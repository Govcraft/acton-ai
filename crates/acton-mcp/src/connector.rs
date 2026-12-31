//! Open a new session on each connection attempt. A host can reuse the
//! connector across reconnects and supply a client identity for its application.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use crate::events::{EventError, EventHttp, EventPlan, EventTransport, EXTENSION};
use rmcp::model::ProtocolVersion;
use rmcp::model::{ClientCapabilities, ClientConfig, Implementation};
use rmcp::service::{ClientInitializeError, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::Transport;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use rmcp::{ClientLifecycleMode, ClientServiceExt, RoleClient, ServiceExt};

use tokio::task::JoinSet;

use crate::config::McpServerConfig;
use crate::error::{McpError, McpErrorKind};
use crate::reason;

/// A live MCP client session.
pub type McpService = RunningService<RoleClient, ClientConfig>;

/// A future that yields a connection attempt's outcome.
///
/// This API retains its `Send + Sync` contract for callers that share
/// futures. Acton Reactive 10 also accepts Send-only handler futures.
pub type ConnectFuture =
    Pin<Box<dyn Future<Output = Result<McpService, McpError>> + Send + Sync + 'static>>;

/// Establishes a connection to one MCP server.
///
/// Implementations must be callable repeatedly: the supervisor rebuilds the
/// owning actor on failure and the new incarnation connects again.
pub trait McpConnector: fmt::Debug + Send + Sync + 'static {
    /// The configured name of the server, used in errors and log lines.
    fn server_name(&self) -> &str;

    /// Opens a fresh connection.
    fn connect(&self) -> ConnectFuture;

    /// Subscriptions whose checkpoint state survives reconnections.
    fn events(&self) -> Option<&EventPlan> {
        None
    }

    /// What to tell a person when the server will not start or its first
    /// call fails, because of how this connector starts it: for one, that
    /// it is started without an environment variable it may need.
    fn start_hint(&self) -> Option<String> {
        None
    }

    /// `text`, which the server wrote in an error, without what this
    /// connector reaches the server with: its address, with any password or
    /// key in it, and its token.
    ///
    /// A connector that needs neither returns the text as it is.
    fn without_keys(&self, text: String) -> String {
        text
    }
}

/// Runs `fut` on its own task and yields its output through a oneshot channel.
///
/// The receiver provides a `Sync` future for Send-only operations. Dropping
/// the receiver leaves the spawned task running. Prefer awaiting an operation
/// directly when its lifetime should follow the caller.
///
/// `None` means the task was cancelled or panicked before producing a value.
pub fn detached<F, T>(fut: F) -> impl Future<Output = Option<T>> + Send + Sync + 'static
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let _ = tx.send(fut.await);
    });
    async move { rx.await.ok() }
}

/// The default identity for callers using this crate directly.
#[must_use]
pub fn client_info() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
    )
}

/// A validated, ready-to-build transport description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportPlan {
    /// Spawn a child process and speak MCP over its stdio.
    #[non_exhaustive]
    Stdio {
        /// Program to execute.
        command: String,
        /// Arguments passed to the program.
        args: Vec<String>,
        /// Additional environment variables for the child.
        env: HashMap<String, String>,
        /// Variables of this process the child is started without.
        env_remove: Vec<String>,
        /// Working directory for the child.
        cwd: Option<PathBuf>,
    },
    /// Speak MCP over a streamable-HTTP endpoint.
    #[non_exhaustive]
    Http {
        /// Endpoint URL.
        url: String,
        /// Bearer token, already resolved from the environment.
        ///
        /// Stored without the `Bearer ` prefix: rmcp's reqwest client applies
        /// `bearer_auth`, which adds the scheme itself.
        token: Option<String>,
    },
}

/// Rejects a server definition that names neither or both transports.
///
/// Pure; called at launch so a malformed `[mcp_servers.*]` block fails fast
/// with the offending name rather than at first use.
///
/// # Errors
///
/// [`McpError::invalid_config`] when `command` and `url` are both set or both
/// absent, or when a set value is blank.
pub fn validate_transport_shape(server: &str, config: &McpServerConfig) -> Result<(), McpError> {
    match (config.command.as_deref(), config.url.as_deref()) {
        (Some(value), None) | (None, Some(value)) if value.trim().is_empty() => Err(
            McpError::invalid_config(server, "the selected transport cannot be blank"),
        ),
        (Some(_), None) | (None, Some(_)) => Ok(()),
        (Some(_), Some(_)) => Err(McpError::invalid_config(
            server,
            "set either `command` (stdio) or `url` (streamable HTTP), not both",
        )),
        (None, None) => Err(McpError::invalid_config(
            server,
            "set either `command` (stdio) or `url` (streamable HTTP)",
        )),
    }
}

/// Resolves a server definition into a [`TransportPlan`].
///
/// Pure with respect to `env_lookup`, which supplies environment variables so
/// the resolution — including the "named but unset" rejection — is unit
/// testable without touching the process environment.
///
/// # Errors
///
/// - [`McpError::invalid_config`] for a malformed transport selection.
/// - [`McpError::invalid_config`] when `auth_token_env` names a variable that
///   is unset or empty; connecting unauthenticated instead would silently
///   downgrade the caller's intent.
pub fn plan_transport(
    server: &str,
    config: &McpServerConfig,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<TransportPlan, McpError> {
    validate_transport_shape(server, config)?;

    if let Some(command) = config.command.as_deref() {
        return Ok(TransportPlan::Stdio {
            command: command.trim().to_string(),
            args: config.args.clone(),
            env: config.env.clone(),
            env_remove: config.env_kept_from_child(),
            cwd: config.cwd.clone(),
        });
    }

    let url = config
        .url
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .to_string();

    let token = match config.auth_token_env.as_deref() {
        None => None,
        Some(var) => {
            let value = env_lookup(var).unwrap_or_default();
            if value.trim().is_empty() {
                return Err(McpError::invalid_config(
                    server,
                    format!("auth_token_env names '{var}', which is unset or empty"),
                ));
            }
            Some(value)
        }
    };

    Ok(TransportPlan::Http { url, token })
}

/// The production connector: builds a transport from `[mcp_servers.*]`
/// configuration and performs the MCP handshake.
#[derive(Debug, Clone)]
pub struct ConfigConnector {
    server_name: String,
    config: McpServerConfig,
    client: ClientConfig,
    discover_events: bool,
    events: Result<Option<EventPlan>, McpError>,
}

impl ConfigConnector {
    /// Creates a connector for a configured server.
    #[must_use]
    pub fn new(server_name: impl Into<String>, config: McpServerConfig) -> Self {
        let server_name = server_name.into();
        let events = (!config.events.is_empty())
            .then(|| EventPlan::new(&server_name, &config))
            .transpose();
        Self {
            server_name,
            config,
            client: client_info(),
            discover_events: false,
            events,
        }
    }

    /// Present the embedding application's identity and capabilities on each handshake.
    #[must_use]
    pub fn with_client(mut self, client: ClientConfig) -> Self {
        self.client = client;
        self
    }

    /// Negotiate Events even without a preconfigured subscription. Call
    /// [`crate::events::list_events`] on the connected peer to discover names
    /// and schemas before building an [`EventPlan`].
    #[must_use]
    pub fn with_event_discovery(mut self) -> Self {
        self.discover_events = true;
        if let Err(error) = crate::events::validate_endpoint(&self.server_name, &self.config) {
            self.events = Err(error);
        }
        self
    }

    /// Wraps this connector for installation on an actor.
    #[must_use]
    pub fn shared(self) -> Arc<dyn McpConnector> {
        Arc::new(self)
    }
}

impl McpConnector for ConfigConnector {
    fn events(&self) -> Option<&EventPlan> {
        self.events.as_ref().ok()?.as_ref()
    }

    fn server_name(&self) -> &str {
        &self.server_name
    }

    fn start_hint(&self) -> Option<String> {
        self.config.withheld_env_hint(&self.server_name)
    }

    fn without_keys(&self, text: String) -> String {
        let Some(url) = self.config.url.as_deref().map(str::trim) else {
            return text;
        };
        let token = self.config.auth_token_env.as_deref();
        let token = token.and_then(|name| std::env::var(name).ok());
        reason::without_keys(text, url, token.as_deref())
    }

    fn connect(&self) -> ConnectFuture {
        let server = self.server_name.clone();
        let client = self.client.clone();
        let events = self
            .events
            .as_ref()
            .map(|plan| self.discover_events || plan.is_some())
            .map_err(Clone::clone);
        // Planned per attempt, not once at launch, so a reconnect picks up a
        // token that was rotated in the environment since the last one. The
        // variables a child is started without come from the configuration
        // this connector keeps, so a restarted server loses the same ones.
        let plan = plan_transport(&server, &self.config, |var| std::env::var(var).ok());

        Box::pin(async move {
            let plan = plan?;
            let events = events?;
            let owned_server = server.clone();
            // On a task of its own, for a future that is `Sync`. It goes with
            // the attempt: a server that hangs while it starts must not go
            // on when nobody waits for it any more.
            let mut attempt = JoinSet::new();
            attempt.spawn(async move { open(&owned_server, plan, client, events).await });
            match attempt.join_next().await {
                Some(Ok(opened)) => opened,
                _ => Err(McpError::connect_failed(&server, "connect task cancelled")),
            }
        })
    }
}

// rmcp's HTTP client uses reqwest 0.13. In no-provider mode reqwest
// expects the embedding process to have selected a rustls provider.
#[cfg(all(feature = "tls-custom", not(feature = "tls")))]
fn prepare_tls(server: &str) -> Result<(), McpError> {
    use rustls::crypto::CryptoProvider;
    if CryptoProvider::get_default().is_none() {
        return Err(McpError::invalid_config(
            server,
            "install a rustls provider before connecting or enable the default tls feature",
        ));
    }
    Ok(())
}

async fn serve_events(
    server: &str,
    mut client: ClientConfig,
    transport: impl Transport<RoleClient> + 'static,
) -> Result<McpService, McpError> {
    client
        .capabilities
        .extensions
        .get_or_insert_with(Default::default)
        .entry(EXTENSION.to_owned())
        .or_default();
    let mode = ClientLifecycleMode::Discover {
        preferred_versions: vec![ProtocolVersion::V_2026_07_28],
    };
    let failure = |error| {
        McpError::new(McpErrorKind::EventDiscovery {
            server: server.to_owned(),
            error,
        })
    };
    tokio::time::timeout(
        std::time::Duration::from_secs(15),
        client.serve_with_lifecycle(EventTransport::new(transport), mode),
    )
    .await
    .map_err(|_| failure(EventError::Timeout))?
    .map_err(|error| {
        failure(match error {
            e if e.is_authorization_required() || e.auth_challenge().is_some() => {
                EventError::Forbidden
            }
            ClientInitializeError::JsonRpcError(e) => EventError::from_rpc(e),
            ClientInitializeError::TransportError { error, .. } => {
                EventError::from_transport(&error)
            }
            ClientInitializeError::ConnectionClosed(_) => EventError::Disconnected,
            ClientInitializeError::NoCompatibleProtocolVersion { .. } => EventError::Unavailable,
            _ => EventError::InvalidResponse,
        })
    })
}

/// The command that starts a stdio server: this process's environment
/// without `env_remove`, then with `env` set.
fn child_command(
    command: &str,
    args: &[String],
    env: &HashMap<String, String>,
    env_remove: &[String],
    cwd: Option<&std::path::Path>,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(command);
    cmd.args(args);
    for name in env_remove {
        cmd.env_remove(name);
    }
    for (key, value) in env {
        cmd.env(key, value);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    // A server speaks over its pipes. Windows would open a console window for
    // it as well when this program has none, and the window would stay for as
    // long as the server runs.
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Builds the transport described by `plan` and completes the MCP handshake.
async fn open(
    server: &str,
    plan: TransportPlan,
    client: ClientConfig,
    events: bool,
) -> Result<McpService, McpError> {
    match plan {
        TransportPlan::Stdio {
            command,
            args,
            env,
            env_remove,
            cwd,
        } => {
            let mut cmd = child_command(&command, &args, &env, &env_remove, cwd.as_deref());

            if events {
                cmd.kill_on_drop(true);
                let (transport, _) = TokioChildProcess::builder(cmd)
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .map_err(|_| McpError::connect_failed(server, "failed to start MCP server"))?;
                return serve_events(server, client, transport).await;
            }
            let transport = TokioChildProcess::new(cmd).map_err(|e| {
                McpError::connect_failed(server, format!("failed to spawn '{command}': {e}"))
            })?;

            client
                .serve(transport)
                .await
                .map_err(|e| McpError::connect_failed(server, reason::not_ready(&e)))
        }
        TransportPlan::Http { url, token } => {
            #[cfg(all(feature = "tls-custom", not(feature = "tls")))]
            prepare_tls(server)?;
            let mut http_config = StreamableHttpClientTransportConfig::with_uri(url.clone());
            http_config.auth_header.clone_from(&token);
            if events {
                let builder = || {
                    reqwest::Client::builder()
                        .redirect(reqwest::redirect::Policy::none())
                        .retry(reqwest::retry::never())
                };
                let http = match builder().build() {
                    Ok(http) => http,
                    Err(_) => with_bundled_roots(builder())
                        .build()
                        .map_err(|_| no_http_client(server))?,
                };
                let transport = StreamableHttpClientTransport::with_client(
                    EventHttp(http),
                    http_config.reinit_on_expired_session(false),
                );
                return serve_events(server, client, transport).await;
            }
            let http = plain_client().map_err(|_| no_http_client(server))?;
            let transport =
                StreamableHttpClientTransport::with_client(EventHttp(http), http_config);

            client.serve(transport).await.map_err(|e| {
                let why = reason::without_keys(reason::not_ready(&e), &url, token.as_deref());
                McpError::connect_failed(server, format!("{}: {why}", reason::place(&url)))
            })
        }
    }
}

/// The client for a server without Events, set up like the transport's own.
/// That one panics where the system has no CA certificates, as in a slim
/// container image, even for a server reached over plain HTTP. Here it gets
/// some.
fn plain_client() -> reqwest::Result<reqwest::Client> {
    let builder = || {
        reqwest::Client::builder()
            .pool_max_idle_per_host(0)
            .redirect(same_origin_redirects())
    };
    builder()
        .build()
        .or_else(|_| with_bundled_roots(builder()).build())
}

fn no_http_client(server: &str) -> McpError {
    McpError::connect_failed(server, "could not create HTTP client")
}

/// Adds Mozilla's root certificates, which the model clients always use, for
/// a system that has none of its own.
fn with_bundled_roots(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    #[cfg(any(feature = "tls", feature = "tls-custom"))]
    let builder = builder.tls_certs_merge(
        webpki_root_certs::TLS_SERVER_ROOT_CERTS
            .iter()
            .filter_map(|der| reqwest::Certificate::from_der(der).ok()),
    );
    builder
}

/// The redirects the transport's own client follows: those that keep the
/// method and body, and stay on the server the credentials are meant for.
fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let keeps_body = matches!(attempt.status().as_u16(), 307 | 308);
        let same_origin = attempt
            .previous()
            .first()
            .is_some_and(|first| first.origin() == attempt.url().origin());
        if !keeps_body || !same_origin {
            attempt.stop()
        } else if attempt.previous().len() > 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn stdio_config_plans_a_child_process() {
        let config = McpServerConfig::stdio("npx")
            .with_args(["-y", "server"])
            .with_env_var("FOO", "bar")
            .with_cwd("/tmp");

        let plan = plan_transport("fs", &config, no_env).unwrap();
        match plan {
            TransportPlan::Stdio {
                command,
                args,
                env,
                env_remove,
                cwd,
            } => {
                assert!(env_remove.is_empty());
                assert_eq!(command, "npx");
                assert_eq!(args, vec!["-y".to_string(), "server".to_string()]);
                assert_eq!(env.get("FOO").map(String::as_str), Some("bar"));
                assert_eq!(cwd, Some(PathBuf::from("/tmp")));
            }
            other => panic!("expected stdio, got {other:?}"),
        }
    }

    fn removed(config: &McpServerConfig) -> Vec<String> {
        match plan_transport("fs", config, no_env).unwrap() {
            TransportPlan::Stdio { env_remove, .. } => env_remove,
            other => panic!("expected stdio, got {other:?}"),
        }
    }

    #[test]
    fn a_child_is_planned_without_the_withheld_variables_every_time() {
        let config = McpServerConfig::stdio("server")
            .with_withheld_env(["A_KEY", "B_KEY"])
            .with_inherit_env(["B_KEY"]);
        let connector = ConfigConnector::new("fs", config.clone());

        // A restart plans again from the same configuration.
        assert_eq!(removed(&config), ["A_KEY"]);
        assert_eq!(removed(&connector.config), ["A_KEY"]);
        assert_eq!(connector.start_hint(), config.withheld_env_hint("fs"));
        assert!(connector.start_hint().is_some());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_child_starts_without_a_removed_variable_and_with_a_set_one() {
        // Any variable this process has will do: the child must not see it.
        let (name, _) = std::env::vars()
            .find(|(name, value)| name != "PATH" && !value.is_empty())
            .expect("the test process has an environment");
        let script = format!("printf '%s|%s' \"${{{name}-unset}}\" \"$ACTON_MCP_SET\"");
        let args = ["-c".to_string(), script];
        let env = HashMap::from([("ACTON_MCP_SET".to_string(), "set".to_string())]);

        let kept = child_command("/bin/sh", &args, &env, &[], None)
            .output()
            .await
            .unwrap();
        assert_ne!(String::from_utf8_lossy(&kept.stdout), "unset|set");

        let removed = child_command("/bin/sh", &args, &env, &[name], None)
            .output()
            .await
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&removed.stdout), "unset|set");
    }

    #[test]
    fn http_config_without_auth_plans_a_tokenless_endpoint() {
        let config = McpServerConfig::http("https://example.test/mcp");
        let plan = plan_transport("remote", &config, no_env).unwrap();
        assert_eq!(
            plan,
            TransportPlan::Http {
                url: "https://example.test/mcp".to_string(),
                token: None,
            }
        );
    }

    #[test]
    fn auth_token_env_is_resolved_without_a_bearer_prefix() {
        let config =
            McpServerConfig::http("https://example.test/mcp").with_auth_token_env("MCP_TOKEN");

        let plan = plan_transport("remote", &config, |var| {
            (var == "MCP_TOKEN").then(|| "secret-value".to_string())
        })
        .unwrap();

        assert_eq!(
            plan,
            TransportPlan::Http {
                url: "https://example.test/mcp".to_string(),
                token: Some("secret-value".to_string()),
            }
        );
    }

    #[test]
    fn missing_auth_token_env_is_an_error_not_an_anonymous_connection() {
        let config =
            McpServerConfig::http("https://example.test/mcp").with_auth_token_env("MCP_TOKEN");

        let err = plan_transport("remote", &config, no_env).unwrap_err();
        assert_eq!(err.server(), "remote");
        assert!(err.to_string().contains("MCP_TOKEN"));
    }

    #[test]
    fn blank_auth_token_env_is_an_error() {
        let config =
            McpServerConfig::http("https://example.test/mcp").with_auth_token_env("MCP_TOKEN");

        let err = plan_transport("remote", &config, |_| Some("   ".to_string())).unwrap_err();
        assert!(err.to_string().contains("unset or empty"));
    }

    #[test]
    fn both_transports_is_rejected() {
        let mut config = McpServerConfig::stdio("npx");
        config.url = Some("https://example.test/mcp".to_string());

        let err = validate_transport_shape("both", &config).unwrap_err();
        assert!(err.to_string().contains("not both"));
        assert!(plan_transport("both", &config, no_env).is_err());
    }

    #[test]
    fn neither_transport_is_rejected() {
        let config = McpServerConfig::default();
        let err = validate_transport_shape("empty", &config).unwrap_err();
        assert!(err.to_string().contains("either"));
    }

    #[test]
    fn blank_command_counts_as_absent() {
        let config = McpServerConfig::stdio("   ");
        assert!(validate_transport_shape("blank", &config).is_err());
    }

    #[test]
    fn blank_command_does_not_override_an_http_endpoint() {
        let mut config = McpServerConfig::http("https://example.test/mcp");
        config.command = Some(" ".to_owned());
        assert!(plan_transport("ambiguous", &config, no_env).is_err());
    }

    #[cfg(all(feature = "tls-custom", not(feature = "tls")))]
    #[test]
    fn missing_custom_provider_returns_an_error_before_building_the_client() {
        assert!(prepare_tls("catalog").is_err());
    }

    #[tokio::test]
    async fn detached_forwards_the_inner_output() {
        let value = detached(async { 41_u32 + 1 }).await;
        assert_eq!(value, Some(42));
    }

    #[tokio::test]
    async fn detached_reports_none_when_the_task_panics() {
        let value = detached(async { panic!("boom") }).await;
        assert_eq!(value, None::<u32>);
    }
}
