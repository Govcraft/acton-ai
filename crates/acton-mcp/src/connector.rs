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

use crate::config::McpServerConfig;
use crate::error::{McpError, McpErrorKind};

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
    Stdio {
        /// Program to execute.
        command: String,
        /// Arguments passed to the program.
        args: Vec<String>,
        /// Additional environment variables for the child.
        env: HashMap<String, String>,
        /// Working directory for the child.
        cwd: Option<PathBuf>,
    },
    /// Speak MCP over a streamable-HTTP endpoint.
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

    fn connect(&self) -> ConnectFuture {
        let server = self.server_name.clone();
        let client = self.client.clone();
        let events = self
            .events
            .as_ref()
            .map(|plan| self.discover_events || plan.is_some())
            .map_err(Clone::clone);
        // Planned per attempt, not once at launch, so a reconnect picks up a
        // token that was rotated in the environment since the last one.
        let plan = plan_transport(&server, &self.config, |var| std::env::var(var).ok());

        Box::pin(async move {
            let plan = plan?;
            let events = events?;
            let owned_server = server.clone();
            let attempt = async move { open(&owned_server, plan, client, events).await };
            detached(attempt)
                .await
                .unwrap_or_else(|| Err(McpError::connect_failed(&server, "connect task cancelled")))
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
            cwd,
        } => {
            let mut cmd = tokio::process::Command::new(&command);
            cmd.args(&args);
            for (key, value) in &env {
                cmd.env(key, value);
            }
            if let Some(dir) = &cwd {
                cmd.current_dir(dir);
            }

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
                .map_err(|e| McpError::connect_failed(server, e.to_string()))
        }
        TransportPlan::Http { url, token } => {
            #[cfg(all(feature = "tls-custom", not(feature = "tls")))]
            prepare_tls(server)?;
            let mut http_config = StreamableHttpClientTransportConfig::with_uri(url.clone());
            http_config.auth_header = token;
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
            // The transport's own client panics where the system has no CA
            // certificates, as in a slim container image, even for a server
            // reached over plain HTTP. There it gets one that has some.
            let transport = if reqwest::Client::builder().build().is_ok() {
                StreamableHttpClientTransport::from_config(http_config)
            } else {
                let http = with_bundled_roots(reqwest::Client::builder())
                    .pool_max_idle_per_host(0)
                    .redirect(same_origin_redirects())
                    .build()
                    .map_err(|_| no_http_client(server))?;
                StreamableHttpClientTransport::with_client(http, http_config)
            };

            client
                .serve(transport)
                .await
                .map_err(|e| McpError::connect_failed(server, format!("{url}: {e}")))
        }
    }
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
                cwd,
            } => {
                assert_eq!(command, "npx");
                assert_eq!(args, vec!["-y".to_string(), "server".to_string()]);
                assert_eq!(env.get("FOO").map(String::as_str), Some("bar"));
                assert_eq!(cwd, Some(PathBuf::from("/tmp")));
            }
            other => panic!("expected stdio, got {other:?}"),
        }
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
