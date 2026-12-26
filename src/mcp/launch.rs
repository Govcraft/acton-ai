//! Bringing MCP servers up under supervision.
//!
//! One supervisor actor owns every server actor, so `shutdown_all()` reaches
//! them through the normal cascade and their `before_stop` hooks close the
//! sessions. Servers are brought up concurrently; any failure names the
//! server that caused it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use futures::future::join_all;

use crate::config::McpServerConfig;
use crate::mcp::actor::{
    build_server_actor, AwaitReady, DiscoverTools, DiscoveredTool, McpServerState,
};
use crate::mcp::connector::{validate_transport_shape, ConfigConnector, McpConnector};
use crate::mcp::error::McpError;
use crate::mcp::tools::{McpToolExecutor, McpTools};

/// Name of the actor supervising every MCP server connection.
pub const MCP_SUPERVISOR_NAME: &str = "mcp-supervisor";

/// How many restarts a single server may take inside the window before the
/// supervisor gives up on it.
const MAX_RESTARTS: u32 = 10;

/// The window restart counts are measured over.
const RESTART_WINDOW_SECS: u64 = 60;

/// Delay before the first reconnect attempt, doubling up to [`MAX_BACKOFF_MS`].
const INITIAL_BACKOFF_MS: u64 = 100;

/// Ceiling on the reconnect backoff.
const MAX_BACKOFF_MS: u64 = 5_000;

/// State of the supervising actor. It holds nothing: its whole job is to own
/// the children so the restart engine has somewhere to run.
#[acton_actor]
pub struct McpSupervisorState;

/// Everything needed to bring up one MCP server.
///
/// The connector is injectable so tests drive the production actor and
/// supervision path over an in-memory transport.
#[derive(Debug, Clone)]
pub struct McpServerSpec {
    /// Configured name of the server; the `{server}` in `mcp__{server}__{tool}`.
    pub name: String,
    /// How to establish (and re-establish) the connection.
    pub connector: Arc<dyn McpConnector>,
    /// Allowlist of remote tool names; `None` exposes everything.
    pub enabled_tools: Option<Vec<String>>,
    /// Per-call deadline.
    pub tool_timeout: Duration,
}

impl McpServerSpec {
    /// Builds a spec that connects using `[mcp_servers.*]` configuration.
    ///
    /// # Errors
    ///
    /// [`McpError::invalid_config`] when the entry names neither or both
    /// transports.
    pub fn from_config(name: &str, config: &McpServerConfig) -> Result<Self, McpError> {
        validate_transport_shape(name, config)?;
        acton_mcp::EventPlan::new(name, config)?;
        Ok(Self {
            name: name.to_string(),
            enabled_tools: config.enabled_tools.clone(),
            tool_timeout: config.tool_timeout(),
            connector: ConfigConnector::new(name, config.clone()).shared(),
        })
    }

    /// Builds a spec around an already-constructed connector.
    #[must_use]
    pub fn with_connector(name: impl Into<String>, connector: Arc<dyn McpConnector>) -> Self {
        Self {
            name: name.into(),
            connector,
            enabled_tools: None,
            tool_timeout: Duration::from_secs(crate::config::DEFAULT_MCP_TOOL_TIMEOUT_SECS),
        }
    }

    /// Restricts the exposed tools to the given remote names.
    #[must_use]
    pub fn with_enabled_tools<I, S>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.enabled_tools = Some(tools.into_iter().map(Into::into).collect());
        self
    }

    /// Sets the per-call deadline.
    #[must_use]
    pub fn with_tool_timeout(mut self, timeout: Duration) -> Self {
        self.tool_timeout = timeout;
        self
    }
}

/// Converts a `[mcp_servers]` table into specs, rejecting malformed entries.
///
/// Sorted by name so launch order — and therefore log output — is stable.
///
/// # Errors
///
/// The first [`McpError::invalid_config`] encountered, naming its server.
pub fn specs_from_config(
    servers: &HashMap<String, McpServerConfig>,
) -> Result<Vec<McpServerSpec>, McpError> {
    specs_by_name(servers).into_values().collect()
}

/// What each entry of a `[mcp_servers]` table comes to, by name: a spec, or
/// what is wrong with the entry.
pub(crate) fn specs_by_name(
    servers: &HashMap<String, McpServerConfig>,
) -> BTreeMap<String, Result<McpServerSpec, McpError>> {
    let mut taken = Taken::default();
    let names: BTreeSet<&String> = servers.keys().collect();
    names
        .into_iter()
        .map(|name| {
            let config = &servers[name];
            let spec = McpServerSpec::from_config(name, config)
                .and_then(|spec| taken.claim(name, config).map(|()| spec));
            (name.clone(), spec)
        })
        .collect()
}

/// What the event subscriptions of earlier servers have for themselves.
///
/// A plan protects subscriptions on one peer. Servers in this process also
/// share a filesystem and one set of callback routes.
#[derive(Default, Clone)]
struct Taken {
    files: HashSet<PathBuf>,
    listeners: HashSet<SocketAddr>,
    callbacks: HashSet<reqwest::Url>,
}

impl Taken {
    /// Takes what the server `name` needs, or says what of it is taken and
    /// takes nothing.
    fn claim(&mut self, name: &str, config: &McpServerConfig) -> Result<(), McpError> {
        let mut with = self.clone();
        for sub in config.events.values() {
            if let Some(file) = &sub.cursor_file {
                let path = std::path::absolute(file).map_err(|_| {
                    McpError::invalid_config(name, "could not resolve event cursor file")
                })?;
                if !with.files.insert(path) {
                    return Err(McpError::invalid_config(
                        name,
                        "use a separate cursor file per event subscription",
                    ));
                }
            }
            if let Some(hook) = &sub.webhook {
                let route = reqwest::Url::parse(&hook.url)
                    .map_err(|_| McpError::invalid_config(name, "invalid webhook callback URL"))?;
                if !with.listeners.insert(hook.listen) || !with.callbacks.insert(route) {
                    return Err(McpError::invalid_config(
                        name,
                        "webhooks require distinct listeners and callback URLs",
                    ));
                }
            }
        }
        *self = with;
        Ok(())
    }
}

/// Starts the actor that supervises every MCP server connection.
///
/// # Errors
///
/// [`McpError::invalid_config`] if the supervisor's identifier cannot be built.
pub async fn spawn_mcp_supervisor(
    runtime: &mut ActorRuntime,
) -> Result<SupervisorHandle, McpError> {
    let config = ActorConfig::new_with_name(MCP_SUPERVISOR_NAME)
        .map_err(|e| McpError::invalid_config(MCP_SUPERVISOR_NAME, e.to_string()))?
        .with_supervision_strategy(SupervisionStrategy::OneForOne);

    Ok(runtime
        .new_supervisor_with_config::<McpSupervisorState>(config)
        .start()
        .await)
}

/// Registers one server actor under `supervisor` and returns its restart-stable
/// reference.
///
/// The child is `Permanent` so a self-stop — the actor's way of reporting a
/// dead transport — brings it back, while a parent-initiated shutdown does not.
///
/// # Errors
///
/// [`McpError::connect_failed`] if registration fails.
pub async fn spawn_mcp_server(
    runtime: &ActorRuntime,
    supervisor: &SupervisorHandle,
    spec: &McpServerSpec,
) -> Result<SupervisedChild, McpError> {
    // `for_supervised_child`, not `new_with_name`: the parent link lives in the
    // config the spawner replays, and a child built without it never reports
    // its termination — so it would stop and simply stay down.
    let config = ActorConfig::for_supervised_child(
        format!("mcp-{}", spec.name),
        supervisor.clone(),
        Some(runtime.broker()),
    )
    .map_err(|e| McpError::invalid_config(&spec.name, e.to_string()))?
    .with_restart_policy(RestartPolicy::Permanent)
    .with_restart_limiter(RestartLimiterConfig {
        enabled: true,
        max_restarts: MAX_RESTARTS,
        window_secs: RESTART_WINDOW_SECS,
        initial_backoff_ms: INITIAL_BACKOFF_MS,
        max_backoff_ms: MAX_BACKOFF_MS,
        ..Default::default()
    });

    let blueprint = build_server_actor(
        spec.name.clone(),
        Arc::clone(&spec.connector),
        spec.enabled_tools.clone(),
        spec.tool_timeout,
    );

    supervisor
        .supervise_with::<McpServerState, _>(runtime, config, blueprint)
        .await
        .map_err(|e| McpError::connect_failed(&spec.name, format!("supervision failed: {e}")))
}

/// Says that a server took longer than `limit` to connect or list its tools.
fn too_slow(name: &str, limit: Duration) -> McpError {
    let limit = limit.as_secs_f32();
    McpError::connect_failed(name, format!("it did not start within {limit} seconds"))
}

/// Waits for one server to finish connecting, then discovers its tools.
async fn bring_up(
    name: &str,
    child: &mut SupervisedChild,
) -> Result<Vec<DiscoveredTool>, McpError> {
    let handle = child
        .wait_running()
        .await
        .map_err(|e| McpError::connect_failed(name, format!("actor did not start: {e}")))?;

    // Not a sleep: the actor parks this reply until its connection attempt
    // resolves, so completing it proves the handshake finished.
    let status = handle.ask(AwaitReady).await.map_err(|e| match e {
        AskError::TimedOut { after, .. } => too_slow(name, after),
        e => McpError::connect_failed(name, format!("readiness check failed: {e}")),
    })?;

    if let Some(reason) = status.error {
        // The actor names the server too, for the log. Once is enough.
        let named = McpError::connect_failed(name, "").to_string();
        let reason = reason.strip_prefix(&named).unwrap_or(&reason);
        return Err(McpError::connect_failed(name, reason));
    }

    let discovered = handle
        .ask(DiscoverTools)
        .await
        .map_err(|e| McpError::tool_discovery_failed(name, e.to_string()))?;

    if let Some(reason) = discovered.error {
        return Err(McpError::tool_discovery_failed(name, reason));
    }

    Ok(discovered.tools)
}

/// Brings every configured MCP server up and returns their tools.
///
/// Servers connect concurrently; the whole launch fails on the first server
/// that cannot connect or list its tools, naming it.
///
/// # Errors
///
/// [`McpError`] from whichever server failed.
pub async fn launch_mcp_servers(
    runtime: &mut ActorRuntime,
    specs: &[McpServerSpec],
) -> Result<McpTools, McpError> {
    let mut tools = McpTools::new();
    if specs.is_empty() {
        return Ok(tools);
    }

    let supervisor = spawn_mcp_supervisor(runtime).await?;
    let mut started = Vec::with_capacity(specs.len());
    let result = register_servers(runtime, &supervisor, specs, &mut tools, &mut started).await;
    if let Err(error) = result {
        // A sibling can already be receiving events when a later server
        // fails. Each is stopped before the supervisor, so its last word
        // finds the supervisor's mailbox open.
        super::tools::stop_in_order(&supervisor, &started).await;
        return Err(error);
    }
    tools.supervised_by(supervisor);
    Ok(tools)
}

/// How long one server may take to connect and list its tools before a
/// launch goes on without it. The servers start side by side, so this is
/// also the longest that all of them together hold such a launch up.
const START_LIMIT: Duration = Duration::from_secs(30);

/// Brings up the MCP servers that start, and returns their tools.
///
/// Like [`launch_mcp_servers`], but a server that can't connect or list its
/// tools, or takes longer than 30 seconds, is left out. Its actor is
/// stopped, so it isn't tried again, and [`McpTools::failed`] says why.
///
/// # Errors
///
/// [`McpError`] when the actor that supervises the servers can't start.
pub async fn launch_mcp_servers_that_start(
    runtime: &mut ActorRuntime,
    specs: &[McpServerSpec],
) -> Result<McpTools, McpError> {
    start_within(START_LIMIT, runtime, specs).await
}

/// [`launch_mcp_servers_that_start`] with the limit given.
async fn start_within(
    limit: Duration,
    runtime: &mut ActorRuntime,
    specs: &[McpServerSpec],
) -> Result<McpTools, McpError> {
    let mut tools = McpTools::new();
    if specs.is_empty() {
        return Ok(tools);
    }

    let supervisor = spawn_mcp_supervisor(runtime).await?;
    let runtime = &*runtime;
    let started = join_all(
        specs
            .iter()
            .map(|spec| start_or_stop(limit, runtime, &supervisor, spec)),
    )
    .await;
    for (spec, started) in specs.iter().zip(started) {
        match started {
            Ok((child, discovered)) => register(&mut tools, spec, child, discovered),
            Err(error) => tools.add_failed(&spec.name, error),
        }
    }
    tools.supervised_by(supervisor);
    Ok(tools)
}

/// Starts one server, and stops its actor again when it doesn't come up.
async fn start_or_stop(
    limit: Duration,
    runtime: &ActorRuntime,
    supervisor: &SupervisorHandle,
    spec: &McpServerSpec,
) -> Result<(SupervisedChild, Vec<DiscoveredTool>), McpError> {
    let child = spawn_mcp_server(runtime, supervisor, spec).await?;
    let mut starting = child.clone();
    let started = tokio::time::timeout(limit, bring_up(&spec.name, &mut starting))
        .await
        .unwrap_or_else(|_| Err(too_slow(&spec.name, limit)));
    match started {
        Ok(discovered) => Ok((child, discovered)),
        Err(error) => {
            super::tools::stop_one(supervisor, &child).await;
            Err(error)
        }
    }
}

async fn register_servers(
    runtime: &ActorRuntime,
    supervisor: &SupervisorHandle,
    specs: &[McpServerSpec],
    tools: &mut McpTools,
    started: &mut Vec<SupervisedChild>,
) -> Result<(), McpError> {
    let mut children = Vec::with_capacity(specs.len());
    for spec in specs {
        let child = spawn_mcp_server(runtime, supervisor, spec).await?;
        started.push(child.clone());
        children.push(child);
    }

    let brought_up = join_all(
        specs
            .iter()
            .zip(children.iter_mut())
            .map(|(spec, child)| async move { bring_up(&spec.name, child).await }),
    )
    .await;

    for ((spec, child), discovered) in specs.iter().zip(children).zip(brought_up) {
        register(tools, spec, child, discovered?);
    }

    Ok(())
}

/// Records a server that is up, and its tools.
fn register(
    tools: &mut McpTools,
    spec: &McpServerSpec,
    child: SupervisedChild,
    discovered: Vec<DiscoveredTool>,
) {
    tracing::info!(
        server = %spec.name,
        count = discovered.len(),
        tools = %discovered
            .iter()
            .map(|t| t.definition.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        "MCP server ready"
    );

    tools.add_server(&spec.name, child.clone());
    for tool in discovered {
        let executor = McpToolExecutor::new(
            &spec.name,
            &tool.remote_name,
            child.clone(),
            spec.tool_timeout,
        );
        tools.add_tool(tool.definition, executor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;

    #[test]
    fn specs_are_built_in_name_order() {
        let mut servers = HashMap::new();
        servers.insert("zebra".to_string(), McpServerConfig::stdio("z"));
        servers.insert("alpha".to_string(), McpServerConfig::stdio("a"));

        let specs = specs_from_config(&servers).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].name, "alpha");
        assert_eq!(specs[1].name, "zebra");
    }

    #[test]
    fn subscriptions_on_different_servers_cannot_share_a_checkpoint_or_webhook() {
        let first: McpServerConfig = toml::from_str(
            r#"
            command = "server"
            [events.issues]
            name = "issue.opened"
            mode = "webhook"
            cursor_file = "./issues.json"
            arguments = { project = "docs" }
            [events.issues.webhook]
            url = "https://hooks.example.org/issues"
            listen = "127.0.0.1:9081"
            ttl_ms = 3600000
        "#,
        )
        .unwrap();
        let encoded = toml::to_string(&first).unwrap();
        assert_eq!(toml::from_str::<McpServerConfig>(&encoded).unwrap(), first);
        let mut second = first.clone();
        let sub = second.events.get_mut("issues").unwrap();
        sub.cursor_file = Some("issues.json".into());
        let hook = sub.webhook.as_mut().unwrap();
        hook.listen.set_port(9082);
        let check = |candidate: &McpServerConfig| {
            specs_from_config(&HashMap::from([
                ("a".to_owned(), first.clone()),
                ("b".to_owned(), candidate.clone()),
            ]))
        };
        assert!(check(&second).unwrap_err().to_string().contains("cursor"));
        second.events.get_mut("issues").unwrap().cursor_file = None;
        assert!(check(&second).unwrap_err().to_string().contains("webhook"));
        second
            .events
            .get_mut("issues")
            .unwrap()
            .webhook
            .as_mut()
            .unwrap()
            .url
            .push_str("-other");
        assert_eq!(check(&second).unwrap().len(), 2);
    }

    #[test]
    fn a_malformed_entry_fails_the_whole_table_naming_itself() {
        let mut servers = HashMap::new();
        servers.insert("good".to_string(), McpServerConfig::stdio("a"));
        servers.insert("broken".to_string(), McpServerConfig::default());

        let err = specs_from_config(&servers).unwrap_err();
        assert_eq!(err.server(), "broken");
    }

    #[test]
    fn spec_carries_the_configured_timeout_and_allowlist() {
        let config = McpServerConfig::stdio("npx")
            .with_tool_timeout_secs(7)
            .with_enabled_tools(["read"]);

        let spec = McpServerSpec::from_config("fs", &config).unwrap();
        assert_eq!(spec.tool_timeout, Duration::from_secs(7));
        assert_eq!(
            spec.enabled_tools.as_deref(),
            Some(["read".to_string()].as_slice())
        );
    }

    #[test]
    fn a_malformed_entry_takes_nothing_from_the_others() {
        let parse = |text: &str| toml::from_str::<McpServerConfig>(text).unwrap();
        // The first subscription is fine, the second repeats its file.
        let greedy = parse(
            r#"
            command = "server"
            [events.a]
            name = "a"
            mode = "poll"
            cursor_file = "./shared.json"
            [events.b]
            name = "b"
            mode = "poll"
            cursor_file = "./shared.json"
        "#,
        );
        let modest = parse(
            r#"
            command = "server"
            [events.a]
            name = "a"
            mode = "poll"
            cursor_file = "./shared.json"
        "#,
        );
        let specs = specs_by_name(&HashMap::from([
            ("a-greedy".to_owned(), greedy),
            ("b-modest".to_owned(), modest),
            ("c-empty".to_owned(), McpServerConfig::default()),
        ]));
        assert!(specs["a-greedy"].is_err());
        assert!(specs["b-modest"].is_ok(), "{:?}", specs["b-modest"]);
        assert_eq!(specs["c-empty"].as_ref().unwrap_err().server(), "c-empty");
    }

    /// Never answers, as a server that hangs while it starts.
    #[derive(Debug)]
    struct Silent;

    impl McpConnector for Silent {
        fn server_name(&self) -> &str {
            "silent"
        }

        fn connect(&self) -> crate::mcp::ConnectFuture {
            Box::pin(std::future::pending())
        }
    }

    /// Two of them take as long as one.
    #[tokio::test]
    async fn servers_that_hang_hold_the_launch_up_for_one_limit() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let specs =
            ["one", "two"].map(|name| McpServerSpec::with_connector(name, Arc::new(Silent)));

        let limit = Duration::from_millis(500);
        let began = std::time::Instant::now();
        let tools = start_within(limit, &mut runtime, &specs).await.unwrap();
        let took = began.elapsed();

        assert!(tools.is_empty());
        let failed: Vec<_> = tools.failed().map(|(name, _)| name.as_str()).collect();
        assert_eq!(failed, ["one", "two"]);
        let (_, error) = tools.failed().next().unwrap();
        assert!(error.to_string().contains("0.5 seconds"), "{error}");
        assert!(took < STOP_SLACK, "{took:?}");
        runtime.shutdown_all().await.unwrap();
    }

    /// A program that starts and never speaks. Leaving it out ends it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_program_that_is_left_out_does_not_go_on() {
        let dir = tempfile::tempdir().unwrap();
        let noted = dir.path().join("pid");
        let script = format!("echo $$ > '{}'; exec sleep 300", noted.display());
        let config = McpServerConfig::stdio("sh").with_args(["-c", script.as_str()]);
        let spec = McpServerSpec::from_config("mute", &config).unwrap();
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");

        let tools = start_within(Duration::from_secs(2), &mut runtime, &[spec])
            .await
            .unwrap();

        assert_eq!(tools.failed().count(), 1);
        let pid = std::fs::read_to_string(&noted).expect("it had started");
        let pid = pid.trim().to_string();
        let runs = || {
            let asked = std::process::Command::new("kill")
                .args(["-0", &pid])
                .output();
            asked.expect("kill runs").status.success()
        };
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while runs() {
            assert!(std::time::Instant::now() < until, "{pid} goes on");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        runtime.shutdown_all().await.unwrap();
    }

    /// Room for a slow machine, and less than the limit on stopping a
    /// server that does not let go.
    const STOP_SLACK: Duration = Duration::from_secs(4);

    #[tokio::test]
    async fn no_servers_means_no_supervisor_and_no_tools() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let before = runtime.actor_count();

        let tools = launch_mcp_servers(&mut runtime, &[]).await.unwrap();

        assert!(tools.is_empty());
        assert_eq!(runtime.actor_count(), before, "no actors should be spawned");
        runtime.shutdown_all().await.unwrap();
    }
}
