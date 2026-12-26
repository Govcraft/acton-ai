//! The `config` command — show the resolved configuration.
//!
//! Prints which file the CLI loaded (or was told to load via `--config`),
//! the full search order with a marker on the matching path, the database
//! path, and every effective value after merging config and CLI overrides.
//! Use this to debug "which TOML is winning?" questions.

use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::runtime::resolve_db_path;
use crate::cli::ConfigSource;
use crate::config::{self, ActonAIConfig, NamedProviderConfig};
use serde::Serialize;
use std::path::Path;

/// Options for the config command.
#[derive(Debug, clap::Args)]
pub struct ConfigArgs {}

/// Source of the effective default provider, surfaced so operators can tell
/// at a glance whether a `--provider` override won or the TOML value did.
#[derive(Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
enum DefaultSource {
    /// Explicit `default_provider` key in the loaded TOML.
    Config,
    /// `--provider` flag on the CLI.
    CliOverride,
    /// Only one provider was defined, so it's the de-facto default.
    InferredSingle,
    /// Multiple providers, including one named `default`.
    InferredNamed,
    /// No default could be resolved.
    None,
}

/// One entry in the search-path view, with `used = true` on the path that
/// would actually load.
#[derive(Debug, Serialize)]
struct SearchPathEntry {
    path: String,
    exists: bool,
    used: bool,
}

#[derive(Debug, Serialize)]
struct DefaultProviderInfo {
    effective: Option<String>,
    source: DefaultSource,
    cli_override: Option<String>,
}

#[derive(Debug, Serialize)]
struct ConfigReport {
    schema_version: u32,
    config_path: Option<String>,
    search_paths: Vec<SearchPathEntry>,
    db_path: String,
    default_provider: DefaultProviderInfo,
    config: ActonAIConfig,
    /// Settings of the folder's own file that are held back until the
    /// person agrees to it. They are not in `config`.
    held_back: Vec<crate::cli::project_config::Held>,
}

const SCHEMA_VERSION: u32 = 1;

/// Execute the config command.
pub fn execute<'a>(
    _args: &ConfigArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
) -> Result<(), CliError> {
    let report = build_report(config_path.into(), provider_override)?;

    match output.mode() {
        OutputMode::Json => output.write_json(&report)?,
        OutputMode::Plain => write_plain(output, &report)?,
    }

    Ok(())
}

fn build_report(
    source: ConfigSource<'_>,
    provider_override: Option<&str>,
) -> Result<ConfigReport, CliError> {
    let search = config::search_paths();
    let (config, resolved, held_back) = source.listed()?;
    let cfg = scrub_secrets(config);
    let db_path = resolve_db_path(source.explicit, &cfg);

    let search_paths = search
        .into_iter()
        .map(|p| SearchPathEntry {
            used: resolved.as_ref().is_some_and(|r| paths_equal(r, &p)),
            exists: p.exists(),
            path: p.to_string_lossy().into_owned(),
        })
        .collect::<Vec<_>>();

    let (effective, source) = resolve_default_provider(&cfg, provider_override);

    Ok(ConfigReport {
        schema_version: SCHEMA_VERSION,
        config_path: resolved.as_ref().map(|p| p.to_string_lossy().into_owned()),
        search_paths,
        db_path,
        default_provider: DefaultProviderInfo {
            effective,
            source,
            cli_override: provider_override.map(str::to_string),
        },
        config: cfg,
        held_back,
    })
}

/// Canonicalize when possible so `./acton-ai.toml` matches an absolute path
/// to the same file; fall back to a literal compare for paths that don't yet
/// exist.
fn paths_equal(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ac), Ok(bc)) => ac == bc,
        _ => a == b,
    }
}

/// Replaces every credential the config can hold with a marker, so the
/// result is safe to print or to store beside a run.
///
/// The fields that are credentials by name go outright. The rest are the
/// places one can hide: a URL with a password in it, an MCP server's
/// arguments, and the provider-specific request fields. Those keep their
/// shape and lose only what is named or shaped like a credential.
pub(crate) fn scrub_secrets(mut cfg: ActonAIConfig) -> ActonAIConfig {
    use crate::cli::redact::{self, REDACTED};

    for provider in cfg.providers.values_mut() {
        if provider.api_key.is_some() {
            provider.api_key = Some(REDACTED.to_string());
        }
        if let Some(base_url) = provider.base_url.as_mut() {
            *base_url = redact::url(base_url);
        }
        provider.extra_body = scrub_extra_body(&provider.extra_body);
    }
    for job in cfg.jobs.iter_mut().flat_map(|jobs| jobs.values_mut()) {
        job.extra_body = scrub_extra_body(&job.extra_body);
    }
    for server in cfg.mcp_servers.values_mut() {
        // A child process may receive credentials through any env variable.
        for value in server.env.values_mut() {
            REDACTED.clone_into(value);
        }
        server.args = redact::arguments(&server.args);
        if let Some(url) = server.url.as_mut() {
            *url = redact::url(url);
        }
        // What a server is asked to send events about, and where it is to
        // send them: free-form arguments and one more address.
        for event in server.events.values_mut() {
            let mut arguments = serde_json::Value::Object(std::mem::take(&mut event.arguments));
            redact::json(&mut arguments);
            if let serde_json::Value::Object(scrubbed) = arguments {
                event.arguments = scrubbed;
            }
            if let Some(webhook) = event.webhook.as_mut() {
                webhook.url = redact::url(&webhook.url);
            }
        }
    }
    // A search server of one's own is reached at an address, and an
    // address can carry a password.
    if let Some(base_url) = cfg
        .web_search
        .as_mut()
        .and_then(|search| search.base_url.as_mut())
    {
        *base_url = redact::url(base_url);
    }
    // A database can be named by an address as well as by a path. A path
    // comes back as it was.
    for path in [
        cfg.persistence
            .as_mut()
            .and_then(|held| held.db_path.as_mut()),
        cfg.checkpoint
            .as_mut()
            .and_then(|held| held.db_path.as_mut()),
    ]
    .into_iter()
    .flatten()
    {
        *path = redact::url(path);
    }
    // Telemetry headers are how a collector is authenticated, so their values
    // are bearer tokens as surely as `api_key` is. Scrubbed here as well as at
    // the render site, so the secret is gone from the value itself rather than
    // relying on every future printer to remember.
    if let Some(telemetry) = cfg.telemetry.as_mut() {
        for value in telemetry.headers.values_mut() {
            REDACTED.clone_into(value);
        }
        if let Some(endpoint) = telemetry.otlp_endpoint.as_mut() {
            *endpoint = redact::url(endpoint);
        }
    }
    cfg
}

/// Provider-specific request fields with their credentials removed.
pub(in crate::cli) fn scrub_extra_body(
    extra_body: &crate::llm::ExtraBody,
) -> crate::llm::ExtraBody {
    if extra_body.is_empty() {
        return extra_body.clone();
    }
    let mut fields = serde_json::Value::Object(extra_body.as_object().clone());
    crate::cli::redact::json(&mut fields);
    // Redacting replaces values and never adds a field, so what was a valid
    // body still is. Should that ever stop being true, nothing is kept.
    crate::llm::ExtraBody::try_from(fields).unwrap_or_default()
}

fn resolve_default_provider(
    cfg: &ActonAIConfig,
    provider_override: Option<&str>,
) -> (Option<String>, DefaultSource) {
    if let Some(name) = provider_override {
        return (Some(name.to_string()), DefaultSource::CliOverride);
    }
    let Some(name) = cfg.effective_default() else {
        return (None, DefaultSource::None);
    };
    let source = if cfg.default_provider.is_some() {
        DefaultSource::Config
    } else if cfg.providers.len() == 1 {
        DefaultSource::InferredSingle
    } else {
        DefaultSource::InferredNamed
    };
    (Some(name.to_owned()), source)
}

fn write_plain(output: &OutputWriter, report: &ConfigReport) -> Result<(), CliError> {
    let cfg_path = report
        .config_path
        .clone()
        .unwrap_or_else(|| "<none — using built-in defaults>".to_string());
    output.write_line(&format!("Config file:      {cfg_path}"))?;
    output.write_line(&format!("Database path:    {}", report.db_path))?;
    if !report.held_back.is_empty() {
        output.write_line("")?;
        output.write_line(&crate::cli::project_config::note_for_a_listing(
            &report.held_back,
        ))?;
    }

    output.write_line("")?;
    output.write_line("Search paths (first match wins):")?;
    for entry in &report.search_paths {
        let marker = match (entry.used, entry.exists) {
            (true, _) => "[*]",
            (false, true) => "[.]",
            (false, false) => "[ ]",
        };
        output.write_line(&format!("  {marker} {}", entry.path))?;
    }
    output.write_line("  ([*] loaded  [.] present but not loaded  [ ] absent)")?;

    output.write_line("")?;
    let def = &report.default_provider;
    let default_display = def.effective.as_deref().unwrap_or("<none>");
    let source_str = match def.source {
        DefaultSource::Config => "from config",
        DefaultSource::CliOverride => "from --provider",
        DefaultSource::InferredSingle => "inferred (single provider)",
        DefaultSource::InferredNamed => "inferred (provider named default)",
        DefaultSource::None => "unresolved",
    };
    output.write_line(&format!(
        "Default provider: {default_display}  ({source_str})"
    ))?;
    if let Some(ovr) = &def.cli_override {
        output.write_line(&format!("  --provider override: {ovr}"))?;
    }

    output.write_line("")?;
    let providers = &report.config.providers;
    if providers.is_empty() {
        output.write_line("Providers: <none defined>")?;
    } else {
        output.write_line(&format!("Providers ({}):", providers.len()))?;
        let mut names: Vec<&String> = providers.keys().collect();
        names.sort();
        for name in names {
            if let Some(p) = providers.get(name) {
                write_provider_plain(output, name, p)?;
            }
        }
    }

    if let Some(defaults) = &report.config.defaults {
        output.write_line("")?;
        output.write_line("Defaults:")?;
        if let Some(r) = defaults.max_tool_rounds {
            output.write_line(&format!("  max_tool_rounds: {r}"))?;
        }
    }

    if let Some(ctx) = &report.config.context {
        output.write_line("")?;
        output.write_line("Context window:")?;
        if let Some(m) = ctx.max_tokens {
            output.write_line(&format!("  max_tokens:            {m}"))?;
        }
        if let Some(r) = ctx.reserved_for_response {
            output.write_line(&format!("  reserved_for_response: {r}"))?;
        }
        if let Some(s) = &ctx.strategy {
            output.write_line(&format!("  strategy:              {s}"))?;
        }
        // Whether compaction is *on* is the first thing to report, because
        // the threshold and turn-count keys can be present and still inert —
        // a reader who sees only the numbers would assume otherwise.
        if let Some(enabled) = ctx.auto_compact {
            output.write_line(&format!(
                "  auto_compact:          {}",
                if enabled { "enabled" } else { "disabled" },
            ))?;
        }
        if let Some(t) = ctx.compact_threshold {
            output.write_line(&format!("  compact_threshold:     {t}"))?;
        }
        if let Some(k) = ctx.keep_recent_turns {
            output.write_line(&format!("  keep_recent_turns:     {k}"))?;
        }
        if let Some(k) = ctx.keep_tool_rounds {
            output.write_line(&format!("  keep_tool_rounds:      {k}"))?;
        }
        if let Some(k) = ctx.tool_history_tokens {
            output.write_line(&format!("  tool_history_tokens:   {k}"))?;
        }
    }

    if let Some(budget) = &report.config.budget {
        output.write_line("")?;
        output.write_line("Budget:")?;
        if let Some(total) = budget.total_usd {
            output.write_line(&format!("  total_usd:        {total:.2}"))?;
        }
        if let Some(percent) = budget.warn_at_percent {
            output.write_line(&format!("  warn_at_percent:  {percent}"))?;
        }
        if let Some(allow) = budget.allow_unpriced {
            output.write_line(&format!("  allow_unpriced:   {allow}"))?;
        }
        for (name, cap) in &budget.providers {
            output.write_line(&format!("  provider {name}: {cap:.2}"))?;
        }
        for (name, cap) in &budget.provider_tokens {
            output.write_line(&format!("  provider {name}: {cap} tokens"))?;
        }
    }

    if let Some(telemetry) = &report.config.telemetry {
        output.write_line("")?;
        output.write_line("Telemetry:")?;
        if let Some(endpoint) = &telemetry.otlp_endpoint {
            output.write_line(&format!("  otlp_endpoint:         {endpoint}"))?;
        }
        if let Some(name) = &telemetry.service_name {
            output.write_line(&format!("  service_name:          {name}"))?;
        }
        if let Some(secs) = telemetry.metrics_interval_secs {
            output.write_line(&format!("  metrics_interval_secs: {secs}"))?;
        }
        // Header names, never header values: these carry bearer tokens, and
        // `acton-ai config` is the command people paste into issues.
        for name in telemetry.headers.keys() {
            output.write_line(&format!("  header {name}: [redacted]"))?;
        }
    }

    if let Some(introspection) = &report.config.introspection {
        output.write_line("")?;
        output.write_line("Introspection:")?;
        output.write_line(&format!(
            "  enabled:          {}",
            introspection.is_enabled()
        ))?;
        match crate::introspection::IntrospectionConfig::resolve(
            introspection.socket_path.clone(),
            introspection.socket_mode,
        ) {
            Ok(resolved) => {
                match &resolved.socket_path {
                    Some(path) => {
                        output.write_line(&format!("  socket_path:      {}", path.display()))?;
                    }
                    // Deliberately not the resolved default: that name carries
                    // a PID, and the only PID available here is this
                    // short-lived `config` process, so printing it would name a
                    // socket that has never existed. The directory is the part
                    // that is actually true, and it is where the commands look.
                    None => {
                        output.write_line(&format!(
                            "  socket_path:      (default: a per-process socket under {})",
                            crate::introspection::default_socket_dir().display()
                        ))?;
                    }
                }
                output.write_line(&format!("  socket_mode:      {:#o}", resolved.socket_mode))?;
            }
            // Reporting the rejection here beats hiding it: `acton-ai config`
            // is where someone looks after a launch failed, and a section that
            // simply vanished would send them hunting the wrong file.
            Err(error) => {
                output.write_line(&format!("  (invalid: {error})"))?;
            }
        }
    }

    if let Some(policy) = &report.config.tool_policy {
        output.write_line("")?;
        output.write_line("Tool policy:")?;
        match &policy.allow {
            Some(allow) => {
                output.write_line(&format!("  allow:            {}", allow.join(", ")))?;
            }
            // Said out loud, because "no allowlist" and "an empty allowlist"
            // are opposite settings and the difference is invisible otherwise.
            None => output.write_line("  allow:            (every tool)")?,
        }
        if !policy.deny.is_empty() {
            output.write_line(&format!("  deny:             {}", policy.deny.join(", ")))?;
        }
        for (pattern, limit) in &policy.per_turn_caps {
            output.write_line(&format!("  cap {pattern}: {limit} per turn"))?;
        }
    }

    if let Some(audit) = &report.config.audit {
        output.write_line("")?;
        output.write_line("Audit:")?;
        output.write_line(&format!("  enabled:          {}", audit.is_enabled()))?;
        match &audit.path {
            Some(path) => output.write_line(&format!("  path:             {}", path.display()))?,
            None => output.write_line(&format!(
                "  path:             (default: {})",
                crate::audit::default_audit_path().display()
            ))?,
        }
        if let Some(user) = &audit.user {
            output.write_line(&format!("  user:             {user}"))?;
        }
        // Patterns, not what they matched: these are key fragments an operator
        // chose, and printing them is how you check the list is the one you
        // meant. Nothing they matched is ever in this report.
        let patterns = if audit.redact_patterns.is_empty() {
            crate::audit::DEFAULT_REDACT_PATTERNS.join(", ")
        } else {
            audit.redact_patterns.join(", ")
        };
        output.write_line(&format!("  redact_patterns:  {patterns}"))?;
    }

    if let Some(sb) = &report.config.sandbox {
        output.write_line("")?;
        output.write_line("Sandbox:")?;
        if let Some(h) = sb.hardening {
            output.write_line(&format!("  hardening:         {h:?}"))?;
        }
        if let Some(limits) = &sb.limits {
            if let Some(ms) = limits.max_execution_ms {
                output.write_line(&format!("  max_execution_ms:  {ms}"))?;
            }
            if let Some(mb) = limits.max_memory_mb {
                output.write_line(&format!("  max_memory_mb:     {mb}"))?;
            }
        }
    }

    if let Some(p) = &report.config.persistence {
        if let Some(path) = &p.db_path {
            output.write_line("")?;
            output.write_line("Persistence:")?;
            output.write_line(&format!("  db_path:          {path}"))?;
        }
    }

    if let Some(cli) = &report.config.cli {
        let mut lines = Vec::new();
        if let Some(s) = &cli.default_session {
            lines.push(format!("  default_session:       {s}"));
        }
        if let Some(p) = &cli.default_system_prompt {
            lines.push(format!("  default_system_prompt: {p}"));
        }
        if let Some(mode) = cli.approval {
            lines.push(format!("  approval:              {mode}"));
        }
        if let Some(on) = cli.agents_md {
            lines.push(format!("  agents_md:             {on}"));
        }
        if let Some(on) = cli.memory {
            lines.push(format!("  memory:                {on}"));
        }
        if let Some(path) = &cli.record {
            lines.push(format!("  record:                {}", path.display()));
        }
        if let Some(on) = cli.record_chat {
            lines.push(format!("  record_chat:           {on}"));
        }
        if let Some(most) = cli.record_chat_max_mb {
            lines.push(format!("  record_chat_max_mb:    {most}"));
        }
        if let Some(on) = cli.suggestions {
            lines.push(format!("  suggestions:           {on}"));
        }
        if !lines.is_empty() {
            output.write_line("")?;
            output.write_line("CLI defaults:")?;
            for line in lines {
                output.write_line(&line)?;
            }
        }
    }

    if let Some(skills) = &report.config.skills {
        if !skills.paths.is_empty() {
            output.write_line("")?;
            output.write_line("Skill paths:")?;
            for p in &skills.paths {
                output.write_line(&format!("  {}", p.display()))?;
            }
        }
    }

    if let Some(jobs) = &report.config.jobs {
        if !jobs.is_empty() {
            output.write_line("")?;
            output.write_line(&format!("Jobs ({}):", jobs.len()))?;
            let mut names: Vec<&String> = jobs.keys().collect();
            names.sort();
            for n in names {
                output.write_line(&format!("  {n}"))?;
            }
        }
    }

    Ok(())
}

fn write_provider_plain(
    output: &OutputWriter,
    name: &str,
    p: &NamedProviderConfig,
) -> Result<(), CliError> {
    output.write_line(&format!("  - {name}: {}/{}", p.provider_type, p.model))?;
    if let Some(url) = &p.base_url {
        output.write_line(&format!("      base_url:    {url}"))?;
    }
    if let Some(env) = &p.api_key_env {
        let status = if std::env::var(env).is_ok() {
            "set"
        } else {
            "unset"
        };
        output.write_line(&format!("      api_key_env: {env}  ({status})"))?;
    } else if p.api_key.is_some() {
        output.write_line("      api_key:     [redacted — set directly in TOML]")?;
    }
    if let Some(t) = p.timeout_secs {
        output.write_line(&format!("      timeout:     {t}s"))?;
    }
    if let Some(m) = p.max_tokens {
        output.write_line(&format!("      max_tokens:  {m}"))?;
    }
    if let Some(cw) = p.context_window_tokens {
        output.write_line(&format!("      context_window_tokens: {cw}"))?;
    }
    if let Some(rl) = &p.rate_limit {
        output.write_line(&format!(
            "      rate_limit:  {} req/min, {} tok/min",
            rl.requests_per_minute, rl.tokens_per_minute
        ))?;
    }
    // Rendered from the resolved config, not the raw table, so an omitted
    // `[circuit_breaker]` shows the defaults that are actually in force
    // rather than nothing at all — the breaker is on whether or not it was
    // written down.
    let breaker = p
        .circuit_breaker
        .unwrap_or_default()
        .to_circuit_breaker_config();
    if breaker.enabled {
        output.write_line(&format!(
            "      circuit_breaker: open after {} consecutive failures, {}s cooldown",
            breaker.failure_threshold,
            breaker.cooldown.as_secs(),
        ))?;
    } else {
        output.write_line("      circuit_breaker: disabled")?;
    }
    if !p.failover.is_empty() {
        output.write_line(&format!("      failover:    {}", p.failover.join(" → ")))?;
    }
    if let Some(model) = &p.fallback_model {
        output.write_line(&format!("      fallback_model: {model}  (on rate limit)"))?;
    }
    let mut sampling = Vec::new();
    if let Some(t) = p.temperature {
        sampling.push(format!("temperature={t}"));
    }
    if let Some(k) = p.top_k {
        sampling.push(format!("top_k={k}"));
    }
    if let Some(tp) = p.top_p {
        sampling.push(format!("top_p={tp}"));
    }
    if let Some(fp) = p.frequency_penalty {
        sampling.push(format!("frequency_penalty={fp}"));
    }
    if let Some(pp) = p.presence_penalty {
        sampling.push(format!("presence_penalty={pp}"));
    }
    if let Some(s) = p.seed {
        sampling.push(format!("seed={s}"));
    }
    if let Some(seqs) = &p.stop_sequences {
        sampling.push(format!("stop={seqs:?}"));
    }
    if let Some(effort) = p.reasoning_effort {
        sampling.push(format!("reasoning_effort={effort}"));
    }
    if !sampling.is_empty() {
        output.write_line(&format!("      sampling:    {}", sampling.join(", ")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_secrets_redacts_direct_api_key() {
        let cfg = ActonAIConfig::new().with_provider(
            "claude",
            NamedProviderConfig::anthropic("claude-sonnet-4-20250514").with_api_key("sk-secret"),
        );

        let scrubbed = scrub_secrets(cfg);
        let claude = scrubbed.providers.get("claude").unwrap();
        assert_eq!(claude.api_key.as_deref(), Some("[redacted]"));
    }

    #[test]
    fn scrub_secrets_reaches_the_fields_that_are_not_named_for_credentials() {
        let cfg: ActonAIConfig = toml::from_str(
            r#"
            [providers.local]
            type = "openai-compatible"
            model = "m"
            base_url = "https://user:hunter2@llm.example.com/v1?api_key=abc123"
            extra_body = { metadata = { api_key = "abc123", user = "u1" }, num_ctx = 5 }

            [jobs.write]
            system_prompt = "Write."
            extra_body = { auth = { token = "abc123" } }

            [mcp_servers.docs]
            url = "https://tok3n@mcp.example.com/sse"

            [mcp_servers.files]
            command = "npx"
            args = ["-y", "@scope/server", "--api-key", "abc123", "--root=/srv"]

            [telemetry]
            otlp_endpoint = "https://collector.example.com:4318?token=abc123"
            "#,
        )
        .expect("the config parses");

        let scrubbed = scrub_secrets(cfg);

        let shown = serde_json::to_string(&scrubbed).expect("serializes");
        for secret in ["hunter2", "abc123", "tok3n"] {
            assert!(!shown.contains(secret), "{secret} survived: {shown}");
        }
        // What identifies the setup is still there.
        for kept in [
            "llm.example.com",
            "@scope/server",
            "--root=/srv",
            "\"user\":\"u1\"",
        ] {
            assert!(shown.contains(kept), "{kept} was lost: {shown}");
        }
        assert_eq!(
            scrubbed.providers["local"].extra_body.as_object()["num_ctx"],
            5
        );
    }

    #[test]
    fn scrub_secrets_reaches_credentials_written_the_ways_mcp_servers_take_them() {
        let cfg: ActonAIConfig = toml::from_str(
            r#"
            [mcp_servers.remote]
            command = "npx"
            args = [
                "-y", "mcp-remote", "https://mcp.example.com/v1/sse",
                "--header", "Authorization: Bearer hdr-s3cret",
                "--header=X-Api-Key: hdr-s3cret-2",
            ]

            [mcp_servers.docker]
            command = "docker"
            args = ["run", "-i", "--env=API_KEY=env-s3cret", "-e", "DB_PASSWORD=env-s3cret-2", "image:1.2"]

            [mcp_servers.db]
            command = "db-mcp"
            args = ["--user", "app", "--pass", "pass-s3cret", "--pw=pass-s3cret-2"]

            [mcp_servers.hook]
            url = "https://mcp.example.com/token/path-s3cret/sse"

            [mcp_servers.hosted]
            url = "https://mcp.example.com/a1B2c3D4e5F6g7H8i9J0k1L2m3N4/mcp"
            "#,
        )
        .expect("the config parses");

        let scrubbed = scrub_secrets(cfg);

        let shown = serde_json::to_string(&scrubbed).expect("serializes");
        for secret in [
            "hdr-s3cret",
            "env-s3cret",
            "pass-s3cret",
            "path-s3cret",
            "a1B2c3D4e5F6g7H8i9J0k1L2m3N4",
        ] {
            assert!(!shown.contains(secret), "{secret} survived: {shown}");
        }
        for kept in [
            "mcp-remote",
            "https://mcp.example.com/v1/sse",
            "Authorization",
            "X-Api-Key",
            "API_KEY",
            "image:1.2",
            "\"app\"",
            "mcp.example.com/token/",
        ] {
            assert!(shown.contains(kept), "{kept} was lost: {shown}");
        }
    }

    #[test]
    fn scrub_secrets_redacts_telemetry_header_values_but_keeps_the_names() {
        // The name is what an operator needs to confirm; the value is a
        // bearer token, and `acton-ai config` output gets pasted into issues.
        let mut cfg = ActonAIConfig::new();
        let mut headers = std::collections::BTreeMap::new();
        headers.insert("authorization".to_string(), "Bearer hunter2".to_string());
        cfg.telemetry = Some(crate::config::TelemetryFileConfig {
            otlp_endpoint: Some("http://localhost:4318".to_string()),
            headers,
            ..Default::default()
        });

        let scrubbed = scrub_secrets(cfg);
        let telemetry = scrubbed.telemetry.unwrap();
        assert_eq!(
            telemetry.headers.get("authorization").map(String::as_str),
            Some("[redacted]")
        );
        assert!(!format!("{telemetry:?}").contains("hunter2"));
    }

    #[test]
    fn scrub_secrets_leaves_api_key_env_alone() {
        let cfg = ActonAIConfig::new().with_provider(
            "claude",
            NamedProviderConfig::anthropic("claude-sonnet-4-20250514"),
        );

        let scrubbed = scrub_secrets(cfg);
        let claude = scrubbed.providers.get("claude").unwrap();
        assert!(claude.api_key.is_none());
        assert_eq!(claude.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
    }

    #[test]
    fn default_provider_cli_override_wins() {
        let cfg = ActonAIConfig::new()
            .with_provider("claude", NamedProviderConfig::anthropic("m"))
            .with_provider("ollama", NamedProviderConfig::ollama("q"))
            .with_default_provider("claude");

        let (effective, source) = resolve_default_provider(&cfg, Some("ollama"));
        assert_eq!(effective.as_deref(), Some("ollama"));
        assert!(matches!(source, DefaultSource::CliOverride));
    }

    #[test]
    fn default_provider_config_used_when_no_override() {
        let cfg = ActonAIConfig::new()
            .with_provider("claude", NamedProviderConfig::anthropic("m"))
            .with_provider("ollama", NamedProviderConfig::ollama("q"))
            .with_default_provider("claude");

        let (effective, source) = resolve_default_provider(&cfg, None);
        assert_eq!(effective.as_deref(), Some("claude"));
        assert!(matches!(source, DefaultSource::Config));
    }

    #[test]
    fn default_provider_inferred_for_single_provider() {
        let cfg = ActonAIConfig::new().with_provider("only", NamedProviderConfig::ollama("q"));

        let (effective, source) = resolve_default_provider(&cfg, None);
        assert_eq!(effective.as_deref(), Some("only"));
        assert!(matches!(source, DefaultSource::InferredSingle));
    }

    #[test]
    fn default_provider_none_when_ambiguous() {
        let cfg = ActonAIConfig::new()
            .with_provider("a", NamedProviderConfig::ollama("x"))
            .with_provider("b", NamedProviderConfig::ollama("y"));

        let (effective, source) = resolve_default_provider(&cfg, None);
        assert!(effective.is_none());
        assert!(matches!(source, DefaultSource::None));
    }
}
