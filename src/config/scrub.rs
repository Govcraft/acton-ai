//! Taking the credentials out of a configuration.

use super::ActonAIConfig;

/// Replaces every credential the config can hold with a marker, so the
/// result is safe to print or to store beside a run.
///
/// The fields that are credentials by name go outright. The rest are the
/// places one can hide: a URL with a password in it, an MCP server's
/// arguments, and the provider-specific request fields. Those keep their
/// shape and lose only what is named or shaped like a credential.
pub(crate) fn scrub_secrets(mut cfg: ActonAIConfig) -> ActonAIConfig {
    use super::redact::{self, REDACTED};

    for provider in cfg.providers.values_mut() {
        if provider.api_key.is_some() {
            provider.api_key = Some(REDACTED.to_string());
        }
        if let Some(base_url) = provider.base_url.as_mut() {
            *base_url = redact::url(base_url);
        }
        provider.extra_body = scrub_extra_body(&provider.extra_body);
        for model in provider.models.values_mut() {
            model.extra_body = scrub_extra_body(&model.extra_body);
        }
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
    let (chats, facts) = cfg.persistence.as_mut().map_or((None, None), |held| {
        (held.db_path.as_mut(), held.memory_path.as_mut())
    });
    for path in [
        chats,
        facts,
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
pub(crate) fn scrub_extra_body(extra_body: &crate::llm::ExtraBody) -> crate::llm::ExtraBody {
    if extra_body.is_empty() {
        return extra_body.clone();
    }
    let mut fields = serde_json::Value::Object(extra_body.as_object().clone());
    super::redact::json(&mut fields);
    // Redacting replaces values and never adds a field, so what was a valid
    // body still is. Should that ever stop being true, nothing is kept.
    crate::llm::ExtraBody::try_from(fields).unwrap_or_default()
}
