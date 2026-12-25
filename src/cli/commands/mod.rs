//! CLI command implementations.

pub mod audit;
pub mod chat;
pub mod config;
pub mod heartbeat;
pub mod init;
pub mod introspect;
pub mod run_job;
pub mod sampling;
pub mod serve;
pub mod session;

/// Use the same object and reserved-field checks for both commands and TOML.
fn parse_extra_body(raw: &str) -> Result<crate::llm::ExtraBody, serde_json::Error> {
    serde_json::from_str(raw)
}
