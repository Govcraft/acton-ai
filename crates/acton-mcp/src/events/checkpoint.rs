//! One writer per subscription. The blueprint retains the last acknowledged
//! cursor across a supervised restart. A private file optionally survives exit.
use super::{EventError, EventSubscription};
use crate::McpServerConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};
use tokio::sync::watch;

#[derive(Clone)]
pub(super) struct Checkpoint {
    cursor: watch::Sender<Option<String>>,
    file: Option<PathBuf>,
    key: [u8; 32],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    subscription: [u8; 32],
    cursor: String,
}

impl Checkpoint {
    pub fn new(
        server: &str,
        config: &McpServerConfig,
        alias: &str,
        sub: &EventSubscription,
    ) -> Self {
        // The key prevents accidentally applying an old cursor to a different
        // server, filter, or account. Do not store credentials or raw arguments.
        let identity = serde_json::json!([
            server,
            config.url,
            config.command,
            config.args,
            config.cwd,
            config.auth_token_env,
            alias,
            sub.name,
            sub.webhook.as_ref().map(|config| &config.url),
            sub.arguments
        ]);
        Self {
            cursor: watch::channel(None).0,
            file: sub.cursor_file.clone(),
            key: Sha256::digest(identity.to_string()).into(),
        }
    }

    pub fn current(&self) -> Option<String> {
        self.cursor.borrow().clone()
    }

    pub async fn restore(&self) -> Result<(), EventError> {
        let Some(path) = self.file.clone() else {
            return Ok(());
        };
        let key = self.key;
        let cursor = tokio::task::spawn_blocking(move || read(&path, key))
            .await
            .map_err(|_| EventError::Checkpoint)??;
        self.cursor.send_replace(cursor);
        Ok(())
    }

    pub async fn save(&self, next: Option<String>) -> Result<(), EventError> {
        if self.current() == next {
            return Ok(());
        }
        if let Some(path) = self.file.clone() {
            let saved = next.clone().map(|cursor| Saved {
                subscription: self.key,
                cursor,
            });
            tokio::task::spawn_blocking(move || save(&path, saved))
                .await
                .map_err(|_| EventError::Checkpoint)?
                .map_err(|_| EventError::Checkpoint)?;
        }
        self.cursor.send_replace(next);
        Ok(())
    }
}

fn read(path: &Path, key: [u8; 32]) -> Result<Option<String>, EventError> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Ok(meta) if meta.is_file() && meta.len() <= 1024 * 1024 => {}
        _ => return Err(EventError::Checkpoint),
    }
    let bytes = std::fs::read(path).map_err(|_| EventError::Checkpoint)?;
    let record: Saved = serde_json::from_slice(&bytes).map_err(|_| EventError::Checkpoint)?;
    if record.subscription != key {
        return Err(EventError::Checkpoint);
    }
    Ok(Some(record.cursor))
}

fn save(path: &Path, record: Option<Saved>) -> std::io::Result<()> {
    let Some(record) = record else {
        return match std::fs::remove_file(path) {
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            result => result,
        };
    };
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    let bytes = serde_json::to_vec(&record)?;
    if bytes.len() > 1024 * 1024 {
        return Err(std::io::Error::other("event checkpoint exceeds size limit"));
    }
    file.write_all(&bytes)?;
    file.flush()?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}
