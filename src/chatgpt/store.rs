//! Credentials on disk.
//!
//! One folder per app, chosen by the app, holds:
//!
//! - `host.json`: this machine's host ID for the app, and which saved
//!   account is the active one;
//! - `accounts/<id>.json`: one record per registration, in the shape
//!   OpenAI's documentation shows, with the tokens of its sign-in;
//! - `renew.lock`: held while a refresh token is used, so that two
//!   processes never spend the same rotating token.
//!
//! The folder is created for its owner only (0700) and every file in it is
//! written for its owner only (0600), to a temporary file that is then
//! renamed over the old one, so a reader never sees half a record. On
//! Windows the files rely on the protection of the user's profile.
//!
//! Everything here blocks on the file system. It is called from tasks, not
//! from an actor's message handling.

use super::error::ChatGptError;
use super::secret::Secret;
use mti::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The credential folder of one app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Store {
    dir: PathBuf,
    issuer: String,
}

/// What `host.json` holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Host {
    /// This installation's stable, opaque host ID: `urn:uuid:` and a
    /// version 4 UUID, one of the forms OpenAI accepts. It is an
    /// identifier, not a credential.
    pub(crate) ext_agent_host_id: String,
    /// The ID of the account requests are made as, when someone is signed
    /// in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) active: Option<String>,
}

/// One registration and the tokens of its sign-in.
///
/// Signing out clears the three tokens and keeps the rest, so that the
/// next sign-in reuses the registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AccountRecord {
    /// Our own ID for the record, and its file name.
    pub(crate) id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) email: Option<String>,
    pub(crate) issuer: String,
    /// The validated ID token's subject.
    pub(crate) subject: String,
    /// The client ID OpenAI issued for this registration.
    pub(crate) client_id: String,
    pub(crate) ext_agent_host_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) id_token: Option<Secret>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) access_token: Option<Secret>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) refresh_token: Option<Secret>,
    pub(crate) token_type: String,
    pub(crate) expires_in: u64,
    pub(crate) scopes: Vec<String>,
    /// When the token response was received, in seconds since the epoch.
    pub(crate) saved_at: u64,
    /// Before this time, in seconds since the epoch, a refresh is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) earliest_refresh_at: Option<u64>,
    /// Whether the person has been told, once, that this app now uses
    /// their ChatGPT plan.
    #[serde(default)]
    pub(crate) welcomed: bool,
}

impl AccountRecord {
    /// A fresh ID for a new record.
    pub(crate) fn new_id() -> String {
        "chatgpt".create_type_id::<V7>().to_string()
    }

    /// When the access token stops working, in seconds since the epoch.
    pub(crate) fn expires_at(&self) -> u64 {
        self.saved_at.saturating_add(self.expires_in)
    }

    /// Whether the record holds a sign-in that can make or renew requests.
    pub(crate) fn is_signed_in(&self) -> bool {
        self.access_token.is_some() && self.refresh_token.is_some()
    }

    /// Whether the sign-in includes permission to use the plan.
    pub(crate) fn plan_enabled(&self) -> bool {
        self.scopes
            .iter()
            .any(|scope| scope == super::oauth::PLAN_SCOPE)
    }

    /// The record after signing out: the registration without its tokens.
    pub(crate) fn signed_out(mut self) -> Self {
        self.id_token = None;
        self.access_token = None;
        self.refresh_token = None;
        self
    }
}

/// Held while a refresh token is being used. Dropping it lets the next
/// process in.
#[derive(Debug)]
pub(crate) struct RenewLock(File);

impl Drop for RenewLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

impl Store {
    /// The credentials in `dir` that were issued by `issuer`.
    ///
    /// A record from another issuer is left alone and never read out: a
    /// sign-in pointed at a stand-in must not get hold of tokens OpenAI
    /// issued, and the other way round.
    pub(crate) fn new(dir: impl Into<PathBuf>, issuer: impl Into<String>) -> Self {
        Self {
            dir: dir.into(),
            issuer: issuer.into(),
        }
    }

    fn ours(&self, record: Option<AccountRecord>) -> Option<AccountRecord> {
        record.filter(|record| record.issuer == self.issuer)
    }

    /// Removes temporary files a crashed run left behind. They can hold
    /// tokens.
    pub(crate) fn remove_leftovers(&self) {
        for dir in [self.dir.clone(), self.accounts_dir()] {
            for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                let temporary = path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.starts_with("tmp-"));
                if temporary {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }

    fn host_path(&self) -> PathBuf {
        self.dir.join("host.json")
    }

    fn accounts_dir(&self) -> PathBuf {
        self.dir.join("accounts")
    }

    fn account_path(&self, id: &str) -> PathBuf {
        self.accounts_dir().join(format!("{id}.json"))
    }

    /// The host file, made with a fresh host ID the first time.
    pub(crate) fn host(&self) -> Result<Host, ChatGptError> {
        let path = self.host_path();
        if let Some(host) = read_json(&path)? {
            return Ok(host);
        }
        let host = Host {
            ext_agent_host_id: new_host_id(),
            active: None,
        };
        self.write(&path, &host)?;
        Ok(host)
    }

    /// Makes `id` the active account, or nobody.
    pub(crate) fn set_active(&self, id: Option<&str>) -> Result<(), ChatGptError> {
        let mut host = self.host()?;
        host.active = id.map(str::to_owned);
        self.write(&self.host_path(), &host)
    }

    /// The active account's record, when there is one.
    pub(crate) fn active(&self) -> Result<Option<AccountRecord>, ChatGptError> {
        match self.host()?.active {
            Some(id) => self.account(&id),
            None => Ok(None),
        }
    }

    pub(crate) fn account(&self, id: &str) -> Result<Option<AccountRecord>, ChatGptError> {
        // An ID becomes a file name. One that is not ours is not looked up.
        if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Ok(None);
        }
        Ok(self.ours(read_json(&self.account_path(id))?))
    }

    /// Every saved registration, in the order of their IDs, which is the
    /// order they were first made in.
    pub(crate) fn accounts(&self) -> Result<Vec<AccountRecord>, ChatGptError> {
        let dir = self.accounts_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(ChatGptError::store(dir, e)),
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        paths.sort();
        let mut accounts = Vec::new();
        for path in paths {
            accounts.extend(self.ours(read_json(&path)?));
        }
        Ok(accounts)
    }

    pub(crate) fn save(&self, record: &AccountRecord) -> Result<(), ChatGptError> {
        self.write(&self.account_path(&record.id), record)
    }

    /// Waits until no other process is using a refresh token of this
    /// folder, then holds that right until the guard is dropped.
    pub(crate) fn lock(&self) -> Result<RenewLock, ChatGptError> {
        self.prepare_dir(&self.dir)?;
        let path = self.dir.join("renew.lock");
        let file = private_file(&path, false).map_err(|e| ChatGptError::store(&path, e))?;
        file.lock().map_err(|e| ChatGptError::store(&path, e))?;
        Ok(RenewLock(file))
    }

    fn prepare_dir(&self, dir: &Path) -> Result<(), ChatGptError> {
        fs::create_dir_all(dir).map_err(|e| ChatGptError::store(dir, e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .map_err(|e| ChatGptError::store(dir, e))?;
        }
        Ok(())
    }

    /// Writes `value` to `path` for the owner only, all at once.
    fn write<T: Serialize>(&self, path: &Path, value: &T) -> Result<(), ChatGptError> {
        let failed = |e: &dyn std::fmt::Display| ChatGptError::store(path, e);
        self.prepare_dir(&self.dir)?;
        if let Some(parent) = path.parent() {
            self.prepare_dir(parent)?;
        }
        let json = serde_json::to_vec_pretty(value).map_err(|e| failed(&e))?;
        let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
        // A file a crashed run left behind is in the way of `create_new`.
        let _ = fs::remove_file(&temporary);
        let written = private_file(&temporary, true).and_then(|mut file| {
            file.write_all(&json)?;
            file.write_all(b"\n")?;
            file.sync_all()
        });
        if let Err(e) = written.and_then(|()| fs::rename(&temporary, path)) {
            let _ = fs::remove_file(&temporary);
            return Err(failed(&e));
        }
        Ok(())
    }
}

/// Opens a file that only its owner can read, creating it that way.
fn private_file(path: &Path, must_be_new: bool) -> std::io::Result<File> {
    let mut options = fs::OpenOptions::new();
    options.write(true);
    if must_be_new {
        options.create_new(true);
    } else {
        options.create(true).truncate(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, ChatGptError> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            // The parser's message can quote the file, which holds tokens.
            .map_err(|e| ChatGptError::store(path, format!("not readable ({:?})", e.classify()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(ChatGptError::store(path, e)),
    }
}

/// A new host ID: `urn:uuid:` and a version 4 UUID.
///
/// The UUID is made by `mti`, like every ID this project generates. Its
/// time-sortable default is not used here because OpenAI asks for
/// version 4.
fn new_host_id() -> String {
    let id = "host".create_type_id::<V4>();
    format!("urn:uuid:{}", id.suffix().to_uuid().hyphenated())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_from_another_issuer_is_never_read_out() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let openai = Store::new(dir.path(), "https://auth.openai.com");
        let saved = record("chatgpt_real");
        openai.save(&saved).unwrap();
        openai.set_active(Some(&saved.id)).unwrap();

        let stand_in = Store::new(dir.path(), "http://127.0.0.1:4000");
        assert_eq!(stand_in.active().unwrap(), None);
        assert_eq!(stand_in.account(&saved.id).unwrap(), None);
        assert!(stand_in.accounts().unwrap().is_empty());
        assert_eq!(openai.accounts().unwrap().len(), 1, "and it is left alone");
    }

    #[test]
    fn files_a_crashed_run_left_behind_are_removed() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let store = Store::new(dir.path(), "https://auth.openai.com");
        let saved = record("chatgpt_one");
        store.save(&saved).unwrap();
        let leftover = dir.path().join("accounts").join("chatgpt_one.tmp-4242");
        fs::write(&leftover, "a token").unwrap();

        store.remove_leftovers();

        assert!(!leftover.exists());
        assert!(store.account(&saved.id).unwrap().is_some());
    }

    pub(crate) fn record(id: &str) -> AccountRecord {
        AccountRecord {
            id: id.to_string(),
            email: Some("person@example.com".into()),
            issuer: "https://auth.openai.com".into(),
            subject: "user-abc".into(),
            client_id: "oaiapp_test".into(),
            ext_agent_host_id: "urn:uuid:x".into(),
            id_token: Some(Secret::new("id-token")),
            access_token: Some(Secret::new("access-token")),
            refresh_token: Some(Secret::new("refresh-token")),
            token_type: "Bearer".into(),
            expires_in: 3600,
            scopes: vec!["chatgpt.tokens.use.direct".into(), "openid".into()],
            saved_at: 1_800_000_000,
            earliest_refresh_at: None,
            welcomed: false,
        }
    }

    fn store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let store = Store::new(dir.path().join("chatgpt"), "https://auth.openai.com");
        (dir, store)
    }

    #[test]
    fn the_host_id_is_made_once_and_is_a_version_4_uuid_urn() {
        let (_dir, store) = store();
        let first = store.host().expect("a host file");
        let uuid = first
            .ext_agent_host_id
            .strip_prefix("urn:uuid:")
            .expect("a UUID URN");
        assert_eq!(uuid.len(), 36);
        assert_eq!(uuid.as_bytes()[14], b'4', "version 4: {uuid}");
        assert_eq!(store.host().expect("the same file"), first);
        assert_ne!(new_host_id(), new_host_id());
    }

    #[test]
    fn a_saved_account_comes_back_and_can_be_made_active() {
        let (_dir, store) = store();
        let id = AccountRecord::new_id();
        assert!(id.starts_with("chatgpt_"));
        let saved = record(&id);
        assert_eq!(store.active().unwrap(), None);

        store.save(&saved).unwrap();
        store.set_active(Some(&id)).unwrap();

        assert_eq!(store.active().unwrap(), Some(saved.clone()));
        assert_eq!(store.accounts().unwrap(), vec![saved]);
        store.set_active(None).unwrap();
        assert_eq!(store.active().unwrap(), None);
        assert_eq!(store.account("../host").unwrap(), None);
    }

    #[test]
    fn signing_out_keeps_the_registration_and_drops_the_tokens() {
        let out = record("chatgpt_x").signed_out();
        assert!(!out.is_signed_in());
        assert_eq!(out.client_id, "oaiapp_test");
        let json = serde_json::to_string(&out).unwrap();
        assert!(!json.contains("token\":"), "{json}");
    }

    #[cfg(unix)]
    #[test]
    fn files_are_for_their_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, store) = store();
        store.save(&record("chatgpt_x")).unwrap();
        store.host().unwrap();
        let _lock = store.lock().unwrap();

        let mode = |path: PathBuf| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(store.dir.clone()), 0o700);
        assert_eq!(mode(store.accounts_dir()), 0o700);
        assert_eq!(mode(store.account_path("chatgpt_x")), 0o600);
        assert_eq!(mode(store.host_path()), 0o600);
        assert_eq!(mode(store.dir.join("renew.lock")), 0o600);
        let leftovers: Vec<_> = fs::read_dir(store.accounts_dir())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext != "json"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "no temporary file is left: {leftovers:?}"
        );
    }

    #[test]
    fn a_damaged_file_is_an_error_that_does_not_quote_it() {
        let (_dir, store) = store();
        store.save(&record("chatgpt_x")).unwrap();
        fs::write(
            store.account_path("chatgpt_x"),
            "{\"access_token\": \"very-secret",
        )
        .unwrap();
        let error = store
            .account("chatgpt_x")
            .expect_err("the file is cut short");
        assert!(!error.to_string().contains("very-secret"), "{error}");
    }

    #[test]
    fn a_record_does_not_print_its_tokens() {
        let text = format!("{:?}", record("chatgpt_x"));
        assert!(
            !text.contains("access-token") && !text.contains("refresh-token"),
            "{text}"
        );
    }
}
