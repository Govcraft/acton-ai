//! Noticing that the configuration file was changed from outside.
//!
//! The configuration keeper looks at its file every few seconds. What it
//! saw is read here off its mailbox, as a [`Glance`], and weighed in its
//! mailbox by [`Following`], which says when the file has news and holds
//! no text with a credential in it. What the keeper does with the news is
//! in [`keeper`](super::keeper).
//!
//! A file counts as changed once two looks in a row find the same: an
//! editor may empty the file before it writes it, or save by moving
//! another file into its place, and neither of those moments is news.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::{Duration, SystemTime};

use acton_reactive::prelude::*;

/// How long the keeper waits after one look before the next.
pub(crate) const LOOK_EVERY: Duration = Duration::from_secs(2);

/// The configuration file was changed from outside while the runtime ran:
/// by a person in an editor, or by another program that saved a setting.
///
/// Broadcast by the configuration keeper once for every version of the
/// file that changes a setting, after the
/// [`ConfigChanged`](super::ConfigChanged) for what was taken. A key of a
/// price is given as the section, `["providers", NAME, "pricing"]`, as in
/// the list of settings.
///
/// [`next_start`](Self::next_start) and [`held`](Self::held) are the whole
/// of what waits now, from every edit since the runtime started, so a
/// front end shows them in place of the ones it was told before. The event
/// is broadcast too when an edit is taken back, when a file that could not
/// be used is good again, and when a change made here settles something
/// that waited. All three lists may then be empty.
#[acton_message]
#[non_exhaustive]
pub struct ConfigReloaded {
    /// The keeper's revision, with what was taken in it.
    pub revision: u64,
    /// The settings that are in force from now on.
    pub taken: Vec<Vec<String>>,
    /// The settings that count from the next start: nothing takes them
    /// while the runtime runs, or this run has a value of its own.
    pub next_start: Vec<Vec<String>>,
    /// The settings that loosen something, and were not taken because
    /// nobody knows who edited the file. This run keeps the value it has.
    pub held: Vec<HeldInFile>,
}

/// A setting the file changed to a value that loosens something.
///
/// To take it, a person makes the change: send the value as a
/// [`ChangeSettings::saved`](super::ChangeSettings::saved) by
/// [`Caller::Person`](super::Caller::Person), and ask for the word that
/// [`SettingsOutcome::Held`](super::SettingsOutcome::Held) names.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HeldInFile {
    /// The key as a path through the file's tables.
    pub key: Vec<String>,
    /// The value the file has now, or `None` where it was taken out.
    pub value: Option<toml::Value>,
    /// What taking it would mean, a sentence for each thing it loosens.
    pub means: Vec<String>,
}

/// The configuration file cannot be used as it is now, so the runtime
/// keeps what it has. Broadcast once for each version of the file.
#[acton_message]
#[non_exhaustive]
pub struct ConfigFileInvalid {
    /// The file.
    pub file: std::path::PathBuf,
    /// Why, in a sentence. Quotes nothing from the file but names.
    pub why: String,
}

/// What tells two versions of a file apart without reading them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stamp {
    modified: Option<SystemTime>,
    size: u64,
    /// Which file it is and when it last changed in any way, so that
    /// another file moved into its place shows, whatever its own time and
    /// size say.
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl Stamp {
    pub(crate) fn of(about: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            modified: about.modified().ok(),
            size: about.len(),
            #[cfg(unix)]
            identity: (about.dev(), about.ino(), about.ctime(), about.ctime_nsec()),
        }
    }
}

/// One look at the file.
#[derive(Debug, Clone)]
pub(crate) struct Glance {
    stamp: Option<Stamp>,
    found: Found,
}

#[derive(Debug, Clone)]
enum Found {
    /// By its stamp it is the version seen before. It was not read.
    Same,
    Missing,
    /// It is there and could not be read.
    Unreadable(String),
    Text {
        hash: blake3::Hash,
        /// What it says as a configuration without its credentials,
        /// written as TOML, or why it is none.
        says: Result<String, String>,
    },
}

/// Which version of the file a look found.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Version {
    Missing,
    Unreadable(String),
    Text(blake3::Hash),
}

/// Looks at the file at `path`, and reads it unless its stamp is `known`.
pub(crate) async fn look(path: &Path, known: Option<Stamp>) -> Glance {
    let failed = |error: &std::io::Error| Glance {
        stamp: None,
        found: if error.kind() == std::io::ErrorKind::NotFound {
            Found::Missing
        } else {
            Found::Unreadable(error.to_string())
        },
    };
    // Before the text: a write between the two is seen by the next look.
    let stamp = match tokio::fs::metadata(path).await {
        Ok(about) => Stamp::of(&about),
        Err(error) => return failed(&error),
    };
    let found = if known.as_ref() == Some(&stamp) {
        Found::Same
    } else {
        match tokio::fs::read(path).await {
            Ok(bytes) => Found::Text {
                hash: blake3::hash(&bytes),
                says: std::str::from_utf8(&bytes)
                    .map_err(|_| "it is not text".to_string())
                    .and_then(says),
            },
            Err(error) => return failed(&error),
        }
    };
    Glance {
        stamp: Some(stamp),
        found,
    }
}

/// The configuration written as `text`, without its credentials and
/// written as TOML again. The error quotes no line of the text, which
/// could hold a credential.
fn says(text: &str) -> Result<String, String> {
    if let Err(error) = text.parse::<toml::Table>() {
        return Err(super::file::invalid_toml(text, &error));
    }
    let config = super::from_str(text).map_err(|why| why.to_string())?;
    toml::to_string(&super::scrub::scrub_secrets(config)).map_err(|why| why.to_string())
}

impl Glance {
    fn version(&self) -> Option<Version> {
        match &self.found {
            Found::Same => None,
            Found::Missing => Some(Version::Missing),
            Found::Unreadable(why) => Some(Version::Unreadable(why.clone())),
            Found::Text { hash, .. } => Some(Version::Text(*hash)),
        }
    }

    /// What the file at `path` says, with its credentials taken out.
    /// `None` when there is no file.
    pub(crate) fn text(&self, path: &Path) -> Option<Result<String, String>> {
        match &self.found {
            Found::Same | Found::Missing => None,
            Found::Unreadable(why) => {
                Some(Err(format!("{} could not be read: {why}.", path.display())))
            }
            Found::Text { says, .. } => Some(
                says.clone()
                    .map_err(|why| format!("{} is not a configuration: {why}", path.display())),
            ),
        }
    }
}

/// What the keeper remembers of the file it follows.
#[derive(Debug)]
pub(crate) struct Following {
    /// How long to wait between two looks.
    pub(crate) every: Duration,
    /// What the file said when its settings were last weighed, without
    /// credentials. A change is a difference from this and not from what
    /// the run holds, so a value the run has of its own is not undone by
    /// an edit to another line.
    pub(crate) known: String,
    /// The settings that were edited and count from the next start, by the
    /// keys of the list.
    pub(crate) next_start: Vec<Vec<String>>,
    /// Those that were edited and are held.
    pub(crate) held: Vec<HeldInFile>,
    /// Whether the last that was said of the file is that it cannot be
    /// used.
    pub(crate) unusable: bool,
    /// The version that has been dealt with, and its stamp.
    settled: Version,
    stamp: Option<Stamp>,
    /// Another version, found by the last look and not yet by two.
    pending: Option<Version>,
}

impl Following {
    /// Follows a file from `start`, the look taken as the runtime started
    /// on a configuration that says `held`.
    pub(crate) fn from(start: &Glance, held: &str, every: Duration) -> Self {
        let known = match &start.found {
            Found::Text { says: Ok(text), .. } => text.clone(),
            // Whatever is there one day is news against no file at all.
            Found::Missing => String::new(),
            _ => held.to_string(),
        };
        Self {
            every,
            known,
            next_start: Vec::new(),
            held: Vec::new(),
            unusable: false,
            settled: start.version().unwrap_or(Version::Missing),
            stamp: start.stamp.clone(),
            pending: None,
        }
    }

    /// The runtime itself wrote the file, which now says `text`, where
    /// that could be worked out.
    ///
    /// A look that read the file just before may arrive just after. It
    /// must not count as the second one to find what was there: that
    /// version lacks what was written, and taking it would undo the write.
    pub(crate) fn wrote(&mut self, text: Option<String>) {
        if let Some(text) = text {
            self.known = text;
        }
        self.pending = None;
    }

    /// The settings that were edited and are not in force.
    pub(crate) fn outstanding(&self) -> BTreeSet<Vec<String>> {
        let held = self.held.iter().map(|one| &one.key);
        self.next_start.iter().chain(held).cloned().collect()
    }

    /// The stamp of a version there is no need to read again. None while
    /// another one waits for its second look, which has to read it.
    pub(crate) fn stamp(&self) -> Option<Stamp> {
        self.stamp.clone().filter(|_| self.pending.is_none())
    }

    /// Weighs a look. The file has news when two looks in a row found the
    /// same version and it is not the one dealt with last: what it says,
    /// or why it cannot be used.
    pub(crate) fn news(&mut self, glance: &Glance, path: &Path) -> Option<Result<String, String>> {
        let Some(version) = glance.version() else {
            self.pending = None;
            return None;
        };
        if version == self.settled {
            // Written again with what it said already.
            self.stamp.clone_from(&glance.stamp);
            self.pending = None;
            return None;
        }
        if self.pending.as_ref() != Some(&version) {
            self.pending = Some(version);
            return None;
        }
        self.pending = None;
        self.settled = version;
        self.stamp.clone_from(&glance.stamp);
        Some(
            glance
                .text(path)
                .unwrap_or_else(|| Err(format!("{} is gone.", path.display()))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERE: &str = "acton-ai.toml";

    fn text(text: &str) -> Glance {
        Glance {
            stamp: None,
            found: Found::Text {
                hash: blake3::hash(text.as_bytes()),
                says: says(text),
            },
        }
    }

    fn missing() -> Glance {
        Glance {
            stamp: None,
            found: Found::Missing,
        }
    }

    fn following(start: &Glance) -> impl FnMut(&Glance) -> Option<Result<String, String>> {
        let mut following = Following::from(start, "", LOOK_EVERY);
        move |glance| following.news(glance, Path::new(HERE))
    }

    const FIRST: &str = "[budget]\ntotal_usd = 5.0\n";
    const SECOND: &str = "[budget]\ntotal_usd = 2.0\n";

    #[test]
    fn a_version_is_news_once_two_looks_in_a_row_found_it() {
        let mut look = following(&text(FIRST));
        assert_eq!(look(&text(SECOND)), None, "seen once");
        let news = look(&text(SECOND)).expect("seen twice").expect("valid");
        assert!(news.contains("total_usd = 2.0"), "{news}");
        assert_eq!(look(&text(SECOND)), None, "told once");
        // Three versions in three looks settle on none of them.
        assert_eq!(look(&text(FIRST)), None);
        assert_eq!(look(&text("")), None);
        assert_eq!(look(&text(FIRST)), None);
    }

    /// Someone edits the file, and the runtime saves a setting on top of
    /// the edit. A look from before the save that comes in after it says
    /// nothing about what the file is now.
    #[test]
    fn a_late_look_does_not_undo_what_the_runtime_wrote() {
        let (edited, both) = (SECOND, "[budget]\ntotal_usd = 2.0\nwarn_at_percent = 50\n");
        let mut following = Following::from(&text(FIRST), "", LOOK_EVERY);
        let look =
            |following: &mut Following, says: &str| following.news(&text(says), Path::new(HERE));
        assert_eq!(look(&mut following, edited), None);
        following.wrote(Some(both.to_string()));
        assert_eq!(look(&mut following, edited), None, "read before the save");
        assert_eq!(look(&mut following, both), None);
        assert!(look(&mut following, both).is_some());
    }

    /// An editor that saves by moving another file into its place leaves a
    /// moment without one, and one that empties it first leaves half a
    /// file. Neither is told.
    #[test]
    fn a_file_that_is_gone_or_broken_for_a_moment_is_not_news() {
        let mut look = following(&text(FIRST));
        assert_eq!(look(&missing()), None);
        assert_eq!(look(&text("[budget")), None);
        assert_eq!(look(&text(FIRST)), None);
        assert_eq!(look(&text(FIRST)), None);

        assert_eq!(look(&missing()), None);
        let why = look(&missing()).expect("gone").expect_err("no file");
        assert_eq!(why, "acton-ai.toml is gone.");
        assert_eq!(look(&missing()), None, "told once");

        assert_eq!(look(&text("[budget")), None);
        let why = look(&text("[budget")).expect("news").expect_err("broken");
        assert!(why.contains("not a configuration"), "{why}");
        assert_eq!(look(&text("[budget")), None, "told once");
    }

    #[test]
    fn a_broken_file_is_told_without_the_line_that_broke_it() {
        let broken = "[providers.local]\napi_key = \"sk-not-to-be-shown\n";
        let why = says(broken).expect_err("no closing quote");
        assert!(why.contains("line 2"), "{why}");
        assert!(!why.contains("sk-not"), "{why}");
    }

    /// Another file in its place, with the same time and size, is read.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_moved_into_its_place_is_read_whatever_its_time_says() {
        let folder = tempfile::tempdir().expect("a folder");
        let (file, other) = (folder.path().join(HERE), folder.path().join("other"));
        std::fs::write(&file, FIRST).expect("written");
        let first = look(&file, None).await;
        let again = look(&file, first.stamp.clone()).await;
        assert!(matches!(again.found, Found::Same), "{again:?}");

        std::fs::write(&other, SECOND).expect("written");
        let time = std::fs::metadata(&file)
            .and_then(|about| about.modified())
            .expect("a time");
        std::fs::File::options()
            .write(true)
            .open(&other)
            .and_then(|other| other.set_modified(time))
            .expect("the same time");
        std::fs::rename(&other, &file).expect("moved");
        let moved = look(&file, first.stamp).await;
        assert!(matches!(moved.found, Found::Text { .. }), "{moved:?}");
    }
}
