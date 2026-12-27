//! The directory walk that the `glob` and `grep` tools share.
//!
//! A tree can hold millions of files, so a search has to be able to end
//! before it has seen them all. It stops when its time is up, and when nobody
//! is waiting for the result any more.

use crate::tools::security::is_git_dir;
use crate::tools::ToolError;
use ignore::{DirEntry, WalkBuilder, WalkParallel, WalkState};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// What `include_ignored` does, as both tools describe it to the model.
pub(super) const INCLUDE_IGNORED: &str =
    "Also search files that .gitignore excludes, and cache directories (default: false)";

/// How long one search may take before it returns what it has.
const TIME_LIMIT: Duration = Duration::from_secs(20);

/// The first bytes of a valid `CACHEDIR.TAG`, from the cache directory
/// tagging specification. Cargo writes one into every `target` directory.
const CACHE_TAG: &[u8] = b"Signature: 8a477f597d28d172789f06886806bc55";

/// When a search has to stop.
#[derive(Debug, Clone)]
pub(super) struct Limits {
    deadline: Instant,
    abandoned: Arc<AtomicBool>,
}

impl Limits {
    fn new(time: Duration) -> Self {
        Self {
            deadline: Instant::now() + time,
            abandoned: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn reached(&self) -> bool {
        self.abandoned.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }

    /// The same limits with half of the time that is left, for a first step
    /// that must leave time for the next one.
    pub(super) fn first_half(&self) -> Self {
        let left = self.deadline.saturating_duration_since(Instant::now());
        Self {
            deadline: self.deadline - left / 2,
            abandoned: Arc::clone(&self.abandoned),
        }
    }
}

/// Tells the search to stop when the call that wanted it is dropped.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Runs a search off the async threads.
///
/// Walking a tree blocks. On an async thread it would also hold up the
/// message that cancels it.
pub(super) async fn run<T: Send + 'static>(
    tool: &'static str,
    search: impl FnOnce(&Limits) -> T + Send + 'static,
) -> Result<T, ToolError> {
    let limits = Limits::new(TIME_LIMIT);
    let _stop = StopOnDrop(Arc::clone(&limits.abandoned));
    tokio::task::spawn_blocking(move || search(&limits))
        .await
        .map_err(|e| ToolError::execution_failed(tool, format!("the search failed: {e}")))
}

/// What a walk left out.
#[derive(Debug, Default)]
pub(super) struct Omitted {
    /// Whether the walk ended before it had seen everything.
    pub ran_out_of_time: bool,
    /// Whether anything was passed over for being ignored.
    ignored: bool,
}

impl Omitted {
    /// Adds what was left out to a tool's result, so the model does not read
    /// "no matches" as "there are none".
    pub(super) fn describe_in(&self, result: &mut Value) {
        if self.ran_out_of_time {
            result["truncated"] = json!(true);
            result["timed_out"] = json!(true);
            result["timed_out_note"] = json!(format!(
                "The search stopped after {} seconds and did not see every file. \
                 Search a smaller directory with 'path'.",
                TIME_LIMIT.as_secs()
            ));
        }
        if self.ignored {
            result["ignored_files_skipped"] = json!(true);
            result["ignored_files_note"] = json!(
                "Files that .gitignore excludes and cache directories were not searched. \
                 Set 'include_ignored' to true to search them too."
            );
        }
    }
}

/// Where a walk goes.
#[derive(Debug)]
pub(super) struct Scope<'a> {
    /// The directory to start from, which is always entered.
    pub start: &'a Path,
    /// How far below the start to go, if not all the way.
    pub depth: Option<usize>,
    pub follow_links: bool,
    /// Whether names that start with a dot are visited.
    pub hidden: bool,
    /// Whether to visit what `.gitignore` excludes, and cache directories.
    pub ignored: bool,
    /// Folders the walk does not enter, as they resolve: where a sign-in
    /// is kept.
    pub kept_out: Vec<PathBuf>,
}

/// Whether `entry` is a kept-out folder, lies in one, or is a link into one.
fn is_kept_out(entry: &ignore::DirEntry, kept_out: &[PathBuf]) -> bool {
    if kept_out.is_empty() {
        return false;
    }
    let path = entry.path();
    if kept_out.iter().any(|folder| path.starts_with(folder)) {
        return true;
    }
    entry.path_is_symlink()
        && path
            .canonicalize()
            .is_ok_and(|real| kept_out.iter().any(|folder| real.starts_with(folder)))
}

impl Scope<'_> {
    fn walk(&self) -> WalkParallel {
        let (hidden, ignored) = (self.hidden, self.ignored);
        let kept_out = self.kept_out.clone();
        WalkBuilder::new(self.start)
            // Off turns off every ignore file, on follows git's own rules,
            // each nested repository with its own.
            .standard_filters(!ignored)
            .hidden(!hidden)
            .follow_links(self.follow_links)
            .max_depth(self.depth)
            .filter_entry(move |entry| {
                // No tool may read a repository's own files, so the walk
                // spends no time on them.
                !is_git_dir(entry.file_name())
                    && !is_kept_out(entry, &kept_out)
                    && (ignored || !is_dir(entry) || !has_cache_tag(entry.path()))
            })
            .build_parallel()
    }

    /// Whether `directory` has more entries than the `seen` the walk gave.
    fn left_some_out(&self, directory: &Path, seen: usize) -> bool {
        std::fs::read_dir(directory).is_ok_and(|entries| {
            let names = entries.flatten().map(|entry| entry.file_name());
            let visible =
                names.filter(|name| !is_git_dir(name) && (self.hidden || !is_hidden(name)));
            visible.count() > seen
        })
    }
}

/// What the threads of a walk found between them.
#[derive(Default)]
struct Findings {
    wanted: Vec<PathBuf>,
    /// Every directory the walk entered, with how many entries it gave from
    /// each. The walker does not say what it ignored, so the counts are
    /// compared with the directories themselves afterwards.
    entered: HashMap<PathBuf, usize>,
}

impl Findings {
    fn merge(&mut self, other: Self) {
        self.wanted.extend(other.wanted);
        for (directory, seen) in other.entered {
            *self.entered.entry(directory).or_default() += seen;
        }
    }
}

/// One thread's findings, handed over when the thread is done.
struct Share<'a> {
    own: Findings,
    all: &'a Mutex<Findings>,
}

impl Drop for Share<'_> {
    fn drop(&mut self) {
        let own = std::mem::take(&mut self.own);
        self.all
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .merge(own);
    }
}

/// Collects the paths in `scope` that `wanted` accepts, in order.
///
/// Several threads walk at once. A home directory takes one thread minutes
/// and all of them seconds, and most of that time is spent waiting for the
/// disk.
pub(super) fn walk(
    scope: &Scope<'_>,
    limits: &Limits,
    wanted: impl Fn(&DirEntry) -> bool + Sync,
) -> (Vec<PathBuf>, Omitted) {
    let all = Mutex::new(Findings::default());
    let stopped = AtomicBool::new(false);
    scope.walk().run(|| {
        let mut share = Share {
            own: Findings::default(),
            all: &all,
        };
        let (wanted, stopped) = (&wanted, &stopped);
        Box::new(move |entry| {
            if limits.reached() {
                stopped.store(true, Ordering::Relaxed);
                return WalkState::Quit;
            }
            // An unreadable entry is no reason to give up on the others.
            let Ok(entry) = entry else {
                return WalkState::Continue;
            };
            let depth = entry.depth();
            if let Some(parent) = entry.path().parent().filter(|_| depth > 0) {
                count(&mut share.own.entered, parent, 1);
            }
            if is_dir(&entry) && scope.depth.is_none_or(|deepest| depth < deepest) {
                count(&mut share.own.entered, entry.path(), 0);
            }
            if wanted(&entry) {
                share.own.wanted.push(entry.into_path());
            }
            WalkState::Continue
        })
    });

    let Findings {
        mut wanted,
        entered,
    } = all.into_inner().unwrap_or_else(PoisonError::into_inner);
    wanted.sort();
    let ran_out_of_time = stopped.into_inner();
    // A walk that was cut short leaves directories half counted.
    let ignored = !scope.ignored
        && !ran_out_of_time
        && entered
            .iter()
            .any(|(directory, &seen)| scope.left_some_out(directory, seen));
    let omitted = Omitted {
        ran_out_of_time,
        ignored,
    };
    (wanted, omitted)
}

fn count(entered: &mut HashMap<PathBuf, usize>, directory: &Path, entries: usize) {
    match entered.get_mut(directory) {
        Some(seen) => *seen += entries,
        None => {
            entered.insert(directory.to_path_buf(), entries);
        }
    }
}

fn is_dir(entry: &DirEntry) -> bool {
    entry.file_type().is_some_and(|kind| kind.is_dir())
}

fn is_hidden(name: &OsStr) -> bool {
    name.as_encoded_bytes().starts_with(b".")
}

/// Whether a tool marked this directory as a cache, as Cargo does with every
/// `target`. Build output outside a repository has no `.gitignore` to say so.
pub(crate) fn has_cache_tag(directory: &Path) -> bool {
    use std::io::Read;

    let mut start = [0; CACHE_TAG.len()];
    std::fs::File::open(directory.join("CACHEDIR.TAG"))
        .and_then(|mut tag| tag.read_exact(&mut start))
        .is_ok_and(|()| start == CACHE_TAG)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::mpsc;
    use tempfile::TempDir;

    fn everything_visible(start: &Path) -> Scope<'_> {
        Scope {
            start,
            depth: None,
            follow_links: false,
            hidden: false,
            ignored: false,
            kept_out: Vec::new(),
        }
    }

    fn names(scope: &Scope<'_>, limits: &Limits) -> (Vec<String>, Omitted) {
        let (files, omitted) = walk(scope, limits, |entry| !is_dir(entry));
        let names = files
            .iter()
            .filter_map(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        (names, omitted)
    }

    fn tree(files: &[(&str, &str)]) -> TempDir {
        let dir = TempDir::new().unwrap();
        for (path, content) in files {
            let path = dir.path().join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
        dir
    }

    /// A directory above two repositories, which is what a home directory is.
    fn two_repositories() -> TempDir {
        tree(&[
            ("one/.git/HEAD", "ref: refs/heads/main"),
            ("one/.gitignore", "/dist\n*.log\n"),
            ("one/dist/bundle.js", "built"),
            ("one/main.js", "source"),
            ("one/run.log", "noise"),
            ("two/.git/HEAD", "ref: refs/heads/main"),
            ("two/.gitignore", "/out\n"),
            ("two/dist/kept.js", "not ignored here"),
            ("two/out/built.js", "built"),
        ])
    }

    #[test]
    fn each_repository_is_searched_by_its_own_gitignore() {
        let dir = two_repositories();
        let (seen, omitted) = names(&everything_visible(dir.path()), &Limits::new(TIME_LIMIT));
        assert_eq!(seen, ["main.js", "kept.js"]);
        assert!(omitted.ignored);
        assert!(!omitted.ran_out_of_time);
    }

    #[test]
    fn ignored_files_are_searched_when_asked_for() {
        let dir = two_repositories();
        let scope = Scope {
            ignored: true,
            ..everything_visible(dir.path())
        };
        let (seen, omitted) = names(&scope, &Limits::new(TIME_LIMIT));
        assert_eq!(
            seen,
            ["bundle.js", "main.js", "run.log", "kept.js", "built.js"]
        );
        assert!(!omitted.ignored);
    }

    #[test]
    fn a_cache_directory_outside_a_repository_is_left_out() {
        let dir = tree(&[
            (
                "target/CACHEDIR.TAG",
                "Signature: 8a477f597d28d172789f06886806bc55\n# cargo",
            ),
            ("target/debug/out.rs", "built"),
            ("notes/target/plan.txt", "not a build directory"),
        ]);
        let limits = Limits::new(TIME_LIMIT);
        let (seen, omitted) = names(&everything_visible(dir.path()), &limits);
        assert_eq!(seen, ["plan.txt"]);
        assert!(omitted.ignored);

        // Naming it is asking for it.
        let target = dir.path().join("target");
        let (seen, _) = names(&everything_visible(&target), &limits);
        assert_eq!(seen, ["CACHEDIR.TAG", "out.rs"]);
    }

    #[test]
    fn a_repository_without_ignored_files_reports_none() {
        let dir = tree(&[(".git/HEAD", "ref: refs/heads/main"), ("main.rs", "x")]);
        let scope = Scope {
            hidden: true,
            ..everything_visible(dir.path())
        };
        let (seen, omitted) = names(&scope, &Limits::new(TIME_LIMIT));
        assert_eq!(seen, ["main.rs"]);
        assert!(!omitted.ignored);
    }

    /// Hidden files and files below the depth asked for were not ignored, so
    /// the result must not send the model looking for ignored ones.
    #[test]
    fn only_ignored_files_are_reported_as_ignored() {
        let dir = tree(&[("a/b/deep.txt", "x"), ("a/.env", "x"), ("top.txt", "x")]);
        let scope = Scope {
            depth: Some(2),
            ..everything_visible(dir.path())
        };
        let (seen, omitted) = names(&scope, &Limits::new(TIME_LIMIT));
        assert_eq!(seen, ["top.txt"]);
        assert!(!omitted.ignored);
    }

    #[test]
    fn a_walk_out_of_time_says_so() {
        let dir = two_repositories();
        let (seen, omitted) = names(
            &everything_visible(dir.path()),
            &Limits::new(Duration::ZERO),
        );
        assert!(seen.is_empty());

        let mut result = json!({"truncated": false});
        omitted.describe_in(&mut result);
        assert_eq!(result["truncated"], true);
        assert_eq!(result["timed_out"], true);
        assert!(result["timed_out_note"]
            .as_str()
            .unwrap()
            .contains("20 seconds"));
    }

    #[test]
    fn a_complete_walk_adds_nothing_to_the_result() {
        let mut result = json!({"truncated": false});
        Omitted::default().describe_in(&mut result);
        assert_eq!(result, json!({"truncated": false}));
    }

    /// Cancelling a turn drops the tool call's future. The search has to
    /// notice, or it goes on reading the disk with nobody waiting.
    #[tokio::test]
    async fn dropping_the_call_stops_the_search() {
        let (started, has_started) = mpsc::channel();
        let (stopped, has_stopped) = mpsc::channel();
        let call = tokio::spawn(run("grep", move |limits| {
            started.send(()).unwrap();
            while !limits.reached() {
                std::thread::yield_now();
            }
            stopped
                .send(limits.abandoned.load(Ordering::Relaxed))
                .unwrap();
        }));

        tokio::task::spawn_blocking(move || has_started.recv().unwrap())
            .await
            .unwrap();
        call.abort();

        let abandoned = tokio::task::spawn_blocking(move || {
            has_stopped.recv_timeout(Duration::from_secs(10)).unwrap()
        })
        .await
        .unwrap();
        assert!(abandoned, "it stopped because the call was dropped");
    }

    #[test]
    fn a_first_step_leaves_time_for_the_next_one() {
        let limits = Limits::new(TIME_LIMIT);
        let first = limits.first_half();
        assert!(limits.deadline - first.deadline > TIME_LIMIT / 3);
        assert!(!first.reached());

        limits.abandoned.store(true, Ordering::Relaxed);
        assert!(first.reached(), "it stops when the call is dropped too");
    }

    #[test]
    fn half_of_no_time_is_no_time() {
        assert!(Limits::new(Duration::ZERO).first_half().reached());
    }

    #[test]
    fn a_walk_does_not_enter_a_kept_out_folder_or_a_link_into_it() {
        let home = TempDir::new().unwrap();
        let kept = home.path().join("config/sign-in");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join("account.json"), "token").unwrap();
        std::fs::write(home.path().join("config/settings"), "plain").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&kept, home.path().join("way-in")).unwrap();
        let real = home.path().canonicalize().unwrap();

        for follow_links in [false, true] {
            let scope = Scope {
                follow_links,
                kept_out: vec![real.join("config/sign-in")],
                ..everything_visible(&real)
            };
            let (found, _) = walk(&scope, &Limits::new(Duration::from_secs(30)), |_| true);
            let names: Vec<String> = found
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            assert!(
                names.iter().any(|name| name.ends_with("settings")),
                "{names:?}"
            );
            assert!(
                !names.iter().any(|name| name.contains("sign-in")
                    || name.contains("account")
                    || name.ends_with("way-in/account.json")),
                "{names:?}"
            );
        }
    }
}
