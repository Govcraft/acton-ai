//! The web pages a turn drew on, and how far each was really read.
//!
//! A model's answer says "based on the release notes" whether or not it
//! opened them. The tool calls of the turn say what happened: which
//! addresses a search returned, which of them came with their page's text,
//! which pages were fetched, and which fetches came back with nothing to
//! read. [`sources`] reads that record, so a front end can list the
//! sources under an answer in the program's words and not the model's.
//!
//! It is a function of the turn's record and owns no state, so it is not an
//! actor: call it on [`CollectedResponse::tool_calls`] when the turn ends.
//!
//! [`CollectedResponse::tool_calls`]: crate::stream::CollectedResponse

use crate::record::{ToolCallRecord, ToolResult};
use crate::stream::ExecutedToolCall;
use crate::tools::builtins::{release_page, LATEST_RELEASE_TOOL, WEB_SEARCH_TOOL};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The name of the built-in tool that opens a page.
pub(crate) const WEB_FETCH_TOOL: &str = "web_fetch";

/// How far a turn read a page.
///
/// The order is from least to most: when a page shows up more than once in
/// a turn, the most that happened to it is what is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum HowRead {
    /// A service was asked about the thing and had no answer: GitHub has
    /// no release for a repository, or did not reply. No page was opened,
    /// so none failed to open.
    NoAnswer,
    /// A search returned the page with a sentence or two of it. The page
    /// itself was not opened.
    ExcerptOnly,
    /// The turn tried to open the page and got nothing to read: an error,
    /// a refusal, or a page drawn by a script.
    FailedToOpen,
    /// Some of the page's text was read: a fetch that stopped at its
    /// limit, or page text a search sent along and cut.
    ReadInPart,
    /// The whole of the page's text was read.
    Read,
}

impl HowRead {
    /// The words for this in a list a person reads.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::NoAnswer => "no answer",
            Self::ExcerptOnly => "excerpt only",
            Self::FailedToOpen => "failed to open",
            Self::ReadInPart => "read in part",
            Self::Read => "read",
        }
    }
}

impl std::fmt::Display for HowRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// One page a turn drew on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Source {
    /// The page's address, as the search gave it or the model asked for it.
    pub url: String,
    /// The page's title, when a search gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// How far the turn read it.
    pub how: HowRead,
}

/// The pages `calls` drew on, in the order they first appeared, each once.
///
/// Reads the built-in `web_search`, `web_fetch` and `latest_release` calls. A search's
/// results are sources by excerpt, or read where the service sent the
/// page's text along. A fetch that answered with something to read is a
/// page read, whole or in part as its result says, and any other fetch is
/// a page that failed to open. A page that appears more than once is
/// listed with the most that happened to it, so a page that failed once
/// and opened on a second try was read.
///
/// Two addresses are the same page when they differ only by a fragment or
/// a closing slash. A page read in two pieces stays "read in part": the
/// pieces are not added up. Tools from MCP servers are not looked at.
#[must_use]
pub fn sources(calls: &[ExecutedToolCall]) -> Vec<Source> {
    from_calls(calls.iter().map(|call| Call {
        name: &call.name,
        arguments: &call.arguments,
        returned: call.result.as_ref().ok(),
    }))
}

/// [`sources`] for the calls a run record kept, so a turn read back from
/// its record lists what the live turn listed.
///
/// A call that was refused or failed has no result, and a fetch among them
/// is a page that failed to open. The arguments are the ones the tool ran
/// with, where an approval changed them.
#[must_use]
pub fn sources_recorded(calls: &[ToolCallRecord]) -> Vec<Source> {
    from_calls(calls.iter().map(|call| Call {
        name: &call.name,
        arguments: call.arguments_run.as_ref().unwrap_or(&call.arguments),
        returned: match &call.result {
            ToolResult::Ok(value) => Some(value),
            ToolResult::Error(_) => None,
        },
    }))
}

/// What [`sources`] needs of a tool call, live or recorded.
struct Call<'a> {
    name: &'a str,
    arguments: &'a Value,
    /// What the tool returned, when it returned.
    returned: Option<&'a Value>,
}

fn from_calls<'a>(calls: impl Iterator<Item = Call<'a>>) -> Vec<Source> {
    let mut found: Vec<Source> = Vec::new();
    let mut note = |url: &str, title: Option<&str>, how: HowRead| {
        let url = url.trim();
        if url.is_empty() {
            return;
        }
        match found.iter_mut().find(|known| same_page(&known.url, url)) {
            Some(known) => {
                known.how = known.how.max(how);
                if known.title.is_none() {
                    known.title = title.map(str::to_string);
                }
            }
            None => found.push(Source {
                url: url.to_string(),
                title: title.map(str::to_string),
                how,
            }),
        }
    };

    for call in calls {
        match (call.name, call.returned) {
            (WEB_SEARCH_TOOL, Some(answer)) => {
                let results = answer.get("results").and_then(Value::as_array);
                for result in results.into_iter().flatten() {
                    let Some(url) = result.get("url").and_then(Value::as_str) else {
                        continue;
                    };
                    let how = match result.get("page_read").and_then(Value::as_str) {
                        Some("whole") => HowRead::Read,
                        Some(_) => HowRead::ReadInPart,
                        None => HowRead::ExcerptOnly,
                    };
                    let title = result.get("title").and_then(Value::as_str);
                    note(url, title.filter(|title| *title != url), how);
                }
            }
            (WEB_FETCH_TOOL, outcome) => {
                // The address the model asked for, which is the one a
                // search gave it. Where the request ended can differ.
                let Some(url) = call.arguments.get("url").and_then(Value::as_str) else {
                    continue;
                };
                let how = match outcome {
                    Some(page) if page.get("success") == Some(&Value::Bool(true)) => {
                        match page.get("read").and_then(Value::as_str) {
                            Some("part") => HowRead::ReadInPart,
                            _ => HowRead::Read,
                        }
                    }
                    _ => HowRead::FailedToOpen,
                };
                note(url, None, how);
            }
            (LATEST_RELEASE_TOOL, outcome) => {
                // GitHub was asked for one repository's latest release.
                let asked = call.arguments.get("repository").and_then(Value::as_str);
                match outcome {
                    Some(release) => {
                        let Some(url) = release.get("url").and_then(Value::as_str) else {
                            continue;
                        };
                        let text = |key: &str| release.get(key).and_then(Value::as_str);
                        let title = match (text("repository"), text("tag")) {
                            (Some(repository), Some(tag)) => Some(format!("{repository} {tag}")),
                            (Some(repository), None) => Some(format!("{repository} tags")),
                            _ => None,
                        };
                        let how = match text("notes_read") {
                            Some("part") => HowRead::ReadInPart,
                            _ => HowRead::Read,
                        };
                        note(url, title.as_deref(), how);
                    }
                    None => {
                        // GitHub's API was asked, not a page. The
                        // repository's page may open perfectly well.
                        if let Some(page) = asked.and_then(release_page) {
                            note(&page, Some("latest release"), HowRead::NoAnswer);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    found
}

/// Whether two addresses name one page: equal once a fragment and a
/// closing slash are set aside.
fn same_page(one: &str, other: &str) -> bool {
    fn bare(url: &str) -> &str {
        let url = url.split('#').next().unwrap_or(url);
        url.strip_suffix('/').unwrap_or(url)
    }
    bare(one) == bare(other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn search(results: Value) -> ExecutedToolCall {
        ExecutedToolCall::success(
            "c1",
            WEB_SEARCH_TOOL,
            json!({ "query": "tokio release" }),
            json!({ "query": "tokio release", "provider": "tavily", "results": results }),
        )
    }

    fn fetch(url: &str, result: Result<Value, String>) -> ExecutedToolCall {
        ExecutedToolCall {
            id: "c2".to_string(),
            name: WEB_FETCH_TOOL.to_string(),
            arguments: json!({ "url": url }),
            result,
        }
    }

    #[test]
    fn a_release_read_from_github_is_a_page_that_was_read() {
        let release = |repository: &str, result: Result<Value, String>| ExecutedToolCall {
            id: "c3".to_string(),
            name: LATEST_RELEASE_TOOL.to_string(),
            arguments: json!({ "repository": repository }),
            result,
        };
        let found = sources(&[
            release(
                "tokio-rs/tokio",
                Ok(json!({
                    "repository": "tokio-rs/tokio",
                    "tag": "tokio-1.55.0",
                    "url": "https://github.com/tokio-rs/tokio/releases/tag/tokio-1.55.0",
                    "notes": "…",
                    "notes_read": "part",
                })),
            ),
            release("python/cpython", Err("GitHub has no release".to_string())),
            // Nothing was asked for a name that is not a repository.
            release("../../user", Err("not a repository".to_string())),
        ]);

        assert_eq!(found.len(), 2, "{found:?}");
        assert_eq!(
            found[0].url,
            "https://github.com/tokio-rs/tokio/releases/tag/tokio-1.55.0"
        );
        assert_eq!(
            found[0].title.as_deref(),
            Some("tokio-rs/tokio tokio-1.55.0")
        );
        assert_eq!(found[0].how, HowRead::ReadInPart);
        assert_eq!(found[1].url, "https://github.com/python/cpython");
        assert_eq!(found[1].title.as_deref(), Some("latest release"));
        assert_eq!(found[1].how, HowRead::NoAnswer);
        assert_eq!(HowRead::NoAnswer.to_string(), "no answer");
    }

    fn how(found: &[Source], url: &str) -> HowRead {
        found
            .iter()
            .find(|source| source.url == url)
            .unwrap_or_else(|| panic!("{url} is not among {found:?}"))
            .how
    }

    #[test]
    fn a_search_gives_excerpts_and_the_pages_whose_text_came_with_it() {
        let found = sources(&[search(json!([
            { "title": "Releases", "url": "https://a.example/releases", "snippet": "s",
              "page": "text", "page_read": "part" },
            { "title": "Blog", "url": "https://b.example/post", "snippet": "s",
              "page": "text", "page_read": "whole" },
            { "title": "Forum", "url": "https://c.example/t/1", "snippet": "s" },
        ]))]);

        assert_eq!(found.len(), 3);
        assert_eq!(found[0].title.as_deref(), Some("Releases"));
        assert_eq!(found[0].how, HowRead::ReadInPart);
        assert_eq!(found[1].how, HowRead::Read);
        assert_eq!(found[2].how, HowRead::ExcerptOnly);
    }

    #[test]
    fn a_fetch_is_a_page_read_whole_in_part_or_not_at_all() {
        let found = sources(&[
            fetch(
                "https://a.example",
                Ok(json!({ "success": true, "read": "whole" })),
            ),
            fetch(
                "https://b.example",
                Ok(json!({ "success": true, "read": "part" })),
            ),
            fetch(
                "https://c.example",
                Ok(json!({ "success": false, "nearly_empty": true, "read": "whole" })),
            ),
            fetch(
                "https://d.example",
                Ok(json!({ "success": false, "status_code": 404 })),
            ),
            fetch("https://e.example", Err("connection failed".to_string())),
        ]);

        assert_eq!(how(&found, "https://a.example"), HowRead::Read);
        assert_eq!(how(&found, "https://b.example"), HowRead::ReadInPart);
        assert_eq!(how(&found, "https://c.example"), HowRead::FailedToOpen);
        assert_eq!(how(&found, "https://d.example"), HowRead::FailedToOpen);
        assert_eq!(how(&found, "https://e.example"), HowRead::FailedToOpen);
        assert!(found.iter().all(|source| source.title.is_none()));
    }

    #[test]
    fn a_page_is_listed_once_with_the_most_that_happened_to_it() {
        let found = sources(&[
            search(json!([
                { "title": "Releases", "url": "https://a.example/releases/", "snippet": "s" },
                { "title": "Post", "url": "https://x.example/post", "snippet": "s" },
            ])),
            // Opened from the search, by an address that differs by a slash
            // and a fragment.
            fetch(
                "https://a.example/releases#latest",
                Err("timed out".to_string()),
            ),
            fetch(
                "https://x.example/post",
                Ok(json!({ "success": false, "nearly_empty": true })),
            ),
            fetch(
                "https://a.example/releases",
                Ok(json!({ "success": true, "read": "part" })),
            ),
        ]);

        assert_eq!(found.len(), 2, "{found:?}");
        // The search's address and title stay; what happened is the read.
        assert_eq!(found[0].url, "https://a.example/releases/");
        assert_eq!(found[0].title.as_deref(), Some("Releases"));
        assert_eq!(found[0].how, HowRead::ReadInPart);
        // The model had an excerpt and a page that would not open: a claim
        // to have read this page is false, and the list shows it.
        assert_eq!(found[1].how, HowRead::FailedToOpen);
    }

    #[test]
    fn other_tools_failed_searches_and_odd_results_give_no_sources() {
        let failed_search = ExecutedToolCall {
            id: "c1".to_string(),
            name: WEB_SEARCH_TOOL.to_string(),
            arguments: json!({ "query": "x" }),
            result: Err("refused".to_string()),
        };
        let other = ExecutedToolCall::success(
            "c3",
            "read_file",
            json!({ "path": "notes.md" }),
            json!({ "url": "https://not-a-source.example" }),
        );
        let odd = search(json!([{ "title": "No address" }, "not an object", { "url": "  " }]));

        assert!(sources(&[failed_search, other, odd]).is_empty());
        assert!(sources(&[]).is_empty());
    }

    /// `call` as a run record keeps it.
    fn recorded(call: &ExecutedToolCall) -> ToolCallRecord {
        use crate::record::ToolDecision;

        ToolCallRecord {
            in_words: None,
            turn_id: "turn_1".to_string(),
            agent: None,
            delegated_by: None,
            round: Some(0),
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            arguments_run: None,
            decision: ToolDecision::Approved,
            decided_by: "no_policy".to_string(),
            answered: None,
            words: None,
            started_at: "2026-12-26T00:00:00.000Z".to_string(),
            duration_ms: 1,
            result: match &call.result {
                Ok(value) => ToolResult::Ok(value.clone()),
                Err(message) => ToolResult::Error(message.clone()),
            },
        }
    }

    #[test]
    fn a_turn_read_back_from_its_record_lists_what_the_live_turn_listed() {
        let live = [
            search(json!([
                { "title": "Releases", "url": "https://a.example/releases", "snippet": "s",
                  "page": "text", "page_read": "part" },
                { "title": "Post", "url": "https://x.example/post", "snippet": "s" },
            ])),
            fetch("https://x.example/post", Err("timed out".to_string())),
            fetch(
                "https://y.example",
                Ok(json!({ "success": true, "read": "whole" })),
            ),
        ];
        let kept: Vec<ToolCallRecord> = live.iter().map(recorded).collect();

        assert_eq!(sources_recorded(&kept), sources(&live));
        assert_eq!(sources(&live).len(), 3);
    }

    #[test]
    fn a_recorded_fetch_is_read_by_the_address_it_ran_with() {
        let mut call = recorded(&fetch(
            "https://asked.example",
            Ok(json!({ "success": true, "read": "whole" })),
        ));
        call.arguments_run = Some(json!({ "url": "https://ran.example" }));

        let found = sources_recorded(&[call]);

        assert_eq!(found[0].url, "https://ran.example");
        assert_eq!(found[0].how, HowRead::Read);
    }

    #[test]
    fn a_source_is_written_for_a_front_end_in_plain_words() {
        let source = Source {
            url: "https://a.example".to_string(),
            title: None,
            how: HowRead::ReadInPart,
        };

        assert_eq!(
            serde_json::to_value(&source).expect("JSON"),
            json!({ "url": "https://a.example", "how": "read_in_part" })
        );
        assert_eq!(HowRead::FailedToOpen.to_string(), "failed to open");
        assert!(HowRead::Read > HowRead::ReadInPart);
        assert!(HowRead::FailedToOpen > HowRead::ExcerptOnly);
    }
}
