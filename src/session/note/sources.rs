//! The web pages an answer drew on, as they are kept with its turn.
//!
//! [`crate::tools::sources`] works the list out from the turn's calls. It
//! is kept because a saved note holds only the start of a long page, so a
//! list made from the saved calls would leave out what the turn had read.

use crate::stream::ExecutedToolCall;
use crate::tools::{HowRead, Source};
use serde::{Deserialize, Deserializer, Serialize};

/// The longest address that is kept, in bytes. The start of an address is
/// the address of something else, so a longer one is counted instead.
const URL_MAX: usize = 1024;

/// The longest title that is kept, in characters.
const TITLE_MAX: usize = 200;

/// The most pages that are kept by name.
const PAGES_MAX: usize = 100;

/// The pages one turn drew on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TurnSources {
    /// The pages the turn opened or tried to, in the order they came up.
    #[serde(
        default,
        deserialize_with = "readable",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub pages: Vec<Source>,
    /// How many more came back from a search with a sentence or two, and
    /// were not opened.
    #[serde(default)]
    pub excerpts: usize,
    /// How many more were opened, or tried, than there was room to name.
    #[serde(default)]
    pub unnamed: usize,
}

/// Reads a list of pages and leaves out what this version cannot read, so
/// that a page a later version wrote in words of its own does not cost the
/// turn everything else that was saved with it.
fn readable<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<Source>, D::Error> {
    let pages = Vec::<serde_json::Value>::deserialize(from)?;
    Ok(pages
        .into_iter()
        .filter_map(|page| serde_json::from_value(page).ok())
        .collect())
}

impl TurnSources {
    /// The pages `calls` drew on.
    #[must_use]
    pub fn of(calls: &[ExecutedToolCall]) -> Self {
        let (excerpts, pages): (Vec<Source>, Vec<Source>) = crate::tools::sources(calls)
            .into_iter()
            .partition(|source| source.how == HowRead::ExcerptOnly);
        Self {
            pages,
            excerpts: excerpts.len(),
            unnamed: 0,
        }
    }

    /// Whether the turn drew on no page at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pages.is_empty() && self.excerpts == 0 && self.unnamed == 0
    }

    /// The list with `clean` applied to every text in it. `clean` gives
    /// `None` for a text it leaves as it is.
    #[must_use]
    pub(super) fn cleaned(mut self, clean: &impl Fn(&str) -> Option<String>) -> Self {
        for page in &mut self.pages {
            if let Some(url) = clean(&page.url) {
                page.url = url;
            }
            if let Some(title) = page.title.as_deref().and_then(clean) {
                page.title = Some(title);
            }
        }
        self
    }

    /// The list cut down to what is kept with a turn. A page that is not
    /// kept by name is counted.
    #[must_use]
    pub(super) fn clipped(mut self) -> Self {
        let named = self.pages.len();
        self.pages.retain(|page| page.url.len() <= URL_MAX);
        self.pages.truncate(PAGES_MAX);
        self.unnamed += named - self.pages.len();
        for page in &mut self.pages {
            page.title = page
                .title
                .take()
                .map(|title| title.chars().take(TITLE_MAX).collect());
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn search() -> ExecutedToolCall {
        ExecutedToolCall::success(
            "call_1",
            "web_search",
            json!({ "query": "tokio release" }),
            json!({ "results": [
                { "title": "Releases", "url": "https://a.example/releases", "snippet": "s" },
                { "title": "Forum", "url": "https://b.example/t/1", "snippet": "s" },
                { "title": "Blog", "url": "https://c.example/post", "snippet": "s" },
            ] }),
        )
    }

    fn fetch(url: &str, page: serde_json::Value) -> ExecutedToolCall {
        ExecutedToolCall::success("call_2", "web_fetch", json!({ "url": url }), page)
    }

    #[test]
    fn a_page_that_was_opened_is_named_and_the_rest_of_a_search_is_counted() {
        let found = TurnSources::of(&[
            search(),
            fetch(
                "https://a.example/releases",
                json!({ "success": true, "read": "part" }),
            ),
            fetch("https://d.example", json!({ "success": false })),
        ]);

        let pages: Vec<_> = found
            .pages
            .iter()
            .map(|page| (page.url.as_str(), page.title.as_deref(), page.how))
            .collect();
        assert_eq!(
            pages,
            [
                (
                    "https://a.example/releases",
                    Some("Releases"),
                    HowRead::ReadInPart
                ),
                ("https://d.example", None, HowRead::FailedToOpen),
            ]
        );
        assert_eq!(found.excerpts, 2);
        assert!(!found.is_empty());
        assert!(TurnSources::of(&[]).is_empty());
    }

    #[test]
    fn a_list_is_read_back_as_it_was_written() -> Result<(), serde_json::Error> {
        let found = TurnSources::of(&[
            search(),
            fetch(
                "https://a.example/releases",
                json!({ "success": true, "read": "whole" }),
            ),
        ]);
        let written = serde_json::to_string(&found)?;

        assert_eq!(serde_json::from_str::<TurnSources>(&written)?, found);
        assert_eq!(
            serde_json::from_str::<TurnSources>("{}")?,
            TurnSources::default()
        );
        Ok(())
    }

    #[test]
    fn a_page_in_words_this_version_does_not_know_is_left_out_alone(
    ) -> Result<(), serde_json::Error> {
        let read: TurnSources = serde_json::from_value(json!({
            "pages": [
                { "url": "https://a.example", "how": "read" },
                { "url": "https://b.example", "how": "listened_to" },
            ],
            "excerpts": 3,
        }))?;

        assert_eq!(read.pages.len(), 1);
        assert_eq!(read.pages[0].url, "https://a.example");
        assert_eq!(read.excerpts, 3);
        Ok(())
    }

    #[test]
    fn an_address_is_kept_whole_or_counted_and_never_cut() {
        let long = format!("https://a.example/{}", "x".repeat(URL_MAX));
        let page = json!({ "success": true });
        let mut calls = vec![fetch(&long, page.clone())];
        calls.extend(
            (0..PAGES_MAX + 2).map(|n| fetch(&format!("https://b.example/{n}"), page.clone())),
        );

        let kept = TurnSources::of(&calls).clipped();

        assert_eq!(kept.pages.len(), PAGES_MAX);
        assert_eq!(kept.unnamed, 3);
        assert_eq!(kept.pages[0].url, "https://b.example/0");
    }

    #[test]
    fn a_long_title_is_cut_between_two_characters() {
        let mut found = TurnSources::of(&[fetch("https://a.example", json!({ "success": true }))]);
        found.pages[0].title = Some("é".repeat(TITLE_MAX + 5));

        let kept = found.clipped();

        assert_eq!(kept.pages[0].title, Some("é".repeat(TITLE_MAX)));
    }

    #[test]
    fn every_text_of_a_list_is_cleaned() {
        let mut found = TurnSources::of(&[fetch(
            "https://a.example/?key=made-up",
            json!({ "success": true }),
        )]);
        found.pages[0].title = Some("made-up".to_owned());

        let clean = found.cleaned(&|text| {
            text.contains("made-up")
                .then(|| text.replace("made-up", "[removed]"))
        });

        assert_eq!(clean.pages[0].url, "https://a.example/?key=[removed]");
        assert_eq!(clean.pages[0].title.as_deref(), Some("[removed]"));
    }
}
