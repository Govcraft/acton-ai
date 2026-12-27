//! Finding a message sent earlier by some of its letters.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use crate::memory::ListedChat;
use crate::types::ConversationId;

/// Where a person is as they search what they sent before.
///
/// It is the search a shell has behind Ctrl+R: they type some letters, and
/// the newest message that has them is shown; asked for an older one, the
/// one before it. Whoever has the text box holds one of these for as long
/// as the search goes on, and takes the [`found`](Self::found) message into
/// the box when the person says so. Sending it is a step of its own.
///
/// The messages of the open conversation come first, the newest first, and
/// then those of the others. Those can be [added](Self::add_from) while the
/// person types. A message that was sent more than once is there once.
///
/// ```
/// use acton_ai::input::Search;
///
/// let mut search = Search::new(["Run the tests", "Why do the tests fail?", "Thanks"]);
/// search.type_text("TEST");
/// assert_eq!(&*search.found().unwrap().text, "Why do the tests fail?");
/// search.older();
/// assert_eq!(&*search.found().unwrap().text, "Run the tests");
/// ```
#[derive(Clone, Debug, Default)]
pub struct Search {
    /// The newest first.
    messages: Vec<Sent>,
    known: HashSet<Arc<str>>,
    words: String,
    /// The message that is shown.
    at: Option<usize>,
}

#[derive(Clone, Debug)]
struct Sent {
    text: Arc<str>,
    chat: Option<Arc<str>>,
}

/// The message a [`Search`] shows.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Found {
    /// All of it.
    pub text: Arc<str>,
    /// Which conversation it was sent in, by the name it was added under.
    /// `None` for the open one.
    pub chat: Option<Arc<str>>,
    /// Where in the text the letters are, in bytes.
    pub letters: Range<usize>,
}

impl Search {
    /// Searches the messages of the open conversation, the oldest first as
    /// [`sent_list`](super::sent_list) has them.
    #[must_use]
    pub fn new<T: AsRef<str>>(sent: impl IntoIterator<Item = T>) -> Self {
        let mut search = Self::default();
        search.add(None, sent);
        search
    }

    /// Adds the messages of another conversation, the oldest first. They
    /// come after all that is there, so add the conversation used last
    /// first. What is shown stays.
    pub fn add_from<T: AsRef<str>>(&mut self, chat: &str, sent: impl IntoIterator<Item = T>) {
        self.add(Some(Arc::from(chat)), sent);
        if self.at.is_none() {
            self.look_from(0);
        }
    }

    fn add<T: AsRef<str>>(&mut self, chat: Option<Arc<str>>, sent: impl IntoIterator<Item = T>) {
        let mut sent: Vec<T> = sent.into_iter().collect();
        sent.reverse();
        for text in sent {
            let text = text.as_ref().trim();
            if text.is_empty() || self.known.contains(text) {
                continue;
            }
            let text: Arc<str> = Arc::from(text);
            self.known.insert(Arc::clone(&text));
            let chat = chat.clone();
            self.messages.push(Sent { text, chat });
        }
    }

    /// What the person typed to search for.
    #[must_use]
    pub fn words(&self) -> &str {
        &self.words
    }

    /// The person typed more. What is shown stays while it has all of it.
    pub fn type_text(&mut self, text: &str) {
        self.words.push_str(text);
        self.look_from(self.at.unwrap_or_default());
    }

    /// The person took the last letter back. The search begins again at the
    /// newest message.
    pub fn take_back(&mut self) {
        self.words.pop();
        self.look_from(0);
    }

    /// The person took all they typed back, to search for something else.
    pub fn clear(&mut self) {
        self.words.clear();
        self.look_from(0);
    }

    /// Shows the one before. Whether there is one: at the oldest, what is
    /// shown stays.
    pub fn older(&mut self) -> bool {
        let from = self.at.map_or(0, |at| at + 1);
        let next = (from..self.messages.len()).find(|at| self.has(*at));
        self.at = next.or(self.at);
        next.is_some()
    }

    /// Shows the one after. Whether there is one: at the newest, what is
    /// shown stays.
    pub fn newer(&mut self) -> bool {
        let next = (0..self.at.unwrap_or_default())
            .rev()
            .find(|at| self.has(*at));
        self.at = next.or(self.at);
        next.is_some()
    }

    /// The message that is shown. `None` while nothing was typed, and when
    /// no message has it.
    #[must_use]
    pub fn found(&self) -> Option<Found> {
        let sent = self.messages.get(self.at?)?;
        Some(Found {
            text: Arc::clone(&sent.text),
            chat: sent.chat.clone(),
            letters: letters_in(&sent.text, &self.words)?,
        })
    }

    fn look_from(&mut self, from: usize) {
        self.at = (from..self.messages.len()).find(|at| self.has(*at));
    }

    fn has(&self, at: usize) -> bool {
        letters_in(&self.messages[at].text, &self.words).is_some()
    }
}

/// Where `words` are in `text` for the first time, whatever their case.
/// Nowhere when there are none.
fn letters_in(text: &str, words: &str) -> Option<Range<usize>> {
    let first = words.chars().next()?.to_lowercase().next()?;
    text.char_indices()
        .filter(|(_, c)| c.to_lowercase().next() == Some(first))
        .find_map(|(start, _)| {
            let mut wanted = words.chars().flat_map(char::to_lowercase).peekable();
            let mut end = start;
            for c in text[start..].chars() {
                if wanted.peek().is_none() {
                    break;
                }
                if !c.to_lowercase().all(|c| wanted.next() == Some(c)) {
                    return None;
                }
                end += c.len_utf8();
            }
            wanted.peek().is_none().then_some(start..end)
        })
}

/// The most other chats that a search looks through.
pub const CHATS_SEARCHED: usize = 50;

/// What has to be known of a saved chat to say whether a search looks
/// through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Searchable<'a> {
    /// Its conversation.
    pub conversation: &'a ConversationId,
    /// The project it belongs to, when it belongs to one.
    pub project: Option<&'a str>,
    /// When it was used last, as the store says it.
    pub last_active: &'a str,
}

impl<'a> From<&'a ListedChat> for Searchable<'a> {
    fn from(chat: &'a ListedChat) -> Self {
        Self {
            conversation: &chat.session.conversation_id,
            project: chat.session.project.as_deref(),
            last_active: &chat.session.last_active,
        }
    }
}

/// The chats a search looks through beside the open one, the one used last
/// first: those of `project`, and those that belong to none. At most
/// [`CHATS_SEARCHED`].
///
/// `chats` can be any list of them, in any order, and `about` says what one
/// of its entries is. For the store's own [`ListedChat`] that is
/// `|chat| chat.into()`. Ask [`TypedMessages`](super::TypedMessages) with
/// [`ReadTyped`](super::ReadTyped) for what was typed in them, and hand it
/// to [`Search::add_from`] in this order.
#[must_use]
pub fn chats_searched<C>(
    chats: impl IntoIterator<Item = C>,
    open: Option<&ConversationId>,
    project: Option<&str>,
    about: impl for<'a> Fn(&'a C) -> Searchable<'a>,
) -> Vec<C> {
    let looks_through = |chat: &C| {
        let chat = about(chat);
        open != Some(chat.conversation) && (chat.project.is_none() || chat.project == project)
    };
    let mut searched: Vec<C> = chats.into_iter().filter(looks_through).collect();
    searched.sort_by(|one, other| about(other).last_active.cmp(about(one).last_active));
    searched.truncate(CHATS_SEARCHED);
    searched
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(search: &Search) -> Option<String> {
        search.found().map(|found| found.text.to_string())
    }

    #[test]
    fn typing_goes_on_from_what_is_shown_and_taking_back_starts_anew() {
        let mut search = Search::new(["test one", "tesla", "test two", "thanks"]);
        assert_eq!(shown(&search), None);
        search.type_text("te");
        assert_eq!(shown(&search).as_deref(), Some("test two"));
        assert!(search.older());
        search.type_text("st");
        assert_eq!(shown(&search).as_deref(), Some("test one"));
        search.take_back();
        assert_eq!(shown(&search).as_deref(), Some("test two"));
        search.type_text("x");
        assert_eq!((shown(&search), search.words()), (None, "tesx"));
    }

    #[test]
    fn both_ends_hold() {
        let mut search = Search::new(["a1", "b", "a2"]);
        search.type_text("a");
        assert!(!search.newer());
        assert!(search.older() && !search.older());
        assert_eq!(shown(&search).as_deref(), Some("a1"));
        assert!(search.newer());
        assert_eq!(shown(&search).as_deref(), Some("a2"));
    }

    #[test]
    fn other_chats_come_after_this_one_and_nothing_is_there_twice() {
        let mut search = Search::new(["ls", "pwd", "ls"]);
        search.type_text("deploy");
        assert_eq!(shown(&search), None);
        search.add_from("release", ["ls", "deploy it"]);
        search.add_from("old", ["deploy it", "deploy them"]);
        let found = search.found().expect("another chat has it");
        assert_eq!(
            (&*found.text, found.chat.as_deref()),
            ("deploy it", Some("release"))
        );
        assert!(search.older());
        assert_eq!(search.found().unwrap().chat.as_deref(), Some("old"));
        let all: Vec<&str> = search.messages.iter().map(|sent| &*sent.text).collect();
        assert_eq!(all, ["ls", "pwd", "deploy it", "deploy them"]);
    }

    #[test]
    fn letters_are_found_whatever_their_case_and_length() {
        for (text, words, at) in [
            ("Why DOES it", "does", Some(4..8)),
            ("größe ÄNDERN", "änd", Some(8..12)),
            // One letter that is two in lower case.
            ("in İstanbul", "stan", Some(5..9)),
            ("aab", "ab", Some(1..3)),
            ("ab", "abc", None),
            ("ab", "", None),
        ] {
            assert_eq!(letters_in(text, words), at, "{words} in {text}");
        }
    }

    type Chat = (ConversationId, Option<&'static str>, String);

    fn about(chat: &Chat) -> Searchable<'_> {
        Searchable {
            conversation: &chat.0,
            project: chat.1,
            last_active: &chat.2,
        }
    }

    fn chat(project: Option<&'static str>, minute: usize) -> Chat {
        let used = format!("2026-12-25 10:{minute:02}:00");
        (ConversationId::new(), project, used)
    }

    #[test]
    fn a_search_looks_through_the_projects_chats_and_those_of_none_the_last_used_first() {
        let chats = [
            chat(Some("/one"), 1),
            chat(Some("/two"), 5),
            chat(None, 4),
            chat(Some("/one"), 2),
            chat(Some("/one"), 3),
        ];
        let [older, _, none, open, newer] = chats.clone();
        let here = chats_searched(chats.clone(), Some(&open.0), Some("/one"), about);
        assert_eq!(here, [none.clone(), newer, older]);
        assert_eq!(chats_searched(chats, None, None, about), [none]);
    }

    #[test]
    fn a_search_looks_through_the_chats_used_last() {
        let chats: Vec<_> = (0..CHATS_SEARCHED + 2).map(|at| chat(None, at)).collect();
        let last = chats.last().cloned().expect("a chat");
        let found = chats_searched(chats, None, None, about);
        assert_eq!((found.len(), &found[0]), (CHATS_SEARCHED, &last));
    }
}
