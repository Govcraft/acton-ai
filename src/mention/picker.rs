//! The list of files while it is open: what it asks for, which match is
//! chosen, and what a pick does to the text.

use super::files::FilesFound;
use super::rank::{FileMatch, MatchKind};
use super::text::{mention_at, Mention};
use super::walk::Coverage;
use std::ops::Range;

/// The state of a list of files that a person picks from while they write.
///
/// It holds no words and no keys: a front end says what the person did and
/// draws what is here. Send what each call returns to the
/// [`ProjectFiles`](super::ProjectFiles), and give the picker what comes
/// back.
///
/// - The list opens when the person types an `@`, not when a text that has
///   one is put in their box, such as an earlier message. Otherwise the arrow
///   keys would belong to the list there.
/// - It follows the cursor and closes when the mention is left.
/// - Closed by the person, it stays closed for that mention.
/// - Until an answer for the newest letters is here, the matches from before
///   stay up, so that the list doesn't flicker. A pick made meanwhile waits
///   for the answer: the person means what they typed.
///
/// ```
/// use acton_ai::mention::{Looking, Picker};
///
/// let mut picker = Picker::default();
/// let text = "look at @src/ma";
/// assert_eq!(picker.typed(text, text.len()), Looking::For("src/ma".to_string()));
/// assert!(picker.is_open());
/// assert_eq!(picker.close(), Looking::Over);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Picker {
    /// The mention the list is open for.
    mention: Option<Mention>,
    /// The newest answer, which may be for fewer letters.
    found: Option<FilesFound>,
    /// What the chosen match would put in. By this and not by its place: an
    /// answer that comes again can have others before it.
    chosen: Option<String>,
    /// Where the mention starts that the person closed the list for, or
    /// that is done.
    left_alone: Option<usize>,
    /// The person picked before the answer was here.
    pick_waits: bool,
}

/// What to tell the [`ProjectFiles`](super::ProjectFiles).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "the list stays empty when nobody asks for the files"]
pub enum Looking {
    /// Nothing new.
    AsBefore,
    /// To find files for these letters: a
    /// [`FindFiles`](super::FindFiles).
    For(String),
    /// That the list is closed: a [`StopFinding`](super::StopFinding).
    Over,
}

/// What became of a pick.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pick {
    /// This goes into the text.
    Put(Put),
    /// The answer for what was typed is not here yet.
    /// [`Picker::found`] gives the pick when it is.
    Waits,
    /// There is nothing to pick: no list is open, nothing matches, or the
    /// text already has the whole name. The key means what it means without
    /// a list, such as sending the message.
    Nothing,
}

/// A change to the text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Put {
    /// The bytes of the text to replace.
    pub range: Range<usize>,
    /// What to put there.
    pub text: String,
    /// Where the cursor goes, as a byte offset into the new text.
    pub cursor: usize,
}

impl Put {
    /// `text` in place of `range`, with the cursor kept at what it was at.
    /// From inside the range it goes behind the new text.
    pub(super) fn replacing(range: Range<usize>, text: String, cursor: usize) -> Self {
        let cursor = if cursor <= range.start {
            cursor
        } else {
            range.start + text.len() + cursor.saturating_sub(range.end)
        };
        Self {
            range,
            text,
            cursor,
        }
    }

    /// The change that takes this one back. `before` is the text it was
    /// applied to, `now` the text as it is, with the cursor at byte
    /// `cursor`: more may have been typed behind it.
    ///
    /// `None` when what was put there does not stand there any more.
    #[must_use]
    pub fn undo(&self, before: &str, now: &str, cursor: usize) -> Option<Self> {
        let range = self.range.start..self.range.start + self.text.len();
        let there = now.get(range.clone()) == Some(self.text.as_str());
        let was = before.get(self.range.clone()).filter(|_| there)?;
        Some(Self::replacing(range, was.to_string(), cursor))
    }

    /// `text` with the change made.
    ///
    /// The text has to be the one the picker was last told of.
    #[must_use]
    pub fn applied_to(&self, text: &str) -> String {
        let before = text.get(..self.range.start).unwrap_or(text);
        let after = text.get(self.range.end..).unwrap_or_default();
        format!("{before}{}{after}", self.text)
    }
}

impl Picker {
    /// The person typed or deleted something, and `cursor` is now a byte
    /// offset into `text`. This can open the list.
    pub fn typed(&mut self, text: &str, cursor: usize) -> Looking {
        self.at(text, cursor, true)
    }

    /// The cursor moved, or the text changed in another way: it was sent,
    /// pasted into or put there. This can close the list and never opens it.
    pub fn moved(&mut self, text: &str, cursor: usize) -> Looking {
        self.at(text, cursor, false)
    }

    fn at(&mut self, text: &str, cursor: usize, may_open: bool) -> Looking {
        let Some(mention) = mention_at(text, cursor) else {
            self.left_alone = None;
            return self.shut();
        };
        let start = mention.range.start;
        if self.left_alone.is_some_and(|alone| alone != start) {
            self.left_alone = None;
        }
        let goes_on = self
            .mention
            .as_ref()
            .is_some_and(|open| open.range.start == start);
        if self.left_alone.is_some() || !(may_open || goes_on) {
            return self.shut();
        }
        let asked = self.mention.as_ref().map(|open| open.typed.as_str());
        let looking = if goes_on && asked == Some(mention.typed.as_str()) {
            Looking::AsBefore
        } else {
            // New letters, new order: the best match is the first again.
            self.chosen = None;
            self.pick_waits = false;
            Looking::For(mention.typed.clone())
        };
        if !goes_on {
            self.found = None;
        }
        self.mention = Some(mention);
        looking
    }

    /// The person closed the list. It stays closed until they are at
    /// another mention.
    pub fn close(&mut self) -> Looking {
        self.left_alone = self.mention.as_ref().map(|open| open.range.start);
        self.shut()
    }

    fn shut(&mut self) -> Looking {
        self.found = None;
        self.chosen = None;
        self.pick_waits = false;
        match self.mention.take() {
            Some(_) => Looking::Over,
            None => Looking::AsBefore,
        }
    }

    /// An answer came. Returns what became of a pick that waited for it, and
    /// `None` when none did. With [`Pick::Nothing`] the key that was pressed
    /// now does what it does without a list.
    ///
    /// An answer to an earlier question is passed over.
    pub fn found(&mut self, text: &str, found: FilesFound) -> Option<Pick> {
        let newest = self
            .mention
            .as_ref()
            .is_some_and(|open| open.typed == found.typed);
        if !newest {
            return None;
        }
        let answers = is_an_answer(&found);
        self.found = Some(found);
        if answers && std::mem::take(&mut self.pick_waits) {
            return Some(self.pick(text));
        }
        None
    }

    /// Whether the list is open. It can still be empty.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.mention.is_some()
    }

    /// The matches to show, the best first.
    #[must_use]
    pub fn matches(&self) -> &[FileMatch] {
        self.found.as_ref().map_or(&[], |found| &found.matches)
    }

    /// How much of the folder the matches are from.
    #[must_use]
    pub fn coverage(&self) -> Coverage {
        self.found
            .as_ref()
            .map_or(Coverage::Walking, |found| found.coverage)
    }

    /// Which of [`matches`](Self::matches) is chosen. `None` when there is
    /// none.
    #[must_use]
    pub fn chosen(&self) -> Option<usize> {
        let matches = self.matches();
        let held = self.chosen.as_ref().and_then(|chosen| {
            matches
                .iter()
                .position(|one| one.insert.as_str() == chosen.as_str())
        });
        held.or_else(|| (!matches.is_empty()).then_some(0))
    }

    /// Chooses the match after the chosen one. After the last comes the
    /// first.
    pub fn next(&mut self) {
        self.step(1);
    }

    /// Chooses the match before the chosen one.
    pub fn previous(&mut self) {
        let last = self.matches().len().saturating_sub(1);
        self.step(last);
    }

    fn step(&mut self, by: usize) {
        if let Some(at) = self.chosen() {
            self.choose((at + by) % self.matches().len());
        }
    }

    /// Chooses the match at `at`, as a click on it does.
    pub fn choose(&mut self, at: usize) {
        if let Some(one) = self.matches().get(at) {
            self.chosen = Some(one.insert.clone());
        }
    }

    /// Whether a pick waits for an answer. A front end that hears nothing at
    /// all for a while can [`close`](Self::close) the list and let the key
    /// do what it does without one.
    #[must_use]
    pub fn waits(&self) -> bool {
        self.pick_waits
    }

    /// Picks the chosen match. `text` is what is in the box. Nothing is
    /// picked for one that no longer has the name where it was last heard of.
    ///
    /// The picker is as it was until it hears of the new text. So make the
    /// change and say [`typed`](Self::typed): a file ends the mention, and a
    /// folder goes on with what is in it.
    pub fn pick(&mut self, text: &str) -> Pick {
        let Some(open) = &self.mention else {
            return Pick::Nothing;
        };
        let answered = self
            .found
            .as_ref()
            .is_some_and(|found| found.typed == open.typed && is_an_answer(found));
        if !answered {
            self.pick_waits = true;
            return Pick::Waits;
        }
        let Some(one) = self.chosen().and_then(|at| self.matches().get(at)) else {
            return Pick::Nothing;
        };
        let range = open.range.clone();
        // A text the picker has not heard of may have no such place.
        let place = text.get(range.clone()).zip(text.get(range.end..));
        let Some((named, behind)) = place.filter(|(named, _)| named.starts_with('@')) else {
            return Pick::Nothing;
        };
        if named == one.insert {
            return Pick::Nothing;
        }
        let mut put = one.insert.clone();
        let mut cursor = range.start + put.len();
        if one.kind != MatchKind::Folder {
            // The person goes on writing behind the name.
            match behind.chars().next() {
                Some(' ') => cursor += 1,
                Some(next) if next.is_whitespace() => self.left_alone = Some(range.start),
                _ => {
                    put.push(' ');
                    cursor += 1;
                }
            }
        }
        Pick::Put(Put {
            range,
            text: put,
            cursor,
        })
    }
}

/// Whether something can be picked from `found`, or never will be. Nothing
/// yet from a walk that goes on is neither.
fn is_an_answer(found: &FilesFound) -> bool {
    !found.matches.is_empty() || found.coverage != Coverage::Walking
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_match(insert: &str, kind: MatchKind) -> FileMatch {
        FileMatch {
            shown: insert.trim_start_matches('@').to_string(),
            insert: insert.to_string(),
            kind,
            letters: Vec::new(),
        }
    }

    fn files(typed: &str, inserts: &[&str]) -> FilesFound {
        FilesFound {
            typed: typed.to_string(),
            matches: inserts
                .iter()
                .map(|insert| {
                    let kind = if insert.ends_with('/') {
                        MatchKind::Folder
                    } else {
                        MatchKind::File
                    };
                    a_match(insert, kind)
                })
                .collect(),
            coverage: Coverage::Whole,
        }
    }

    /// A picker that was told `text` as it was typed, cursor at the end.
    fn at_the_end_of(text: &str) -> Picker {
        let mut picker = Picker::default();
        let _ = picker.typed(text, text.len());
        picker
    }

    fn put(picker: &mut Picker, text: &str) -> (String, usize) {
        match picker.pick(text) {
            Pick::Put(put) => (put.applied_to(text), put.cursor),
            other => panic!("nothing was put in: {other:?}"),
        }
    }

    #[test]
    fn typing_opens_the_list_and_a_text_that_was_put_there_does_not() {
        let mut picker = Picker::default();
        assert_eq!(picker.moved("see @src", 8), Looking::AsBefore);
        assert!(!picker.is_open());

        assert_eq!(picker.typed("see @src/", 9), Looking::For("src/".into()));
        assert_eq!(picker.moved("see @src/", 9), Looking::AsBefore);
        assert_eq!(picker.moved("see @src/", 7), Looking::For("sr".into()));
        assert_eq!(picker.moved("see @src/", 2), Looking::Over);
        assert_eq!(picker.moved("", 0), Looking::AsBefore);
    }

    #[test]
    fn a_list_the_person_closed_stays_closed_for_that_name_only() {
        let mut picker = at_the_end_of("@sr");
        assert_eq!(picker.close(), Looking::Over);
        assert_eq!(picker.typed("@src", 4), Looking::AsBefore);
        assert!(!picker.is_open());

        assert_eq!(picker.typed("@src @l", 7), Looking::For("l".into()));
    }

    #[test]
    fn a_file_ends_the_mention_and_a_folder_goes_on_in_it() {
        let text = "read @ma, please";
        let mut picker = Picker::default();
        let _ = picker.typed(text, 8);
        let _ = picker.found(text, files("ma", &["@src/main.rs"]));
        // The comma belongs to the word, as it could to a name.
        assert_eq!(
            put(&mut picker, text),
            ("read @src/main.rs please".into(), 18)
        );

        let mut picker = at_the_end_of("read @sr");
        let _ = picker.found("read @sr", files("sr", &["@src/"]));
        let (text, cursor) = put(&mut picker, "read @sr");
        assert_eq!((text.as_str(), cursor), ("read @src/", 10));
        assert_eq!(picker.typed(&text, cursor), Looking::For("src/".into()));
    }

    #[test]
    fn a_file_picked_at_the_end_of_a_line_closes_the_list() {
        let text = "read @ma\nand say why";
        let mut picker = Picker::default();
        let _ = picker.typed(text, 8);
        let _ = picker.found(text, files("ma", &["@main.rs"]));
        let (text, cursor) = put(&mut picker, text);
        assert_eq!(text, "read @main.rs\nand say why");
        assert_eq!(picker.typed(&text, cursor), Looking::Over);
    }

    #[test]
    fn a_name_that_is_whole_already_leaves_the_key_to_the_message() {
        let mut picker = at_the_end_of("@main.rs");
        let _ = picker.found("@main.rs", files("main.rs", &["@main.rs"]));
        assert_eq!(picker.pick("@main.rs"), Pick::Nothing);
        let _ = picker.found("@main.rs", files("main.rs", &[]));
        assert_eq!(picker.pick("@main.rs"), Pick::Nothing);
    }

    #[test]
    fn a_text_the_picker_has_not_heard_of_is_left_as_it_is() {
        let mut picker = at_the_end_of("read @ma");
        let _ = picker.found("read @ma", files("ma", &["@main.rs"]));
        // Shorter, with the end inside a letter, and with another word there.
        for text in ["read", "read @mé", "", "read them"] {
            assert_eq!(picker.pick(text), Pick::Nothing, "{text}");
        }

        let mut waits = at_the_end_of("read @ma");
        assert_eq!(waits.pick("read @ma"), Pick::Waits);
        let found = files("ma", &["@main.rs"]);
        assert!(!matches!(waits.found("rea", found), Some(Pick::Put(_))));
    }

    #[test]
    fn a_pick_before_the_answer_waits_for_it() {
        let mut picker = at_the_end_of("@m");
        let _ = picker.found("@m", files("m", &["@many.rs"]));
        let _ = picker.typed("@main", 5);
        assert_eq!(picker.matches().len(), 1, "what was there stays up");
        assert_eq!(picker.pick("@main"), Pick::Waits);

        // Neither a late answer nor a walk with nothing yet is the answer.
        let late = picker.found("@main", files("m", &["@many.rs"]));
        assert_eq!(late, None);
        let mut nothing_yet = files("main", &[]);
        nothing_yet.coverage = Coverage::Walking;
        assert_eq!(picker.found("@main", nothing_yet), None);

        let answer = picker.found("@main", files("main", &["@main.rs"]));
        assert!(matches!(answer, Some(Pick::Put(put)) if put.text == "@main.rs "));
    }

    #[test]
    fn another_key_takes_back_a_pick_that_waits() {
        let mut picker = at_the_end_of("@m");
        assert_eq!(picker.pick("@m"), Pick::Waits);
        let _ = picker.typed("@ma", 3);
        let answer = picker.found("@ma", files("ma", &["@main.rs"]));
        assert_eq!(answer, None);

        // One that waits for a name nothing has is told so.
        assert_eq!(at_the_end_of("@you").pick("@you"), Pick::Waits);
        let mut picker = at_the_end_of("@you");
        let _ = picker.pick("@you");
        assert_eq!(picker.found("@you", files("you", &[])), Some(Pick::Nothing));
    }

    #[test]
    fn the_choice_stays_on_its_file_when_the_answer_comes_again() {
        let mut picker = at_the_end_of("@m");
        let _ = picker.found("@m", files("m", &["@a.rs", "@b.rs"]));
        assert_eq!(picker.chosen(), Some(0));
        picker.next();
        let _ = picker.found("@m", files("m", &["@new.rs", "@a.rs", "@b.rs"]));
        assert_eq!(picker.chosen(), Some(2));
        picker.next();
        assert_eq!(picker.chosen(), Some(0));
        picker.previous();
        assert_eq!(picker.chosen(), Some(2));
        // Letters typed since start again with the best.
        let _ = picker.typed("@mo", 3);
        assert_eq!(picker.chosen(), Some(0));
    }
}
