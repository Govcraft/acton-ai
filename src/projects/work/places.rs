//! The places that a change touched, as a list to go through.
//!
//! A model that looks at a whole change says what caught its eye and is
//! silent on the rest. With a list, nothing it passed over stays unsaid.
//!
//! A place has a name and no number. A model miscounts: it took the first
//! line of a function and its `return` for one place, and said of the third
//! place what it had found in the fourth.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::within::function_at;
use crate::worktrees::BeganWith;

/// The most places that are listed.
const MOST: usize = 30;

/// How many lines apart two changes are at most to be one place, where no
/// function is known that they are in.
const NEAR: u64 = 3;

/// The most lines of a place that the agent is shown, and the person.
const MOST_LINES: usize = 8;
const MOST_LINES_SAID: usize = 4;

/// The most characters that the agent is shown of a line, and the person.
const MOST_SHOWN: usize = 100;
const MOST_SAID: usize = 60;

/// Lines of a file that belong together and changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Place {
    /// What the agent calls it by. No other place has the same.
    name: String,
    file: String,
    /// The function that the lines are in, where one is known.
    function: Option<String>,
    lines: Vec<Line>,
    /// What there is to say of it that its lines don't.
    about: Option<String>,
}

/// A line that came or went.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Line {
    /// Where it stands in the file as it is now, or where it stood.
    at: u64,
    /// With its `+` or `-`.
    text: String,
}

/// What a change touched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Places {
    each: Vec<Place>,
    /// Whether some of them are whole files, or the long rest of one, because
    /// there are very many or the change is very long.
    pub(super) have_files: bool,
    /// How many files have no place of their own, because there are too
    /// many.
    pub(super) more_files: usize,
}

impl Places {
    /// The places of a change. With very many, each file is one. The text of
    /// a very long change ends before the change does: the rest of the file
    /// that it ends in is a place too, and each file behind that.
    ///
    /// `reads` gives a file as it is now, and `seen` what the agent calls it.
    pub(super) fn of(
        change: &BeganWith,
        reads: impl Fn(&Path) -> Option<String>,
        seen: impl Fn(&Path) -> PathBuf,
    ) -> Self {
        let (files, is_within) = in_text(&change.diff.text);
        let mut found = Vec::new();
        for file in &files {
            let now = reads(Path::new(&file.name)).filter(|_| !file.is_whole);
            found.extend(file.places(now.as_deref()));
        }
        if let Some(file) = files.last().filter(|_| change.diff.is_cut && is_within) {
            found.push(Place {
                name: format!("{}, from line {}", file.name, file.end),
                file: file.name.clone(),
                about: Some("all that follows in this file, which is too long for here".into()),
                ..Place::default()
            });
        }
        // A picture has no lines.
        for file in &change.files {
            let file = file.path.display().to_string();
            if !found.iter().any(|place| place.file == file) {
                found.push(Place {
                    name: file.clone(),
                    file,
                    ..Place::default()
                });
            }
        }
        let are_many = found.len() > MOST;
        if are_many {
            found = by_file(found);
        }
        let more_files = found.len().saturating_sub(MOST);
        found.truncate(MOST);
        for place in &mut found {
            let file = seen(Path::new(&place.file)).display().to_string();
            place.name = place.name.replacen(&place.file, &file, 1);
            place.file = file;
        }
        Self {
            each: found,
            have_files: are_many || change.diff.is_cut,
            more_files,
        }
    }

    /// How many there are.
    pub(super) fn len(&self) -> usize {
        self.each.len()
    }

    /// The name of each.
    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.each.iter().map(|place| place.name.as_str())
    }

    /// Where the place with this name stands.
    pub(super) fn find(&self, name: &str) -> Option<usize> {
        let name = name.trim_matches(['`', ' ']);
        self.names().position(|one| one == name)
    }

    /// The name of the place that stands there.
    pub(super) fn name(&self, at: usize) -> &str {
        self.each.get(at).map_or("", |place| &place.name)
    }

    /// All of them for the agent, each with its lines.
    pub(super) fn listed(&self) -> String {
        self.shown(0..self.len())
    }

    /// Those that stand there, for the agent.
    pub(super) fn shown(&self, which: impl IntoIterator<Item = usize>) -> String {
        let places = which.into_iter().filter_map(|at| self.each.get(at));
        let places: Vec<_> = places.map(Place::for_the_agent).collect();
        places.join("\n")
    }

    /// One of them in a line, for the person.
    pub(super) fn said(&self, at: usize) -> String {
        self.each.get(at).map_or_else(String::new, Place::in_a_line)
    }

    #[cfg(test)]
    pub(super) fn named_as(places: &[(&str, &str)]) -> Self {
        let each = places.iter().map(|(name, line)| Place {
            name: (*name).to_string(),
            file: (*name).to_string(),
            lines: vec![Line {
                at: 2,
                text: (*line).to_string(),
            }],
            ..Place::default()
        });
        Self {
            each: each.collect(),
            ..Self::default()
        }
    }
}

impl Place {
    fn for_the_agent(&self) -> String {
        let mut says = format!("- `{}`", self.name);
        if let Some(about) = &self.about {
            let _ = write!(says, ": {about}");
        }
        for Line { at, text } in self.lines.iter().take(MOST_LINES) {
            let _ = write!(says, "\n    line {at}: {}", cut(text, MOST_SHOWN));
        }
        if let Some(more) = more(&self.lines, MOST_LINES) {
            let _ = write!(says, "\n    {more}");
        }
        says
    }

    fn in_a_line(&self) -> String {
        let mut says = self.file.clone();
        if let Some(first) = self.lines.first() {
            let _ = write!(says, ", line {}", first.at);
        }
        if let Some(function) = &self.function {
            let _ = write!(says, ", in {function}");
        }
        let lines = self.lines.iter().take(MOST_LINES_SAID);
        let lines: Vec<_> = lines.map(|line| cut(&line.text, MOST_SAID)).collect();
        let about = self.about.iter().cloned();
        let says_it: Vec<_> = about.chain(lines).collect();
        if !says_it.is_empty() {
            let _ = write!(says, ": {}", says_it.join(" / "));
        }
        if let Some(more) = more(&self.lines, MOST_LINES_SAID) {
            let _ = write!(says, " {more}");
        }
        says
    }
}

/// As in "and 3 more lines", where there are more than `most`.
fn more(lines: &[Line], most: usize) -> Option<String> {
    match lines.len().saturating_sub(most) {
        0 => None,
        1 => Some("and 1 more line".to_string()),
        more => Some(format!("and {more} more lines")),
    }
}

fn cut(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// One place for each file, which says how many there are in it.
fn by_file(places: Vec<Place>) -> Vec<Place> {
    let mut files: Vec<(Place, usize)> = Vec::new();
    for place in places {
        match files.iter_mut().find(|(one, _)| one.file == place.file) {
            Some((one, times)) => {
                one.lines.extend(place.lines);
                *times += 1;
            }
            None => files.push((place, 1)),
        }
    }
    let files = files.into_iter().map(|(place, times)| match times {
        1 => place,
        times => Place {
            name: place.file.clone(),
            function: None,
            about: Some(format!("{times} places")),
            ..place
        },
    });
    files.collect()
}

/// What git writes of one file.
#[derive(Debug, Default)]
struct InFile<'a> {
    name: String,
    /// Whether the file came or went with the change.
    is_whole: bool,
    rows: Vec<Row<'a>>,
    /// The line in the file as it is now that the text ends before.
    end: u64,
}

/// A line of a file's difference.
#[derive(Clone, Copy, Debug)]
struct Row<'a> {
    /// The line in the file as it is now.
    at: u64,
    /// `+`, `-`, or something else where it is the same in both.
    side: u8,
    text: &'a str,
}

impl InFile<'_> {
    /// The lines that changed, by the function that they are in, and by how
    /// far they are apart where none is known. `now` is the whole file.
    fn places(&self, now: Option<&str>) -> Vec<Place> {
        let functions = now.map(|now| self.functions(now)).unwrap_or_default();
        let changed = self.rows.iter().enumerate();
        let changed = changed.filter(|(_, row)| matches!(row.side, b'+' | b'-'));
        // An empty line says nothing, unless there is nothing else.
        let has_text = changed.clone().any(|(_, row)| !row.text.trim().is_empty());
        let changed = changed.filter(|(_, row)| !has_text || !row.text.trim().is_empty());
        let mut places: Vec<Place> = Vec::new();
        for (at, row) in changed {
            let function = functions.get(&at);
            let line = Line {
                at: row.at,
                text: format!("{}{}", char::from(row.side), row.text.trim()),
            };
            let is_near = |place: &Place| {
                let last = place.lines.last().map_or(0, |last| last.at);
                row.at.abs_diff(last) <= NEAR
            };
            let same = places.iter_mut().rev().find(|place| {
                let is_same = place.function.as_ref() == function;
                self.is_whole || is_same && (function.is_some() || is_near(place))
            });
            if let Some(place) = same {
                place.lines.push(line);
                continue;
            }
            let name = match function {
                _ if self.is_whole => self.name.clone(),
                Some(function) => format!("{}:{function}", self.name),
                None => format!("{}:{}", self.name, row.at),
            };
            places.push(Place {
                name,
                file: self.name.clone(),
                function: function.cloned(),
                lines: vec![line],
                about: None,
            });
        }
        places
    }

    /// The function that each row which changed is in, where one is known.
    /// What went is looked up in the file as it was, which is put together
    /// here.
    fn functions(&self, now: &str) -> BTreeMap<usize, String> {
        let now: Vec<_> = now.lines().collect();
        let (mut was, mut next) = (Vec::new(), 0);
        let mut went = Vec::new();
        let mut functions = BTreeMap::new();
        for (at, row) in self.rows.iter().enumerate() {
            let here = usize::try_from(row.at).unwrap_or(usize::MAX);
            let here = here.saturating_sub(1).min(now.len());
            if here > next {
                was.extend_from_slice(&now[next..here]);
                next = here;
            }
            match row.side {
                b'-' => {
                    went.push((at, was.len()));
                    was.push(row.text);
                }
                b'+' => {
                    functions.extend(function_at(&now, here).map(|name| (at, name)));
                    next = here + 1;
                }
                _ => {
                    was.push(row.text);
                    next = here + 1;
                }
            }
        }
        was.extend(now.iter().skip(next));
        let went = went.into_iter();
        functions.extend(went.filter_map(|(at, line)| Some((at, function_at(&was, line)?))));
        functions
    }
}

/// The files in what git writes of a change, and whether the text ends in one
/// of them.
fn in_text(text: &str) -> (Vec<InFile<'_>>, bool) {
    let mut files: Vec<InFile<'_>> = Vec::new();
    // How many lines of the part are still to come, before and after.
    let (mut old, mut new) = (0_u64, 0_u64);
    let mut line = 0_u64;
    for row in text.lines() {
        if old == 0 && new == 0 {
            if row.starts_with("diff --git ") {
                files.push(InFile::default());
                continue;
            }
            let Some(file) = files.last_mut() else {
                continue;
            };
            file.is_whole |= row == "--- /dev/null" || row == "+++ /dev/null";
            if let Some(name) = named(row, "--- a/").or_else(|| named(row, "+++ b/")) {
                file.name = name;
            } else if let Some(part) = Part::read(row) {
                (old, new, line) = (part.old, part.new, part.from);
                file.end = line;
            }
            continue;
        }
        let side = row.as_bytes().first().copied().unwrap_or(b' ');
        // `\ No newline at end of file`
        if side == b'\\' {
            continue;
        }
        old -= u64::from(side != b'+').min(old);
        new -= u64::from(side != b'-').min(new);
        let text = row.get(1..).unwrap_or_default();
        if let Some(file) = files.last_mut() {
            file.rows.push(Row {
                at: line,
                side,
                text,
            });
            line += u64::from(side != b'-');
            file.end = line;
        }
    }
    // One whose lines are not in the text has no name here.
    let is_within = files.last().is_some_and(|file| !file.name.is_empty());
    files.retain(|file| !file.name.is_empty());
    (files, is_within)
}

/// The file that a row names behind `before`. Git puts odd names in quotes.
fn named(row: &str, before: &str) -> Option<String> {
    let quoted = row.replacen('"', "", 1);
    let name = row.strip_prefix(before).or_else(|| {
        let name = quoted.strip_prefix(before)?;
        Some(name.trim_end().trim_end_matches('"'))
    })?;
    // Git ends a name with a space in it with a tab.
    Some(name.trim_end_matches('\t').to_string())
}

/// A part of a file's difference, from its `@@ -7,2 +7,3 @@` line.
struct Part {
    old: u64,
    new: u64,
    /// The line that it begins with in the new file.
    from: u64,
}

impl Part {
    fn read(row: &str) -> Option<Self> {
        let mut words = row.strip_prefix("@@ -")?.split(' ');
        let many = |range: &str| match range.split_once(',') {
            Some((_, many)) => many.parse().ok(),
            None => Some(1),
        };
        let old = many(words.next()?)?;
        let range = words.next()?.strip_prefix('+')?;
        let from = range.split(',').next()?.parse().ok()?;
        Some(Self {
            old,
            new: many(range)?,
            from,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worktrees::{ChangedFile, FileDiff, HowChanged};

    const CART: &str = "TAX = 2\n\n\ndef total(items, shipping=0):\n    got = 0\n    \
        for item in items:\n        got += item\n\n    # rounded\n    got = round(got)\n\n    \
        return got + shipping\n\n\ndef count(items):\n    return len(items)\n";

    /// Two parts are in one function, one went whole, and a picture came.
    const CHANGE: &str = "diff --git a/shop/cart.py b/shop/cart.py\n\
        index 1..2 100644\n\
        --- a/shop/cart.py\n\
        +++ b/shop/cart.py\n\
        @@ -1,10 +1,6 @@\n\
        -TAX = 1\n\
        +TAX = 2\n \n\
        -def old():\n\
        -    return 1\n\
        --- a/trap\n\
        -\n \n\
        -def total(items):\n\
        +def total(items, shipping=0):\n     got = 0\n     for item in items:\n\
        @@ -13,5 +9,8 @@ def total(items):\n     # rounded\n     got = round(got)\n \n\
        -    return got\n\
        +    return got + shipping\n \n\
        +\n\
        +def count(items):\n\
        +    return len(items)\n\
        \\ No newline at end of file\n\
        diff --git a/gone.py b/gone.py\n\
        --- a/gone.py\n\
        +++ /dev/null\n\
        @@ -1 +0,0 @@\n\
        -x = 1\n\
        diff --git a/new one.py b/new one.py\n\
        --- /dev/null\n\
        +++ b/new one.py\t\n\
        @@ -0,0 +1,5 @@\n\
        +def one():\n\
        +    pass\n\
        +\n\
        +def two():\n\
        +    pass\n\
        diff --git a/a.png b/a.png\n\
        Binary files /dev/null and b/a.png differ\n";

    const FILES: [&str; 4] = ["shop/cart.py", "gone.py", "new one.py", "a.png"];

    fn of(text: &str, is_cut: bool, now: Option<&str>) -> Places {
        let files = FILES.iter().map(|path| ChangedFile {
            path: path.into(),
            how: HowChanged::Edited,
            lines: None,
        });
        let change = BeganWith {
            files: files.collect(),
            diff: FileDiff {
                text: text.into(),
                is_cut,
            },
        };
        let reads = |file: &Path| now.filter(|_| file.ends_with("cart.py"));
        Places::of(
            &change,
            |file| reads(file).map(str::to_string),
            Path::to_path_buf,
        )
    }

    fn names(places: &Places) -> Vec<&str> {
        places.names().collect()
    }

    #[test]
    fn what_changed_in_one_function_is_one_place() {
        let places = of(CHANGE, false, Some(CART));
        assert_eq!(
            names(&places),
            [
                "shop/cart.py:1",
                "shop/cart.py:old",
                "shop/cart.py:total",
                "shop/cart.py:count",
                "gone.py",
                "new one.py",
                "a.png"
            ]
        );
        assert_eq!(
            places.shown([2]),
            "- `shop/cart.py:total`\n    \
                 line 4: -def total(items):\n    \
                 line 4: +def total(items, shipping=0):\n    \
                 line 12: -return got\n    \
                 line 12: +return got + shipping"
        );
        assert_eq!(
            places.said(0),
            "shop/cart.py, line 1: -TAX = 1 / +TAX = 2 / --- a/trap"
        );
        assert_eq!(
            places.said(1),
            "shop/cart.py, line 3, in old: -def old(): / -return 1"
        );
        assert_eq!(places.said(6), "a.png");
        assert!(!places.have_files);
    }

    /// The file is there no more, or is no text.
    #[test]
    fn where_no_function_is_known_what_is_near_is_one_place() {
        let places = of(CHANGE, false, None);
        let named = &names(&places)[..3];
        assert_eq!(named, ["shop/cart.py:1", "shop/cart.py:12", "gone.py"]);
        assert!(places.said(0).ends_with("and 3 more lines"));
        assert!(places.said(0).contains("-def old()"));
    }

    #[test]
    fn a_place_goes_by_its_whole_name() {
        let places = of(CHANGE, false, Some(CART));
        assert_eq!(places.find("shop/cart.py:total"), Some(2));
        assert_eq!(places.find("`a.png` "), Some(6));
        for other in ["total", "shop/cart.py", "3", ""] {
            assert_eq!(places.find(other), None, "{other}");
        }
    }

    /// Nothing behind the end of the text is taken for looked at.
    #[test]
    fn the_rest_of_a_change_that_is_cut_is_a_place_too() {
        // In the middle of a function, and between two files.
        let within = CHANGE.find("+    return got").expect("it is there");
        let cut = of(&CHANGE[..within], true, Some(CART));
        assert!(cut.have_files);
        assert_eq!(names(&cut)[2], "shop/cart.py:total");
        assert_eq!(names(&cut)[3], "shop/cart.py, from line 12");
        assert_eq!(names(&cut)[4..], FILES[1..]);
        let between = CHANGE.find("--- a/gone.py").expect("it is there");
        let cut = of(&CHANGE[..between], true, Some(CART));
        assert_eq!(names(&cut)[4..], FILES[1..]);
    }

    #[test]
    fn a_long_place_is_shown_by_its_beginning() {
        let rows = (0..40).map(|at| format!("+{at}{}\n", "x".repeat(200)));
        let rows: String = rows.collect();
        let text = format!(
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ b/gone.py\n@@ -0,0 +1,40 @@\n{rows}"
        );
        let places = of(&text, false, None);
        let shown = places.shown([0]);
        assert_eq!(shown.lines().count(), 1 + MOST_LINES + 1);
        assert!(shown.ends_with("and 32 more lines"), "{shown}");
        assert!(shown.lines().all(|line| line.chars().count() < 120));
        assert!(places.said(0).ends_with("… and 36 more lines"));
    }

    #[test]
    fn with_very_many_places_each_file_is_one() {
        let places = (0..40).map(|at| Place {
            name: format!("{}.rs:{at}", at % 3),
            file: format!("{}.rs", at % 3),
            ..Place::default()
        });
        let files = by_file(places.collect());
        let files: Vec<_> = files.iter().map(Place::for_the_agent).collect();
        let few = "`: 13 places";
        let all = [
            "- `0.rs`: 14 places".to_string(),
            format!("- `1.rs{few}"),
            format!("- `2.rs{few}"),
        ];
        assert_eq!(files, all);
    }

    /// An agent in a lower folder finds the files by what they are called.
    #[test]
    fn a_place_is_named_as_the_agent_sees_its_file() {
        let change = BeganWith {
            files: Vec::new(),
            diff: FileDiff {
                text: CHANGE.into(),
                is_cut: false,
            },
        };
        let seen = |file: &Path| Path::new("..").join(file);
        let places = Places::of(&change, |_| None, seen);
        assert_eq!(places.name(0), "../shop/cart.py:1");
        assert!(places.said(0).starts_with("../shop/cart.py, line 1: "));
    }
}
