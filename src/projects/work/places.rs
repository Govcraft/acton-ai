//! The places that a change touched, as a list to go through.
//!
//! A model that looks at a whole change says what caught its eye and is
//! silent on the rest. With a list, nothing it passed over stays unsaid.

use std::path::Path;

use crate::worktrees::BeganWith;

/// The most places that are listed.
const MOST: usize = 30;

/// Stands for what the text of a change has no more room for.
const REST: &str = "and all that follows in this file, which is too long to be listed here";

/// The most characters that are shown of a place's first line.
const MOST_SHOWN: usize = 100;

/// Lines of a file that changed together.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Place {
    file: String,
    /// The line in the file as it is now.
    line: Option<u64>,
    /// The first of the lines, with its `+` or `-`.
    shows: String,
}

/// What a change touched, in words. A place's number is where it stands,
/// counted from one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Places {
    named: Vec<String>,
    /// Whether some of them are whole files, or the long rest of one, because
    /// there are very many or the change is very long.
    pub(super) have_files: bool,
    /// How many files have no number of their own, because there are too
    /// many.
    pub(super) more_files: usize,
}

impl Places {
    /// The places of a change. With very many, each file is one. The text of
    /// a very long change ends before the change does: the rest of the file
    /// that it ends in is a place too, and each file behind that.
    pub(super) fn of(change: &BeganWith) -> Self {
        let (mut found, end) = in_text(&change.diff.text);
        if let Some((file, line)) = end.filter(|_| change.diff.is_cut) {
            found.push(Place {
                file,
                line: Some(line),
                shows: REST.to_string(),
            });
        }
        // A picture has no lines.
        for file in &change.files {
            let file = shown(&file.path);
            if !found.iter().any(|place| place.file == file) {
                found.push(Place {
                    file,
                    line: None,
                    shows: String::new(),
                });
            }
        }
        let are_many = found.len() > MOST;
        if are_many {
            found = by_file(found);
        }
        let more_files = found.len().saturating_sub(MOST);
        found.truncate(MOST);
        let named = found.iter().map(Place::to_string).collect();
        Self {
            named,
            have_files: are_many || change.diff.is_cut,
            more_files,
        }
    }

    /// The list, a line for each.
    pub(super) fn listed(&self) -> String {
        let named = self.named.iter().enumerate();
        let named: Vec<_> = named
            .map(|(at, place)| format!("{}. {place}", at + 1))
            .collect();
        named.join("\n")
    }

    /// The place with this number.
    pub(super) fn named(&self, number: usize) -> Option<&str> {
        let named = self.named.get(number.checked_sub(1)?);
        named.map(String::as_str)
    }

    #[cfg(test)]
    pub(super) fn named_as(places: &[&str]) -> Self {
        Self {
            named: places.iter().map(ToString::to_string).collect(),
            ..Self::default()
        }
    }

    /// The first place that is not among `numbers`, with its number.
    pub(super) fn first_beyond(&self, numbers: &[usize]) -> Option<(usize, &str)> {
        let mut named = (1..).zip(&self.named);
        let missing = named.find(|(number, _)| !numbers.contains(number));
        missing.map(|(number, place)| (number, place.as_str()))
    }
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.file)?;
        if let Some(line) = self.line {
            write!(f, ", line {line}")?;
        }
        if !self.shows.is_empty() {
            write!(f, ": {}", self.shows)?;
        }
        Ok(())
    }
}

fn shown(path: &Path) -> String {
    path.display().to_string()
}

/// One place for each file, which says how many there are in it.
fn by_file(places: Vec<Place>) -> Vec<Place> {
    let mut files: Vec<(Place, usize)> = Vec::new();
    for place in places {
        match files.iter_mut().find(|(one, _)| one.file == place.file) {
            Some((_, times)) => *times += 1,
            None => files.push((place, 1)),
        }
    }
    let files = files.into_iter().map(|(place, times)| match times {
        1 => place,
        times => Place {
            line: None,
            shows: format!("{times} places"),
            ..place
        },
    });
    files.collect()
}

/// The places in what git writes of a change, and the file and the line that
/// the text ends in.
fn in_text(text: &str) -> (Vec<Place>, Option<(String, u64)>) {
    let mut places = Vec::new();
    let mut file = String::new();
    // How many lines of the part are still to come, before and after.
    let (mut old, mut new) = (0_u64, 0_u64);
    let (mut line, mut is_within) = (0_u64, false);
    for row in text.lines() {
        if old == 0 && new == 0 {
            is_within = false;
            if row.starts_with("diff --git ") {
                (file, line) = (String::new(), 0);
            }
            if let Some(name) = named(row, "--- a/").or_else(|| named(row, "+++ b/")) {
                file = name;
            } else if let Some(part) = Part::read(row) {
                (old, new, line) = (part.old, part.new, part.from);
            }
            continue;
        }
        let is_changed = match row.as_bytes().first() {
            Some(b'-') => {
                old = old.saturating_sub(1);
                true
            }
            Some(b'+') => {
                new = new.saturating_sub(1);
                true
            }
            // `\ No newline at end of file`
            Some(b'\\') => continue,
            _ => {
                old = old.saturating_sub(1);
                new = new.saturating_sub(1);
                false
            }
        };
        if is_changed && !is_within {
            places.push(Place {
                file: file.clone(),
                line: Some(line),
                shows: String::new(),
            });
        }
        // An empty line says nothing of what the place is.
        let says = row.get(1..).unwrap_or_default().trim();
        if let Some(place) = places.last_mut().filter(|_| is_changed) {
            if place.shows.is_empty() && !says.is_empty() {
                let says: String = says.chars().take(MOST_SHOWN).collect();
                place.shows = format!("{}{says}", &row[..1]);
                // Where it stands, and not where the empty lines before it do.
                place.line = Some(line);
            }
        }
        is_within = is_changed;
        if !row.starts_with('-') {
            line += 1;
        }
    }
    let end = (!file.is_empty()).then_some((file, line));
    (places, end)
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

    const UNITS: &str = "diff --git a/units.py b/units.py\n\
        index 1..2 100644\n\
        --- a/units.py\n\
        +++ b/units.py\n\
        @@ -1,8 +1,11 @@\n \
         def km_to_miles(km):\n\
        -    return km * 0.62\n\
        +    return round(km * 0.62, 5)\n \n \
         def old():\n\
        --- a/trap\n \
             pass\n \n\
        +\n\
        +def to_gallons(l):\n\
        +    return l / 3.785\n\
        +\n \
         # end\n\
        \\ No newline at end of file\n\
        diff --git a/gone.py b/gone.py\n\
        --- a/gone.py\n\
        +++ /dev/null\n\
        @@ -1 +0,0 @@\n\
        -x = 1\n\
        diff --git a/new one.py b/new one.py\n\
        --- /dev/null\n\
        +++ b/new one.py\t\n\
        @@ -0,0 +1,2 @@\n\
        +y = 2\n\
        +z = 3\n";

    fn listed(text: &str) -> Vec<String> {
        let (places, _) = in_text(text);
        places.iter().map(Place::to_string).collect()
    }

    #[test]
    fn each_place_is_named_by_its_file_its_line_and_what_stands_there() {
        assert_eq!(
            listed(UNITS),
            [
                "units.py, line 2: -return km * 0.62",
                "units.py, line 5: --- a/trap",
                "units.py, line 8: +def to_gallons(l):",
                "gone.py, line 0: -x = 1",
                "new one.py, line 1: +y = 2",
            ]
        );
    }

    /// Nothing behind the end of the text is taken for looked at.
    #[test]
    fn the_rest_of_a_change_that_is_cut_is_a_place_too() {
        let named = |text: &str, is_cut: bool| {
            let change = began_with(&["units.py", "gone.py", "new one.py"], text, is_cut);
            let places = Places::of(&change);
            (places.named, places.have_files)
        };
        let (whole, have_files) = named(UNITS, false);
        assert_eq!((whole.len(), have_files), (5, false));

        // In the middle of a function, and between two files.
        let within = UNITS.find("+    return l").expect("it is there");
        let (cut, have_files) = named(&UNITS[..within], true);
        assert!(have_files);
        assert_eq!(cut[..3], whole[..3]);
        assert_eq!(cut[3], format!("units.py, line 9: {REST}"));
        assert_eq!(cut[4..], ["gone.py", "new one.py"]);
        let between = UNITS.find("--- a/gone.py").expect("it is there");
        let (cut, have_files) = named(&UNITS[..between], true);
        assert!(have_files);
        assert_eq!(cut[3..], ["gone.py", "new one.py"]);
    }

    fn began_with(files: &[&str], text: &str, is_cut: bool) -> BeganWith {
        let files = files.iter().map(|path| ChangedFile {
            path: path.into(),
            how: HowChanged::Edited,
            lines: None,
        });
        BeganWith {
            files: files.collect(),
            diff: FileDiff {
                text: text.into(),
                is_cut,
            },
        }
    }

    #[test]
    fn with_very_many_places_each_file_is_one() {
        let places = (0..40).map(|at| Place {
            file: format!("{}.rs", at % 3),
            line: Some(at),
            shows: "+x".to_string(),
        });
        let files: Vec<_> = by_file(places.collect())
            .iter()
            .map(Place::to_string)
            .collect();
        assert_eq!(
            files,
            ["0.rs: 14 places", "1.rs: 13 places", "2.rs: 13 places"]
        );
    }

    #[test]
    fn the_first_place_that_is_missing_is_found() {
        let places = Places::named_as(&["a", "b"]);
        assert_eq!(places.listed(), "1. a\n2. b");
        assert_eq!(places.first_beyond(&[2, 7]), Some((1, "a")));
        assert_eq!(places.first_beyond(&[1]), Some((2, "b")));
        assert_eq!(places.first_beyond(&[2, 1]), None);
        assert_eq!((places.named(0), places.named(2)), (None, Some("b")));
    }
}
