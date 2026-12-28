//! Code in an answer, split into parts by what each of them is.
//!
//! A code block names its language, and this finds its keywords, strings,
//! numbers, comments and names, for a front end that gives each a look of
//! its own. It reads a line at a time, as the answer arrives, and knows a
//! handful of languages by a few facts: their keywords, how a comment
//! starts, what quotes a string. That is far from a parser, and it does not
//! need to be one. A reader finds their way through code by its strings and
//! comments first, and those are what it gets right.
//!
//! ```rust
//! use acton_ai::code::{CodeBlock, Kind};
//!
//! // The label is what stands behind the fence, such as "```rust".
//! let mut block = CodeBlock::of("rust").expect("a language known here");
//! let line = "let answer = 42; // of course";
//! let parts = block.line(line);
//! assert_eq!((parts[0].kind, &line[parts[0].range.clone()]), (Kind::Keyword, "let"));
//! assert_eq!(parts.last().map(|part| part.kind), Some(Kind::Comment));
//! ```
//!
//! A line can also be shown while it is still arriving, by a front end that
//! can't change what it has drawn. [`CodeBlock::preview`] reads such a line
//! only as far as it is settled: `le` could become `let` or `length`, and
//! waits for the character that says which.

use std::ops::Range;

/// What a part of a line of code is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kind {
    /// Nothing in particular.
    Plain,
    /// A word of the language's own.
    Keyword,
    /// Text the program holds as data: a string or a character.
    Quoted,
    /// A number or a named constant, such as `true`.
    Number,
    /// A note for the reader.
    Comment,
    /// The name of a type, of a function being called, of a shell variable
    /// or of a setting.
    Name,
    /// A line that a diff adds.
    Added,
    /// A line that a diff takes away.
    Removed,
    /// Where in the file a part of a diff belongs.
    Position,
}

/// A part of a line of code.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Part {
    /// What it is.
    pub kind: Kind,
    /// Where it is in the line, in bytes, always between two characters.
    pub range: Range<usize>,
}

/// What a language's text is made of, as far as telling its parts apart needs to know.
#[derive(Debug)]
struct Language {
    family: Family,
    /// The language's own words, with a space between them.
    keywords: &'static str,
    /// Named values, such as `true` and `null`, with a space between them.
    constants: &'static str,
    /// What begins a comment that runs to the end of the line.
    line_comments: &'static [&'static str],
    /// What opens and closes a comment that may span lines.
    block_comment: Option<(&'static str, &'static str)>,
    /// What quotes a string that ends with its line at the latest.
    quotes: &'static [char],
    /// What quotes a string that may span lines. Looked for first.
    long_quotes: &'static [&'static str],
    /// Whether keywords are written in any case.
    any_case: bool,
}

/// The few ways the languages differ beyond their words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    /// Programs: a capitalised name is a type and a name before `(` is a
    /// call.
    Program,
    /// Rust: a program, where `'` also begins a lifetime and `name!` is a
    /// macro.
    Rust,
    /// Shell: `$name` is a variable, and `#` begins a comment only at the
    /// start of a word.
    Shell,
    /// Settings and data: what stands before `:` or `=` is a name.
    Data,
    /// Data whose lines may also be `[section]` headers.
    Sections,
    /// A diff: a line is added, removed or a position.
    Diff,
}

const NONE: &[&str] = &[];

const RUST: Language = Language {
    family: Family::Rust,
    keywords: "\
        as async await break const continue crate dyn else enum extern fn for if impl in let \
        loop match mod move mut pub ref return self Self static struct super trait type \
        unsafe use where while",
    constants: "true false",
    line_comments: &["//"],
    block_comment: Some(("/*", "*/")),
    quotes: &['"'],
    long_quotes: NONE,
    any_case: false,
};

const PYTHON: Language = Language {
    family: Family::Program,
    keywords: "\
        and as assert async await break case class continue def del elif else except finally \
        for from global if import in is lambda match nonlocal not or pass raise return try \
        while with yield",
    constants: "True False None",
    line_comments: &["#"],
    block_comment: None,
    quotes: &['"', '\''],
    long_quotes: &["\"\"\"", "'''"],
    any_case: false,
};

const SCRIPT: Language = Language {
    family: Family::Program,
    keywords: "\
        abstract as async await break case catch class const continue debugger declare \
        default delete do else enum export extends finally for from function if implements \
        import in instanceof interface keyof let namespace new of private protected public \
        readonly return satisfies static super switch this throw try type typeof var void \
        while yield",
    constants: "true false null undefined NaN",
    line_comments: &["//"],
    block_comment: Some(("/*", "*/")),
    quotes: &['"', '\''],
    long_quotes: &["`"],
    any_case: false,
};

const GO: Language = Language {
    family: Family::Program,
    keywords: "\
        break case chan const continue default defer else fallthrough for func go goto if \
        import interface map package range return select struct switch type var",
    constants: "true false nil iota",
    line_comments: &["//"],
    block_comment: Some(("/*", "*/")),
    quotes: &['"', '\''],
    long_quotes: &["`"],
    any_case: false,
};

const C: Language = Language {
    family: Family::Program,
    keywords: "\
        auto bool break case catch char class const constexpr continue default delete do \
        double else enum extern float for goto if inline int long namespace new override \
        private protected public return short signed sizeof static struct switch template \
        throw try typedef typename union unsigned using virtual void volatile while",
    constants: "true false NULL nullptr",
    line_comments: &["//"],
    block_comment: Some(("/*", "*/")),
    quotes: &['"', '\''],
    long_quotes: NONE,
    any_case: false,
};

/// Java, Kotlin, C#, Swift and their relatives, which share most of their
/// words.
const MANAGED: Language = Language {
    family: Family::Program,
    keywords: "\
        abstract as async await boolean break byte case catch char class const continue \
        default do double else enum extends extension final finally float for fun func guard \
        if implements import in instanceof int interface internal is let long namespace new \
        object override package private protected protocol public record return short static \
        struct super switch synchronized this throw throws try using val var void when while",
    constants: "true false null nil",
    line_comments: &["//"],
    block_comment: Some(("/*", "*/")),
    quotes: &['"', '\''],
    long_quotes: &["\"\"\""],
    any_case: false,
};

const RUBY: Language = Language {
    family: Family::Program,
    keywords: "\
        alias and begin break case class def do else elsif end ensure for if in module next \
        not or require rescue retry return self super then unless until when while yield",
    constants: "true false nil",
    line_comments: &["#"],
    block_comment: None,
    quotes: &['"', '\''],
    long_quotes: NONE,
    any_case: false,
};

const SQL: Language = Language {
    family: Family::Data,
    keywords: "\
        all alter and as asc begin between by case commit constraint create default delete \
        desc distinct drop else end exists foreign from full group having in index inner \
        insert into is join key left like limit not offset on or order outer primary \
        references returning right rollback select set table then union unique update values \
        view when where with",
    constants: "true false null",
    line_comments: &["--"],
    block_comment: Some(("/*", "*/")),
    quotes: &['\'', '"'],
    long_quotes: NONE,
    any_case: true,
};

const SHELL: Language = Language {
    family: Family::Shell,
    keywords:
        "case do done elif else esac export fi for function if in local return then until while",
    constants: "",
    line_comments: &["#"],
    block_comment: None,
    quotes: &[],
    // A quoted string in a script runs until its quote, across lines.
    long_quotes: &["\"", "'"],
    any_case: false,
};

const JSON: Language = Language {
    family: Family::Data,
    keywords: "",
    constants: "true false null",
    line_comments: &["//"],
    block_comment: None,
    quotes: &['"'],
    long_quotes: NONE,
    any_case: false,
};

const YAML: Language = Language {
    family: Family::Data,
    keywords: "",
    constants: "true false null yes no",
    line_comments: &["#"],
    block_comment: None,
    quotes: &['"', '\''],
    long_quotes: NONE,
    any_case: false,
};

const TOML: Language = Language {
    family: Family::Sections,
    keywords: "",
    constants: "true false",
    line_comments: &["#"],
    block_comment: None,
    quotes: &['"', '\''],
    long_quotes: &["\"\"\"", "'''"],
    any_case: false,
};

const DIFF: Language = Language {
    family: Family::Diff,
    keywords: "",
    constants: "",
    line_comments: NONE,
    block_comment: None,
    quotes: &[],
    long_quotes: NONE,
    any_case: false,
};

/// The language a code block's label names, if it is one known here.
fn language(label: &str) -> Option<&'static Language> {
    // `rust,ignore` and `python title="x"` name a language and then say
    // more.
    let name: String = label
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '#' | '-' | '_'))
        .collect::<String>()
        .to_ascii_lowercase();
    Some(match name.as_str() {
        "rust" | "rs" => &RUST,
        "python" | "py" | "python3" => &PYTHON,
        "javascript" | "js" | "jsx" | "mjs" | "typescript" | "ts" | "tsx" => &SCRIPT,
        "go" | "golang" => &GO,
        "c" | "h" | "cpp" | "c++" | "cc" | "cxx" | "hpp" => &C,
        "java" | "kotlin" | "kt" | "csharp" | "cs" | "c#" | "swift" | "scala" | "dart" => &MANAGED,
        "ruby" | "rb" => &RUBY,
        "sql" | "sqlite" | "postgres" | "postgresql" | "mysql" => &SQL,
        "bash" | "sh" | "shell" | "zsh" | "console" | "shellsession" | "shell-session" => &SHELL,
        "json" | "jsonc" | "json5" | "jsonl" => &JSON,
        "yaml" | "yml" => &YAML,
        "toml" => &TOML,
        "diff" | "patch" => &DIFF,
        _ => return None,
    })
}

/// What a line begins inside of, left open by the lines before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Inside {
    /// Nothing: the line begins as code.
    #[default]
    Code,
    /// A comment, until the language's mark that closes one.
    Comment,
    /// A string, until this mark.
    Text(&'static str),
}

/// One code block being read, line by line. See the
/// [module documentation](self).
#[derive(Debug, Clone)]
pub struct CodeBlock {
    language: &'static Language,
    inside: Inside,
}

impl CodeBlock {
    /// A reader for the block whose fence carries `label`. `None` when the
    /// label names no language known here, and the block is shown as
    /// written.
    #[must_use]
    pub fn of(label: &str) -> Option<Self> {
        language(label).map(|language| Self {
            language,
            inside: Inside::Code,
        })
    }

    /// The parts of the block's next line, which is all there. They follow
    /// each other from its first byte to its last.
    pub fn line(&mut self, raw: &str) -> Vec<Part> {
        let (line, inside) = self.read(raw, true);
        self.inside = inside;
        line
    }

    /// The parts of a line that is still arriving, as far as nothing that
    /// follows can change them. What they leave out at its end is not settled
    /// yet.
    #[must_use]
    pub fn preview(&self, raw: &str) -> Vec<Part> {
        self.read(raw, false).0
    }

    fn read(&self, raw: &str, whole: bool) -> (Vec<Part>, Inside) {
        let mut reader = Reader {
            language: self.language,
            chars: raw.chars().collect(),
            at: 0,
            whole,
            parts: Vec::new(),
            inside: self.inside,
        };
        reader.run();
        (reader.parts, reader.inside)
    }
}

/// One pass over one line.
struct Reader {
    language: &'static Language,
    chars: Vec<char>,
    at: usize,
    /// Whether the line is finished. When it is not, reading stops at the
    /// first text whose kind the next character could change.
    whole: bool,
    parts: Vec<Part>,
    inside: Inside,
}

/// Whether to go on reading the line.
#[derive(PartialEq, Eq)]
enum Next {
    On,
    /// The rest is not settled yet, or the line is done.
    Stop,
}

impl Reader {
    fn run(&mut self) {
        if self.language.family == Family::Diff {
            return self.diff();
        }
        match self.inside {
            Inside::Code => {}
            Inside::Comment => {
                let close = self.language.block_comment.map_or("", |(_, close)| close);
                self.until(close, Kind::Comment);
            }
            Inside::Text(close) => self.until(close, Kind::Quoted),
        }
        if self.inside == Inside::Code && self.at == 0 && self.start() == Next::Stop {
            return;
        }
        while self.at < self.chars.len() && self.inside == Inside::Code {
            if self.token() == Next::Stop {
                return;
            }
        }
    }

    /// A line of a diff takes one kind from its first character.
    fn diff(&mut self) {
        let kind = match self.chars.first() {
            Some('+') => Kind::Added,
            Some('-') => Kind::Removed,
            Some('@') => Kind::Position,
            _ => Kind::Plain,
        };
        self.take(self.chars.len(), kind);
    }

    /// What only the start of a line can be: a section header, or the name
    /// of a setting.
    fn start(&mut self) -> Next {
        if !matches!(self.language.family, Family::Data | Family::Sections) {
            return Next::On;
        }
        if self.language.family == Family::Sections && self.chars.first() == Some(&'[') {
            // `[package]`, to the end of the line or a comment.
            let end = self.find("#").unwrap_or(self.chars.len());
            self.take(end, Kind::Name);
            return Next::On;
        }
        // Indentation, and the dashes of a list of settings.
        let mut from = 0;
        while matches!(self.chars.get(from), Some(' ' | '\t'))
            || (self.chars.get(from) == Some(&'-') && self.chars.get(from + 1) == Some(&' '))
        {
            from += 1;
        }
        let name = |c: &char| c.is_alphanumeric() || matches!(c, '_' | '.' | '-');
        let mut end = from;
        while self.chars.get(end).is_some_and(name) {
            end += 1;
        }
        if end == from {
            return Next::On;
        }
        let mut after = end;
        while self.chars.get(after) == Some(&' ') {
            after += 1;
        }
        match self.chars.get(after) {
            Some(':' | '=') => {
                self.take(from, Kind::Plain);
                self.take(end, Kind::Name);
                Next::On
            }
            // It may yet turn out to be a name.
            None if !self.whole => {
                self.take(from, Kind::Plain);
                Next::Stop
            }
            _ => Next::On,
        }
    }

    /// Reads one token at the current place.
    fn token(&mut self) -> Next {
        let language = self.language;
        let c = self.chars[self.at];
        if c.is_whitespace() {
            self.take(self.at + 1, Kind::Plain);
            return Next::On;
        }
        // A comment to the end of the line.
        if language
            .line_comments
            .iter()
            .any(|mark| self.comment_begins(mark))
        {
            self.take(self.chars.len(), Kind::Comment);
            return Next::Stop;
        }
        // A comment that may run on.
        if let Some((open, _)) = language.block_comment {
            if self.begins(open) {
                self.take(self.at + open.chars().count(), Kind::Comment);
                self.inside = Inside::Comment;
                let close = language.block_comment.map_or("", |(_, close)| close);
                self.until(close, Kind::Comment);
                return Next::On;
            }
        }
        // One character of a comment's mark may be all that has arrived.
        if !self.whole && self.may_begin_a_comment() {
            return Next::Stop;
        }
        // A string that may run on.
        if let Some(quote) = language.long_quotes.iter().find(|quote| self.begins(quote)) {
            self.take(self.at + quote.chars().count(), Kind::Quoted);
            self.inside = Inside::Text(quote);
            self.until(quote, Kind::Quoted);
            return Next::On;
        }
        if language.family == Family::Rust && c == '\'' {
            return self.tick();
        }
        if language.quotes.contains(&c) {
            return self.string(c);
        }
        if language.family == Family::Shell && c == '$' {
            return self.variable();
        }
        if c.is_ascii_digit() {
            return self.number();
        }
        if c.is_alphabetic() || c == '_' {
            return self.word();
        }
        self.take(self.at + 1, Kind::Plain);
        Next::On
    }

    /// A string that ends with its line.
    fn string(&mut self, quote: char) -> Next {
        let mut end = self.at + 1;
        let mut closed = false;
        while let Some(c) = self.chars.get(end) {
            end += 1;
            match c {
                '\\' => end += 1,
                c if *c == quote => {
                    closed = true;
                    break;
                }
                _ => {}
            }
        }
        let end = end.min(self.chars.len());
        if matches!(self.language.family, Family::Data | Family::Sections) {
            // A string before a colon is the name of what follows it.
            let mut after = end;
            while self.chars.get(after) == Some(&' ') {
                after += 1;
            }
            match self.chars.get(after) {
                Some(':') if closed => {
                    self.take(end, Kind::Name);
                    return Next::On;
                }
                None if !self.whole => return Next::Stop,
                _ => {}
            }
        }
        self.take(end, Kind::Quoted);
        Next::On
    }

    /// Rust's `'`: a character such as `'a'` or `'\n'`, or else the mark of
    /// a lifetime, which is left as it is.
    fn tick(&mut self) -> Next {
        let ahead = |n: usize| self.chars.get(self.at + n).copied();
        match (ahead(1), ahead(2)) {
            (Some('\\'), _) => self.string('\''),
            (Some(_), Some('\'')) => {
                self.take(self.at + 3, Kind::Quoted);
                Next::On
            }
            (Some(_), Some(_)) => {
                self.take(self.at + 1, Kind::Plain);
                Next::On
            }
            _ if self.whole => {
                self.take(self.at + 1, Kind::Plain);
                Next::On
            }
            _ => Next::Stop,
        }
    }

    /// A shell variable: `$name`, `${name}`, `$1`, `$?`.
    fn variable(&mut self) -> Next {
        let word = |c: &char| c.is_alphanumeric() || *c == '_';
        match self.chars.get(self.at + 1) {
            Some('{') => {
                let end = self
                    .find_from(self.at, "}")
                    .map_or(self.chars.len(), |end| end + 1);
                self.take(end, Kind::Name);
            }
            Some(c) if c.is_alphabetic() || *c == '_' => {
                let mut end = self.at + 1;
                while self.chars.get(end).is_some_and(word) {
                    end += 1;
                }
                self.take(end, Kind::Name);
            }
            Some(c) if c.is_ascii_digit() || matches!(c, '?' | '@' | '#' | '*' | '!' | '$') => {
                self.take(self.at + 2, Kind::Name);
            }
            None if !self.whole => return Next::Stop,
            _ => self.take(self.at + 1, Kind::Plain),
        }
        Next::On
    }

    fn number(&mut self) -> Next {
        let mut end = self.at;
        loop {
            match self.chars.get(end) {
                Some(c) if c.is_alphanumeric() || *c == '_' => end += 1,
                // A point belongs to the number only before a digit.
                Some('.') => match self.chars.get(end + 1) {
                    Some(c) if c.is_ascii_digit() => end += 1,
                    None if !self.whole => {
                        self.take(end, Kind::Number);
                        return Next::Stop;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        self.take(end, Kind::Number);
        Next::On
    }

    fn word(&mut self) -> Next {
        let language = self.language;
        let mut end = self.at;
        while self
            .chars
            .get(end)
            .is_some_and(|c| c.is_alphanumeric() || *c == '_')
        {
            end += 1;
        }
        // The word may not have ended.
        if end == self.chars.len() && !self.whole {
            return Next::Stop;
        }
        let word: String = self.chars[self.at..end].iter().collect();
        let is = |words: &str| {
            words.split(' ').any(|known| {
                if language.any_case {
                    known.eq_ignore_ascii_case(&word)
                } else {
                    known == word
                }
            })
        };
        let program = matches!(language.family, Family::Program | Family::Rust);
        let kind = if is(language.keywords) {
            Kind::Keyword
        } else if is(language.constants) {
            Kind::Number
        } else if program && self.chars.get(end) == Some(&'(') {
            Kind::Name
        } else if language.family == Family::Rust && self.chars.get(end) == Some(&'!') {
            // `name!(…)` is a macro, and `a != b` is not.
            match self.chars.get(end + 1) {
                Some('(' | '[' | '{') => Kind::Name,
                None if !self.whole => return Next::Stop,
                _ => Kind::Plain,
            }
        } else if program
            && word.starts_with(char::is_uppercase)
            && word.contains(char::is_lowercase)
        {
            Kind::Name
        } else {
            Kind::Plain
        };
        self.take(end, kind);
        Next::On
    }

    /// Takes text as `kind` up to and including `close`, or to the end of
    /// the line when it does not close here.
    fn until(&mut self, close: &str, kind: Kind) {
        let escapes = kind == Kind::Quoted;
        let mark: Vec<char> = close.chars().collect();
        let mut end = self.at;
        while end < self.chars.len() {
            if escapes && self.chars[end] == '\\' {
                end += 2;
                continue;
            }
            if !mark.is_empty() && self.chars[end..].starts_with(&mark) {
                self.inside = Inside::Code;
                self.take(end + mark.len(), kind);
                return;
            }
            end += 1;
        }
        self.take(self.chars.len(), kind);
    }

    /// Moves to `end`, giving the text passed over `kind`.
    fn take(&mut self, end: usize, kind: Kind) {
        let end = end.min(self.chars.len());
        if end > self.at {
            let bytes: usize = self.chars[self.at..end].iter().map(|c| c.len_utf8()).sum();
            self.at = end;
            match self.parts.last_mut() {
                Some(last) if last.kind == kind => last.range.end += bytes,
                last => {
                    let from = last.map_or(0, |last| last.range.end);
                    let range = from..from + bytes;
                    self.parts.push(Part { kind, range });
                }
            }
        }
    }

    fn begins(&self, mark: &str) -> bool {
        let mark: Vec<char> = mark.chars().collect();
        self.chars[self.at..].starts_with(&mark)
    }

    /// Whether a comment to the end of the line begins here. In a script
    /// and in settings `#` only begins one at the start of a word:
    /// `${#items}` and `page#top` are not comments.
    fn comment_begins(&self, mark: &str) -> bool {
        if !self.begins(mark) {
            return false;
        }
        let at_a_word = matches!(
            self.language.family,
            Family::Shell | Family::Data | Family::Sections
        ) && mark == "#";
        !at_a_word || self.at == 0 || self.chars[self.at - 1].is_whitespace()
    }

    /// Whether what is left of an unfinished line is the first part of a
    /// mark that begins a comment.
    fn may_begin_a_comment(&self) -> bool {
        let language = self.language;
        let left = &self.chars[self.at..];
        language
            .line_comments
            .iter()
            .chain(language.block_comment.iter().map(|(open, _)| open))
            // Only a mark longer than what is left can still be arriving,
            // so a long line is never compared past a mark's length.
            .any(|mark| {
                let mut mark = mark.chars();
                left.iter().all(|c| mark.next() == Some(*c)) && mark.next().is_some()
            })
    }

    fn find(&self, mark: &str) -> Option<usize> {
        self.find_from(self.at, mark)
    }

    fn find_from(&self, from: usize, mark: &str) -> Option<usize> {
        let mark: Vec<char> = mark.chars().collect();
        (from..self.chars.len()).find(|at| self.chars[*at..].starts_with(&mark))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a line with their text, as far as they go.
    fn spans(raw: &str, parts: Vec<Part>) -> Vec<(Kind, &str)> {
        let parts = parts.into_iter();
        parts.map(|part| (part.kind, &raw[part.range])).collect()
    }

    fn next<'a>(block: &mut CodeBlock, raw: &'a str) -> Vec<(Kind, &'a str)> {
        let parts = block.line(raw);
        spans(raw, parts)
    }

    fn all_of(parts: &[(Kind, &str)]) -> String {
        parts.iter().map(|(_, text)| *text).collect()
    }

    /// What the parts of one line are, leaving out what is plain.
    fn toned(label: &str, raw: &str) -> Vec<(Kind, String)> {
        let parts = CodeBlock::of(label).expect("a known language").line(raw);
        let parts = spans(raw, parts);
        assert_eq!(all_of(&parts), raw, "no text is lost or added");
        let parts = parts.into_iter();
        parts
            .filter(|(kind, _)| *kind != Kind::Plain)
            .map(|(kind, text)| (kind, text.to_string()))
            .collect()
    }

    fn s(text: &str) -> String {
        text.to_string()
    }

    #[test]
    fn rust_keywords_strings_numbers_names_and_comments() {
        assert_eq!(
            toned("rust", "let total: Vec<u32> = parse(\"1 2\", 0x10); // sum"),
            [
                (Kind::Keyword, s("let")),
                (Kind::Name, s("Vec")),
                (Kind::Name, s("parse")),
                (Kind::Quoted, s("\"1 2\"")),
                (Kind::Number, s("0x10")),
                (Kind::Comment, s("// sum")),
            ]
        );
    }

    #[test]
    fn a_rust_lifetime_is_not_the_start_of_a_string() {
        assert_eq!(
            toned("rs", "fn first<'a>(xs: &'a str) -> char { 'x' }"),
            [(Kind::Keyword, s("fn")), (Kind::Quoted, s("'x'"))]
        );
        assert_eq!(
            toned("rust", "println!(\"{}\", '\\n'); a != b"),
            [
                (Kind::Name, s("println")),
                (Kind::Quoted, s("\"{}\"")),
                (Kind::Quoted, s("'\\n'")),
            ]
        );
    }

    #[test]
    fn python_with_a_string_that_spans_lines() {
        let mut code = CodeBlock::of("python").expect("python");
        let first = next(&mut code, "def mean(xs):  # average");
        let second = next(&mut code, "    \"\"\"Return the");
        let third = next(&mut code, "    mean.\"\"\"");
        let fourth = next(&mut code, "    return sum(xs) / len(xs) if xs else None");
        assert_eq!(
            first,
            [
                (Kind::Keyword, "def"),
                (Kind::Plain, " "),
                (Kind::Name, "mean"),
                (Kind::Plain, "(xs):  "),
                (Kind::Comment, "# average"),
            ]
        );
        assert_eq!(
            second,
            [(Kind::Plain, "    "), (Kind::Quoted, "\"\"\"Return the")]
        );
        assert_eq!(third, [(Kind::Quoted, "    mean.\"\"\"")]);
        assert_eq!(fourth[1].0, Kind::Keyword);
        assert_eq!(fourth.last().map(|part| part.0), Some(Kind::Number));
    }

    #[test]
    fn a_comment_that_spans_lines_ends_where_it_is_closed() {
        let mut code = CodeBlock::of("ts").expect("typescript");
        let first = next(&mut code, "const a = 1; /* begins");
        let second = next(&mut code, "still */ const b = `x");
        let third = next(&mut code, "y`;");
        assert_eq!(first.last().map(|part| part.1), Some("/* begins"));
        assert_eq!(
            second,
            [
                (Kind::Comment, "still */"),
                (Kind::Plain, " "),
                (Kind::Keyword, "const"),
                (Kind::Plain, " b = "),
                (Kind::Quoted, "`x"),
            ]
        );
        assert_eq!(third, [(Kind::Quoted, "y`"), (Kind::Plain, ";")]);
    }

    #[test]
    fn a_script_has_variables_and_a_hash_that_is_not_always_a_comment() {
        assert_eq!(
            toned(
                "bash",
                "for f in \"$dir\"/*; do echo ${#f} $1 a#b; done # all"
            ),
            [
                (Kind::Keyword, s("for")),
                (Kind::Keyword, s("in")),
                (Kind::Quoted, s("\"$dir\"")),
                (Kind::Keyword, s("do")),
                (Kind::Name, s("${#f}")),
                (Kind::Name, s("$1")),
                (Kind::Keyword, s("done")),
                (Kind::Comment, s("# all")),
            ]
        );
    }

    #[test]
    fn settings_name_what_stands_before_the_colon_or_the_equals_sign() {
        assert_eq!(
            toned("json", "  \"name\": \"acton\", \"size\": 3, \"ok\": true"),
            [
                (Kind::Name, s("\"name\"")),
                (Kind::Quoted, s("\"acton\"")),
                (Kind::Name, s("\"size\"")),
                (Kind::Number, s("3")),
                (Kind::Name, s("\"ok\"")),
                (Kind::Number, s("true")),
            ]
        );
        assert_eq!(
            toned("yaml", "  - base-url: http://host/#top # local"),
            [(Kind::Name, s("base-url")), (Kind::Comment, s("# local"))]
        );
        assert_eq!(
            toned("toml", "context_window_tokens = 16384"),
            [
                (Kind::Name, s("context_window_tokens")),
                (Kind::Number, s("16384")),
            ]
        );
        assert_eq!(
            toned("toml", "[providers.ollama] # local"),
            [
                (Kind::Name, s("[providers.ollama] ")),
                (Kind::Comment, s("# local")),
            ]
        );
    }

    #[test]
    fn sql_keywords_are_known_in_any_case() {
        assert_eq!(
            toned("sql", "SELECT name from users WHERE id = 7 -- one"),
            [
                (Kind::Keyword, s("SELECT")),
                (Kind::Keyword, s("from")),
                (Kind::Keyword, s("WHERE")),
                (Kind::Number, s("7")),
                (Kind::Comment, s("-- one")),
            ]
        );
    }

    #[test]
    fn a_diff_is_told_apart_by_line() {
        let mut code = CodeBlock::of("diff").expect("diff");
        assert_eq!(
            next(&mut code, "@@ -1 +1 @@"),
            [(Kind::Position, "@@ -1 +1 @@")]
        );
        assert_eq!(next(&mut code, "-old"), [(Kind::Removed, "-old")]);
        assert_eq!(next(&mut code, "+new"), [(Kind::Added, "+new")]);
        assert_eq!(next(&mut code, " same"), [(Kind::Plain, " same")]);
    }

    #[test]
    fn a_mark_that_may_be_arriving_is_told_by_its_first_characters_only() {
        let code = CodeBlock::of("rust").expect("rust");
        // One slash may become `//` or `/*`, and waits.
        let settled = |raw: &str| all_of(&spans(raw, code.preview(raw)));
        assert_eq!(settled("a /"), "a ");
        assert_eq!(settled("a / b "), "a / b ");
        // A long line is shown whole: nothing in it is mistaken for a mark.
        let long = format!("{} ", "x = y / z;".repeat(2_000));
        assert_eq!(settled(&long), long);
    }

    #[test]
    fn a_part_lies_between_two_characters() {
        let mut code = CodeBlock::of("python").expect("python");
        let line = next(&mut code, "größe = \"été\"  # ü");
        assert_eq!(
            line,
            [
                (Kind::Plain, "größe = "),
                (Kind::Quoted, "\"été\""),
                (Kind::Plain, "  "),
                (Kind::Comment, "# ü"),
            ]
        );
    }

    #[test]
    fn a_label_may_say_more_than_the_language() {
        assert!(CodeBlock::of("rust,ignore").is_some());
        assert!(CodeBlock::of("Python title=\"x.py\"").is_some());
        assert!(CodeBlock::of("").is_none());
        assert!(CodeBlock::of("text").is_none());
    }

    #[test]
    fn a_part_that_was_shown_never_becomes_another() {
        for (label, lines) in [
            (
                "rust",
                &[
                    "let total: Vec<u32> = parse(\"1 2\", 0x10) / 2; // sum",
                    "fn first<'a>(xs: &'a str) -> char { 'x' } /* note */ let y = 1.5;",
                    "println!(\"{}\", '\\n'); a != b; x!y; for i in 0..10 {}",
                    "/* open",
                    "closed */ impl Display for Thing {}",
                ][..],
            ),
            (
                "python",
                &[
                    "def mean(xs):  # average",
                    "    \"\"\"Return the",
                    "    mean.\"\"\" ; x = 'it''s' + f\"{a}\"",
                    "    return sum(xs) / len(xs) if xs else None",
                ][..],
            ),
            (
                "bash",
                &[
                    "for f in \"$dir\"/*; do echo ${#f} $1 $? a#b $; done # all",
                    "echo 'two",
                    "lines' && curl -s https://x.dev/a | jq .",
                ][..],
            ),
            (
                "json",
                &["  \"name\": \"acton\", \"size\": 3.5, \"tags\": [\"a\", \"b\"], \"ok\": true"][..],
            ),
            (
                "yaml",
                &[
                    "  - base-url: http://host/#top # local",
                    "plain words here",
                    "key : 'v'",
                ][..],
            ),
            (
                "toml",
                &[
                    "[providers.ollama] # local",
                    "window = 16_384",
                    "a.b = \"\"\"x",
                ][..],
            ),
            ("sql", &["SELECT a - b from t WHERE id = 7 -- one"][..]),
            ("ts", &["const a = x / 2; // half", "let s = `t"][..]),
            ("diff", &["@@ -1 +1 @@", "-old", "+new"][..]),
        ] {
            let mut code = CodeBlock::of(label).expect("a known language");
            for raw in lines {
                let chars: Vec<char> = raw.chars().collect();
                let mut seen_before = 0;
                let each = |raw: &str, parts: Vec<Part>| -> Vec<(Kind, char)> {
                    let parts = spans(raw, parts).into_iter();
                    parts
                        .flat_map(|(kind, text)| text.chars().map(move |c| (kind, c)))
                        .collect()
                };
                let flat = each(raw, code.read(raw, true).0);
                for cut in 0..=chars.len() {
                    let part: String = chars[..cut].iter().collect();
                    let seen = each(&part, code.preview(&part));
                    assert!(
                        seen.len() <= flat.len() && seen[..] == flat[..seen.len()],
                        "{label}: after {part:?} the screen showed {seen:?}, \
                         and the line ends up as {flat:?}"
                    );
                    assert!(
                        seen.len() >= seen_before,
                        "{label}: {part:?} took text back"
                    );
                    seen_before = seen.len();
                }
                code.line(raw);
            }
        }
    }
}
