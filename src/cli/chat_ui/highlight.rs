//! Code in an answer, coloured by what each part of it is.
//!
//! A code block names its language, and this gives its keywords, strings,
//! numbers, comments and names a tone each. It reads a line at a time, as the
//! answer arrives, and knows a handful of languages by a few facts: their
//! keywords, how a comment starts, what quotes a string. That is far from a
//! parser, and it does not need to be one. A reader finds their way through
//! code by its strings and comments first, and those are what it gets right.
//!
//! A line is also shown while it is still arriving, and text on the screen
//! is never recoloured. So an unfinished line is coloured only as far as it
//! is settled: `le` could become `let` or `length`, and waits for the
//! character that says which.

use super::text::{Line, Tone};

/// What a language's text is made of, as far as colouring needs to know.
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

/// One code block being read.
#[derive(Debug)]
pub(crate) struct Code {
    language: &'static Language,
    inside: Inside,
}

impl Code {
    /// A reader for the block whose fence carries `label`. `None` when the
    /// label names no language known here, and the block is shown as
    /// written.
    pub(crate) fn of(label: &str) -> Option<Self> {
        language(label).map(|language| Self {
            language,
            inside: Inside::Code,
        })
    }

    /// A finished line of the block.
    pub(crate) fn line(&mut self, raw: &str) -> Line {
        let (line, inside) = self.read(raw, true);
        self.inside = inside;
        line
    }

    /// A line still arriving, as far as its colours are settled.
    pub(crate) fn preview(&self, raw: &str) -> Line {
        self.read(raw, false).0
    }

    fn read(&self, raw: &str, whole: bool) -> (Line, Inside) {
        let mut reader = Reader {
            language: self.language,
            chars: raw.chars().collect(),
            at: 0,
            whole,
            line: Line::new(),
            inside: self.inside,
        };
        reader.run();
        (reader.line, reader.inside)
    }
}

/// One pass over one line.
struct Reader {
    language: &'static Language,
    chars: Vec<char>,
    at: usize,
    /// Whether the line is finished. When it is not, reading stops at the
    /// first text whose tone the next character could change.
    whole: bool,
    line: Line,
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
                self.until(close, Tone::Comment);
            }
            Inside::Text(close) => self.until(close, Tone::Quoted),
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

    /// A line of a diff takes one tone from its first character.
    fn diff(&mut self) {
        let tone = match self.chars.first() {
            Some('+') => Tone::Good,
            Some('-') => Tone::Bad,
            Some('@') => Tone::Accent,
            _ => Tone::Plain,
        };
        self.take(self.chars.len(), tone);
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
            self.take(end, Tone::Name);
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
                self.take(from, Tone::Plain);
                self.take(end, Tone::Name);
                Next::On
            }
            // It may yet turn out to be a name.
            None if !self.whole => {
                self.take(from, Tone::Plain);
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
            self.take(self.at + 1, Tone::Plain);
            return Next::On;
        }
        // A comment to the end of the line.
        if language
            .line_comments
            .iter()
            .any(|mark| self.comment_begins(mark))
        {
            self.take(self.chars.len(), Tone::Comment);
            return Next::Stop;
        }
        // A comment that may run on.
        if let Some((open, _)) = language.block_comment {
            if self.begins(open) {
                self.take(self.at + open.chars().count(), Tone::Comment);
                self.inside = Inside::Comment;
                let close = language.block_comment.map_or("", |(_, close)| close);
                self.until(close, Tone::Comment);
                return Next::On;
            }
        }
        // One character of a comment's mark may be all that has arrived.
        if !self.whole && self.may_begin_a_comment() {
            return Next::Stop;
        }
        // A string that may run on.
        if let Some(quote) = language.long_quotes.iter().find(|quote| self.begins(quote)) {
            self.take(self.at + quote.chars().count(), Tone::Quoted);
            self.inside = Inside::Text(quote);
            self.until(quote, Tone::Quoted);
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
        self.take(self.at + 1, Tone::Plain);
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
                    self.take(end, Tone::Name);
                    return Next::On;
                }
                None if !self.whole => return Next::Stop,
                _ => {}
            }
        }
        self.take(end, Tone::Quoted);
        Next::On
    }

    /// Rust's `'`: a character such as `'a'` or `'\n'`, or else the mark of
    /// a lifetime, which is left as it is.
    fn tick(&mut self) -> Next {
        let ahead = |n: usize| self.chars.get(self.at + n).copied();
        match (ahead(1), ahead(2)) {
            (Some('\\'), _) => self.string('\''),
            (Some(_), Some('\'')) => {
                self.take(self.at + 3, Tone::Quoted);
                Next::On
            }
            (Some(_), Some(_)) => {
                self.take(self.at + 1, Tone::Plain);
                Next::On
            }
            _ if self.whole => {
                self.take(self.at + 1, Tone::Plain);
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
                self.take(end, Tone::Name);
            }
            Some(c) if c.is_alphabetic() || *c == '_' => {
                let mut end = self.at + 1;
                while self.chars.get(end).is_some_and(word) {
                    end += 1;
                }
                self.take(end, Tone::Name);
            }
            Some(c) if c.is_ascii_digit() || matches!(c, '?' | '@' | '#' | '*' | '!' | '$') => {
                self.take(self.at + 2, Tone::Name);
            }
            None if !self.whole => return Next::Stop,
            _ => self.take(self.at + 1, Tone::Plain),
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
                        self.take(end, Tone::Number);
                        return Next::Stop;
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        self.take(end, Tone::Number);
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
        let tone = if is(language.keywords) {
            Tone::Keyword
        } else if is(language.constants) {
            Tone::Number
        } else if program && self.chars.get(end) == Some(&'(') {
            Tone::Name
        } else if language.family == Family::Rust && self.chars.get(end) == Some(&'!') {
            // `name!(…)` is a macro, and `a != b` is not.
            match self.chars.get(end + 1) {
                Some('(' | '[' | '{') => Tone::Name,
                None if !self.whole => return Next::Stop,
                _ => Tone::Plain,
            }
        } else if program
            && word.starts_with(char::is_uppercase)
            && word.contains(char::is_lowercase)
        {
            Tone::Name
        } else {
            Tone::Plain
        };
        self.take(end, tone);
        Next::On
    }

    /// Takes text in `tone` up to and including `close`, or to the end of
    /// the line when it does not close here.
    fn until(&mut self, close: &str, tone: Tone) {
        let escapes = tone == Tone::Quoted;
        let mark: Vec<char> = close.chars().collect();
        let mut end = self.at;
        while end < self.chars.len() {
            if escapes && self.chars[end] == '\\' {
                end += 2;
                continue;
            }
            if !mark.is_empty() && self.chars[end..].starts_with(&mark) {
                self.inside = Inside::Code;
                self.take(end + mark.len(), tone);
                return;
            }
            end += 1;
        }
        self.take(self.chars.len(), tone);
    }

    /// Moves to `end`, giving the text passed over `tone`.
    fn take(&mut self, end: usize, tone: Tone) {
        let end = end.min(self.chars.len());
        if end > self.at {
            let text: String = self.chars[self.at..end].iter().collect();
            self.line.push(tone, text);
            self.at = end;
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

    fn spans(line: &Line) -> Vec<(Tone, &str)> {
        line.0
            .iter()
            .map(|span| (span.tone, span.text.as_str()))
            .collect()
    }

    /// The tones of one line, leaving out what is plain.
    fn toned(label: &str, raw: &str) -> Vec<(Tone, String)> {
        let line = Code::of(label).expect("a known language").line(raw);
        assert_eq!(line.text(), raw, "no text is lost or added");
        line.0
            .into_iter()
            .filter(|span| span.tone != Tone::Plain)
            .map(|span| (span.tone, span.text))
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
                (Tone::Keyword, s("let")),
                (Tone::Name, s("Vec")),
                (Tone::Name, s("parse")),
                (Tone::Quoted, s("\"1 2\"")),
                (Tone::Number, s("0x10")),
                (Tone::Comment, s("// sum")),
            ]
        );
    }

    #[test]
    fn a_rust_lifetime_is_not_the_start_of_a_string() {
        assert_eq!(
            toned("rs", "fn first<'a>(xs: &'a str) -> char { 'x' }"),
            [(Tone::Keyword, s("fn")), (Tone::Quoted, s("'x'"))]
        );
        assert_eq!(
            toned("rust", "println!(\"{}\", '\\n'); a != b"),
            [
                (Tone::Name, s("println")),
                (Tone::Quoted, s("\"{}\"")),
                (Tone::Quoted, s("'\\n'")),
            ]
        );
    }

    #[test]
    fn python_with_a_string_that_spans_lines() {
        let mut code = Code::of("python").expect("python");
        let first = code.line("def mean(xs):  # average");
        let second = code.line("    \"\"\"Return the");
        let third = code.line("    mean.\"\"\"");
        let fourth = code.line("    return sum(xs) / len(xs) if xs else None");
        assert_eq!(
            spans(&first),
            [
                (Tone::Keyword, "def"),
                (Tone::Plain, " "),
                (Tone::Name, "mean"),
                (Tone::Plain, "(xs):  "),
                (Tone::Comment, "# average"),
            ]
        );
        assert_eq!(
            spans(&second),
            [(Tone::Plain, "    "), (Tone::Quoted, "\"\"\"Return the")]
        );
        assert_eq!(spans(&third), [(Tone::Quoted, "    mean.\"\"\"")]);
        assert_eq!(fourth.0[1].tone, Tone::Keyword);
        assert_eq!(fourth.0.last().map(|span| span.tone), Some(Tone::Number));
    }

    #[test]
    fn a_comment_that_spans_lines_ends_where_it_is_closed() {
        let mut code = Code::of("ts").expect("typescript");
        let first = code.line("const a = 1; /* begins");
        let second = code.line("still */ const b = `x");
        let third = code.line("y`;");
        assert_eq!(first.0.last().map(|s| s.text.as_str()), Some("/* begins"));
        assert_eq!(
            spans(&second),
            [
                (Tone::Comment, "still */"),
                (Tone::Plain, " "),
                (Tone::Keyword, "const"),
                (Tone::Plain, " b = "),
                (Tone::Quoted, "`x"),
            ]
        );
        assert_eq!(spans(&third), [(Tone::Quoted, "y`"), (Tone::Plain, ";")]);
    }

    #[test]
    fn a_script_has_variables_and_a_hash_that_is_not_always_a_comment() {
        assert_eq!(
            toned(
                "bash",
                "for f in \"$dir\"/*; do echo ${#f} $1 a#b; done # all"
            ),
            [
                (Tone::Keyword, s("for")),
                (Tone::Keyword, s("in")),
                (Tone::Quoted, s("\"$dir\"")),
                (Tone::Keyword, s("do")),
                (Tone::Name, s("${#f}")),
                (Tone::Name, s("$1")),
                (Tone::Keyword, s("done")),
                (Tone::Comment, s("# all")),
            ]
        );
    }

    #[test]
    fn settings_name_what_stands_before_the_colon_or_the_equals_sign() {
        assert_eq!(
            toned("json", "  \"name\": \"acton\", \"size\": 3, \"ok\": true"),
            [
                (Tone::Name, s("\"name\"")),
                (Tone::Quoted, s("\"acton\"")),
                (Tone::Name, s("\"size\"")),
                (Tone::Number, s("3")),
                (Tone::Name, s("\"ok\"")),
                (Tone::Number, s("true")),
            ]
        );
        assert_eq!(
            toned("yaml", "  - base-url: http://host/#top # local"),
            [(Tone::Name, s("base-url")), (Tone::Comment, s("# local"))]
        );
        assert_eq!(
            toned("toml", "context_window_tokens = 16384"),
            [
                (Tone::Name, s("context_window_tokens")),
                (Tone::Number, s("16384")),
            ]
        );
        assert_eq!(
            toned("toml", "[providers.ollama] # local"),
            [
                (Tone::Name, s("[providers.ollama] ")),
                (Tone::Comment, s("# local")),
            ]
        );
    }

    #[test]
    fn sql_keywords_are_known_in_any_case() {
        assert_eq!(
            toned("sql", "SELECT name from users WHERE id = 7 -- one"),
            [
                (Tone::Keyword, s("SELECT")),
                (Tone::Keyword, s("from")),
                (Tone::Keyword, s("WHERE")),
                (Tone::Number, s("7")),
                (Tone::Comment, s("-- one")),
            ]
        );
    }

    #[test]
    fn a_diff_is_coloured_by_line() {
        let mut code = Code::of("diff").expect("diff");
        assert_eq!(
            spans(&code.line("@@ -1 +1 @@")),
            [(Tone::Accent, "@@ -1 +1 @@")]
        );
        assert_eq!(spans(&code.line("-old")), [(Tone::Bad, "-old")]);
        assert_eq!(spans(&code.line("+new")), [(Tone::Good, "+new")]);
        assert_eq!(spans(&code.line(" same")), [(Tone::Plain, " same")]);
    }

    #[test]
    fn a_mark_that_may_be_arriving_is_told_by_its_first_characters_only() {
        let code = Code::of("rust").expect("rust");
        // One slash may become `//` or `/*`, and waits.
        assert_eq!(code.preview("a /").text(), "a ");
        assert_eq!(code.preview("a / b ").text(), "a / b ");
        // A long line is shown whole: nothing in it is mistaken for a mark.
        let long = format!("{} ", "x = y / z;".repeat(2_000));
        assert_eq!(code.preview(&long).text(), long);
    }

    #[test]
    fn a_label_may_say_more_than_the_language() {
        assert!(Code::of("rust,ignore").is_some());
        assert!(Code::of("Python title=\"x.py\"").is_some());
        assert!(Code::of("").is_none());
        assert!(Code::of("text").is_none());
    }

    #[test]
    fn a_line_shown_as_it_arrives_never_has_to_be_recoloured() {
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
            let mut code = Code::of(label).expect("a known language");
            for raw in lines {
                let chars: Vec<char> = raw.chars().collect();
                let mut seen_before = 0;
                let whole = code.read(raw, true).0;
                let flat: Vec<(Tone, char)> = whole
                    .0
                    .iter()
                    .flat_map(|span| span.text.chars().map(|c| (span.tone, c)))
                    .collect();
                for cut in 0..=chars.len() {
                    let part: String = chars[..cut].iter().collect();
                    let seen: Vec<(Tone, char)> = code
                        .preview(&part)
                        .0
                        .iter()
                        .flat_map(|span| span.text.chars().map(|c| (span.tone, c)))
                        .collect();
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
