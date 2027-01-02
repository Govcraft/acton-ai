//! Which function of a file a line is in, told from how the lines are set in.
//!
//! A model speaks of a function by its name, so a place that changed is called
//! by that. This knows no language. It knows words that begin a function in
//! many of them, and that what is inside of one stands further in. Where that
//! finds nothing, nothing is said, and a line goes by its number.

/// Words that a function's name follows.
const FUNCTIONS: [&str; 7] = ["def", "fn", "func", "fun", "function", "sub", "proc"];

/// Words that the name of something follows which has functions in it.
const AROUND: [&str; 12] = [
    "class",
    "struct",
    "enum",
    "trait",
    "interface",
    "mod",
    "module",
    "namespace",
    "object",
    "protocol",
    "extension",
    "impl",
];

/// Words that may stand before one of those.
const BEFORE: [&str; 24] = [
    "pub",
    "public",
    "private",
    "protected",
    "internal",
    "export",
    "default",
    "declare",
    "static",
    "async",
    "const",
    "unsafe",
    "extern",
    "abstract",
    "final",
    "sealed",
    "open",
    "override",
    "inline",
    "suspend",
    "data",
    "partial",
    "local",
    "virtual",
];

/// The function that the line at `at`, counted from zero, is in, with what
/// that one is in: `Cart.total`. A note or a mark right above a function
/// belongs to it.
pub(super) fn function_at<'a>(lines: &[&'a str], at: usize) -> Option<String> {
    let mut at = at;
    while lines.get(at).is_some_and(|line| is_above(line)) {
        at += 1;
    }
    let line = lines.get(at).filter(|line| !line.trim().is_empty())?;
    let mut around: Vec<Defined<'a>> = defined(line).into_iter().collect();
    // What closes a function stands as far in as its head.
    let closes = line.trim_start().starts_with([')', ']', '}']);
    let mut set_in = set_in(line) + usize::from(closes);
    for line in lines[..at].iter().rev() {
        let text = line.trim_start();
        // The end of a head that has more than one line says nothing.
        let is_end = text.starts_with([')', ']', '}', '{']) || text.starts_with("where");
        if text.is_empty() || is_end || self::set_in(line) >= set_in {
            continue;
        }
        set_in = self::set_in(line);
        around.extend(defined(line));
    }
    let function = around.iter().position(|one| one.is_function)?;
    let names = around[function..].iter().rev().map(|one| one.name);
    Some(names.collect::<Vec<_>>().join("."))
}

/// Whether a line is a note or a mark, which is about what comes next.
fn is_above(line: &str) -> bool {
    ["@", "#", "//", "/*", "*"]
        .iter()
        .any(|mark| line.trim_start().starts_with(mark))
}

fn set_in(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// Something with a name that a line begins.
struct Defined<'a> {
    name: &'a str,
    is_function: bool,
}

fn defined(line: &str) -> Option<Defined<'_>> {
    let mut rest = line.trim_start();
    loop {
        let (word, after) = word(rest);
        let after = after.trim_start();
        if FUNCTIONS.contains(&word) {
            // `function* each`, and `func (c *Cart) Total`
            let after = after.trim_start_matches('*').trim_start();
            let (name, after) = self::word(behind(after, '(', ')'));
            let after = after.trim_start_matches(['?', '!']).trim_start();
            let is_head = after.is_empty() || after.starts_with(['(', '<', '[', '{', ':', '=']);
            return (!name.is_empty() && is_head).then_some(Defined {
                name,
                is_function: true,
            });
        }
        if AROUND.contains(&word) {
            let name = match word {
                "impl" => of_an_impl(after),
                _ => self::word(after).0,
            };
            return (!name.is_empty()).then_some(Defined {
                name,
                is_function: false,
            });
        }
        if !BEFORE.contains(&word) {
            return None;
        }
        // `pub(crate) fn`, and `extern "C" fn`
        rest = behind(behind(after, '(', ')'), '"', '"');
    }
}

/// `Place` of `<T> fmt::Display for work::Place<T> {`.
fn of_an_impl(head: &str) -> &str {
    let head = head.split(" where").next().unwrap_or(head);
    let named = match head.split_once(" for ") {
        Some((_, named)) => named,
        None if head.starts_with('<') => head.split_once("> ").map_or("", |(_, named)| named),
        None => head,
    };
    let named = named.trim_start_matches('&');
    let path = named.split(['<', '{', ' ']).next().unwrap_or(named);
    path.rsplit("::").next().unwrap_or(path)
}

/// The word that `text` begins with, and the rest.
fn word(text: &str) -> (&str, &str) {
    let end = text.find(|one: char| !one.is_alphanumeric() && one != '_');
    text.split_at(end.unwrap_or(text.len()))
}

/// `text` without what stands between two marks at its beginning.
fn behind(text: &str, opens: char, closes: char) -> &str {
    let inner = text.strip_prefix(opens);
    let after = inner.and_then(|inner| inner.split_once(closes));
    after.map_or(text, |(_, after)| after.trim_start())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The function of the one line that has `HERE` in it.
    fn of(text: &str) -> Option<String> {
        let lines: Vec<_> = text.lines().collect();
        let at = lines.iter().position(|line| line.contains("HERE"));
        function_at(&lines, at.expect("it is there"))
    }

    #[test]
    fn a_line_is_in_the_function_that_it_is_set_into() {
        let python = "class Cart:\n    tax = 1\n\n    def total(\n        self,\n    ):\n        \
                      def each():\n            pass\n\n        if x:\n            return HERE\n";
        assert_eq!(of(python).as_deref(), Some("Cart.total"));
        let rust = "impl<T> fmt::Display for work::Place<T>\nwhere\n    T: X,\n{\n    \
                    pub(crate) async fn fmt<A>(\n        &self,\n    ) -> u8 {\n        HERE\n";
        assert_eq!(of(rust).as_deref(), Some("Place.fmt"));
        let go = "func (c *Cart) Total() int {\n\treturn HERE\n}\n";
        assert_eq!(of(go).as_deref(), Some("Total"));
        let script = "export default async function total(a) {\n  return HERE\n}\n";
        assert_eq!(of(script).as_deref(), Some("total"));
        assert_eq!(of("def HERE\n").as_deref(), Some("HERE"));
        let closed = "fn total() {\n    if x {\n    }\n} // HERE\n";
        assert_eq!(of(closed).as_deref(), Some("total"));
        assert_eq!(of("fn total() {\n}\nX = [\n] // HERE\n"), None);
    }

    #[test]
    fn what_stands_right_above_a_function_belongs_to_it() {
        let above = "x = 1\n# HERE\n@cached\ndef total():\n    pass\n";
        assert_eq!(of(above).as_deref(), Some("total"));
        assert_eq!(of("# HERE\nx = 1\n"), None);
    }

    #[test]
    fn nothing_is_said_where_no_function_is_known() {
        assert_eq!(of("def total():\n    pass\n\nHERE = 1\n"), None);
        assert_eq!(of("class Cart:\n    HERE = 1\n"), None);
        assert_eq!(of("    int total() {\n        return HERE;\n"), None);
        // That is a sentence.
        assert_eq!(of("function of the cart\n    HERE\n"), None);
        assert_eq!(function_at(&["x"], 7), None);
    }
}
