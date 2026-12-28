//! Text without what a person cannot see in it.

use crate::approval::cannot_be_seen;

/// A name somebody typed or pasted, without control characters and without
/// characters that draw nothing: marks of no width, direction marks,
/// variation selectors, tags.
///
/// A name copied from a web page or a terminal can bring some along. The
/// person sees the right name, and nothing finds it. Everything they can see
/// stays as it is, the spaces at both ends too, so trim it where a name
/// has none.
///
/// A line break is a control character and goes without a space in its
/// place, so take the line you want before you call this. It is for names
/// and not for messages: an emoji that is made of several is joined by a
/// character that cannot be seen, and comes apart. Text of a model's that
/// is shown beside a question goes through
/// [`make_safe`](crate::approval::make_safe), which shows that something
/// was there.
///
/// ```rust
/// use acton_ai::input::only_visible;
///
/// assert_eq!(only_visible("qwen3\u{200B}:8b\r\n"), "qwen3:8b");
/// ```
#[must_use]
pub fn only_visible(name: &str) -> String {
    name.chars()
        .filter(|c| !c.is_control() && !cannot_be_seen(*c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_cannot_be_seen_goes_and_the_rest_stays_as_it_was() {
        for (typed, seen) in [
            ("\u{FEFF}gemma4:26b", "gemma4:26b"),
            ("gemma\u{00AD}4\u{202E}", "gemma4"),
            ("\u{1b}[31mred", "[31mred"),
            ("two\nlines\tand a tab", "twolinesand a tab"),
            (" meta/llama 4 ", " meta/llama 4 "),
            ("モデル-é", "モデル-é"),
            ("\u{E0041}\u{200D}", ""),
        ] {
            assert_eq!(only_visible(typed), seen, "{typed:?}");
        }
    }
}
