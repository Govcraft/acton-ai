//! Simple math code as plain characters.
//!
//! Models write `$32^\circ\text{F}$` even when they are told that nobody
//! draws it. [`plain`] turns what has a plain way of writing into that:
//! `32°F`. It is meant for the moment an answer is shown. What is saved and
//! what the model is sent stay as the model wrote them.
//!
//! It is all or nothing for each piece of math. One sign that is not known
//! here leaves the whole piece as it was typed, because half a formula is
//! harder to read than its code. Code blocks and code between backticks are
//! never touched, and neither is a price: `$5 to $10` is not math.
//!
//! The text is Markdown before and after, so a character that Markdown would
//! take for its own is escaped on the way out.
//!
//! [`settled`] is for a line that is still arriving.

use std::borrow::Cow;

/// The longest piece of math that is looked at, in bytes. What is longer is
/// no simple case.
const LONGEST: usize = 400;

/// How deep braces go. What is deeper is no simple case.
const DEEPEST: usize = 8;

/// `markdown` with its simple math in plain characters.
///
/// ```
/// use acton_ai::plain_math::plain;
///
/// assert_eq!(plain(r"It is $32^\circ\text{F}$ now."), "It is 32°F now.");
/// assert_eq!(plain("It costs $5 to $10."), "It costs $5 to $10.");
/// assert_eq!(plain(r"`$x^2$` is x²"), r"`$x^2$` is x²");
/// ```
#[must_use]
pub fn plain(markdown: &str) -> Cow<'_, str> {
    if !markdown.contains('$') && !markdown.contains(r"\(") && !markdown.contains(r"\[") {
        return Cow::Borrowed(markdown);
    }
    let mut out = String::new();
    // How much of the text is in `out`.
    let mut taken = 0;
    for prose in prose(markdown) {
        let mut at = prose.start;
        while at < prose.end {
            let rest = &markdown[at..prose.end];
            let before = markdown[..at].chars().next_back();
            let math = match next(rest, before, true) {
                Next::Math(math) => math,
                Next::Text(length) | Next::Open(length) => {
                    at += length;
                    continue;
                }
            };
            let end = at + math.length;
            if let Some(written) = written(math.code) {
                out.push_str(&markdown[taken..at]);
                out.push_str(&escaped(&written, starts_a_line(markdown, at)));
                taken = end;
            }
            at = end;
        }
    }
    if taken == 0 {
        return Cow::Borrowed(markdown);
    }
    out.push_str(&markdown[taken..]);
    Cow::Owned(out)
}

/// How much of a line that is still arriving can be shown now, for a front
/// end that cannot take back what it has shown. [`plain`] makes of it how
/// the whole line will begin.
///
/// It ends before a mark that may begin math. A mark holds the rest back
/// only while it may: a `$` with a word behind it is a price.
///
/// ```
/// use acton_ai::plain_math::settled;
///
/// assert_eq!(settled(r"It is $32^\circ"), "It is ");
/// assert_eq!(settled(r"It is $32^\circ$ now"), r"It is $32^\circ$ now");
/// assert_eq!(settled("It costs $5 for"), "It costs $5 for");
/// ```
#[must_use]
pub fn settled(line: &str) -> &str {
    let mut at = 0;
    // A line that opens a code block stops being one when a backtick
    // follows, and a mark in it counts then.
    let mut in_code = fence_of(line).is_some();
    while at < line.len() {
        let rest = &line[at..];
        let before = line[..at].chars().next_back();
        if in_code && may_begin_math(rest) {
            break;
        }
        at += match next(rest, before, false) {
            Next::Open(ticks) if rest.starts_with('`') => {
                in_code = true;
                ticks
            }
            Next::Open(_) => break,
            Next::Math(math) => math.length,
            Next::Text(length) => length,
        };
    }
    &line[..at]
}

/// Whether `rest` begins with a mark of math, or with what may become one.
fn may_begin_math(rest: &str) -> bool {
    rest == "\\"
        || ["$", r"\(", r"\["]
            .iter()
            .any(|mark| rest.starts_with(mark))
}

/// What a text goes on with.
enum Next<'a> {
    /// So many bytes with no math in them.
    Text(usize),
    Math(Math<'a>),
    /// A mark of so many bytes, which is only text as long as nothing more
    /// follows, and may turn out to begin math or code when more does.
    Open(usize),
}

/// What `rest` begins with, behind the character `before`. `whole` is whether
/// nothing more follows it.
fn next(rest: &str, before: Option<char>, whole: bool) -> Next<'_> {
    skipped(rest, whole).unwrap_or_else(|| Math::at(rest, before, whole))
}

/// The paragraphs of `markdown`, without its code blocks. A piece of math
/// never goes on past the end of one.
fn prose(markdown: &str) -> Vec<std::ops::Range<usize>> {
    let mut found = Vec::new();
    let mut open: Option<usize> = None;
    let mut fence: Option<(char, usize)> = None;
    let mut at = 0;
    for line in markdown.split_inclusive('\n') {
        let start = at;
        at += line.len();
        let mark = fence_of(line);
        let inside = match (fence, mark) {
            (Some((sign, length)), Some(this)) => {
                // Only a fence of its own kind, with nothing behind it, ends
                // a code block.
                if this.sign == sign && this.length >= length && this.bare {
                    fence = None;
                }
                true
            }
            (Some(_), None) => true,
            (None, Some(this)) => {
                fence = Some((this.sign, this.length));
                true
            }
            (None, None) => false,
        };
        let blank = line.trim_matches(['>', ' ', '\t', '\n', '\r']).is_empty();
        if inside || blank || is_indented(line) {
            found.extend(open.take().map(|from| from..start));
        } else {
            open.get_or_insert(start);
        }
    }
    found.extend(open.map(|from| from..at));
    found
}

/// A line that opens or closes a code block.
struct Fence {
    sign: char,
    length: usize,
    /// Nothing stands behind it.
    bare: bool,
}

fn fence_of(line: &str) -> Option<Fence> {
    // It may stand in a quote or in a list.
    let line = line.trim_start_matches(['>', ' ', '\t']);
    let line = in_list(line);
    let sign = line.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let behind = line.trim_start_matches(sign);
    let length = line.len() - behind.len();
    let opens = length >= 3 && !(sign == '`' && behind.contains('`'));
    opens.then(|| Fence {
        sign,
        length,
        bare: behind.trim().is_empty(),
    })
}

/// `line` without the mark of a list in front of it.
fn in_list(line: &str) -> &str {
    let digits = line.trim_start_matches(|c: char| c.is_ascii_digit());
    let behind = if digits.len() == line.len() {
        line.strip_prefix(['-', '*', '+'])
    } else {
        digits.strip_prefix(['.', ')'])
    };
    behind
        .filter(|rest| rest.starts_with(' '))
        .map_or(line, str::trim_start)
}

/// Whether `line` may be code because it is set in. In a list it is not, but
/// then its math is only left as it was typed.
fn is_indented(line: &str) -> bool {
    line.starts_with("    ") || line.starts_with('\t')
}

/// What `rest` begins with when math is not looked for in it: code between
/// backticks, the address of a link, an escaped sign.
fn skipped(rest: &str, whole: bool) -> Option<Next<'_>> {
    if rest.starts_with('`') {
        let behind = rest.trim_start_matches('`');
        let ticks = rest.len() - behind.len();
        // Backticks at the very end may be the first of more.
        let end = closing_ticks(behind, ticks).filter(|end| whole || *end < behind.len());
        return Some(end.map_or(Next::Open(ticks), |end| Next::Text(ticks + end)));
    }
    if let Some(address) = rest.strip_prefix("](") {
        let end = address.find([')', '\n']).unwrap_or(address.len());
        return Some(Next::Text(2 + end));
    }
    let escaped = rest.strip_prefix('\\')?;
    let Some(next) = escaped.chars().next() else {
        return Some(Next::Open(1));
    };
    (!matches!(next, '(' | '[')).then(|| Next::Text(1 + next.len_utf8()))
}

/// Where the run of exactly `ticks` backticks in `text` ends.
fn closing_ticks(text: &str, ticks: usize) -> Option<usize> {
    let mut at = 0;
    while let Some(found) = text[at..].find('`') {
        let start = at + found;
        let run = text[start..].len() - text[start..].trim_start_matches('`').len();
        at = start + run;
        if run == ticks {
            return Some(at);
        }
    }
    None
}

/// A piece of math as it was typed.
struct Math<'a> {
    /// What stands between its marks.
    code: &'a str,
    /// Its length with them.
    length: usize,
}

impl<'a> Math<'a> {
    /// What the beginning of `rest`, behind the character `before`, is.
    fn at(rest: &'a str, before: Option<char>, whole: bool) -> Next<'a> {
        let first = rest.chars().next().map_or(1, char::len_utf8);
        let text = Next::Text(first);
        for (open, close) in [("$$", "$$"), (r"\(", r"\)"), (r"\[", r"\]")] {
            let Some(inside) = rest.strip_prefix(open) else {
                continue;
            };
            return match inside.find(close) {
                Some(end) if end <= LONGEST => Next::Math(Self {
                    code: &inside[..end],
                    length: open.len() + end + close.len(),
                }),
                None if inside.len() < LONGEST + close.len() => Next::Open(first),
                _ => text,
            };
        }
        let Some(inside) = rest.strip_prefix('$') else {
            return text;
        };
        // `US$5` is a price, and so is `$ 5`.
        if before.is_some_and(char::is_alphanumeric) || inside.starts_with(char::is_whitespace) {
            return text;
        }
        let Some(end) = closing_dollar(inside) else {
            let may_end = inside.len() <= LONGEST && !has_a_word(inside);
            return if may_end { Next::Open(first) } else { text };
        };
        let code = &inside[..end];
        if end > LONGEST || code.ends_with(char::is_whitespace) || reads_as_words(code) {
            return text;
        }
        // No number follows the mark that ends math. In `$5-$10` it does not
        // end any. In `$A/$B` it does not either, but `$72^{\circ}$F` is
        // code for sure.
        let ends = match inside[end + 1..].chars().next() {
            None if !whole => return Next::Open(first),
            None => true,
            Some(c) if c.is_alphabetic() || c == '_' => code.contains(['\\', '^', '{']),
            Some(c) => !c.is_ascii_digit(),
        };
        if ends {
            Next::Math(Self {
                code,
                length: end + 2,
            })
        } else {
            text
        }
    }
}

/// Where the next `$` in `text` is that is not escaped.
fn closing_dollar(text: &str) -> Option<usize> {
    let mut escaped = false;
    text.char_indices().find_map(|(at, c)| {
        let ends = c == '$' && !escaped;
        escaped = c == '\\' && !escaped;
        ends.then_some(at)
    })
}

/// Whether `code` is words between two dollar signs, and not math. Without
/// any sign of code in it, two letters side by side are a word already:
/// `$5 or so$`.
fn reads_as_words(code: &str) -> bool {
    let is_code = code.contains(['\\', '^', '_', '{']);
    let word = |word: &str| word.chars().count() > 1;
    has_a_word(code) || (!is_code && code.split(|c: char| !c.is_alphabetic()).any(word))
}

/// Whether there is a word in `code` that math has no place for: three
/// letters or more, not in braces and not the name of a command. More text
/// behind it does not change that.
fn has_a_word(code: &str) -> bool {
    let (mut letters, mut braces, mut command) = (0, 0_usize, false);
    code.chars().any(|c| {
        if c.is_alphabetic() {
            letters += usize::from(braces == 0 && !command);
            return letters > 2;
        }
        letters = 0;
        command = c == '\\';
        match c {
            '{' => braces += 1,
            '}' => braces = braces.saturating_sub(1),
            _ => {}
        }
        false
    })
}

/// Whether what stands at `at` begins its line, where some characters mean
/// something else.
fn starts_a_line(markdown: &str, at: usize) -> bool {
    let line = markdown[..at].rfind('\n').map_or(0, |end| end + 1);
    markdown[line..at].trim_matches(['>', ' ', '\t']).is_empty()
}

/// `text` so that Markdown shows it as it is.
fn escaped(text: &str, starts_a_line: bool) -> String {
    let mut out = String::with_capacity(text.len());
    if starts_a_line && text.starts_with(['-', '+', '=', '#']) {
        out.push('\\');
    }
    for c in text.chars() {
        if matches!(
            c,
            '\\' | '*' | '_' | '`' | '[' | ']' | '<' | '>' | '|' | '~' | '$' | '&'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// `code` in plain characters. `None` where some of it has none, or is not
/// known here.
fn written(code: &str) -> Option<String> {
    let mut rest = code.trim();
    let out = run(&mut rest, None, DEEPEST)?;
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let out = out.replace(" °", "°");
    (!out.is_empty()).then_some(out)
}

/// Reads up to `end`, which is taken as well, or to the end of the code.
fn run(rest: &mut &str, end: Option<char>, deeper: usize) -> Option<String> {
    let deeper = deeper.checked_sub(1)?;
    let mut out = String::new();
    while let Some(c) = rest.chars().next() {
        if Some(c) == end {
            *rest = &rest[c.len_utf8()..];
            return Some(out);
        }
        match c {
            '^' => {
                *rest = &rest[1..];
                out.push_str(&raised(&argument(rest, deeper)?)?);
            }
            '_' => {
                *rest = &rest[1..];
                out.push_str(&lowered(&argument(rest, deeper)?)?);
            }
            // The columns of a table of formulas, a comment, a stray end.
            '&' | '%' | '#' | '}' | '$' => return None,
            // Room between two signs means nothing in math code, but it
            // reads well.
            _ => out.push_str(&one(rest, deeper)?),
        }
    }
    end.is_none().then_some(out)
}

/// Reads what a sign such as `^` goes with: a group, a command or one
/// character.
fn argument(rest: &mut &str, deeper: usize) -> Option<String> {
    *rest = rest.trim_start();
    if rest.starts_with(['^', '_', '}', '&', '%', '#', '$']) {
        return None;
    }
    one(rest, deeper)
}

/// Reads one group, command or character.
fn one(rest: &mut &str, deeper: usize) -> Option<String> {
    let c = rest.chars().next()?;
    *rest = &rest[c.len_utf8()..];
    match c {
        '{' => run(rest, Some('}'), deeper),
        '\\' => command(rest, deeper),
        // An apostrophe is a prime.
        '\'' => Some("′".to_owned()),
        c => Some(c.to_string()),
    }
}

/// Reads the command whose `\` was taken.
fn command(rest: &mut &str, deeper: usize) -> Option<String> {
    let letters = rest.len()
        - rest
            .trim_start_matches(|c: char| c.is_ascii_alphabetic())
            .len();
    if letters == 0 {
        let sign = rest.chars().next()?;
        *rest = &rest[sign.len_utf8()..];
        return match sign {
            ',' | ';' | ':' | ' ' => Some(" ".to_owned()),
            '!' => Some(String::new()),
            '%' | '$' | '#' | '&' | '_' | '{' | '}' => Some(sign.to_string()),
            _ => None,
        };
    }
    let name = &rest[..letters];
    *rest = &rest[letters..];
    match name {
        "text" | "textrm" | "textbf" | "textit" | "mbox" => words(rest),
        "mathrm" | "mathbf" | "mathit" | "mathsf" | "operatorname" | "boxed" => {
            argument(rest, deeper)
        }
        "frac" | "dfrac" | "tfrac" => {
            let above = argument(rest, deeper)?;
            let below = argument(rest, deeper)?;
            Some(format!("{}/{}", grouped(&above), grouped(&below)))
        }
        "sqrt" => {
            // `\sqrt[3]{x}` is another root.
            if rest.trim_start().starts_with('[') {
                return None;
            }
            Some(format!("√{}", grouped(&argument(rest, deeper)?)))
        }
        // They only say how large the bracket behind them is.
        "left" | "right" => {
            let bracket = rest.trim_start();
            bracket
                .starts_with(['(', ')', '[', ']', '|'])
                .then(String::new)
        }
        _ => symbol(name).map(str::to_owned),
    }
}

/// Reads the words of `\text{…}`, which are no math.
fn words(rest: &mut &str) -> Option<String> {
    let inside = rest.trim_start().strip_prefix('{')?;
    let end = inside.find('}')?;
    let words = &inside[..end];
    if words.contains(['\\', '{', '$']) {
        return None;
    }
    *rest = &inside[end + 1..];
    Some(words.to_owned())
}

/// `part` of a fraction or a root, in brackets where it is more than one
/// number or name.
fn grouped(part: &str) -> String {
    let part = part.trim();
    if part.chars().all(|c| c.is_alphanumeric() || c == '.') {
        part.to_owned()
    } else {
        format!("({part})")
    }
}

/// `text` as a power, where each of its characters has such a form.
fn raised(text: &str) -> Option<String> {
    let text = text.trim();
    if matches!(text, "°" | "′" | "″") {
        return Some(text.to_owned());
    }
    let up = |c| {
        Some(match c {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            '+' => '⁺',
            '-' => '⁻',
            '=' => '⁼',
            '(' => '⁽',
            ')' => '⁾',
            'a' => 'ᵃ',
            'b' => 'ᵇ',
            'c' => 'ᶜ',
            'd' => 'ᵈ',
            'e' => 'ᵉ',
            'f' => 'ᶠ',
            'g' => 'ᵍ',
            'h' => 'ʰ',
            'i' => 'ⁱ',
            'j' => 'ʲ',
            'k' => 'ᵏ',
            'l' => 'ˡ',
            'm' => 'ᵐ',
            'n' => 'ⁿ',
            'o' => 'ᵒ',
            'p' => 'ᵖ',
            'r' => 'ʳ',
            's' => 'ˢ',
            't' => 'ᵗ',
            'u' => 'ᵘ',
            'v' => 'ᵛ',
            'w' => 'ʷ',
            'x' => 'ˣ',
            'y' => 'ʸ',
            'z' => 'ᶻ',
            _ => return None,
        })
    };
    each(text, up)
}

/// `text` as an index, where each of its characters has such a form.
fn lowered(text: &str) -> Option<String> {
    let down = |c: char| {
        if let Some(digit) = c.to_digit(10) {
            return char::from_u32('₀' as u32 + digit);
        }
        Some(match c {
            '+' => '₊',
            '-' => '₋',
            '=' => '₌',
            '(' => '₍',
            ')' => '₎',
            'a' => 'ₐ',
            'e' => 'ₑ',
            'h' => 'ₕ',
            'i' => 'ᵢ',
            'j' => 'ⱼ',
            'k' => 'ₖ',
            'l' => 'ₗ',
            'm' => 'ₘ',
            'n' => 'ₙ',
            'o' => 'ₒ',
            'p' => 'ₚ',
            'r' => 'ᵣ',
            's' => 'ₛ',
            't' => 'ₜ',
            'u' => 'ᵤ',
            'v' => 'ᵥ',
            'x' => 'ₓ',
            _ => return None,
        })
    };
    each(text.trim(), down)
}

fn each(text: &str, form: impl Fn(char) -> Option<char>) -> Option<String> {
    // Room between small signs would tear them apart.
    let signs = text.chars().filter(|c| !c.is_whitespace());
    let text: String = signs.map(form).collect::<Option<_>>()?;
    (!text.is_empty()).then_some(text)
}

/// The character for the command `name`.
fn symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "circ" | "degree" => "°",
        "times" => "×",
        "cdot" => "·",
        "div" => "÷",
        "pm" => "±",
        "mp" => "∓",
        "leq" | "le" => "≤",
        "geq" | "ge" => "≥",
        "neq" | "ne" => "≠",
        "lt" => "<",
        "gt" => ">",
        "approx" => "≈",
        "sim" => "∼",
        "equiv" => "≡",
        "propto" => "∝",
        "infty" => "∞",
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "partial" => "∂",
        "nabla" => "∇",
        "in" => "∈",
        "notin" => "∉",
        "cup" => "∪",
        "cap" => "∩",
        "to" | "rightarrow" => "→",
        "leftarrow" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" | "implies" => "⇒",
        "Leftrightarrow" | "iff" => "⇔",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "ldots" | "cdots" | "dots" => "…",
        "prime" => "′",
        "quad" | "qquad" => " ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" => "π",
        "rho" => "ρ",
        "sigma" => "σ",
        "tau" => "τ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "sin" => "sin",
        "cos" => "cos",
        "tan" => "tan",
        "log" => "log",
        "ln" => "ln",
        "exp" => "exp",
        "min" => "min",
        "max" => "max",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each text and what it becomes.
    fn become_these(cases: &[(&str, &str)]) {
        for (typed, shown) in cases {
            assert_eq!(plain(typed), *shown, "from {typed}");
        }
    }

    fn stay(cases: &[&str]) {
        for typed in cases {
            let shown = plain(typed);
            assert_eq!(shown, *typed);
            assert!(matches!(shown, Cow::Borrowed(_)), "{typed} was copied");
        }
    }

    #[test]
    fn the_simple_cases_are_in_plain_characters() {
        become_these(&[
            (r"$32^\circ\text{F}$", "32°F"),
            (r"$72^{\circ}$F", "72°F"),
            (r"$20 ^\circ C$", "20° C"),
            (r"$25\,^\circ\mathrm{C}$", "25°C"),
            (r"$3 \times 4 = 12$", "3 × 4 = 12"),
            (r"$5 \pm 0.2$", "5 ± 0.2"),
            ("$x^2 + y^{10}$", "x² + y¹⁰"),
            ("$10^{-3}$", "10⁻³"),
            ("$H_2O$", "H₂O"),
            (r"$\frac{1}{2}$", "1/2"),
            (r"$\frac12$", "1/2"),
            (r"$\frac{a + b}{2}$", "(a + b)/2"),
            (r"$\sqrt{16} = 4$", "√16 = 4"),
            (r"$50\%$", "50%"),
            (r"$x \leq 3$", "x ≤ 3"),
            (r"$\left(\pi r^2\right)$", "(π r²)"),
            (r"\(x \approx 3\)", "x ≈ 3"),
            ("$x$ and $y$", "x and y"),
            ("$f'$", "f′"),
            (r"$\sum_{i=1}^{n} i^2$", "∑ᵢ₌₁ⁿ i²"),
            (r"$\prod_{k = 0}^{n - 1} a_k$", "∏ₖ₌₀ⁿ⁻¹ aₖ"),
            ("$x^y$ and $T_{max}$", "xʸ and Tₘₐₓ"),
        ]);
    }

    #[test]
    fn math_on_lines_of_its_own_is_one_line_of_text() {
        become_these(&[
            ("so:\n\n$$\nx^2 = 9\n$$\n\ndone", "so:\n\nx² = 9\n\ndone"),
            ("\\[ a \\to b \\]", "a → b"),
        ]);
    }

    /// What it does not know in one piece does not keep it from the next.
    #[test]
    fn what_is_not_known_stays_as_it_was_typed() {
        stay(&[
            r"$\oint_C f$",
            r"$\begin{matrix} a & b \end{matrix}$",
            "$x^q$",
            "$T_{total, b}$",
            r"$\sum_{i \in S} i$",
            r"$\sqrt[3]{8}$",
            r"$\frac{1}$",
            "$x^{2$",
            "$x^$",
            "$$x^2",
            r"\(x^2",
        ]);
        become_these(&[(r"$\oint$ and $x^2$", r"$\oint$ and x²")]);
    }

    #[test]
    fn a_price_is_not_math() {
        stay(&[
            "$5 to $10",
            "$5-$10",
            "from $5, or US$7 and A$8",
            "It is $5.",
            "$5 or so, and then 10$",
            "$ 5 and 6 $",
            r"\$5 and \$6$",
            "between $1,000 and $2,000 ($500 less)",
        ]);
    }

    /// A script's variables stand close together, and nothing in them is
    /// code of math.
    #[test]
    fn names_of_variables_are_not_math() {
        stay(&[
            "$A/$B",
            "$DIR_1/$DIR_2",
            "$A$B",
            "$x_1$_y",
            "in $HOME/$USER and $PATH$",
        ]);
        become_these(&[(r"$72^{\circ}$F", "72°F"), ("$x^2$y", "x²y")]);
    }

    /// Shows each text as it arrives, character by character: what was shown
    /// is always how the whole text begins.
    #[test]
    fn what_is_settled_never_changes() {
        for typed in [
            r"It is $32^\circ\text{F}$ now, not $72^{\circ}$F.",
            r"\(x \approx 3\) and \[a \to b\], \$5 and $$x^2$$ and $$ alone",
            "from $5, or US$7 to $10-$12, $1,000 ($500 less) and 10$",
            "$A/$B and $DIR_1/$DIR_2 but $x^2$",
            "`$x^2$` and ``a ` $x^2$`` and ` $x^2$",
            "`$x^2$``, $x^2$",
            "```a $x^2$ ` $y^2$",
            "- ```a $x^2$",
            "[a $x^2$](http://localhost/$x^2$) $x^2$",
            "$x^y$ $x$$y$ ü$ü $ü$ü",
            "    $x^2$ and $y$",
        ] {
            let whole = plain(typed);
            for (at, _) in typed.char_indices() {
                let part = settled(&typed[..at]);
                assert!(typed.starts_with(part));
                let shown = plain(part);
                assert!(whole.starts_with(&*shown), "{shown} of {typed}");
            }
        }
    }

    #[test]
    fn a_price_does_not_hold_the_rest_back() {
        for (typed, wanted) in [
            ("It costs $5 for", "It costs $5 for"),
            ("It costs $5 a day, $6 a", "It costs $5 a day, "),
            ("$5 to $10 to pay", "$5 to $10 to pay"),
            ("$5, $", "$5, "),
            (r"$32^\circ$", ""),
            (r"$32^\circ$ ", r"$32^\circ$ "),
        ] {
            assert_eq!(settled(typed), wanted, "of {typed}");
        }
        // Without a word it is no longer than math may be.
        let long = format!("${}", "1 ".repeat(LONGEST / 2 + 1));
        assert_eq!(settled(&long), long);
    }

    #[test]
    fn code_is_left_alone() {
        stay(&[
            "`$x^2$`",
            "``a ` $x^2$``",
            "```\n$x^2$\n```",
            "~~~tex\n$x^2$\n```\n$x^2$\n~~~",
            "- ```\n  $x^2$\n  ```",
            "> ```\n> $x^2$\n> ```",
            "```\n$x^2$",
            "    $x^2$",
            "[a](http://localhost/$x^2$)",
        ]);
        become_these(&[
            ("```\n$x^2$\n```\n$x^2$", "```\n$x^2$\n```\nx²"),
            ("one ` tick, $x^2$", "one ` tick, x²"),
        ]);
    }

    #[test]
    fn math_does_not_go_on_past_its_paragraph() {
        stay(&["$x^2\n\ny$", "$$\nx^2\n\ny\n$$"]);
    }

    /// The result is Markdown again, and must not mean something else there.
    #[test]
    fn what_comes_out_is_not_taken_for_markdown() {
        become_these(&[
            ("a $x * y * z$", r"a x \* y \* z"),
            ("$a < b$", r"a \< b"),
            ("$|x|$", r"\|x\|"),
            ("$-5$", r"\-5"),
            ("it is $-5$", "it is -5"),
            (r"$[1, 2]$(a)", r"\[1, 2\](a)"),
            (r"$\text{a_b}$", r"a\_b"),
        ]);
    }

    #[test]
    fn a_text_with_no_math_is_not_copied() {
        stay(&["", "nothing here", "ü$ü", "$", "$$", "$$$$", r"\", r"$\"]);
    }

    #[test]
    fn very_long_or_deep_math_stays() {
        let long = format!("${}$", "x".repeat(LONGEST + 1));
        let deep = format!("${}x{}$", "{".repeat(200), "}".repeat(200));
        stay(&[&long, &deep]);
    }
}
