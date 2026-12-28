//! Which pictures an answer names, and where in the folder they would be.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use crate::mention::WhyLeftOut;
use markdown::mdast::Node;
use markdown::ParseOptions;
use percent_encoding::percent_decode_str;

use super::NotShown;

/// The pictures that `markdown` shows, by the names it has for them, in
/// order and each once.
///
/// It reads the text as a front end that draws Markdown does. So a picture
/// in a code block is none, and one that a definition elsewhere in the text
/// names is.
///
/// ```
/// use acton_ai::pictures::names;
///
/// let answer = "Here it is:\n\n![Rain by day](rain.png)\n\n`![no](code.png)`";
/// let found = names(answer);
/// assert_eq!(found.iter().map(|name| &**name).collect::<Vec<_>>(), ["rain.png"]);
/// ```
#[must_use]
pub fn names(markdown: &str) -> Vec<Arc<str>> {
    // Most answers have none, and an answer that is still arriving is read
    // again with every piece of it.
    if !markdown.contains("![") {
        return Vec::new();
    }
    let mut options = ParseOptions::gfm();
    options.constructs.math_text = true;
    options.constructs.math_flow = true;
    // Only the other flavor of Markdown, with code in it, can fail.
    let Ok(read) = markdown::to_mdast(markdown, &options) else {
        return Vec::new();
    };
    let mut all = Vec::new();
    collect(&read, &mut |node| all.push(node));
    let defined = |wanted: &str| {
        all.iter().find_map(|node| match node {
            Node::Definition(one) if one.identifier == wanted => Some(&one.url),
            _ => None,
        })
    };
    let mut names: Vec<Arc<str>> = Vec::new();
    for node in &all {
        let name = match node {
            Node::Image(image) => Some(&image.url),
            Node::ImageReference(image) => defined(&image.identifier),
            _ => None,
        };
        if let Some(name) = name.filter(|name| names.iter().all(|known| **known != ***name)) {
            names.push(Arc::from(name.as_str()));
        }
    }
    names
}

/// Gives `each` every node under `node`, in the order of the text.
fn collect<'a>(node: &'a Node, each: &mut impl FnMut(&'a Node)) {
    each(node);
    for child in node.children().into_iter().flatten() {
        collect(child, each);
    }
}

/// Where the picture an answer calls `name` would be, as a path inside
/// `folder`. It reads no disk, and says nothing about whether the model's
/// tools may read the file: that is for the runtime to say.
///
/// A name is a path in the folder, a whole path that leads into it, or a
/// `file:` address of one.
///
/// # Errors
///
/// Says why no file in the folder can be meant.
pub fn place(folder: &Path, name: &str) -> Result<PathBuf, NotShown> {
    let written = match scheme(name) {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("file") => {
            local(rest).ok_or(NotShown::Address)?
        }
        Some(_) => return Err(NotShown::Address),
        // The same as an address, with the page's own scheme.
        None if name.starts_with("//") => return Err(NotShown::Address),
        None => name,
    };
    let path = percent_decode_str(written)
        .decode_utf8()
        .map_or_else(|_| PathBuf::from(written), |path| PathBuf::from(&*path));
    let inside = if path.is_absolute() {
        path.strip_prefix(folder)
            .map_err(|_| NotShown::Refused(WhyLeftOut::OutOfReach))?
    } else {
        &path
    };
    let mut found = PathBuf::new();
    for part in inside.components() {
        match part {
            Component::Normal(name) => found.push(name),
            Component::CurDir => {}
            _ => return Err(NotShown::Refused(WhyLeftOut::OutOfReach)),
        }
    }
    if found.as_os_str().is_empty() {
        return Err(NotShown::Missing);
    }
    Ok(found)
}

/// The scheme `name` begins with, as an address does, and what is behind
/// it. A single letter is a drive, not a scheme.
fn scheme(name: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = name.split_once(':')?;
    let is_one = scheme.len() > 1
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    is_one.then_some((scheme, rest))
}

/// The path in a `file:` address, from what stands behind its scheme.
/// `None` for a file on another computer.
fn local(rest: &str) -> Option<&str> {
    let path = match rest.strip_prefix("//") {
        None => rest,
        Some(with_host) => {
            let (host, _) = with_host.split_once('/')?;
            if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
                return None;
            }
            &with_host[host.len()..]
        }
    };
    // `/C:/plot.png` is `C:/plot.png`.
    let drive = path
        .strip_prefix('/')
        .filter(|path| cfg!(windows) && path.as_bytes().get(1) == Some(&b':'));
    Some(drive.unwrap_or(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(markdown: &str) -> Vec<String> {
        names(markdown).iter().map(ToString::to_string).collect()
    }

    #[test]
    fn the_pictures_of_an_answer_are_found_in_order_and_once() {
        let answer = "One ![a](a.png) and\n\n- ![b](sub/b.jpg \"title\")\n- ![a](a.png)\n\n\
                      | x |\n|---|\n| ![c](<my plot.png>) |\n\n![d][d]\n\n[d]: d.gif\n";
        assert_eq!(
            found(answer),
            ["a.png", "sub/b.jpg", "my plot.png", "d.gif"]
        );
    }

    #[test]
    fn what_only_looks_like_a_picture_is_none() {
        assert!(found("`![a](a.png)`").is_empty());
        assert!(found("```\n![a](a.png)\n```").is_empty());
        assert!(found("[a](a.png)").is_empty());
        assert!(found("![a][nowhere]").is_empty());
        // It is still arriving.
        assert!(found("![a](a.pn").is_empty());
        assert!(found("").is_empty());
    }

    fn at(name: &str) -> Result<String, NotShown> {
        let path = place(Path::new("/home/me/project"), name)?;
        Ok(path.to_str().expect("it is text").replace('\\', "/"))
    }

    #[test]
    fn a_file_in_the_folder_can_be_named_in_many_ways() {
        assert_eq!(at("plot.png"), Ok("plot.png".to_owned()));
        assert_eq!(at("./out/plot.png"), Ok("out/plot.png".to_owned()));
        assert_eq!(at("my%20plot.png"), Ok("my plot.png".to_owned()));
        assert_eq!(at("100%.png"), Ok("100%.png".to_owned()));
        assert_eq!(at("at 10:30.png"), Ok("at 10:30.png".to_owned()));
    }

    #[cfg(unix)]
    #[test]
    fn a_whole_path_counts_when_it_leads_into_the_folder() {
        assert_eq!(at("/home/me/project/a.png"), Ok("a.png".to_owned()));
        assert_eq!(at("file:///home/me/project/a.png"), Ok("a.png".to_owned()));
        assert_eq!(
            at("file://localhost/home/me/project/a%20b.png"),
            Ok("a b.png".to_owned())
        );
        let outside = Err(NotShown::Refused(WhyLeftOut::OutOfReach));
        assert_eq!(at("/home/me/other/a.png"), outside);
        assert_eq!(at("/home/me/project2/a.png"), outside);
        assert_eq!(at("file:///etc/a.png"), outside);
        assert_eq!(at("/home/me/project"), Err(NotShown::Missing));
    }

    #[test]
    fn a_way_out_of_the_folder_is_refused() {
        let outside = Err(NotShown::Refused(WhyLeftOut::OutOfReach));
        assert_eq!(at("../a.png"), outside);
        assert_eq!(at("sub/../../a.png"), outside);
        assert_eq!(at("%2e%2e/a.png"), outside);
        assert_eq!(at("sub%2f..%2f..%2fa.png"), outside);
    }

    #[test]
    fn an_address_is_never_a_file() {
        for name in [
            "https://example.com/a.png",
            "HTTP://example.com/a.png",
            "//example.com/a.png",
            "data:image/png;base64,AAAA",
            "file://server/share/a.png",
            "ftp:a.png",
        ] {
            assert_eq!(at(name), Err(NotShown::Address), "{name}");
        }
        assert_eq!(at(""), Err(NotShown::Missing));
    }
}
