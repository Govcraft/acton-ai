//! What a Claude model's name says of it.
//!
//! What a model takes follows from its family and version, so a request can
//! be put in the form it accepts without asking the service first.

/// A Claude model, by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClaudeName<'a> {
    /// The name says nothing of a version, as an alias of one's own does.
    Unknown,
    /// `claude-3-7-sonnet` and older, which are named the other way round.
    Old,
    /// `claude-mythos-preview`.
    MythosPreview,
    /// A family, such as `opus`, and its major and minor version.
    Version(&'a str, (u32, u32)),
}

/// Reads a Claude model's name, which a cloud platform or a gateway may
/// have put something in front of.
pub(crate) fn claude_name(model: &str) -> ClaudeName<'_> {
    let Some((_, name)) = model.rsplit_once("claude-") else {
        return ClaudeName::Unknown;
    };
    let mut parts = name.split(['-', '.', '@', ':']);
    let family = parts.next().unwrap_or_default();
    if family.parse::<u32>().is_ok() {
        return ClaudeName::Old;
    }
    if name == "mythos-preview" {
        return ClaudeName::MythosPreview;
    }
    // A date is no part of the version.
    let mut number = || parts.next()?.parse::<u32>().ok().filter(|part| *part < 100);
    number().map_or(ClaudeName::Unknown, |major| {
        ClaudeName::Version(family, (major, number().unwrap_or(0)))
    })
}
