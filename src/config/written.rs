//! A setting's name as a person writes it in the configuration file.

/// The key of a setting as it is written in a TOML file: its steps, joined
/// with dots, and in quotes where TOML needs them.
///
/// A provider's or a model's name can hold a slash, a dot or a quote. Joined
/// as they are, the steps of such a key name another setting, or are no key
/// at all. Use this for a key you tell a person to write, such as
/// [`ActonAIError::cap_setting`](crate::error::ActonAIError::cap_setting).
///
/// ```rust
/// use acton_ai::config::written_key;
///
/// assert_eq!(written_key(&["budget", "total_usd"]), "budget.total_usd");
/// assert_eq!(
///     written_key(&["providers", "a", "models", "qwen3.5:9b", "pricing"]),
///     r#"providers.a.models."qwen3.5:9b".pricing"#,
/// );
/// ```
#[must_use]
pub fn written_key<S: AsRef<str>>(steps: &[S]) -> String {
    let steps = steps
        .iter()
        .map(|step| toml_edit::Key::new(step.as_ref()).to_string());
    steps.collect::<Vec<_>>().join(".")
}

#[cfg(test)]
mod tests {
    use super::written_key;

    /// Whatever a name holds, the line a person pastes names that setting.
    #[test]
    fn a_written_key_reads_back_as_its_steps() {
        for name in [
            "plain",
            "a/b",
            "x.1",
            "with space",
            "it's",
            r#"say "hi""#,
            r#"both ' and ""#,
            r"back\slash",
            r"C:\new\u0041",
            "two\nlines",
            "bell\u{7}",
            "é",
            "",
            "#no comment",
            "]",
        ] {
            let header = format!(
                "[{}]\nhere = 1\n",
                written_key(&["providers", name, "pricing"])
            );
            let table: toml::Table = header
                .parse()
                .unwrap_or_else(|why| panic!("{name:?}: {header} {why}"));
            assert_eq!(
                table["providers"][name]["pricing"]["here"].as_integer(),
                Some(1),
                "{header}"
            );
            assert_eq!(
                header.lines().count(),
                2,
                "one line for the table: {header}"
            );
        }
    }
}
