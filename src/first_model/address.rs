//! The address of a model server, checked before it is used.

use std::fmt;

/// An address a model server can be asked at: one `http` or `https`
/// address that names a host and holds nothing secret.
///
/// It is safe to show and to write to a file. [`parse`](Self::parse)
/// refuses an address with a name, a password or a query in it, because
/// that is where a key would be.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ServerAddress(String);

/// Why a text is not a [`ServerAddress`].
///
/// None of them repeats the text, which may hold a key. A front end says
/// what is wrong in its own words.
///
/// Marked `#[non_exhaustive]`: match with a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AddressProblem {
    /// There is a space or a line break in it.
    Spaces,
    /// It reads as more than one address.
    SeveralAddresses,
    /// It is not an address.
    NotAnAddress,
    /// It starts with something other than `http://` or `https://`.
    Scheme,
    /// It names no host.
    NoHost,
    /// It holds a user name or a password, as in `http://name:password@host`.
    HoldsSignIn,
    /// It has a query or a fragment: the part after a `?` or a `#`.
    HoldsQuery,
}

impl fmt::Display for AddressProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Spaces => "the address has a space in it",
            Self::SeveralAddresses => "the text reads as more than one address",
            Self::NotAnAddress => "the text is not an address",
            Self::Scheme => "the address does not start with http:// or https://",
            Self::NoHost => "the address names no server",
            Self::HoldsSignIn => "the address holds a user name or a password",
            Self::HoldsQuery => "the address has a query or a fragment",
        })
    }
}

impl std::error::Error for AddressProblem {}

impl ServerAddress {
    /// Reads an address as a person typed it. Space around it and slashes
    /// at its end are dropped.
    ///
    /// # Errors
    ///
    /// The first [`AddressProblem`] found.
    ///
    /// # Example
    ///
    /// ```rust
    /// use acton_ai::first_model::{AddressProblem, ServerAddress};
    ///
    /// let address = ServerAddress::parse("http://localhost:8080/v1/")?;
    /// assert_eq!(address.as_str(), "http://localhost:8080/v1");
    ///
    /// let refused = ServerAddress::parse("http://me:secret@box.example/v1");
    /// assert_eq!(refused, Err(AddressProblem::HoldsSignIn));
    /// # Ok::<(), AddressProblem>(())
    /// ```
    pub fn parse(typed: &str) -> Result<Self, AddressProblem> {
        let typed = typed.trim().trim_end_matches('/');
        if typed.chars().any(char::is_whitespace) {
            return Err(AddressProblem::Spaces);
        }
        if typed.matches("://").count() > 1 {
            return Err(AddressProblem::SeveralAddresses);
        }
        let parsed = url::Url::parse(typed).map_err(|_| AddressProblem::NotAnAddress)?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(AddressProblem::Scheme);
        }
        if parsed.host_str().is_none_or(str::is_empty) {
            return Err(AddressProblem::NoHost);
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(AddressProblem::HoldsSignIn);
        }
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(AddressProblem::HoldsQuery);
        }
        Ok(Self(typed.to_owned()))
    }

    /// Where Ollama is when nothing says otherwise.
    #[must_use]
    pub fn usual_ollama() -> Self {
        Self("http://localhost:11434".to_owned())
    }

    /// Where the Ollama server on this machine is: `OLLAMA_HOST` as Ollama
    /// itself reads it. Its usual address when the variable is unset or
    /// holds no address that can be used.
    pub(super) fn ollama(host: Option<&str>) -> Self {
        let host = host
            .map(str::trim)
            .filter(|host| !host.is_empty())
            .unwrap_or("localhost");
        let (scheme, rest) = host.split_once("://").unwrap_or(("http", host));
        let rest = rest.trim_end_matches('/');
        // A server told to listen on every address is reached on this one,
        // and so is one given a port and no host.
        let every = ["0.0.0.0", "[::]"]
            .iter()
            .find_map(|every| rest.strip_prefix(every))
            .filter(|port| port.is_empty() || port.starts_with(':'));
        let rest = match every {
            Some(port) => format!("localhost{port}"),
            None if rest.is_empty() || rest.starts_with(':') => format!("localhost{rest}"),
            None => rest.to_owned(),
        };
        let has_port = rest
            .rsplit_once(':')
            .is_some_and(|(_, port)| port.parse::<u16>().is_ok());
        let address = if has_port {
            format!("{scheme}://{rest}")
        } else {
            format!("{scheme}://{rest}:11434")
        };
        Self::parse(&address).unwrap_or_else(|_| Self::usual_ollama())
    }

    /// The address as text, without a slash at its end.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ServerAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::str::FromStr for ServerAddress {
    type Err = AddressProblem;

    fn from_str(typed: &str) -> Result<Self, Self::Err> {
        Self::parse(typed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ollama(host: Option<&str>) -> String {
        ServerAddress::ollama(host).to_string()
    }

    #[test]
    fn the_local_server_is_found_where_ollama_itself_would_listen() {
        assert_eq!(ollama(None), "http://localhost:11434");
        assert_eq!(ollama(Some("")), "http://localhost:11434");
        assert_eq!(ollama(Some("127.0.0.1:11500")), "http://127.0.0.1:11500");
        assert_eq!(ollama(Some("0.0.0.0")), "http://localhost:11434");
        assert_eq!(ollama(Some("0.0.0.0:8000")), "http://localhost:8000");
        assert_eq!(ollama(Some(":11500")), "http://localhost:11500");
        assert_eq!(ollama(Some("[::]")), "http://localhost:11434");
        assert_eq!(ollama(Some("[::]:8000")), "http://localhost:8000");
        assert_eq!(ollama(Some("[::1]")), "http://[::1]:11434");
        assert_eq!(ollama(Some("[::1]:8000")), "http://[::1]:8000");
        assert_eq!(ollama(Some("http://")), "http://localhost:11434");
        assert_eq!(
            ollama(Some("https://box.example/")),
            "https://box.example:11434"
        );
    }

    #[test]
    fn a_variable_with_a_password_in_it_is_not_carried_on() {
        assert_eq!(
            ollama(Some("http://me:secret@box.example:11434")),
            "http://localhost:11434"
        );
        assert_eq!(ollama(Some("not a host")), "http://localhost:11434");
    }

    #[test]
    fn an_address_is_kept_as_typed_without_the_slash_at_its_end() {
        for (typed, kept) in [
            (
                " https://box.example/api/v1/ ",
                "https://box.example/api/v1",
            ),
            ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
        ] {
            assert_eq!(ServerAddress::parse(typed).unwrap().as_str(), kept);
        }
    }

    #[test]
    fn what_is_wrong_is_said_by_kind_and_never_by_repeating_the_text() {
        for (typed, problem) in [
            ("http://a b/v1", AddressProblem::Spaces),
            ("http://a/v1http://b/v1", AddressProblem::SeveralAddresses),
            ("localhost", AddressProblem::NotAnAddress),
            ("localhost:8080", AddressProblem::Scheme),
            ("ftp://box.example", AddressProblem::Scheme),
            ("http://", AddressProblem::NotAnAddress),
            ("http://hunter2@box.example/v1", AddressProblem::HoldsSignIn),
            (
                "http://me:hunter2@box.example/v1",
                AddressProblem::HoldsSignIn,
            ),
            (
                "https://box.example/v1?key=hunter2",
                AddressProblem::HoldsQuery,
            ),
            ("https://box.example/v1#hunter2", AddressProblem::HoldsQuery),
        ] {
            let refused = ServerAddress::parse(typed).unwrap_err();
            assert_eq!(refused, problem, "{typed}");
            assert!(!format!("{refused} {refused:?}").contains("hunter2"));
        }
    }
}
