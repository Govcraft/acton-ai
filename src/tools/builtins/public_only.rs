//! Keeps a tool's requests on the public internet.
//!
//! `web_fetch` opens addresses a model chose, and a model can be talked
//! into choosing one by a page it read. A server on this machine or on the
//! private network trusts whoever can reach it, so such a request must not
//! arrive there.
//!
//! The decision is made on addresses, not on how a host is written:
//!
//! - A host written as an address is judged before anything is sent.
//! - A host written as a name is judged where the connection is made. The
//!   client's own lookup goes through [`PublicOnly`], which hands on only
//!   public addresses, so there is no second lookup that could answer
//!   differently from the one that was checked.
//! - Every redirect is judged the same two ways.
//!
//! Behind a proxy the proxy looks names up, and this machine never learns
//! the address. Then only the first check is left: addresses and
//! `localhost` names are refused here, and what a name leads to is up to
//! the proxy.

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use url::{Host, Url};

/// A request that was stopped because it led somewhere that is not public.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct NotPublic {
    host: String,
}

impl fmt::Display for NotPublic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The address a name led to is left out: a model that was talked
        // into asking has no business learning the private network's.
        write!(
            f,
            "cannot fetch from localhost or private IP addresses, and {} leads to one. Only \
             public addresses can be fetched, so trying again or using another name for the \
             same server will not help.",
            self.host
        )
    }
}

impl std::error::Error for NotPublic {}

impl NotPublic {
    /// The refusal behind a failed request, if that is why it failed.
    pub(super) fn behind(error: &reqwest::Error) -> Option<&Self> {
        let mut cause = std::error::Error::source(error);
        while let Some(error) = cause {
            if let Some(refused) = error.downcast_ref::<Self>() {
                return Some(refused);
            }
            cause = error.source();
        }
        None
    }
}

/// The rule, and what it needs to know: where names are looked up, and
/// which names are the proxy's.
#[derive(Clone)]
pub(super) struct PublicOnly {
    lookup: Arc<dyn Resolve>,
    judge: fn(IpAddr) -> bool,
    /// The configured proxies' own names. The client looks these up to
    /// reach the proxy, which is usually on the private network. A URL
    /// that names one is refused, so the exception serves nothing else.
    proxies: Vec<String>,
}

impl fmt::Debug for PublicOnly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublicOnly")
            .field("proxies", &self.proxies)
            .finish_non_exhaustive()
    }
}

impl PublicOnly {
    /// The rule with the system's lookup and the environment's proxies.
    pub(super) fn new() -> Self {
        // The variables reqwest reads its proxies from.
        let proxies = [
            "ALL_PROXY",
            "all_proxy",
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
        ]
        .into_iter()
        .filter_map(|variable| std::env::var(variable).ok())
        .filter_map(|proxy| proxy_name(&proxy))
        .collect();
        Self {
            lookup: Arc::new(SystemLookup),
            judge: is_public,
            proxies,
        }
    }

    /// Makes a client keep to the rule: in its lookups and its redirects.
    pub(super) fn applied_to(&self, client: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
        let rule = self.clone();
        client
            .dns_resolver(Arc::new(self.clone()))
            .redirect(redirect::Policy::custom(move |attempt| {
                match rule.check(attempt.url()) {
                    Ok(()) => redirect::Policy::default().redirect(attempt),
                    Err(refused) => attempt.error(refused),
                }
            }))
    }

    /// Judges what a URL says of its host. A name passes unless it is
    /// `localhost` or a proxy's; where it leads is judged on connecting.
    ///
    /// `Url` has already read every spelling of an IPv4 address, such as
    /// `127.1` and `0x7f000001`, as the address it is.
    pub(super) fn check(&self, url: &Url) -> Result<(), NotPublic> {
        let passes = match url.host() {
            Some(Host::Ipv4(address)) => (self.judge)(address.into()),
            Some(Host::Ipv6(address)) => (self.judge)(address.into()),
            Some(Host::Domain(name)) => {
                let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
                name != "localhost"
                    && !name.ends_with(".localhost")
                    && !self.proxies.contains(&name)
            }
            None => false,
        };
        if passes {
            Ok(())
        } else {
            Err(NotPublic {
                host: url.host_str().unwrap_or("this URL").to_string(),
            })
        }
    }
}

impl Resolve for PublicOnly {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        let found = self.lookup.resolve(name);
        if self.proxies.contains(&host.to_ascii_lowercase()) {
            return found;
        }
        let judge = self.judge;
        Box::pin(async move {
            let mut public = found
                .await?
                .filter(move |address| judge(address.ip()))
                .peekable();
            // A name with no address at all is a failed lookup, and the
            // system's lookup reports that as an error of its own.
            if public.peek().is_none() {
                return Err(NotPublic { host }.into());
            }
            Ok(Box::new(public) as Addrs)
        })
    }
}

/// The system's own lookup, which is what reqwest uses by itself.
struct SystemLookup;

impl Resolve for SystemLookup {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            // Port 0 is replaced by the URL's.
            let found: Vec<_> = tokio::net::lookup_host((name.as_str(), 0)).await?.collect();
            Ok(Box::new(found.into_iter()) as Addrs)
        })
    }
}

/// The name in a proxy variable's value. `None` for an address, which is
/// never looked up.
fn proxy_name(proxy: &str) -> Option<String> {
    let proxy = proxy.trim();
    let url = if proxy.contains("://") {
        Url::parse(proxy)
    } else {
        Url::parse(&format!("http://{proxy}"))
    };
    match url.ok()?.host()? {
        Host::Domain(name) => Some(name.to_ascii_lowercase()),
        _ => None,
    }
}

/// Whether an address is on the public internet, after IANA's registries of
/// special-purpose addresses.
fn is_public(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => is_public_v4(address),
        IpAddr::V6(address) => is_public_v6(address),
    }
}

fn is_public_v4(address: Ipv4Addr) -> bool {
    let [a, b, c, _] = address.octets();
    !matches!(
        (a, b, c),
        (0, ..)                     // this network; 0.0.0.0 reaches this machine
            | (10, ..)              // private
            | (100, 64..=127, _)    // shared by a carrier's customers
            | (127, ..)             // loopback
            | (169, 254, _)         // link-local, and a cloud's metadata server
            | (172, 16..=31, _)     // private
            | (192, 0, 0 | 2)       // protocol assignments, documentation
            | (192, 168, _)         // private
            | (198, 18..=19, _)     // benchmarking
            | (198, 51, 100)        // documentation
            | (203, 0, 113)         // documentation
            | (224..=255, ..) // multicast, reserved, broadcast
    )
}

fn is_public_v6(address: Ipv6Addr) -> bool {
    let [a, b, c, d, e, f, g, h] = address.segments();
    let v4 = |high: u16, low: u16| {
        let ([a, b], [c, d]) = (high.to_be_bytes(), low.to_be_bytes());
        is_public_v4(Ipv4Addr::new(a, b, c, d))
    };
    match (a, b) {
        // An IPv4 address in IPv6 form is what it holds: mapped, or
        // translated by a network that has only IPv6.
        (0, 0) if (c, d, e, f) == (0, 0, 0, 0xffff) => v4(g, h),
        (0x64, 0xff9b) if (c, d, e, f) == (0, 0, 0, 0) => v4(g, h),
        (0x2002, _) => v4(b, c),
        // Protocol assignments, with Teredo among them; documentation.
        (0x2001, 0..=0x1ff | 0xdb8) => false,
        (0x3fff, 0..=0xfff) => false,
        // Every public address is in 2000::/3. Loopback, unique-local,
        // link-local and multicast addresses are outside it.
        _ => (0x2000..=0x3fff).contains(&a),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use axum::http::{header, StatusCode, Uri};
    use axum::response::IntoResponse;
    use std::net::SocketAddr;
    use std::sync::Mutex;

    /// Looks every name up in a list, so that no test asks a real server.
    struct Listed(Vec<(&'static str, Vec<IpAddr>)>);

    impl Resolve for Listed {
        fn resolve(&self, name: Name) -> Resolving {
            let found = self
                .0
                .iter()
                .find(|(listed, _)| *listed == name.as_str())
                .map(|(_, addresses)| addresses.clone());
            Box::pin(async move {
                let found = found.ok_or("no such name")?;
                Ok(Box::new(found.into_iter().map(|ip| SocketAddr::new(ip, 0))) as Addrs)
            })
        }
    }

    fn ip(text: &str) -> IpAddr {
        text.parse().expect("an address")
    }

    /// The rule with a list of names in place of the system's lookup.
    pub(in crate::tools::builtins) fn rule(names: Vec<(&'static str, Vec<IpAddr>)>) -> PublicOnly {
        PublicOnly {
            lookup: Arc::new(Listed(names)),
            judge: is_public,
            proxies: Vec::new(),
        }
    }

    /// For a test that needs a server it may reach: 127.0.0.1 counts as
    /// public, and every other address is judged as always.
    fn stand_in_is_public(address: IpAddr) -> bool {
        address == ip("127.0.0.1") || is_public(address)
    }

    fn client(rule: &PublicOnly) -> reqwest::Client {
        rule.applied_to(reqwest::Client::builder().no_proxy())
            .build()
            .expect("a client")
    }

    type Asked = Arc<Mutex<Vec<String>>>;

    /// A server on 127.0.0.1. `/to?URL` redirects to URL; anything else is
    /// answered with "a page".
    async fn server() -> (u16, Asked) {
        let asked = Asked::default();
        let record = Arc::clone(&asked);
        let app = axum::Router::new().fallback(move |uri: Uri| {
            record.lock().expect("the record").push(uri.to_string());
            async move {
                match (uri.path(), uri.query()) {
                    ("/to", Some(to)) => {
                        (StatusCode::FOUND, [(header::LOCATION, to.to_string())]).into_response()
                    }
                    _ => "a page".into_response(),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let port = listener.local_addr().expect("the port").port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, asked)
    }

    fn asked(asked: &Asked) -> Vec<String> {
        asked.lock().expect("the record").clone()
    }

    #[test]
    fn an_address_is_public_or_it_is_not() {
        for private in [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "100.127.255.255",
            "127.0.0.1",
            "127.8.8.8",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.0.1",
            "192.168.1.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::127.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b:1::1",
            "2001::1",
            "2001:db8::1",
            "2002:7f00:1::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
        ] {
            assert!(!is_public(ip(private)), "{private}");
        }
        for public in [
            "1.1.1.1",
            "100.63.255.255",
            "100.128.0.1",
            "172.15.0.1",
            "172.32.0.1",
            "172.200.1.1",
            "192.0.1.1",
            "198.20.0.1",
            "223.255.255.255",
            "::ffff:1.1.1.1",
            "64:ff9b::101:101",
            "2002:101:101::1",
            "2001:4860:4860::8888",
            "2606:4700:4700::1111",
        ] {
            assert!(is_public(ip(public)), "{public}");
        }
    }

    #[test]
    fn a_url_is_judged_by_its_address_however_it_is_written() {
        let rule = rule(Vec::new());
        let check = |url: &str| rule.check(&Url::parse(url).expect("a URL"));

        for refused in [
            "http://localhost/",
            "http://LOCALHOST./",
            "http://notes.localhost:8080/",
            "http://127.1/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
            "http://0/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://169.254.169.254/latest/meta-data/",
        ] {
            let said = check(refused).expect_err(refused).to_string();
            assert!(said.contains("localhost or private"), "{said}");
        }
        for passed in [
            "http://172.200.1.1/",
            "https://10.example.com/",
            "https://192.168.example.com/",
            "https://localhost.example.com/",
            "http://[2606:4700:4700::1111]/",
        ] {
            assert_eq!(check(passed), Ok(()), "{passed}");
        }
    }

    /// The gap this closes: a name that passes every look at its text and
    /// leads to this machine.
    #[tokio::test]
    async fn a_name_that_leads_to_this_machine_is_refused_and_nothing_is_sent() {
        let (port, record) = server().await;
        let rule = rule(vec![("innocent.example", vec![ip("127.0.0.1"), ip("::1")])]);

        let error = client(&rule)
            .get(format!("http://innocent.example:{port}/"))
            .send()
            .await
            .expect_err("a refusal");

        let refused = NotPublic::behind(&error).expect("the reason");
        assert_eq!(refused.host, "innocent.example");
        // Where it led is not said.
        assert!(!refused.to_string().contains("127.0.0.1"), "{refused}");
        assert!(asked(&record).is_empty());
    }

    #[tokio::test]
    async fn only_the_public_addresses_of_a_name_are_connected_to() {
        let rule = rule(vec![(
            "both.example",
            vec![ip("10.0.0.1"), ip("1.1.1.1"), ip("fd00::1")],
        )]);

        let found: Vec<IpAddr> = rule
            .resolve("both.example".parse().expect("a name"))
            .await
            .expect("an address")
            .map(|address| address.ip())
            .collect();

        assert_eq!(found, [ip("1.1.1.1")]);
    }

    #[tokio::test]
    async fn a_failed_lookup_is_not_called_a_private_address() {
        let error = client(&rule(Vec::new()))
            .get("http://nowhere.example/")
            .send()
            .await
            .expect_err("no such name");
        assert!(NotPublic::behind(&error).is_none(), "{error:?}");
    }

    #[tokio::test]
    async fn every_redirect_is_judged_like_the_first_address() {
        let (port, record) = server().await;
        let mut rule = rule(vec![
            ("site.example", vec![ip("127.0.0.1")]),
            ("inside.example", vec![ip("10.0.0.1")]),
        ]);
        rule.judge = stand_in_is_public;
        let client = client(&rule);
        let site = format!("http://site.example:{port}");

        // One that stays public is followed.
        let page = client
            .get(format!("{site}/to?{site}/page"))
            .send()
            .await
            .expect("a page");
        assert_eq!(page.url().path(), "/page");

        // By address, by name, by `localhost`, and on the second hop.
        for (to, host) in [
            ("http://169.254.169.254/".to_string(), "169.254.169.254"),
            ("http://inside.example/".to_string(), "inside.example"),
            (format!("http://x.localhost:{port}/"), "x.localhost"),
            (format!("{site}/to?http://[::1]:{port}/"), "[::1]"),
        ] {
            let error = client
                .get(format!("{site}/to?{to}"))
                .send()
                .await
                .expect_err(&to);
            assert_eq!(NotPublic::behind(&error).expect("the reason").host, host);
        }
        assert!(
            asked(&record)
                .iter()
                .all(|path| path.starts_with("/to") || path == "/page"),
            "{record:?}"
        );
    }

    /// The proxy is on the private network and is reached all the same. A
    /// name is the proxy's to look up; an address is still refused here,
    /// and so is the proxy itself.
    #[tokio::test]
    async fn behind_a_proxy_the_proxy_is_reached_and_addresses_are_still_judged() {
        let (port, record) = server().await;
        let mut rule = rule(vec![("proxy.corp", vec![ip("127.0.0.1")])]);
        rule.proxies = vec!["proxy.corp".to_string()];
        let client = rule
            .applied_to(
                reqwest::Client::builder().no_proxy().proxy(
                    reqwest::Proxy::all(format!("http://proxy.corp:{port}")).expect("a proxy"),
                ),
            )
            .build()
            .expect("a client");

        client
            .get("http://anything.example/page")
            .send()
            .await
            .expect("the proxy's answer");
        assert_eq!(asked(&record), ["http://anything.example/page"]);

        for refused in ["http://10.0.0.1/", "http://proxy.corp:3128/"] {
            assert!(rule.check(&Url::parse(refused).expect("a URL")).is_err());
        }
    }

    #[test]
    fn a_proxy_variable_gives_the_proxys_name() {
        let name = |proxy: &str| proxy_name(proxy);
        assert_eq!(
            name("http://Proxy.corp:3128").as_deref(),
            Some("proxy.corp")
        );
        assert_eq!(name("proxy.corp:3128").as_deref(), Some("proxy.corp"));
        assert_eq!(
            name("http://me:pw@proxy.corp").as_deref(),
            Some("proxy.corp")
        );
        assert_eq!(name("http://127.0.0.1:3128"), None);
        assert_eq!(name(""), None);
    }
}
