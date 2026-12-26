//! The three cryptographic operations sign-in needs, from the library the
//! TLS stack already links.
//!
//! A build uses ring (`tls-ring`) or AWS-LC in FIPS mode (`fips`) for every
//! TLS connection. Checking an ID token's signature with anything else
//! would put a second crypto library in a build that exists to claim it
//! uses one. So the random values, the SHA-256 of the PKCE verifier and the
//! RS256 check all go through rustls's provider for that library.

use rustls::crypto::CryptoProvider;
use rustls::{SignatureScheme, SupportedCipherSuite};

/// The provider this build's TLS uses.
fn provider() -> CryptoProvider {
    #[cfg(feature = "fips")]
    {
        rustls::crypto::default_fips_provider()
    }
    // rustls marks the ring provider deprecated because it has no
    // post-quantum key exchange. That concerns TLS handshakes. Here it is
    // the source of a digest, a signature check and random bytes, and it is
    // the library a `tls-ring` build already uses for its connections.
    #[cfg(not(feature = "fips"))]
    #[allow(deprecated)]
    {
        rustls::crypto::ring::default_provider()
    }
}

/// `N` bytes from the system's secure random source.
///
/// `None` when the source fails, which a caller must treat as "cannot sign
/// in now": a guessable state or verifier is worse than none.
pub(crate) fn random_bytes<const N: usize>() -> Option<[u8; N]> {
    let mut bytes = [0_u8; N];
    provider().secure_random.fill(&mut bytes).ok()?;
    Some(bytes)
}

/// The SHA-256 digest of `data`.
pub(crate) fn sha256(data: &[u8]) -> Option<Vec<u8>> {
    provider()
        .cipher_suites
        .iter()
        .map(|suite| match suite {
            SupportedCipherSuite::Tls12(suite) => suite.common.hash_provider,
            SupportedCipherSuite::Tls13(suite) => suite.common.hash_provider,
        })
        .find(|hash| hash.algorithm() == rustls::crypto::hash::HashAlgorithm::SHA256)
        .map(|hash| hash.hash(data).as_ref().to_vec())
}

/// Whether `signature` is the RS256 signature of `message` by the RSA key
/// with modulus `n` and exponent `e`, both big-endian.
pub(crate) fn rs256_is_valid(n: &[u8], e: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let key = rsa_public_key_der(n, e);
    provider()
        .signature_verification_algorithms
        .mapping
        .iter()
        .filter(|(scheme, _)| *scheme == SignatureScheme::RSA_PKCS1_SHA256)
        .flat_map(|(_, algorithms)| algorithms.iter())
        .any(|algorithm| algorithm.verify_signature(&key, message, signature).is_ok())
}

/// The DER `RSAPublicKey` (a sequence of the two integers), which is the
/// form a signature check takes the key in.
fn rsa_public_key_der(n: &[u8], e: &[u8]) -> Vec<u8> {
    let mut body = der_integer(n);
    body.extend(der_integer(e));
    der(0x30, &body)
}

/// An unsigned big-endian number as a DER integer: no leading zeros, and
/// one zero byte in front when the top bit is set.
fn der_integer(bytes: &[u8]) -> Vec<u8> {
    let first = bytes
        .iter()
        .position(|&byte| byte != 0)
        .unwrap_or(bytes.len());
    let mut value = bytes[first..].to_vec();
    if value.first().is_none_or(|&byte| byte & 0x80 != 0) {
        value.insert(0, 0);
    }
    der(0x02, &value)
}

fn der(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    let length = content.len();
    if length < 0x80 {
        out.push(length as u8);
    } else {
        let bytes = length.to_be_bytes();
        let significant = &bytes[bytes.iter().position(|&b| b != 0).unwrap_or(0)..];
        out.push(0x80 | significant.len() as u8);
        out.extend_from_slice(significant);
    }
    out.extend_from_slice(content);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_the_published_vector() {
        let digest = sha256(b"abc").expect("a SHA-256 implementation");
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn random_values_differ() {
        let one: [u8; 32] = random_bytes().expect("random bytes");
        let two: [u8; 32] = random_bytes().expect("random bytes");
        assert_ne!(one, two);
    }

    #[test]
    fn integers_are_encoded_as_der_wants_them() {
        assert_eq!(
            der_integer(&[0x01, 0x00, 0x01]),
            [0x02, 0x03, 0x01, 0x00, 0x01]
        );
        assert_eq!(der_integer(&[0x00, 0x80]), [0x02, 0x02, 0x00, 0x80]);
        assert_eq!(der_integer(&[]), [0x02, 0x01, 0x00]);
        let long = der(0x30, &[0_u8; 300]);
        assert_eq!(&long[..4], [0x30, 0x82, 0x01, 0x2c]);
    }
}
