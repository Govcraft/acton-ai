//! What the chat says when older turn records were removed to make room.
//!
//! Removing them is the library's: see [`crate::record::shelf`].

use crate::record::shelf::Tidied;

/// What the records of every chat's turns may take together, in MiB, when
/// the config does not say.
pub(crate) const DEFAULT_LIMIT_MB: u64 = crate::config::list::DEFAULT_RECORDS_LIMIT_MB;

const MIB: u64 = 1024 * 1024;

impl Tidied {
    /// What a person is told, when anything was removed.
    pub(crate) fn said(&self, limit_mb: u64) -> Option<String> {
        let records = match self.removed {
            0 => return None,
            1 => "1 older turn record".to_string(),
            n => format!("{n} older turn records"),
        };
        Some(format!(
            "Removed {records}, {}, to keep the records under {limit_mb} MB (record_chat_max_mb).",
            megabytes(self.bytes),
        ))
    }
}

/// A size as a person reads it: `48 MB`, or `0.2 MB` for less than one.
fn megabytes(bytes: u64) -> String {
    if bytes >= MIB {
        format!("{} MB", (bytes + MIB / 2) / MIB)
    } else {
        // Tenths, and never nothing for something.
        let tenths = (bytes.saturating_mul(10) + MIB / 2) / MIB;
        format!("0.{} MB", tenths.clamp(1, 9))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_removed_is_said_in_megabytes() {
        let none = Tidied::default();
        assert_eq!(none.said(1024), None);
        let one = Tidied {
            removed: 1,
            bytes: 200 * 1024,
        };
        assert_eq!(
            one.said(1024).as_deref(),
            Some("Removed 1 older turn record, 0.2 MB, to keep the records under 1024 MB (record_chat_max_mb).")
        );
        let many = Tidied {
            removed: 12,
            bytes: 48 * MIB + 10,
        };
        assert_eq!(
            many.said(64).as_deref(),
            Some("Removed 12 older turn records, 48 MB, to keep the records under 64 MB (record_chat_max_mb).")
        );
        assert_eq!(megabytes(1), "0.1 MB");
    }
}
