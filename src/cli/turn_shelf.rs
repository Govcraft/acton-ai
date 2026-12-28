//! What the chat says when older turn records were removed to make room.
//!
//! Removing them is the library's: see [`crate::record::TurnRecords`].

/// What the records of every chat's turns may take together, in MiB, when
/// the config does not say.
pub(crate) const DEFAULT_LIMIT_MB: u64 = crate::record::DEFAULT_RECORDS_LIMIT_MB;

const MIB: u64 = 1024 * 1024;

/// What a person is told when `removed` records of `bytes` bytes went.
pub(crate) fn said(removed: usize, bytes: u64, limit_mb: u64) -> Option<String> {
    said_of("turn", removed, bytes, limit_mb)
}

/// The same for the records of runs that `/again` made.
pub(crate) fn said_of_runs(removed: usize, bytes: u64, limit_mb: u64) -> Option<String> {
    said_of("run", removed, bytes, limit_mb)
}

fn said_of(what: &str, removed: usize, bytes: u64, limit_mb: u64) -> Option<String> {
    let records = match removed {
        0 => return None,
        1 => format!("1 older {what} record"),
        n => format!("{n} older {what} records"),
    };
    Some(format!(
        "Removed {records}, {}, to keep the records under {limit_mb} MB (record_chat_max_mb).",
        megabytes(bytes),
    ))
}

/// A size as a person reads it: `48 MB`, or `0.2 MB` for less than one.
pub(super) fn megabytes(bytes: u64) -> String {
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
        assert_eq!(said(0, 0, 1024), None);
        assert_eq!(
            said(1, 200 * 1024, 1024).as_deref(),
            Some("Removed 1 older turn record, 0.2 MB, to keep the records under 1024 MB (record_chat_max_mb).")
        );
        assert_eq!(
            said(12, 48 * MIB + 10, 64).as_deref(),
            Some("Removed 12 older turn records, 48 MB, to keep the records under 64 MB (record_chat_max_mb).")
        );
        assert_eq!(
            said_of_runs(2, 3 * MIB, 64).as_deref(),
            Some("Removed 2 older run records, 3 MB, to keep the records under 64 MB (record_chat_max_mb).")
        );
        assert_eq!(megabytes(1), "0.1 MB");
    }
}
