//! Verify Acton-AI entries using the shared chain rules.

use crate::audit::entry::AuditEntry;
use crate::types::TrailId;
pub use acton_audit::{ChainBreak, ChainBreakKind, ChainHead};

impl acton_audit::ChainEntry for AuditEntry {
    fn sequence(&self) -> u64 {
        self.sequence
    }
    fn prev_hash(&self) -> &str {
        &self.prev_hash
    }
    fn hash(&self) -> &str {
        &self.hash
    }
    fn trail_id(&self) -> Option<&TrailId> {
        self.trail_id.as_ref()
    }
    fn recompute_hash(&self) -> String {
        AuditEntry::recompute_hash(self)
    }
}

/// Verify one entry against an existing head.
///
/// # Errors
///
/// Returns the first failed integrity check, annotated with the supplied line number.
pub fn verify_next(
    head: &ChainHead,
    entry: &AuditEntry,
    line: usize,
) -> Result<ChainHead, ChainBreak> {
    acton_audit::verify_next(head, entry, line)
}

/// Verify a trail from genesis. Compare the result to a trusted head to detect truncation.
///
/// # Errors
///
/// Returns the first broken link.
pub fn verify_chain(entries: &[AuditEntry]) -> Result<ChainHead, ChainBreak> {
    acton_audit::verify_chain(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::entry::{AuditDecision, AuditOutcome, InvocationRecord, GENESIS_HASH};
    use crate::policy::Decider;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;

    fn record(index: u64) -> InvocationRecord {
        InvocationRecord {
            timestamp: format!("2026-08-19T12:00:0{index}Z"),
            correlation_id: CorrelationId::new(),
            conversation_id: None,
            user: None,
            turn_id: TurnId::new(),
            tool_call_id: format!("toolu_{index}"),
            tool_name: format!("tool_{index}"),
            arguments: json!({"index": index}),
            outcome: AuditOutcome::Success {
                summary: "ok".to_string(),
            },
            decision: AuditDecision::approved(Decider::NoPolicy),
            duration_ms: index,
            response_size_bytes: Some(4),
            resumed: false,
            agent: None,
            delegated_by: None,
        }
    }

    /// Builds an intact chain of `count` legacy (unidentified) entries.
    fn chain(count: u64) -> Vec<AuditEntry> {
        chain_under(count, &[])
    }

    /// Builds an intact chain of `count` entries, where entry `i` (1-based)
    /// carries `trails[i - 1]` — `None` past the end of the slice.
    fn chain_under(count: u64, trails: &[Option<&TrailId>]) -> Vec<AuditEntry> {
        let mut prev = GENESIS_HASH.to_string();
        let mut entries = Vec::new();
        for index in 1..=count {
            let trail = trails.get(index as usize - 1).copied().flatten();
            let entry = AuditEntry::seal(record(index), index, &prev, trail);
            prev.clone_from(&entry.hash);
            entries.push(entry);
        }
        entries
    }

    #[test]
    fn an_empty_chain_verifies_to_the_genesis_head() {
        let head = verify_chain(&[]).expect("an empty chain is intact");
        assert_eq!(head, ChainHead::empty());
        assert!(head.is_empty());
        assert_eq!(head.trail_id, None);
    }

    #[test]
    fn an_intact_chain_verifies() {
        let entries = chain(5);
        let head = verify_chain(&entries).expect("an untouched chain must verify");

        assert_eq!(head.entries, 5);
        assert_eq!(head.sequence, 5);
        assert_eq!(head.hash, entries[4].hash);
        assert!(!head.is_empty());
        assert_eq!(head.trail_id, None, "a legacy chain has no identity");
    }

    #[test]
    fn the_first_entry_links_to_the_genesis_hash() {
        let entries = chain(1);
        assert_eq!(entries[0].prev_hash, GENESIS_HASH);
        assert!(verify_chain(&entries).is_ok());
    }

    #[test]
    fn a_tampered_middle_entry_is_reported_at_that_entry() {
        let mut entries = chain(5);
        entries[2].arguments = Some(json!({"index": "tampered"}));

        let broken = verify_chain(&entries).expect_err("an edited entry must break the chain");

        assert_eq!(broken.line, 3, "the third line is the edited one");
        assert_eq!(broken.sequence, 3);
        assert!(
            matches!(broken.kind, ChainBreakKind::HashMismatch { .. }),
            "an edit is a hash mismatch, got {:?}",
            broken.kind
        );
    }

    #[test]
    fn rewriting_an_entry_and_its_own_hash_still_breaks_the_next_link() {
        // The thorough forger: edit the entry, then reseal it so it hashes to
        // itself. The chain still breaks, because the *next* entry was
        // computed from the old hash. This is the property the chain buys.
        let mut entries = chain(5);
        let resealed = AuditEntry::seal(
            InvocationRecord {
                arguments: json!({"index": "tampered"}),
                ..record(3)
            },
            3,
            &entries[1].hash,
            None,
        );
        entries[2] = resealed;

        let broken = verify_chain(&entries).expect_err("a resealed entry must still be caught");

        assert_eq!(broken.line, 4, "the break surfaces at the following entry");
        assert!(
            matches!(broken.kind, ChainBreakKind::PrevHashMismatch { .. }),
            "got {:?}",
            broken.kind
        );
    }

    #[test]
    fn a_removed_entry_is_reported_as_a_sequence_gap() {
        let mut entries = chain(5);
        entries.remove(2);

        let broken = verify_chain(&entries).expect_err("a removed entry must break the chain");

        assert_eq!(broken.line, 3);
        assert_eq!(
            broken.kind,
            ChainBreakKind::SequenceGap {
                expected: 3,
                found: 4
            }
        );
    }

    #[test]
    fn reordered_entries_break_the_chain() {
        let mut entries = chain(5);
        entries.swap(1, 3);

        let broken = verify_chain(&entries).expect_err("reordering must break the chain");
        assert_eq!(broken.line, 2);
    }

    #[test]
    fn a_truncated_tail_still_verifies_but_moves_the_head() {
        // Documented, deliberate limitation: only the head reveals truncation.
        let full = chain(5);
        let truncated = &full[..3];

        let head = verify_chain(truncated).expect("a truncated prefix is internally consistent");

        assert_eq!(head.entries, 3);
        assert_ne!(
            head.hash, full[4].hash,
            "the head is what reveals the truncation"
        );
    }

    #[test]
    fn only_the_first_break_is_reported() {
        let mut entries = chain(5);
        entries[1].tool_name = Some("edited".to_string());
        entries[3].tool_name = Some("also_edited".to_string());

        let broken = verify_chain(&entries).expect_err("the chain is broken");
        assert_eq!(broken.line, 2, "the earliest break is the one reported");
    }

    #[test]
    fn verifying_one_step_at_a_time_reaches_the_same_head_as_the_walk() {
        let trail = TrailId::new();
        let entries = chain_under(4, &[Some(&trail); 4]);

        let mut head = ChainHead::empty();
        for (index, entry) in entries.iter().enumerate() {
            head = verify_next(&head, entry, index + 1).expect("each link holds");
            assert_eq!(head.sequence, entry.sequence);
            assert_eq!(head.entries, entry.sequence);
            assert_eq!(head.trail_id.as_ref(), Some(&trail));
        }

        assert_eq!(head, verify_chain(&entries).unwrap());
    }

    #[test]
    fn an_identified_chain_reports_its_trail_in_the_head() {
        let trail = TrailId::new();
        let entries = chain_under(3, &[Some(&trail); 3]);

        let head = verify_chain(&entries).expect("an identified chain verifies");
        assert_eq!(head.trail_id, Some(trail));
    }

    #[test]
    fn a_legacy_prefix_followed_by_identified_entries_verifies() {
        // A trail written before identities existed, appended to by a build
        // that has one: the chain takes on the identity where it first
        // appears and keeps verifying.
        let trail = TrailId::new();
        let entries = chain_under(4, &[None, None, Some(&trail), Some(&trail)]);

        let head = verify_chain(&entries).expect("gaining an identity is allowed once");
        assert_eq!(head.trail_id, Some(trail));
        assert_eq!(head.entries, 4);
    }

    #[test]
    fn an_identified_chain_cannot_lose_its_identity() {
        let trail = TrailId::new();
        let entries = chain_under(3, &[Some(&trail), Some(&trail), None]);

        let broken =
            verify_chain(&entries).expect_err("dropping the identity must break the chain");

        assert_eq!(broken.line, 3);
        assert_eq!(
            broken.kind,
            ChainBreakKind::TrailMismatch {
                expected: Some(trail.to_string()),
                found: None,
            }
        );
        assert!(broken.to_string().contains("unidentified"), "{broken}");
    }

    #[test]
    fn two_different_identities_break_the_chain() {
        let ours = TrailId::new();
        let theirs = TrailId::new();
        let entries = chain_under(3, &[Some(&ours), Some(&ours), Some(&theirs)]);

        let broken = verify_chain(&entries).expect_err("a second identity must break the chain");

        assert_eq!(broken.line, 3);
        assert_eq!(
            broken.kind,
            ChainBreakKind::TrailMismatch {
                expected: Some(ours.to_string()),
                found: Some(theirs.to_string()),
            }
        );
        let text = broken.to_string();
        assert!(text.contains(&ours.to_string()), "{text}");
        assert!(text.contains(&theirs.to_string()), "{text}");
    }

    #[test]
    fn relabelling_a_whole_trail_is_caught_at_the_first_entry() {
        // The forger who rewrites every entry's trail_id to pass one trail's
        // evidence off as another's: the identity is in the hash, so the very
        // first entry no longer hashes to itself.
        let mut entries = chain_under(3, &[Some(&TrailId::new()); 3]);
        let other = TrailId::new();
        for entry in &mut entries {
            entry.trail_id = Some(other.clone());
        }

        let broken = verify_chain(&entries).expect_err("a relabelled trail must not verify");
        assert_eq!(broken.line, 1);
        assert!(matches!(broken.kind, ChainBreakKind::HashMismatch { .. }));
    }

    #[test]
    fn the_head_serializes_without_an_absent_identity() {
        // Consumers reading the head as JSON — the CLI report, an embedder's
        // status endpoint — see the same shape they did before identities.
        let json = serde_json::to_value(ChainHead::empty()).unwrap();
        assert!(json.get("trail_id").is_none(), "{json}");

        let trail = TrailId::new();
        let head = ChainHead {
            trail_id: Some(trail.clone()),
            ..ChainHead::empty()
        };
        let json = serde_json::to_value(&head).unwrap();
        assert_eq!(json["trail_id"], json!(trail.to_string()));
        assert_eq!(serde_json::from_value::<ChainHead>(json).unwrap(), head);
    }
}
