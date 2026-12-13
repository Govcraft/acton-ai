use acton_audit::{
    verify_chain, verify_next, ChainBreakKind, ChainHead, Entry, Redactor, SealError, TrailId,
};
use serde_json::json;

fn genesis() -> ChainHead {
    ChainHead::for_trail(TrailId::new())
}

#[test]
fn redacted_entries_survive_storage_and_verify_incrementally() {
    let head = genesis();
    let original = json!({"payload": [{"api_key": "keep-this-out", "answer": 0.34125}]});
    let first = Entry::seal(&head, Redactor::default().redact(&original)).unwrap();
    let after_first = verify_next(&head, &first, 1).unwrap();
    let second = Entry::seal(&after_first, json!({"done": true})).unwrap();
    let expected = verify_next(&after_first, &second, 2).unwrap();
    let serialized = serde_json::to_string(&[first, second]).unwrap();
    assert!(!serialized.contains("keep-this-out"));
    let entries: Vec<Entry> = serde_json::from_str(&serialized).unwrap();
    assert_eq!(verify_chain(&entries), Ok(expected));
    assert_ne!(verify_chain(&entries[..1]).unwrap().hash, entries[1].hash);
}

#[test]
fn editing_or_resealing_an_entry_breaks_the_chain() {
    let head = genesis();
    let first = Entry::seal(&head, json!("initial")).unwrap();
    let second = Entry::seal(&verify_next(&head, &first, 1).unwrap(), json!("end")).unwrap();
    let mut edited = first.clone();
    edited.payload = json!("changed");
    let error = verify_next(&head, &edited, 42).unwrap_err();
    assert_eq!(error.line, 42);
    assert!(matches!(error.kind, ChainBreakKind::HashMismatch { .. }));

    let resealed = Entry::seal(&head, edited.payload).unwrap();
    let error = verify_chain(&[resealed, second.clone()]).unwrap_err();
    assert_eq!(error.line, 2);
    assert!(matches!(
        error.kind,
        ChainBreakKind::PrevHashMismatch { .. }
    ));
    let error = verify_chain(&[second]).unwrap_err();
    assert!(matches!(
        error.kind,
        ChainBreakKind::SequenceGap {
            expected: 1,
            found: 2
        }
    ));
}

#[test]
fn changing_identity_breaks_even_an_otherwise_valid_link() {
    let head = genesis();
    let first = Entry::seal(&head, json!("event")).unwrap();
    let other = genesis();
    let error = verify_next(&other, &first, 1).unwrap_err();
    assert!(matches!(error.kind, ChainBreakKind::TrailMismatch { .. }));

    let mut forged = first;
    forged.trail_id = other.trail_id.clone().unwrap();
    let error = verify_next(&other, &forged, 1).unwrap_err();
    assert!(matches!(error.kind, ChainBreakKind::HashMismatch { .. }));
}

#[test]
fn missing_identity_or_overflow_cannot_create_a_link() {
    assert_eq!(
        Entry::seal(&ChainHead::empty(), json!({})),
        Err(SealError::MissingIdentity)
    );
    let mut head = genesis();
    let entry = Entry::seal(&head, json!({})).unwrap();
    head.sequence = u64::MAX;
    assert_eq!(
        Entry::seal(&head, json!({})),
        Err(SealError::SequenceExhausted)
    );
    let error = verify_next(&head, &entry, 1).unwrap_err();
    assert!(matches!(error.kind, ChainBreakKind::SequenceExhausted));
}
