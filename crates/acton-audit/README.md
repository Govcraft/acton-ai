# acton-audit

Build and verify tamper-evident JSON audit trails. The crate provides BLAKE3
hash chaining, typed trail identities, recursive key-based redaction and
exclusive writer claims. It has no async runtime requirement.

```rust
use acton_audit::{verify_chain, verify_next, ChainHead, Entry, Redactor, TrailId};
use serde_json::json;

let start = ChainHead::for_trail(TrailId::new());
let payload = Redactor::default().redact(&json!({
    "action": "sync", "api_key": "sensitive"
}));
let first = Entry::seal(&start, payload)?;
let head = verify_next(&start, &first, 1)?;
let second = Entry::seal(&head, json!({"status": "complete"}))?;
let verified = verify_chain(&[first, second])?;
assert_eq!(verified.entries, 2);
assert_eq!(verified.trail_id, start.trail_id);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For a file-backed writer, hold the handle returned by `claim_trail` from
before reading the head until the last append finishes. The caller handles
storage and durability. Use `read_trail_id`, `resolve_trail_id` and
`write_trail_id` to reconcile a sidecar with a verified chain on startup.

Implement `ChainEntry` to check an existing record format with the same
verifier. Acton-AI does this for its model and tool records. A standalone
`Entry` uses its own JSON envelope.

## What verification covers

Verification checks sequence numbers, predecessor links, content hashes and
trail identity. Keep a trusted copy of the latest head outside the writer's
control to detect a removed tail or a completely rewritten chain. These
hashes do not authenticate the author. Review the redaction patterns for
your data before recording it. Secrets in free text remain visible.
