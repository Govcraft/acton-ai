//! Shared by the embedded and hosted turn machines.

/// Progress recorded before a process or device stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Progress<T> {
    /// No effect was issued.
    Pending,
    /// The operation may have executed.
    Started,
    /// Its result is durable.
    Completed(T),
}

/// What a resumed driver can safely do with a tool call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Recovery<T> {
    /// Ask the current authority for permission to run.
    Review,
    /// Report the uncertainty to the model without running the effect again.
    Uncertain,
    /// Supply the existing result without another execution.
    UseStored(T),
}

/// Recover a single operation using the trusted implementation's retry policy.
#[must_use]
pub fn recover<T>(progress: Progress<T>, idempotent: bool) -> Recovery<T> {
    match progress {
        Progress::Completed(result) => Recovery::UseStored(result),
        Progress::Started if !idempotent => Recovery::Uncertain,
        Progress::Pending | Progress::Started => Recovery::Review,
    }
}

/// Advance a one-based model round counter within a caller-supplied bound.
#[must_use]
pub const fn next_round(current: usize, max: usize) -> Option<usize> {
    if current < max {
        Some(current + 1)
    } else {
        None
    }
}
