//! Room on the heap for a large future.

use std::future::Future;
use std::pin::Pin;

/// Starts a future on the heap, from a frame of its own.
///
/// A future is built on the stack of whoever calls for it before it is
/// moved anywhere, and an unoptimized build gives every one of them its own
/// space in the caller's frame for as long as the caller runs. A function
/// that starts one of several, or awaits a few in a row, would hold room for
/// them all at once, several hundred kilobytes for the commands of the
/// command line, under everything the chosen one goes on to do. Built here,
/// a future's room on the stack is given back before it is polled.
#[inline(never)]
pub(crate) fn on_heap<F: Future>(start: impl FnOnce() -> F) -> Pin<Box<F>> {
    Box::pin(start())
}
