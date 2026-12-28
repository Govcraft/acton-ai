//! The clock that waits are measured by.

use std::sync::Arc;
use std::time::Instant;

use acton_reactive::prelude::*;

/// What a runtime's actors measure their waits by: the limits and the breaker
/// of a provider, and whoever waits for one of those.
///
/// They all use the same one, so a test that moves it moves all of them. It
/// is not [`TimeSource`](super::TimeSource), which says what day it is.
#[derive(Debug, Clone)]
pub(crate) struct WaitClock(Arc<dyn Clock>);

impl Default for WaitClock {
    fn default() -> Self {
        Self(Arc::new(SystemClock))
    }
}

impl WaitClock {
    /// One that a test moves by hand.
    #[cfg(test)]
    pub(crate) fn by_hand(clock: &ManualClock) -> Self {
        Self(Arc::new(clock.clone()))
    }

    pub(crate) fn now(&self) -> Instant {
        self.0.now()
    }

    /// `handle`, with timers that ring by this clock.
    pub(crate) fn times(&self, handle: &ActorHandle) -> ActorHandle {
        handle.with_clock(Arc::clone(&self.0))
    }

    /// The clock itself, for an actor that keeps one.
    pub(crate) fn shared(&self) -> Arc<dyn Clock> {
        Arc::clone(&self.0)
    }
}
