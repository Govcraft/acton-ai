//! Pure circuit breaker transitions for one provider.
//!
//! Store one [`BreakerState`] per provider. Use [`phase`] before dispatch and
//! [`next_state`] after each request. The caller owns the clock and admission
//! policy, including limiting concurrent probes in the half-open phase.

use crate::CircuitBreakerConfig;
use std::time::Instant;

/// The recorded state of one provider's circuit breaker.
///
/// Deliberately two variants, not three: "half-open" is not a state anything
/// writes down, it is what [`Open`](Self::Open) *means* once its deadline has
/// passed. Storing it would create a third thing that has to be kept in step
/// with the clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    /// Requests flow. Carries how many have failed back-to-back so far.
    Closed {
        /// Consecutive failures observed since the last success.
        consecutive_failures: u32,
    },
    /// The circuit is tripped. `until` is when the next request may probe.
    Open {
        /// When this circuit becomes probeable.
        until: Instant,
    },
}

impl Default for BreakerState {
    fn default() -> Self {
        Self::Closed {
            consecutive_failures: 0,
        }
    }
}

/// What a breaker permits right now.
///
/// Derived from a [`BreakerState`] and the current instant by [`phase`];
/// never stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerPhase {
    /// Healthy: dispatch normally.
    Closed,
    /// Tripped: refuse without touching the wire.
    Open,
    /// Cooldown elapsed: the next request is the probe.
    HalfOpen,
}

/// What a breaker permits right now, given the clock.
pub fn phase(state: BreakerState, now: Instant) -> BreakerPhase {
    match state {
        BreakerState::Closed { .. } => BreakerPhase::Closed,
        BreakerState::Open { until } if now >= until => BreakerPhase::HalfOpen,
        BreakerState::Open { .. } => BreakerPhase::Open,
    }
}

/// The state a breaker moves to after observing one request outcome.
///
/// Pure. The rules, in full:
///
/// - Success always closes the circuit and clears the counter, whether the
///   request was a half-open probe or ordinary traffic.
/// - A failure while closed increments the counter, and trips the circuit
///   once the counter reaches the threshold.
/// - A failure while open — which in practice means a half-open probe
///   failed — re-opens for another full cooldown.
/// - A disabled breaker counts failures but never trips, so switching it on
///   later starts from an honest number rather than from zero.
pub fn next_state(
    state: BreakerState,
    config: &CircuitBreakerConfig,
    succeeded: bool,
    now: Instant,
) -> BreakerState {
    if succeeded {
        return BreakerState::Closed {
            consecutive_failures: 0,
        };
    }

    match state {
        BreakerState::Closed {
            consecutive_failures,
        } => {
            let failures = consecutive_failures.saturating_add(1);
            if config.enabled && failures >= config.failure_threshold {
                BreakerState::Open {
                    until: now + config.cooldown,
                }
            } else {
                BreakerState::Closed {
                    consecutive_failures: failures,
                }
            }
        }
        BreakerState::Open { until } if !config.enabled => {
            // The breaker was switched off while tripped. Nothing may keep a
            // circuit open that is no longer allowed to trip.
            let _ = until;
            BreakerState::Closed {
                consecutive_failures: config.failure_threshold,
            }
        }
        BreakerState::Open { .. } => BreakerState::Open {
            until: now + config.cooldown,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Threshold 2 so "one more failure" and "the failure that trips it" are
    /// different lines in a test.
    fn breaker() -> CircuitBreakerConfig {
        CircuitBreakerConfig::new(2, Duration::from_secs(30))
    }

    #[test]
    fn a_fresh_breaker_is_closed_with_no_failures() {
        assert_eq!(
            BreakerState::default(),
            BreakerState::Closed {
                consecutive_failures: 0
            }
        );
        assert_eq!(
            phase(BreakerState::default(), Instant::now()),
            BreakerPhase::Closed
        );
    }

    #[test]
    fn failures_below_the_threshold_only_count() {
        let now = Instant::now();

        let state = next_state(BreakerState::default(), &breaker(), false, now);

        assert_eq!(
            state,
            BreakerState::Closed {
                consecutive_failures: 1
            }
        );
        assert_eq!(phase(state, now), BreakerPhase::Closed);
    }

    #[test]
    fn reaching_the_threshold_opens_the_circuit() {
        let now = Instant::now();
        let config = breaker();

        let state = next_state(
            BreakerState::Closed {
                consecutive_failures: 1,
            },
            &config,
            false,
            now,
        );

        assert_eq!(
            state,
            BreakerState::Open {
                until: now + config.cooldown
            }
        );
        assert_eq!(phase(state, now), BreakerPhase::Open);
    }

    #[test]
    fn a_success_resets_the_counter() {
        let now = Instant::now();

        let state = next_state(
            BreakerState::Closed {
                consecutive_failures: 1,
            },
            &breaker(),
            true,
            now,
        );

        assert_eq!(
            state,
            BreakerState::Closed {
                consecutive_failures: 0
            },
            "a success between failures must not leave the next one one-from-tripping"
        );
    }

    #[test]
    fn an_open_circuit_becomes_half_open_at_its_deadline() {
        let now = Instant::now();
        let state = BreakerState::Open {
            until: now + Duration::from_secs(30),
        };

        assert_eq!(phase(state, now), BreakerPhase::Open);
        assert_eq!(
            phase(state, now + Duration::from_secs(29)),
            BreakerPhase::Open
        );
        assert_eq!(
            phase(state, now + Duration::from_secs(30)),
            BreakerPhase::HalfOpen,
            "the deadline itself must already admit the probe"
        );
    }

    #[test]
    fn a_successful_probe_closes_the_circuit() {
        let now = Instant::now();
        let open = BreakerState::Open { until: now };

        let state = next_state(open, &breaker(), true, now);

        assert_eq!(
            state,
            BreakerState::Closed {
                consecutive_failures: 0
            }
        );
    }

    #[test]
    fn a_failed_probe_opens_the_circuit_for_another_full_cooldown() {
        let now = Instant::now();
        let config = breaker();
        let open = BreakerState::Open { until: now };

        let state = next_state(open, &config, false, now);

        assert_eq!(
            state,
            BreakerState::Open {
                until: now + config.cooldown
            },
            "a failed probe must not leave a deadline that is already in the past"
        );
        assert_eq!(phase(state, now), BreakerPhase::Open);
    }

    #[test]
    fn a_disabled_breaker_never_opens() {
        let now = Instant::now();
        let config = CircuitBreakerConfig::disabled();

        let mut state = BreakerState::default();
        for _ in 0..100 {
            state = next_state(state, &config, false, now);
            assert_eq!(phase(state, now), BreakerPhase::Closed);
        }

        assert_eq!(
            state,
            BreakerState::Closed {
                consecutive_failures: 100
            },
            "failures are still counted, so switching the breaker on later starts from the truth"
        );
    }

    #[test]
    fn disabling_a_breaker_releases_a_circuit_it_had_already_tripped() {
        let now = Instant::now();
        let open = BreakerState::Open {
            until: now + Duration::from_secs(3600),
        };

        let state = next_state(open, &CircuitBreakerConfig::disabled(), false, now);

        assert_eq!(phase(state, now), BreakerPhase::Closed);
    }

    #[test]
    fn a_zero_cooldown_is_probeable_immediately() {
        let now = Instant::now();
        let config = CircuitBreakerConfig::new(1, Duration::ZERO);

        let state = next_state(BreakerState::default(), &config, false, now);

        assert_eq!(state, BreakerState::Open { until: now });
        assert_eq!(
            phase(state, now),
            BreakerPhase::HalfOpen,
            "a zero cooldown means the very next request probes"
        );
    }
}
