//! How often runs passed, and how far that figure can be trusted.

/// z for 95%, squared.
const Z2: f64 = 1.96 * 1.96;

/// How many runs passed their check, out of those that finished.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PassRate {
    /// How many passed.
    pub passed: usize,
    /// How many finished.
    pub of: usize,
    /// The one over the other, from 0 to 1.
    pub rate: f64,
    /// How far the rate can be trusted.
    pub doubt: Doubt,
}

/// How far a pass rate of a few runs can be from the true one.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Doubt {
    /// The rate's standard error, from 0 to 1.
    StandardError(f64),
    /// Every run passed. The true rate may be as low as this, from 0 to 1:
    /// the 95% Wilson bound.
    AsLowAs(f64),
    /// No run passed. The true rate may be as high as this, from 0 to 1:
    /// the 95% Wilson bound.
    AsHighAs(f64),
}

impl PassRate {
    /// The rate of `passed` out of `of` runs. `None` when no run finished.
    #[must_use]
    pub fn of(passed: usize, of: usize) -> Option<Self> {
        if of == 0 || passed > of {
            return None;
        }
        let rate = count(passed) / count(of);
        // Runs that all went one way have a standard error of nothing,
        // which reads as certainty.
        let doubt = if passed == of {
            Doubt::AsLowAs(as_low_as(of))
        } else if passed == 0 {
            Doubt::AsHighAs(as_high_as(of))
        } else {
            Doubt::StandardError((rate * (1.0 - rate) / count(of)).sqrt())
        };
        Some(Self {
            passed,
            of,
            rate,
            doubt,
        })
    }
}

/// How low the true rate may be after `units` independent observations
/// that all passed: the Wilson 95% bound.
pub(crate) fn as_low_as(units: usize) -> f64 {
    count(units) / (count(units) + Z2)
}

/// How high the true rate may be after `units` that all failed.
pub(crate) fn as_high_as(units: usize) -> f64 {
    Z2 / (count(units) + Z2)
}

/// A count as a float. Counts here are numbers of runs and cases.
fn count(n: usize) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rate_comes_with_how_far_it_can_be_trusted() {
        let some = PassRate::of(3, 5).expect("five runs");
        assert!((some.rate - 0.6).abs() < 1e-9);
        let Doubt::StandardError(error) = some.doubt else {
            panic!("{some:?}");
        };
        assert!((error - 0.219).abs() < 1e-3);

        // Every run alike is not certainty after five runs.
        let Some(Doubt::AsLowAs(low)) = PassRate::of(5, 5).map(|all| all.doubt) else {
            panic!("five of five");
        };
        assert!((low - 0.57).abs() < 5e-3, "{low}");
        let Some(Doubt::AsHighAs(high)) = PassRate::of(0, 5).map(|none| none.doubt) else {
            panic!("none of five");
        };
        assert!((high - 0.43).abs() < 5e-3, "{high}");
        assert_eq!(PassRate::of(0, 0), None);
    }
}
