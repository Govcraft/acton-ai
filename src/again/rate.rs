//! How often runs passed, and how far that figure can be trusted.

/// z for 95%, squared.
const Z2: f64 = 1.959_963_984_540_054 * 1.959_963_984_540_054;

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
        let rate = (of > 0).then(|| count(passed) / count(of))?;
        let error = (rate * (1.0 - rate) / count(of)).sqrt();
        Self::over(passed, of, of, Some(error))
    }

    /// The rate of `passed` out of `of` runs that make up only `units`
    /// independent observations, such as the cases they are runs of.
    /// `standard_error` is the rate's, over those units.
    ///
    /// `None` when no run finished, or when the doubt is not known.
    pub(crate) fn over(
        passed: usize,
        of: usize,
        units: usize,
        standard_error: Option<f64>,
    ) -> Option<Self> {
        if of == 0 || passed > of || units == 0 {
            return None;
        }
        // Runs that all went one way have a standard error of nothing,
        // which reads as certainty.
        let doubt = if passed == of {
            Doubt::AsLowAs(as_low_as(units))
        } else if passed == 0 {
            Doubt::AsHighAs(as_high_as(units))
        } else {
            Doubt::StandardError(standard_error?)
        };
        Some(Self {
            passed,
            of,
            rate: count(passed) / count(of),
            doubt,
        })
    }
}

/// How far one pass rate is from another, and how far that can be trusted.
///
/// The interval is Newcombe's, made from the Wilson interval of each rate
/// (method 10 in Newcombe, "Interval estimation for the difference between
/// independent proportions", Statistics in Medicine 17, 1998). It holds the
/// true change about 95 times in 100. With a few runs of each it is wide:
/// with five of each, 5 passed against 3 leaves zero in it, and 5 against 2
/// does not.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RateChange {
    /// The later rate less the earlier, from -1 to 1.
    pub change: f64,
    /// The least the true change may be, from -1 to 1.
    pub low: f64,
    /// The most the true change may be, from -1 to 1.
    pub high: f64,
}

impl RateChange {
    /// The change from the rate `before` to the rate `after`, each of runs
    /// of its own.
    #[must_use]
    pub fn between(before: PassRate, after: PassRate) -> Self {
        let (low_before, high_before) = wilson(before.rate, before.of);
        let (low_after, high_after) = wilson(after.rate, after.of);
        let change = after.rate - before.rate;
        Self {
            change,
            low: change - (after.rate - low_after).hypot(high_before - before.rate),
            high: change + (high_after - after.rate).hypot(before.rate - low_before),
        }
    }

    /// Whether the runs show that the rate changed: zero is outside the
    /// interval.
    #[must_use]
    pub fn is_shown(&self) -> bool {
        self.low > 0.0 || self.high < 0.0
    }
}

/// The Wilson 95% interval of the rate `p` over `of` independent
/// observations, of which there is at least one.
pub(crate) fn wilson(p: f64, of: usize) -> (f64, f64) {
    let n = count(of);
    let middle = p + Z2 / (2.0 * n);
    let half = (Z2 * (p * (1.0 - p) / n + Z2 / (4.0 * n * n))).sqrt();
    let whole = 1.0 + Z2 / n;
    // Rounding can put a bound a hair past the rate itself.
    (
        ((middle - half) / whole).clamp(0.0, p),
        ((middle + half) / whole).clamp(p, 1.0),
    )
}

/// How low the true rate may be after `units` independent observations
/// that all passed: the Wilson 95% bound.
fn as_low_as(units: usize) -> f64 {
    count(units) / (count(units) + Z2)
}

/// How high the true rate may be after `units` that all failed.
fn as_high_as(units: usize) -> f64 {
    Z2 / (count(units) + Z2)
}

/// A count as a float. Counts here are numbers of runs, trials and cases.
pub(crate) fn count(n: usize) -> f64 {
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

    fn between(before: (usize, usize), after: (usize, usize)) -> RateChange {
        let rate = |(passed, of)| PassRate::of(passed, of).expect("some runs");
        RateChange::between(rate(before), rate(after))
    }

    /// 7 of 34 against 1 of 34 is printed in Fagerland, Lydersen and Laake,
    /// "Recommended confidence intervals for two independent binomial
    /// proportions" (2011), Table 3. The two where every run went one way
    /// are in Newcombe's paper on paired proportions, Statistics in Medicine
    /// 17, 2635 (1998), Table III, method 10, which is the same interval
    /// when nothing correlates.
    #[test]
    fn the_interval_of_a_change_is_the_published_one() {
        let close = |found: f64, printed: f64, by: f64| (found - printed).abs() <= by;
        for (after, before, low, high, by) in [
            ((7, 34), (1, 34), 0.019, 0.34, 5e-3),
            ((54, 54), (54, 54), -0.0664, 0.0664, 5e-5),
            ((30, 30), (0, 30), 0.8395, 1.0, 5e-5),
        ] {
            let change = between(before, after);
            assert!(
                close(change.low, low, by) && close(change.high, high, by),
                "{after:?} against {before:?}: {change:?}"
            );
            // The other way round it is the same interval, mirrored.
            let back = between(after, before);
            assert!(close(back.low, -change.high, 1e-12) && close(back.high, -change.low, 1e-12));
        }
    }

    #[test]
    fn a_change_is_shown_only_where_the_interval_leaves_out_zero() {
        // None of either, or all of both, is no change, with a doubt that
        // is the same both ways.
        for passed in [0, 5] {
            let same = between((passed, 5), (passed, 5));
            assert!(same.change.abs() < 1e-12 && !same.is_shown(), "{same:?}");
            assert!((same.low + same.high).abs() < 1e-12, "{same:?}");
            assert!((same.high - 0.4345).abs() < 1e-3, "{same:?}");
        }
        // From none to all is as far as it goes, and no further.
        let all = between((0, 5), (5, 5));
        assert!(all.is_shown() && all.low > 0.0, "{all:?}");
        assert!((all.high - 1.0).abs() < 1e-12, "{all:?}");
        assert!(between((5, 5), (0, 5)).is_shown());

        let better = between((3, 5), (5, 5));
        assert!((better.change - 0.4).abs() < 1e-12, "{better:?}");
        assert!((better.low + 0.118).abs() < 1e-3 && (better.high - 0.769).abs() < 1e-3);
        assert!(!better.is_shown());
        assert!(between((2, 5), (5, 5)).is_shown());
    }
}
