//! Whether a difference between two runs of the same cases is more than
//! chance.
//!
//! The test is the exact sign-flip test for pairs. If two runs were equally
//! good, the difference on each case could as well have gone the other way.
//! So every way to turn the differences around is as likely as the one that
//! was seen, and the answer is the share of those ways whose sum is at least
//! as far from zero. It holds for any number of cases. The usual interval
//! made from a standard error does not: with a handful of cases it is too
//! narrow, and with cases that all changed alike it has no width at all.
//!
//! # Whole numbers
//!
//! A results file holds rates, not counts, and the two runs may have had
//! different numbers of trials. A rate is a fraction of two counts, and the
//! fraction with the smallest denominator can be read back from it. All
//! rates are then brought to one denominator, so that sums are compared as
//! whole numbers and never as rounded ones.
//!
//! # Time and memory
//!
//! The ways are not listed but counted by their sum, one case after another.
//! Sums farther out than [`REACH`] standard deviations are not followed:
//! together they are about one way in 10^17, and they are added to the
//! answer, so it can only be too high. Should the work still pass
//! [`MOST_WORK`], or a rate be no such fraction, the answer is Hoeffding's
//! bound. That is too high as well: it can miss a difference and never makes
//! one up.

/// The most trials of a case that a rate is read back as.
const MOST_TRIALS: u32 = 1_000;

/// How far a rate may be from a fraction and still be it. Two different
/// fractions of up to [`MOST_TRIALS`] are at least a thousand times as
/// far apart.
const SAME_RATE: f64 = 1e-9;

/// How many standard deviations of the sum are followed.
const REACH: f64 = 9.0;

/// The most steps of counting, which take about a second. Some thousand
/// cases with ten trials each stay far under it.
const MOST_WORK: f64 = 1e9;

/// The most sums that are held at once, eight bytes each.
const MOST_SUMS: f64 = 4e6;

/// How often two equally good runs would differ by as much as `pairs` do or
/// more, from 0 to 1. Each pair is one case's rate in the one run and in the
/// other. 1 when nothing differs.
pub(super) fn of_a_change_like(pairs: &[(f64, f64)]) -> f64 {
    let Some(differences) = in_whole_numbers(pairs) else {
        let differences: Vec<f64> = pairs.iter().map(|(one, other)| other - one).collect();
        return at_most(&differences);
    };
    let as_floats: Vec<f64> = differences.iter().map(|d| *d as f64).collect();
    let spread = REACH * as_floats.iter().map(|d| d * d).sum::<f64>().sqrt();
    let farthest: f64 = as_floats.iter().map(|d| d.abs()).sum();
    let followed = spread.ceil().min(farthest);
    let sums = 2.0 * followed + 1.0;
    if sums > MOST_SUMS || sums * as_floats.len() as f64 > MOST_WORK {
        return at_most(&as_floats);
    }
    counted(&differences, followed as usize)
}

/// The share of the ways to turn `differences` around whose sum is at least
/// as far from zero as theirs, following sums up to `farthest`.
fn counted(differences: &[i64], farthest: usize) -> f64 {
    let middle = farthest;
    // How likely each sum is, from the one `farthest` under zero.
    let mut likely = vec![0.0_f64; 2 * farthest + 1];
    likely[middle] = 1.0;
    let mut lost = 0.0;
    for difference in differences {
        let step = usize::try_from(difference.unsigned_abs()).unwrap_or(usize::MAX);
        let mut next = vec![0.0; likely.len()];
        for (sum, share) in likely.iter().enumerate().filter(|(_, share)| **share > 0.0) {
            for to in [sum.checked_sub(step), sum.checked_add(step)] {
                match to.and_then(|to| next.get_mut(to)) {
                    Some(to) => *to += share / 2.0,
                    None => lost += share / 2.0,
                }
            }
        }
        likely = next;
    }
    let seen = differences.iter().sum::<i64>().unsigned_abs();
    let as_far = likely.iter().enumerate().filter(|(sum, _)| {
        u64::try_from(sum.abs_diff(middle)).is_ok_and(|distance| distance >= seen)
    });
    (as_far.map(|(_, share)| share).sum::<f64>() + lost).min(1.0)
}

/// Hoeffding's bound on the same share: it is never higher than this.
fn at_most(differences: &[f64]) -> f64 {
    let squares: f64 = differences.iter().map(|d| d * d).sum();
    let sum: f64 = differences.iter().sum();
    if squares <= 0.0 {
        return 1.0;
    }
    (2.0 * (-sum * sum / (2.0 * squares)).exp()).min(1.0)
}

/// The differences between the rates of `pairs`, as multiples of the
/// largest fraction they all are multiples of. Pairs that are alike are left
/// out: turning them around changes nothing. `None` when a rate is no
/// fraction of two counts, or when there is no common denominator of a
/// workable size.
fn in_whole_numbers(pairs: &[(f64, f64)]) -> Option<Vec<i64>> {
    let mut fractions = Vec::with_capacity(pairs.len());
    let mut common = 1;
    for (one, other) in pairs {
        let (one, other) = (fraction(*one)?, fraction(*other)?);
        for (_, of) in [one, other] {
            common = common / divisor(common, of) * of;
            if common > i64::from(MOST_TRIALS) * i64::from(MOST_TRIALS) {
                return None;
            }
        }
        fractions.push((one, other));
    }
    let mut differences: Vec<i64> = fractions
        .into_iter()
        .map(|((one, of_one), (other, of_other))| {
            other * (common / of_other) - one * (common / of_one)
        })
        .filter(|difference| *difference != 0)
        .collect();
    let shared = differences
        .iter()
        .fold(0, |shared, d| divisor(shared, d.abs()));
    for difference in &mut differences {
        *difference /= shared;
    }
    Some(differences)
}

/// `rate` as passed trials over trials, in lowest terms.
fn fraction(rate: f64) -> Option<(i64, i64)> {
    if !(0.0..=1.0).contains(&rate) {
        return None;
    }
    (1..=MOST_TRIALS).find_map(|of| {
        let passed = (rate * f64::from(of)).round();
        let same = (rate - passed / f64::from(of)).abs() <= SAME_RATE;
        same.then_some((passed as i64, i64::from(of)))
    })
}

/// The greatest common divisor. That of a number and zero is the number.
const fn divisor(mut one: i64, mut other: i64) -> i64 {
    while other != 0 {
        (one, other) = (other, one % other);
    }
    one
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Every way to turn the differences around, one by one.
    fn listed(pairs: &[(f64, f64)]) -> f64 {
        let differences: Vec<f64> = pairs.iter().map(|(one, other)| other - one).collect();
        let seen = differences.iter().sum::<f64>().abs();
        let ways = 1_u32 << differences.len();
        let as_far = (0..ways).filter(|way| {
            let turned = differences.iter().enumerate();
            let sum: f64 = turned
                .map(|(at, d)| if way >> at & 1 == 1 { -d } else { *d })
                .sum();
            sum.abs() >= seen - 1e-9
        });
        as_far.count() as f64 / f64::from(ways)
    }

    /// `cases` pairs of rates that look scattered and are the same each
    /// time, of `before` and `after` trials.
    fn scattered(cases: u32, before: u32, after: u32) -> Vec<(f64, f64)> {
        let rate = |mixed: u32, of: u32| f64::from(mixed % (of + 1)) / f64::from(of);
        (0..cases)
            .map(|case| {
                let mixed = case.wrapping_mul(2_654_435_761) >> 7;
                (rate(mixed, before), rate(mixed / 97, after))
            })
            .collect()
    }

    #[test]
    fn it_is_the_share_of_all_ways_to_turn_the_differences_around() {
        for (cases, before, after) in [(1, 1, 1), (5, 3, 3), (12, 3, 3), (13, 2, 5), (14, 7, 10)] {
            let pairs = scattered(cases, before, after);
            let (exact, listed) = (of_a_change_like(&pairs), listed(&pairs));
            assert!(
                (exact - listed).abs() < 1e-12,
                "{pairs:?}: {exact}, {listed}"
            );
        }
    }

    #[test]
    fn six_cases_that_all_changed_alike_are_the_fewest_that_show_anything() {
        let all_better = |cases| of_a_change_like(&vec![(0.0, 1.0); cases]);
        assert_eq!(all_better(2), 0.5);
        assert_eq!(all_better(5), 0.0625);
        assert_eq!(all_better(6), 0.03125);
        // Cases that did not change say nothing either way.
        let mut pairs = vec![(1.0, 1.0); 40];
        pairs.extend([(0.0, 1.0); 5]);
        assert_eq!(of_a_change_like(&pairs), 0.0625);
    }

    #[test]
    fn it_is_the_same_whichever_run_came_first() {
        let pairs = scattered(30, 3, 4);
        let turned: Vec<_> = pairs.iter().map(|(one, other)| (*other, *one)).collect();
        assert_eq!(of_a_change_like(&pairs), of_a_change_like(&turned));
    }

    #[test]
    fn nothing_that_differs_is_certainly_chance() {
        assert_eq!(of_a_change_like(&[]), 1.0);
        assert_eq!(of_a_change_like(&[(0.5, 0.5), (1.0, 1.0)]), 1.0);
        // They differ, and cancel out.
        assert_eq!(of_a_change_like(&[(0.0, 1.0), (1.0, 0.0)]), 1.0);
    }

    #[test]
    fn rates_of_different_numbers_of_trials_are_compared_as_whole_numbers() {
        // A third less is as far as a sixth and a sixth: a tie that rounded
        // sums can miss.
        let pairs = [(1.0 / 3.0, 0.0), (0.5, 1.0 / 3.0), (0.5, 1.0 / 3.0)];
        assert_eq!(in_whole_numbers(&pairs), Some(vec![-2, -1, -1]));
        assert_eq!(of_a_change_like(&pairs), 0.25);
        assert_eq!(fraction(2.0 / 3.0), Some((2, 3)));
        assert_eq!(fraction(997.0 / 1_000.0), Some((997, 1_000)));
    }

    #[test]
    fn a_rate_nobody_counted_is_held_to_the_higher_bound() {
        let odd = std::f64::consts::FRAC_1_PI;
        let pairs = vec![(odd, 1.0); 8];
        assert_eq!(in_whole_numbers(&pairs), None);
        let bound = of_a_change_like(&pairs);
        let exact = of_a_change_like(&vec![(0.0, 1.0); 8]);
        assert!(exact < bound && bound < 0.05, "{exact}, {bound}");
        assert_eq!(of_a_change_like(&[(f64::NAN, 1.0)]).min(1.0), 1.0);
    }

    #[test]
    fn some_thousand_cases_take_no_time_to_speak_of() {
        for (cases, before, after) in [(5_000, 3, 5), (5_000, 10, 10), (3_000, 997, 1_000)] {
            let pairs = scattered(cases, before, after);
            let began = Instant::now();
            let chance = of_a_change_like(&pairs);
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "{cases}, {before}"
            );
            assert!((0.0..=1.0).contains(&chance), "{chance}");
        }
        // Where most sums are left out, what is left out is counted in.
        let differences = vec![1; 400];
        let whole = counted(&differences[..100], 100);
        let most_of_it = counted(&differences[..100], 90);
        assert!(whole <= most_of_it && most_of_it < 1e-17, "{most_of_it}");
        assert!(counted(&differences, 20) >= counted(&differences, 400));
    }
}
