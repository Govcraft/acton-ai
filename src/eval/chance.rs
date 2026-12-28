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
//! # As many trials of each
//!
//! Turning a case around is fair only when both runs tried it equally often.
//! One trial comes out as 0 or 1, while ten come close to the true rate. On
//! easy cases that alone makes one run look better: in a simulation of 20
//! cases that pass 95 times in 100, one trial against ten passed for a
//! difference in 31 of 100 tries. So the caller takes as many trials of a
//! case from each run as both have, and gives their passes. Those are whole
//! numbers, and sums of them are compared without rounding.
//!
//! # Time and memory
//!
//! The ways are not listed but counted by their sum, one case after another.
//! Sums farther out than [`REACH`] standard deviations are not followed:
//! together they are about one way in 10^17, and they are added to the
//! answer, so it can only be too high. Should the work still pass
//! [`MOST_WORK`], the answer is Hoeffding's bound. That is too high as well:
//! it can miss a difference and never makes one up.

/// How rarely chance may bring about a difference that counts as shown.
const RARELY: f64 = 0.05;

/// How many standard deviations of the sum are followed.
const REACH: f64 = 9.0;

/// The most steps of counting, which take about a second. Some thousand
/// cases with ten trials each stay far under it.
const MOST_WORK: f64 = 1e9;

/// The most sums that are held at once, eight bytes each.
const MOST_SUMS: f64 = 4e6;

/// Whether a difference that chance makes this often counts as shown.
pub(super) fn is_ruled_out(chance: f64) -> bool {
    chance <= RARELY
}

/// The fewest cases with which one of `pairs` pairs of runs can be shown to
/// differ at all: every one of them has to come out the same way.
pub(super) fn cases_needed(pairs: usize) -> usize {
    let smallest = |cases: usize| 0.5_f64.powi(i32::try_from(cases).unwrap_or(i32::MAX) - 1);
    let pairs = pairs.max(1) as f64;
    (1..)
        .find(|cases| is_ruled_out(smallest(*cases) * pairs))
        .unwrap_or(usize::MAX)
}

/// `chances`, each of one pair of several, as high as they have to be for
/// all of them to be read at once.
///
/// Among many pairs of equally good runs, some differ by chance. This is
/// Holm's correction: a chance is multiplied by how many are no smaller than
/// it, and is never put before a smaller one.
pub(super) fn among_all(chances: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..chances.len()).collect();
    order.sort_by(|one, other| chances[*one].total_cmp(&chances[*other]));
    let mut corrected = vec![1.0; chances.len()];
    let mut least = 0.0_f64;
    for (place, at) in order.into_iter().enumerate() {
        let of = (chances.len() - place) as f64;
        least = least.max(chances[at] * of).min(1.0);
        corrected[at] = least;
    }
    corrected
}

/// How often two equally good runs would differ by as much as `pairs` do or
/// more, from 0 to 1. Each pair is how many trials of one case passed in the
/// one run and in the other, out of equally many. 1 when nothing differs.
pub(super) fn of_a_change_like(pairs: &[(usize, usize)]) -> f64 {
    // A case that came out the same is the same turned around.
    let mut differences: Vec<i64> = pairs
        .iter()
        .map(|(one, other)| whole(*other) - whole(*one))
        .filter(|difference| *difference != 0)
        .collect();
    // In steps as large as they all allow, so that there are fewer sums.
    let step = differences.iter().fold(0, |step, d| divisor(step, d.abs()));
    for difference in &mut differences {
        *difference /= step;
    }

    let squares: f64 = differences.iter().map(|d| (*d as f64).powi(2)).sum();
    let farthest: f64 = differences.iter().map(|d| d.abs() as f64).sum();
    let followed = (REACH * squares.sqrt()).ceil().min(farthest);
    let sums = 2.0 * followed + 1.0;
    if sums > MOST_SUMS || sums * differences.len() as f64 > MOST_WORK {
        return at_most(squares, differences.iter().sum::<i64>() as f64);
    }
    counted(&differences, followed as usize)
}

fn whole(count: usize) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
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

/// Hoeffding's bound on the same share, for differences that add up to
/// `sum` and whose squares add up to `squares`. The share is never higher.
fn at_most(squares: f64, sum: f64) -> f64 {
    (2.0 * (-sum * sum / (2.0 * squares)).exp()).min(1.0)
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
    fn listed(pairs: &[(usize, usize)]) -> f64 {
        let differences: Vec<i64> = pairs
            .iter()
            .map(|(one, other)| whole(*other) - whole(*one))
            .collect();
        let seen = differences.iter().sum::<i64>().abs();
        let ways = 1_u32 << differences.len();
        let as_far = (0..ways).filter(|way| {
            let turned = differences.iter().enumerate();
            let sum: i64 = turned
                .map(|(at, d)| if way >> at & 1 == 1 { -d } else { *d })
                .sum();
            sum.abs() >= seen
        });
        as_far.count() as f64 / f64::from(ways)
    }

    /// `cases` pairs of counts out of `trials` that look scattered and are
    /// the same each time.
    fn scattered(cases: usize, trials: usize) -> Vec<(usize, usize)> {
        (0..cases)
            .map(|case| {
                let mixed = (case * 2_654_435 + 7_919) >> 3;
                (mixed % (trials + 1), mixed / 97 % (trials + 1))
            })
            .collect()
    }

    #[test]
    fn it_is_the_share_of_all_ways_to_turn_the_differences_around() {
        for (cases, trials) in [(1, 1), (5, 3), (12, 3), (13, 5), (14, 10)] {
            let pairs = scattered(cases, trials);
            let (exact, listed) = (of_a_change_like(&pairs), listed(&pairs));
            assert!(
                (exact - listed).abs() < 1e-12,
                "{pairs:?}: {exact}, {listed}"
            );
        }
    }

    #[test]
    fn six_cases_that_all_changed_alike_are_the_fewest_that_show_anything() {
        let all_better = |cases| of_a_change_like(&vec![(0, 3); cases]);
        assert_eq!(all_better(2), 0.5);
        assert_eq!(all_better(5), 0.0625);
        assert_eq!(all_better(6), 0.03125);
        // Cases that did not change say nothing either way.
        let mut pairs = vec![(3, 3); 40];
        pairs.extend([(0, 1); 5]);
        assert_eq!(of_a_change_like(&pairs), 0.0625);
    }

    #[test]
    fn the_cases_needed_grow_with_the_pairs() {
        assert_eq!([1, 3, 6, 10].map(cases_needed), [6, 7, 8, 9]);
        let all_better = |cases| of_a_change_like(&vec![(0, 1); cases]);
        for pairs in [1, 3, 6, 10, 45] {
            let needed = cases_needed(pairs);
            let shown = |cases| is_ruled_out(all_better(cases) * pairs as f64);
            assert!(shown(needed) && !shown(needed - 1), "{pairs}");
        }
    }

    #[test]
    fn chances_of_several_pairs_are_corrected_by_holms_rule() {
        // 0.01 of three, 0.02 of the two left, and 0.03 alone, which is not
        // put before the one ahead of it.
        assert_eq!(among_all(&[0.03, 0.01, 0.02]), [0.04, 0.03, 0.04]);
        assert_eq!(among_all(&[0.02]), [0.02]);
        assert_eq!(among_all(&[0.6, 0.6]), [1.0, 1.0]);
        assert_eq!(among_all(&[]), Vec::<f64>::new());
    }

    #[test]
    fn it_is_the_same_whichever_run_came_first() {
        let pairs = scattered(30, 4);
        let turned: Vec<_> = pairs.iter().map(|(one, other)| (*other, *one)).collect();
        assert_eq!(of_a_change_like(&pairs), of_a_change_like(&turned));
    }

    #[test]
    fn nothing_that_differs_is_certainly_chance() {
        assert_eq!(of_a_change_like(&[]), 1.0);
        assert_eq!(of_a_change_like(&[(2, 2), (0, 0)]), 1.0);
        // They differ, and cancel out.
        assert_eq!(of_a_change_like(&[(0, 1), (1, 0)]), 1.0);
    }

    #[test]
    fn a_difference_as_far_off_as_what_was_seen_counts() {
        // Two less is as far as one less and one less.
        assert_eq!(of_a_change_like(&[(2, 0), (3, 2), (3, 2)]), 0.25);
    }

    #[test]
    fn some_thousand_cases_take_no_time_to_speak_of() {
        for (cases, trials) in [(5_000, 3), (5_000, 10), (3_000, 1_000)] {
            let pairs = scattered(cases, trials);
            let began = Instant::now();
            let chance = of_a_change_like(&pairs);
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "{cases}, {trials}"
            );
            assert!((0.0..=1.0).contains(&chance), "{chance}");
        }
    }

    #[test]
    fn what_is_left_out_is_counted_in() {
        let differences = vec![1; 400];
        let whole = counted(&differences[..100], 100);
        let most_of_it = counted(&differences[..100], 90);
        assert!(whole <= most_of_it && most_of_it < 1e-17, "{most_of_it}");
        assert!(counted(&differences, 20) >= counted(&differences, 400));
        for sum in [0.0, 8.0, 20.0, 60.0] {
            let least = (200.0 + sum / 2.0) as usize;
            let differences: Vec<i64> =
                (0..400).map(|at| if at < least { 1 } else { -1 }).collect();
            assert!(counted(&differences, 400) <= at_most(400.0, sum), "{sum}");
        }
    }
}
