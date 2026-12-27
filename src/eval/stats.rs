//! Means and how far they can be trusted.

use crate::again::rate::count;

/// How far a rate may sit past a bar and still count as on it. Rates are
/// sums of fractions, so two that should be equal can differ in the last
/// bits.
pub(super) const TOLERANCE: f64 = 1e-9;

pub(super) fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / count(values.len())
}

/// The standard error of the mean of `values`: their sample deviation over
/// the root of how many there are. `None` with fewer than two.
pub(super) fn standard_error(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = mean(values);
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count(values.len() - 1);
    Some((variance / count(values.len())).sqrt())
}
