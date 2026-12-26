//! Running the same work several times, side by side.
//!
//! - [`bench`] sends runs out, no more than so many at once, and collects
//!   what each came to.
//! - [`files`] makes a copy of a workspace's files that a run can change
//!   freely.

pub(crate) mod bench;
pub(crate) mod files;
