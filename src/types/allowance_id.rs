//! Which allowance of the accountant's a request counts under.

use mti::prelude::*;
use std::fmt;

/// Identifies what a part of the work may use, while the accountant counts
/// for it. Example: `allowance_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct AllowanceId(MagicTypeId);

impl AllowanceId {
    const PREFIX: &'static str = "allowance";

    /// A new one, sortable by the time it was made.
    pub(crate) fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }
}

impl fmt::Display for AllowanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
