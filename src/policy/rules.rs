//! The rule-based half of the policy gate.
//!
//! Everything here is pure: rules in, verdict out. No IO, no clock, no
//! callback. That is what makes the precedence between a denylist, an
//! allowlist and a per-turn cap testable on its own, without a model or a
//! runtime in the picture.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Why a tool call was refused.
///
/// A denial is an *outcome*, not a failure, so this deliberately does not
/// implement [`std::error::Error`]: it is rendered into the tool result the
/// model reads and recorded in the audit trail, and it never aborts a turn.
///
/// Marked `#[non_exhaustive]` so new rule kinds can be added without breaking
/// downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DenialReason {
    /// An allowlist was configured and the tool was not on it.
    NotAllowed {
        /// The tool the model asked for.
        tool_name: String,
    },
    /// The tool was named on the denylist.
    Denied {
        /// The tool the model asked for.
        tool_name: String,
    },
    /// The per-turn cap for this tool was already reached.
    CapExceeded {
        /// The tool the model asked for.
        tool_name: String,
        /// The configured cap.
        limit: u32,
        /// How many calls had already been made this turn.
        used: u32,
    },
    /// A person was asked and said no.
    Declined {
        /// The tool the model asked for.
        tool_name: String,
        /// What they said with it, in their own words.
        words: Option<String>,
    },
    /// The person said no to this very call earlier in the turn, so they
    /// were not asked again.
    DeclinedAlready {
        /// The tool the model asked for.
        tool_name: String,
    },
    /// Its arguments, or the file it would change, show that it cannot work,
    /// so nobody was asked about it. The model reads what the tool would have answered.
    CannotWork {
        /// What the tool says of it.
        why: String,
    },
    /// The approval hook refused it.
    Callback {
        /// The reason the hook gave.
        reason: String,
    },
    /// The audit trail is strict and its writer is degraded: an earlier
    /// entry never reached the disk, so a call that could change the world
    /// is refused rather than run unrecorded.
    AuditDegraded {
        /// How many appends have failed in this process.
        failures: u64,
        /// What the operating system said about the most recent one.
        last_error: Option<String>,
    },
    /// The audit trail is strict and its writer could not be asked at all.
    ///
    /// Distinct from degraded because nothing is known about the trail: the
    /// actor is gone, or did not answer in time. The guard fails closed
    /// either way.
    AuditUnreachable {
        /// Why the writer could not be consulted.
        error: String,
    },
}

impl fmt::Display for DenialReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAllowed { tool_name } => {
                write!(f, "the tool '{tool_name}' is not on this agent's allowlist",)
            }
            Self::Denied { tool_name } => {
                write!(f, "the tool '{tool_name}' is denied by policy")
            }
            Self::CapExceeded {
                tool_name,
                limit,
                used,
            } => write!(
                f,
                "the tool '{tool_name}' may be called at most {limit} time(s) per turn \
                 and has already been called {used} time(s)",
            ),
            Self::Declined { tool_name, words } => {
                write!(f, "the person declined this '{tool_name}' call")?;
                match words {
                    Some(words) => write!(f, " and said: {words}"),
                    None => Ok(()),
                }
            }
            Self::DeclinedAlready { tool_name } => write!(
                f,
                "the person already declined this same '{tool_name}' call, and was not asked again"
            ),
            Self::CannotWork { why } => f.write_str(why),
            Self::Callback { reason } => {
                write!(f, "{HOOK_REFUSED}{reason}")
            }
            Self::AuditDegraded {
                failures,
                last_error,
            } => {
                write!(
                    f,
                    "the audit trail is degraded ({failures} append failure(s)"
                )?;
                if let Some(error) = last_error {
                    write!(f, ", last error: {error}")?;
                }
                write!(
                    f,
                    "); mutating tools are refused until the trail is repaired and the agent \
                     restarted"
                )
            }
            Self::AuditUnreachable { error } => write!(
                f,
                "the audit trail is strict and its writer could not be consulted ({error}); \
                 mutating tools are refused until it answers"
            ),
        }
    }
}

/// Why a tool call did not run, for whoever shows the turn.
///
/// The refusals a person has to tell apart are cases of their own. The rest
/// are [`Other`](Self::Other), and the event's `summary` says which it was.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Refused {
    /// A person was asked and said no.
    Declined {
        /// What they said with it, in their own words. It is as they typed
        /// it: make it safe for the screen it goes to, for a terminal with
        /// [`make_safe`](crate::approval::make_safe).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        words: Option<String>,
    },
    /// The person had said no to this very call a moment before, in the
    /// same turn. They were not asked again.
    DeclinedAlready,
    /// A rule, the approval mode, a limit or a hook refused it, or there was
    /// nobody to ask.
    Other,
}

/// What stands before the reason an approval hook gives, for the model. A
/// person who reads why a call was refused is shown the reason alone.
pub(crate) const HOOK_REFUSED: &str = "the approval hook refused this call: ";

impl From<&DenialReason> for Refused {
    fn from(reason: &DenialReason) -> Self {
        match reason {
            DenialReason::Declined { words, .. } => Self::Declined {
                words: words.clone(),
            },
            DenialReason::DeclinedAlready { .. } => Self::DeclinedAlready,
            _ => Self::Other,
        }
    }
}

/// Which rule, or which party, decided a tool call's fate.
///
/// Recorded in every audit entry so a reviewer can tell a blanket denylist
/// from a human pressing "no".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Decider {
    /// No policy was configured; the call ran unexamined.
    NoPolicy,
    /// A policy was in force and its rules raised no objection.
    ///
    /// Distinct from [`NoPolicy`](Self::NoPolicy) on purpose: "nobody was
    /// watching" and "the rules looked and were content" are different
    /// findings, and only the second one is evidence.
    ///
    /// On a refused call it means that the rules would have had somebody
    /// asked, and nobody was: its arguments, or the file it would change, show
    /// that it [cannot work](DenialReason::CannotWork).
    Rules,
    /// An allowlist admitted or refused it.
    Allowlist,
    /// A denylist refused it.
    Denylist,
    /// A per-turn invocation cap refused it.
    PerTurnCap,
    /// The approval hook decided.
    Callback,
    /// The crash-recovery settlement decided.
    ///
    /// A resumed turn found the call mid-flight in a dead process's pending
    /// ledger and resolved it on the tool's idempotency declaration rather
    /// than through the gate — the gate already admitted it once, on the
    /// attempt that died.
    Settlement,
    /// The strict audit trail's guard refused it.
    ///
    /// The writer was degraded or unreachable and the tool is not declared
    /// idempotent, so the call was refused before any policy looked at it.
    AuditGuard,
}

impl Decider {
    /// The decider a stored record names, as [`Display`](fmt::Display)
    /// writes it. `None` for a name this version does not know.
    pub(crate) fn named(name: &str) -> Option<Self> {
        serde_json::from_value(serde_json::Value::from(name)).ok()
    }
}

impl fmt::Display for Decider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::NoPolicy => "no_policy",
            Self::Rules => "rules",
            Self::Allowlist => "allowlist",
            Self::Denylist => "denylist",
            Self::PerTurnCap => "per_turn_cap",
            Self::Callback => "callback",
            Self::Settlement => "settlement",
            Self::AuditGuard => "audit_guard",
        };
        f.write_str(name)
    }
}

/// How many times each tool has been invoked so far this turn.
///
/// Owned by the turn, which is a single actor, so this is a plain map rather
/// than shared state. A tool call decides against a copy.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnCounts(BTreeMap<String, u32>);

impl TurnCounts {
    /// Creates an empty set of counts.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// How many times `tool_name` has been invoked this turn.
    #[must_use]
    pub fn used(&self, tool_name: &str) -> u32 {
        self.0.get(tool_name).copied().unwrap_or(0)
    }

    /// Records one invocation of `tool_name`.
    ///
    /// Saturates rather than wrapping: a turn that somehow reached
    /// `u32::MAX` calls should stay capped, not roll over to zero and start
    /// admitting calls again.
    pub fn record(&mut self, tool_name: &str) {
        let slot = self.0.entry(tool_name.to_string()).or_insert(0);
        *slot = slot.saturating_add(1);
    }

    /// Takes back one invocation of `tool_name`, for a call that was counted
    /// and then did not run.
    pub(crate) fn forget(&mut self, tool_name: &str) {
        if let Some(slot) = self.0.get_mut(tool_name) {
            *slot = slot.saturating_sub(1);
        }
    }
}

/// The calls the person has declined so far this turn.
///
/// A model that is told no often sends the very same call again at once.
/// The person has already answered for that call, so the turn refuses it
/// again without asking and tells the model so. A different call, even to
/// the same tool, is asked about as usual.
///
/// Only a person's no is kept, which a hook gives with
/// [`refusal::declined`](crate::approval::refusal::declined). A hook that
/// refuses for another reason may answer differently a moment later ("run
/// the tests first"), so it is asked every time.
///
/// Owned by the turn that keeps the [`TurnCounts`], so it lasts exactly as
/// long as one message from the person: their next message starts a turn
/// that remembers nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TurnRefusals(Vec<DeclinedCall>);

/// One call the person declined: what the model proposed and what it was told.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DeclinedCall {
    tool_name: String,
    arguments: serde_json::Value,
    reason: String,
}

impl TurnRefusals {
    /// Records that the person declined this call, with what the model was told.
    ///
    /// The arguments are the ones the model proposed. Two calls are the same
    /// call when their tool and their arguments are equal as JSON, whatever
    /// order an object's keys came in.
    pub(crate) fn record(&mut self, tool_name: &str, arguments: &serde_json::Value, reason: &str) {
        if self.refused(tool_name, arguments).is_some() {
            return;
        }
        self.0.push(DeclinedCall {
            tool_name: tool_name.to_string(),
            arguments: arguments.clone(),
            reason: reason.to_string(),
        });
    }

    /// What the model was told when the person declined this very call
    /// earlier in the turn, or `None` when they have not.
    pub(crate) fn refused(&self, tool_name: &str, arguments: &serde_json::Value) -> Option<&str> {
        self.0
            .iter()
            .find(|refused| refused.tool_name == tool_name && refused.arguments == *arguments)
            .map(|refused| refused.reason.as_str())
    }
}

/// Matches a tool name against a policy pattern.
///
/// Exact match, or a single trailing `*` acting as a prefix wildcard. That is
/// enough to name a whole MCP server's tools (`mcp__fs__*`) without pulling in
/// a glob dependency or letting a policy file express something subtle enough
/// to be misread.
///
/// # Examples
///
/// ```
/// use acton_ai::policy::name_matches;
///
/// assert!(name_matches("bash", "bash"));
/// assert!(!name_matches("bash", "bash_extra"));
/// assert!(name_matches("mcp__fs__*", "mcp__fs__read_file"));
/// assert!(!name_matches("mcp__fs__*", "mcp__net__fetch"));
/// assert!(name_matches("*", "anything"));
/// ```
#[must_use]
pub fn name_matches(pattern: &str, name: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => pattern == name,
    }
}

/// The static rules shared by tool advertisement and execution.
/// A deny pattern wins even when an allow pattern also matches.
pub(super) fn evaluate_name(
    allow: Option<&[String]>,
    deny: &[String],
    tool_name: &str,
) -> Result<(), (DenialReason, Decider)> {
    if deny.iter().any(|pattern| name_matches(pattern, tool_name)) {
        return Err((
            DenialReason::Denied {
                tool_name: tool_name.to_string(),
            },
            Decider::Denylist,
        ));
    }

    if let Some(allow) = allow {
        if !allow.iter().any(|pattern| name_matches(pattern, tool_name)) {
            return Err((
                DenialReason::NotAllowed {
                    tool_name: tool_name.to_string(),
                },
                Decider::Allowlist,
            ));
        }
    }

    Ok(())
}

/// Applies the static rules, then checks the per-turn cap at call time.
pub(crate) fn evaluate_rules(
    allow: Option<&[String]>,
    deny: &[String],
    caps: &BTreeMap<String, u32>,
    tool_name: &str,
    counts: &TurnCounts,
) -> Result<(), (DenialReason, Decider)> {
    evaluate_name(allow, deny, tool_name)?;

    // The cap is keyed by pattern too, so `mcp__fs__* = 5` caps a server as a
    // whole. The tightest matching cap wins, which keeps a specific entry
    // meaningful alongside a broad one.
    let cap = caps
        .iter()
        .filter(|(pattern, _)| name_matches(pattern, tool_name))
        .map(|(_, limit)| *limit)
        .min();

    if let Some(limit) = cap {
        let used = counts.used(tool_name);
        // `used >= limit`, not `used + 1 > limit`: the counts saturate at
        // `u32::MAX`, and the second form would overflow there rather than
        // keep refusing.
        if used >= limit {
            return Err((
                DenialReason::CapExceeded {
                    tool_name: tool_name.to_string(),
                    limit,
                    used,
                },
                Decider::PerTurnCap,
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_call_is_known_by_its_tool_and_its_arguments() {
        use serde_json::json;
        let mut refusals = TurnRefusals::default();
        let call = json!({"command": "rm -rf build", "timeout": 5});
        assert_eq!(refusals.refused("bash", &call), None);

        refusals.record("bash", &call, "no");
        // The first answer is the one that stands.
        refusals.record("bash", &call, "still no");

        assert_eq!(refusals.refused("bash", &call), Some("no"));
        // The order of an object's keys is not part of the call.
        let reordered = json!({"timeout": 5, "command": "rm -rf build"});
        assert_eq!(refusals.refused("bash", &reordered), Some("no"));
        // Another command, or the same arguments to another tool, is
        // another call.
        assert_eq!(refusals.refused("bash", &json!({"command": "ls"})), None);
        assert_eq!(refusals.refused("shell", &call), None);
    }

    fn caps(pairs: &[(&str, u32)]) -> BTreeMap<String, u32> {
        pairs
            .iter()
            .map(|(name, limit)| ((*name).to_string(), *limit))
            .collect()
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn exact_patterns_do_not_match_by_prefix() {
        assert!(name_matches("bash", "bash"));
        assert!(!name_matches("bash", "bashful"));
        assert!(!name_matches("bash", "rebash"));
    }

    #[test]
    fn a_trailing_star_matches_by_prefix() {
        assert!(name_matches("mcp__fs__*", "mcp__fs__read_file"));
        assert!(name_matches("mcp__fs__*", "mcp__fs__"));
        assert!(!name_matches("mcp__fs__*", "mcp__network__get"));
    }

    #[test]
    fn no_rules_admits_everything() {
        let verdict = evaluate_rules(None, &[], &BTreeMap::new(), "bash", &TurnCounts::new());
        assert!(verdict.is_ok());
    }

    #[test]
    fn an_allowlist_refuses_a_tool_it_does_not_name() {
        let allow = names(&["read_file"]);
        let (reason, decider) = evaluate_rules(
            Some(&allow),
            &[],
            &BTreeMap::new(),
            "mcp__fs__delete",
            &TurnCounts::new(),
        )
        .expect_err("a tool outside the allowlist must be refused");

        assert_eq!(decider, Decider::Allowlist);
        assert_eq!(
            reason,
            DenialReason::NotAllowed {
                tool_name: "mcp__fs__delete".to_string()
            }
        );
    }

    #[test]
    fn the_denylist_wins_over_the_allowlist() {
        let allow = names(&["bash"]);
        let deny = names(&["bash"]);
        let (_, decider) = evaluate_rules(
            Some(&allow),
            &deny,
            &BTreeMap::new(),
            "bash",
            &TurnCounts::new(),
        )
        .expect_err("a tool on both lists must be refused");

        assert_eq!(decider, Decider::Denylist);
    }

    #[test]
    fn a_cap_admits_exactly_its_limit_then_refuses() {
        let limits = caps(&[("bash", 2)]);
        let mut counts = TurnCounts::new();

        for call in 0..2 {
            evaluate_rules(None, &[], &limits, "bash", &counts)
                .unwrap_or_else(|_| panic!("call {call} must be admitted"));
            counts.record("bash");
        }

        let (reason, decider) = evaluate_rules(None, &[], &limits, "bash", &counts)
            .expect_err("the third call must be refused");

        assert_eq!(decider, Decider::PerTurnCap);
        assert_eq!(
            reason,
            DenialReason::CapExceeded {
                tool_name: "bash".to_string(),
                limit: 2,
                used: 2
            }
        );
    }

    #[test]
    fn a_cap_only_counts_its_own_tool() {
        let limits = caps(&[("bash", 1)]);
        let mut counts = TurnCounts::new();
        counts.record("read_file");
        counts.record("read_file");

        assert!(evaluate_rules(None, &[], &limits, "bash", &counts).is_ok());
    }

    #[test]
    fn the_tightest_matching_cap_wins() {
        let limits = caps(&[("mcp__fs__*", 5), ("mcp__fs__delete", 1)]);
        let mut counts = TurnCounts::new();
        counts.record("mcp__fs__delete");

        let (_, decider) = evaluate_rules(None, &[], &limits, "mcp__fs__delete", &counts)
            .expect_err("the specific cap of 1 must bind, not the broad cap of 5");

        assert_eq!(decider, Decider::PerTurnCap);
    }

    #[test]
    fn counts_saturate_rather_than_wrapping() {
        let mut counts = TurnCounts::new();
        for _ in 0..3 {
            counts.record("bash");
        }
        assert_eq!(counts.used("bash"), 3);
        assert_eq!(counts.used("never_called"), 0);
    }

    #[test]
    fn denial_reasons_render_something_a_model_can_act_on() {
        let reason = DenialReason::CapExceeded {
            tool_name: "bash".to_string(),
            limit: 2,
            used: 2,
        };
        let rendered = reason.to_string();
        assert!(rendered.contains("bash"), "names the tool: {rendered}");
        assert!(rendered.contains('2'), "names the limit: {rendered}");
    }

    #[test]
    fn an_audit_refusal_says_the_trail_is_degraded_and_for_how_long() {
        let with_error = DenialReason::AuditDegraded {
            failures: 3,
            last_error: Some("No space left on device".to_string()),
        }
        .to_string();
        assert!(
            with_error.contains("audit trail is degraded"),
            "{with_error}"
        );
        assert!(with_error.contains("3 append failure"), "{with_error}");
        assert!(
            with_error.contains("No space left on device"),
            "{with_error}"
        );
        assert!(with_error.contains("restarted"), "{with_error}");

        let without_error = DenialReason::AuditDegraded {
            failures: 1,
            last_error: None,
        }
        .to_string();
        assert!(!without_error.contains("last error"), "{without_error}");

        let unreachable = DenialReason::AuditUnreachable {
            error: "timed out".to_string(),
        }
        .to_string();
        assert!(
            unreachable.contains("could not be consulted"),
            "{unreachable}"
        );
        assert!(unreachable.contains("timed out"), "{unreachable}");
    }

    #[test]
    fn the_audit_guard_is_a_decider_in_its_own_right() {
        assert_eq!(Decider::AuditGuard.to_string(), "audit_guard");
        assert_eq!(
            serde_json::to_string(&Decider::AuditGuard).expect("serializes"),
            "\"audit_guard\""
        );
        assert_eq!(
            serde_json::from_str::<Decider>("\"audit_guard\"").expect("parses"),
            Decider::AuditGuard
        );
    }
}
