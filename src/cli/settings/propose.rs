//! Checking a change before anything is touched.

use super::catalog::{approval_shown, exact_dollars, grouped, number};
use super::{Entry, Id, Keep, Kind, Live, Sheet, When};
use crate::config::config_file::Edit;
use crate::config::list::{price_from, price_shown, price_typed, INPUT_PRICE, OUTPUT_PRICE};
use crate::config::loosening_words::price_down;
use std::collections::BTreeSet;

use crate::config::redact::Unprinted;
use crate::config::ApprovalMode;
use crate::llm::{ReasoningEffort, SamplingParams};
use crate::providers::{MoveMeans, ProviderInfo};

/// What the checks know about the configuration beyond the entries.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Context {
    /// The provider in use.
    pub(crate) provider: String,
    /// Providers the configuration gives no prices for.
    pub(crate) no_price: BTreeSet<String>,
    /// Providers with a cap in tokens of their own.
    pub(crate) token_capped: BTreeSet<String>,
    /// Providers that use the ChatGPT sign-in.
    pub(crate) on_sign_in: BTreeSet<String>,
    /// Whether spending that cannot be priced is let through.
    pub(crate) allow_unpriced: bool,
    /// Whether the configuration file has a cap in dollars on a provider
    /// other than the one in use.
    pub(crate) capped_elsewhere: bool,
    /// The approval mode the configuration file holds, which every chat
    /// without a flag starts with. A chat that is running may be on
    /// another.
    pub(crate) saved_approval: Option<String>,
    /// Whether commands run in the sandbox now.
    pub(crate) sandboxed: bool,
    /// Whether the next chat starts with the sandbox.
    pub(crate) sandbox_saved: bool,
    /// The workspace, as a person would type it, in a chat.
    pub(crate) workspace: Option<String>,
    /// The cap the configuration file holds, which the next chat starts
    /// with. A chat that is running may still have another.
    pub(crate) saved_cap: Option<f64>,
    /// The cap in dollars the file holds for the provider in use.
    pub(crate) saved_provider_cap: Option<f64>,
    /// The price the file gives the provider in use, input and output.
    pub(crate) saved_price: Option<(f64, f64)>,
    /// The token cap the configuration file holds for the provider in
    /// use.
    pub(crate) saved_token_cap: Option<u64>,
    /// The token cap the file holds for the whole ChatGPT sign-in.
    pub(crate) saved_sign_in_cap: Option<u64>,
    /// The reasoning effort and the temperature the chat's provider was
    /// started with, as they are shown. A request that sets neither is
    /// sent with these, so a running chat cannot go back to sending none.
    pub(crate) started_with: Vec<(Id, String)>,
    /// What a chat needs to know of each provider to say what moving to
    /// it means. Empty outside a chat.
    pub(crate) providers: Vec<ProviderInfo>,
}

impl Context {
    /// Whether the configuration file holds a cap in dollars, whatever
    /// this run was started with.
    fn capped(&self) -> bool {
        self.saved_cap.is_some() || self.saved_provider_cap.is_some() || self.capped_elsewhere
    }

    /// The providers with no price that no cap in tokens counts either,
    /// with `sign_in_capped` saying whether the ChatGPT sign-in has one:
    /// what a cap in dollars cannot see.
    fn unpriced(&self, sign_in_capped: bool) -> Vec<&str> {
        self.no_price
            .iter()
            .filter(|name| !self.token_capped.contains(*name))
            .filter(|name| !(sign_in_capped && self.on_sign_in.contains(*name)))
            .map(String::as_str)
            .collect()
    }

    /// Whether the token cap on the ChatGPT sign-in counts the provider in
    /// use.
    fn under_sign_in_cap(&self) -> bool {
        self.saved_sign_in_cap.is_some() && self.on_sign_in.contains(&self.provider)
    }
}

/// A change that takes away something that holds the model back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Loosening {
    /// What it means, a sentence a line.
    pub(crate) means: Unprinted<Vec<String>>,
    /// The word a person types to go ahead.
    pub(crate) word: Unprinted<String>,
}

/// What a move to `next` changes for the chat, as a sentence or two. `None`
/// for what this command does not say.
fn said_of(change: &MoveMeans, next: &ProviderInfo) -> Option<String> {
    Some(match change {
        // From one service to another it had left already, and the line that
        // reports the move names the place.
        MoveMeans::SentElsewhere { from, to } => {
            if from.hosted_host().is_some() {
                return None;
            }
            let host = to.hosted_host()?;
            format!(
                "Your next message sends this whole conversation to {host}. Until now it \
                 stayed on this machine or your own network."
            )
        }
        MoveMeans::LessRoom { from, to } => format!(
            "{} has room for {} tokens, less than the {} this chat has now. A \
             conversation longer than that is summarised or cut to fit on your next \
             message.",
            next.model,
            grouped(*to as u64),
            grouped(*from as u64),
        ),
        MoveMeans::EffortRefused(level) => format!(
            "This session's reasoning effort does not fit: {}. Your messages are refused \
             until you change it with /settings effort.",
            next.check_effort(*level).err()?
        ),
        MoveMeans::TemperatureRefused(_) => format!(
            "This session's temperature does not fit: {} is on a ChatGPT plan, which takes \
             none. Your messages are refused until you drop it with /settings temperature \
             default.",
            next.model
        ),
    })
}

/// A change that has been checked and can be carried out.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Proposal {
    pub(crate) id: Id,
    pub(crate) name: &'static str,
    /// The value before and after, as the list shows them.
    pub(crate) from: String,
    pub(crate) to: String,
    /// The new value as it would be typed. `None` goes back to the default.
    pub(crate) value: Option<String>,
    /// What saving it writes.
    pub(crate) edits: Vec<Edit>,
    /// What it does to the chat it is made in, when it can do anything.
    pub(crate) live: Option<Live>,
    pub(crate) when: When,
    pub(crate) loosens: Option<Loosening>,
    /// The session drops its own value and the chat goes back to the one
    /// it was started with from the configuration, which `value` and `to`
    /// then are.
    pub(crate) back_to_file: bool,
    /// Why the saved value is not, or will not be, the one in use, when
    /// something else comes first: a value the chat was started with, a
    /// flag, or the environment. For a first cap or a price, what it counts.
    pub(crate) comes_first: Option<String>,
    /// The table to add to the file with a move that is not saved itself:
    /// that of the model moved to, which the file does not name yet.
    pub(crate) adds: Option<Edit>,
    /// What there is to say of a model that was just added, a sentence
    /// each.
    pub(crate) notices: Vec<String>,
}

/// Why a change was not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No setting has that name.
    NoSuchSetting { named: String, words: Vec<String> },
    /// The setting is not changed here.
    Fixed { name: &'static str, why: String },
    /// The value is not one the setting takes.
    NotAValue { name: &'static str, takes: String },
    /// The value is what the setting already is.
    Unchanged { name: &'static str, shown: String },
    /// A chat cannot take the change, and it was asked to stay with the chat.
    NeedsSaving { name: &'static str },
    /// A chat cannot take the change, and it loosens something, so it is
    /// not saved without being asked to.
    AskedToSave { name: &'static str },
    /// The change would stop the next chat from starting, or make no sense.
    WouldBreak { name: &'static str, why: String },
    /// A running chat cannot drop a value its provider was started with.
    StartedWith { name: &'static str, held: String },
}

impl Refusal {
    /// The refusal as one or two sentences.
    pub(crate) fn said(&self) -> String {
        match self {
            Self::NoSuchSetting { named, words } => {
                format!(
                    "`{named}` is not a setting. The settings are: {}.",
                    words.join(", ")
                )
            }
            Self::Fixed { name, why } => format!("{name} is not changed here. {why}"),
            Self::NotAValue { name, takes } => format!("{name} takes {takes}."),
            Self::Unchanged { name, shown } => format!("{name} is unchanged ({shown})."),
            Self::NeedsSaving { name } => format!(
                "{name} is read when a chat starts, so it cannot change in this one. Leave \
                 out --session to save it for your next chat."
            ),
            Self::AskedToSave { name } => format!(
                "{name} is read when a chat starts, and this change takes away something \
                 that holds the model back, so it is saved only when you ask. Add --save to \
                 save it for your next chat."
            ),
            Self::WouldBreak { why, .. } => why.clone(),
            Self::StartedWith { name, held } => format!(
                "This chat was started with {name} {held} from the configuration, and a \
                 running chat cannot go back to sending none. Give a value to change it \
                 here, or leave out --session to take it out of the file for your next chat."
            ),
        }
    }
}

/// What a person asked a setting to become.
#[derive(Debug, Clone, PartialEq)]
enum Wanted {
    Default,
    Word(String),
    Whole(u64),
    Decimal(f64),
    /// What a million tokens of input cost, and of output.
    Price(f64, f64),
}

impl Entry {
    /// The values this setting takes, in words.
    pub(crate) fn takes(&self) -> String {
        let entry = self;
        let or_default = if entry.resets { ", or `default`" } else { "" };
        match &entry.kind {
            Kind::Choice(choices) if choices.is_empty() => "only `default` here".to_string(),
            Kind::Choice(choices) => {
                let values: Vec<&str> = choices.iter().map(|c| c.value.as_str()).collect();
                format!("one of {}{or_default}", values.join(", "))
            }
            Kind::Whole { least, most } if *most >= u64::from(u32::MAX) => {
                format!("a whole number of at least {}{or_default}", grouped(*least))
            }
            Kind::Whole { least, most } => format!(
                "a whole number from {} to {}{or_default}",
                grouped(*least),
                grouped(*most)
            ),
            Kind::Decimal { least, most } => {
                format!(
                    "a number from {} to {}{or_default}",
                    number(*least),
                    number(*most)
                )
            }
            Kind::Dollars => "an amount in dollars above zero, such as 5 or 2.50, or `none`".into(),
            Kind::Price => "two amounts in dollars for a million tokens, input and then output, \
                            such as 3/15, or `none`"
                .into(),
            Kind::Text => "a name without spaces".to_string(),
            Kind::Fixed(_) => "nothing".to_string(),
        }
    }
}

fn parse(entry: &Entry, raw: &str) -> Result<Wanted, Refusal> {
    let not_a_value = || Refusal::NotAValue {
        name: entry.name,
        takes: entry.takes(),
    };
    let text = raw.trim();
    let lowered = text.to_ascii_lowercase();
    let reset = lowered == "default"
        || (matches!(
            entry.id,
            Id::SpendCap | Id::ProviderCap | Id::TokenCap | Id::SignInCap | Id::Price
        ) && lowered == "none");
    if reset && entry.resets {
        return Ok(Wanted::Default);
    }
    // Digits with separators a person might type: `131,072`, `131_072`.
    let digits = || text.replace([',', '_'], "");
    match &entry.kind {
        Kind::Fixed(why) => Err(Refusal::Fixed {
            name: entry.name,
            why: why.clone(),
        }),
        Kind::Choice(choices) => choices
            .iter()
            .find(|choice| choice.value.eq_ignore_ascii_case(text))
            // Names of providers keep the case they were written in.
            .map(|choice| Wanted::Word(choice.value.clone()))
            // A provider can be named by its model, when only one has it.
            .or_else(|| {
                let mut with_model = choices
                    .iter()
                    .filter(|choice| entry.id == Id::Provider && choice.note == text);
                let only = with_model.next()?;
                with_model
                    .next()
                    .is_none()
                    .then(|| Wanted::Word(only.value.clone()))
            })
            .or_else(|| {
                let switch = choices.iter().any(|choice| choice.value == "on");
                match lowered.as_str() {
                    "true" | "yes" if switch => Some(Wanted::Word("on".to_string())),
                    "false" | "no" if switch => Some(Wanted::Word("off".to_string())),
                    _ => None,
                }
            })
            .ok_or_else(not_a_value),
        Kind::Whole { least, most } => digits()
            .parse::<u64>()
            .ok()
            .filter(|value| (least..=most).contains(&value))
            .map(Wanted::Whole)
            .ok_or_else(not_a_value),
        Kind::Decimal { least, most } => text
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite() && (*least..=*most).contains(value))
            .map(Wanted::Decimal)
            .ok_or_else(not_a_value),
        Kind::Dollars => digits()
            .trim_start_matches('$')
            .parse::<f64>()
            .ok()
            .filter(|amount| amount.is_finite() && *amount > 0.0 && *amount <= 1_000_000.0)
            .map(Wanted::Decimal)
            .ok_or_else(not_a_value),
        Kind::Price => {
            let amounts: Option<Vec<f64>> = text
                .split(|c: char| c == '/' || c.is_whitespace())
                .filter(|part| !part.is_empty())
                .map(|part| {
                    part.trim_start_matches('$')
                        .parse::<f64>()
                        .ok()
                        .filter(|amount| (0.0..=1_000_000.0).contains(amount))
                })
                .collect();
            match amounts.as_deref() {
                Some([input, output]) => Ok(Wanted::Price(*input, *output)),
                _ => Err(not_a_value()),
            }
        }
        Kind::Text => {
            let fits = !text.is_empty()
                && text.len() <= 200
                && !text.chars().any(|c| c.is_whitespace() || c.is_control());
            fits.then(|| Wanted::Word(text.to_string()))
                .ok_or_else(not_a_value)
        }
    }
}

impl Sheet {
    /// Where a change is kept when the person did not say.
    ///
    /// It is saved to the configuration file, so that it is there in
    /// every chat. Three kinds of change stay with the chat they are made
    /// in: one that takes away something that holds the model back, a
    /// move to another provider, and `default` for a value the session
    /// set itself, which undoes that. Each of them is saved only when
    /// the person asks for it.
    pub(crate) fn keeps(&self, named: &str, raw: &str) -> Keep {
        if !self.in_chat {
            return Keep::Saved;
        }
        let Some(entry) = self.find(named) else {
            return Keep::Saved;
        };
        if entry.id == Id::Provider {
            return Keep::ThisChat;
        }
        let own = matches!(
            entry.source,
            super::Source::ThisChat | super::Source::ThisSession
        );
        if own && matches!(parse(entry, raw), Ok(Wanted::Default)) {
            return Keep::ThisChat;
        }
        match self.propose(named, raw, Keep::Saved) {
            Ok(proposal) if proposal.loosens.is_some() => Keep::ThisChat,
            _ => Keep::Saved,
        }
    }

    /// Checks a change a person asked for.
    ///
    /// # Errors
    ///
    /// A [`Refusal`] says why the change cannot be made. Nothing has been
    /// touched either way.
    pub(crate) fn propose(&self, named: &str, raw: &str, keep: Keep) -> Result<Proposal, Refusal> {
        let entry = self.find(named).ok_or_else(|| Refusal::NoSuchSetting {
            named: named.trim().to_string(),
            words: self.words().into_iter().map(String::from).collect(),
        })?;
        let wanted = parse(entry, raw)?;
        let Some(key) = entry.key.clone() else {
            return Err(Refusal::Fixed {
                name: entry.name,
                why: "It has no key in the configuration.".to_string(),
            });
        };
        // A chat cannot take a value that is read when it starts. Outside a
        // chat every change is a saved one.
        // Nor one the runtime takes from the saved configuration only.
        let cap = matches!(
            entry.id,
            Id::SpendCap
                | Id::ProviderCap
                | Id::TokenCap
                | Id::SignInCap
                | Id::Unpriced
                | Id::Price
        );
        // What the runtime follows from the saved configuration by itself.
        let limit = matches!(
            entry.id,
            Id::Window | Id::Summaries | Id::ToolRounds | Id::RepeatedRounds
        );
        if self.in_chat && keep == Keep::ThisChat && (entry.when == When::NextChat || cap || limit)
        {
            return Err(Refusal::NeedsSaving { name: entry.name });
        }

        let (value, to) = self.outcome(entry, &wanted);
        // The provider was started with a value of its own, and sends it
        // with every request that does not name another. Taking the
        // setting back to its default therefore changes the file, and the
        // next chat, but not this one.
        let held = value
            .is_none()
            .then(|| {
                let started = &self.context.started_with;
                started.iter().find(|(id, _)| *id == entry.id)
            })
            .flatten()
            .filter(|_| self.in_chat);
        // What the file has for the next chat. The chat itself may be able
        // to take it now, when it was held back from an edit to the file.
        let waits = entry
            .next
            .as_deref()
            .filter(|_| !self.in_chat || entry.when == When::NextChat || held.is_some());
        // Saved for the next chat already, and asked for again.
        let pending_same = waits == Some(to.as_str());
        let same_now = value == entry.value && entry.next.is_none();
        // Saving a value that only this run has, from a flag or an earlier
        // change, is a change: the file does not hold it yet.
        let only_here = keep == Keep::Saved
            && matches!(
                entry.source,
                super::Source::ThisChat
                    | super::Source::ThisSession
                    | super::Source::Flag(_)
                    | super::Source::Override
            );
        if (same_now && !only_here) || pending_same {
            return Err(Refusal::Unchanged {
                name: entry.name,
                shown: to,
            });
        }
        self.would_break(entry, value.as_deref())?;
        if let (Some((_, held)), Keep::ThisChat) = (held, keep) {
            // The value is the session's own, laid over the one the chat
            // started with. Dropping it uncovers that one, and says so.
            let own = matches!(
                entry.source,
                super::Source::ThisChat | super::Source::ThisSession
            );
            if !own {
                return Err(Refusal::StartedWith {
                    name: entry.name,
                    held: held.clone(),
                });
            }
            return Ok(Proposal {
                id: entry.id,
                name: entry.name,
                from: entry.shown.clone(),
                to: held.clone(),
                value: Some(held.clone()),
                edits: Vec::new(),
                live: live(entry.id, None),
                when: entry.when,
                loosens: None,
                back_to_file: true,
                comes_first: None,
                adds: None,
                notices: Vec::new(),
            });
        }

        let edits = match (entry.id, value.as_deref()) {
            // The section's presence switches a sandbox on, and one with
            // only `enabled = true` in it would replace the CLI's own
            // profile with the library's. Taking the key out says "on".
            (Id::Sandbox, Some("on")) | (_, None) => vec![Edit::remove(key)],
            (Id::Sandbox, Some(_)) => vec![Edit::set(key, false)],
            (
                Id::Summaries
                | Id::AgentsMd
                | Id::KeepChanges
                | Id::Suggestions
                | Id::Notify
                | Id::DateLine
                | Id::Releases
                | Id::Unpriced,
                Some(word),
            ) => vec![Edit::set(key, word == "on")],
            (_, Some(_)) => match wanted {
                Wanted::Price(input, output) => {
                    let to = |name: &str, amount: f64| {
                        let key = key.iter().cloned().chain([name.to_string()]);
                        Edit::set(key, amount)
                    };
                    vec![to(INPUT_PRICE, input), to(OUTPUT_PRICE, output)]
                }
                _ => vec![Edit::set(key, toml_value(&wanted))],
            },
        };
        Ok(Proposal {
            id: entry.id,
            name: entry.name,
            from: waits.unwrap_or(&entry.shown).to_string(),
            live: live(entry.id, value.as_deref())
                .filter(|_| self.in_chat && held.is_none())
                // A cap changes under a chat whose runtime follows the
                // configuration's caps.
                .or((cap && self.in_chat && entry.when == When::AtOnce).then_some(Live::Caps))
                // So does a limit under a chat whose runtime follows the
                // configuration's limits.
                .or((limit && self.in_chat && entry.when == When::AtOnce).then_some(Live::Limits)),
            loosens: self.loosening(entry, value.as_deref(), &to, keep),
            to,
            value,
            edits,
            when: entry.when,
            back_to_file: false,
            comes_first: (keep == Keep::Saved)
                .then(|| self.comes_first(entry, held.map(|(_, held)| held.as_str())))
                .flatten()
                .or_else(|| self.first_cap(entry)),
            adds: None,
            notices: Vec::new(),
        })
    }

    /// What a first cap, or a new price, counts in a chat that is running,
    /// in a sentence.
    fn first_cap(&self, entry: &Entry) -> Option<String> {
        if entry.id == Id::Price {
            return (self.in_chat && entry.when == When::AtOnce).then(|| {
                "It also counts for what this chat used since you last opened it.".to_string()
            });
        }
        let first = match entry.id {
            Id::SpendCap | Id::ProviderCap => !self.context.capped(),
            Id::TokenCap => !self.context.capped() && self.context.saved_token_cap.is_none(),
            Id::SignInCap => self.context.saved_sign_in_cap.is_none(),
            _ => false,
        };
        (first && self.in_chat && entry.when == When::AtOnce).then(|| {
            "It counts everything since you last opened this chat, not only what comes next."
                .to_string()
        })
    }

    /// What stands between a saved value and its use, in a sentence.
    fn comes_first(&self, entry: &Entry, held: Option<&str>) -> Option<String> {
        if let Some(held) = held {
            return Some(format!(
                "This chat was started with {} {held}, and its provider sends that until \
                 the chat ends.",
                entry.name
            ));
        }
        match &entry.source {
            super::Source::Environment(variable) => Some(format!(
                "${variable} is set and comes before the file, so a chat started with it \
                 set does not use the saved value."
            )),
            // A running chat takes a value it can take over its flag.
            super::Source::Flag(_) | super::Source::Override
                if self.in_chat && entry.when == When::AtOnce =>
            {
                None
            }
            super::Source::Flag(flag) => Some(format!(
                "This run was started with {flag}, which comes before the file whenever \
                 it is given."
            )),
            super::Source::Override => Some(
                "This run was started with --set for it, which comes before the file \
                 whenever it is given."
                    .to_string(),
            ),
            _ => None,
        }
    }

    /// What a person is told before a running chat moves to another
    /// provider, when the move does more than change who answers. `None`
    /// when it does not, or outside a chat, where nothing moves.
    fn moving(&self, to: &str, keep: Keep) -> Option<Loosening> {
        if !self.in_chat {
            return None;
        }
        let named = |name: &str| self.context.providers.iter().find(|p| p.name == name);
        let (now, next) = (named(&self.context.provider)?, named(to)?);
        let mut means: Vec<String> = now
            .moving_to(next, &self.sent_with_the_chat())
            .iter()
            .filter_map(|change| said_of(change, next))
            .collect();
        if means.is_empty() {
            return None;
        }
        means.push(match keep {
            Keep::ThisChat => "This session remembers the choice. Nothing is saved.".to_string(),
            Keep::Saved => "For this session and, saved, for every new chat.".to_string(),
        });
        Some(Loosening {
            means: means.into(),
            word: to.to_string().into(),
        })
    }

    /// The effort and temperature that the chat sends itself, which go along
    /// when it moves. A provider's own stay behind.
    fn sent_with_the_chat(&self) -> SamplingParams {
        let sent = |id| {
            let own = self.entry(id).filter(|entry| {
                matches!(
                    entry.source,
                    super::Source::ThisSession | super::Source::ThisChat | super::Source::Flag(_)
                )
            });
            own.and_then(|entry| entry.value.as_deref())
        };
        SamplingParams {
            reasoning_effort: sent(Id::Effort).and_then(ReasoningEffort::from_name),
            temperature: sent(Id::Temperature).and_then(|value| value.parse().ok()),
            ..SamplingParams::default()
        }
    }

    /// The new value as it would be typed, and as the list would show it.
    fn outcome(&self, entry: &Entry, wanted: &Wanted) -> (Option<String>, String) {
        let value = match wanted {
            Wanted::Default => None,
            Wanted::Word(word) => Some(word.clone()),
            Wanted::Whole(count) => Some(count.to_string()),
            // A cap is kept as it was typed, however small.
            Wanted::Decimal(amount) if entry.kind == Kind::Dollars => Some(amount.to_string()),
            Wanted::Decimal(amount) => Some(number(*amount)),
            Wanted::Price(input, output) => Some(price_typed(*input, *output)),
        };
        let shown = match (entry.id, wanted) {
            (Id::Approval, Wanted::Word(word)) => word.parse::<ApprovalMode>().map_or_else(
                |_| word.clone(),
                |mode| approval_shown(mode.as_str()).to_string(),
            ),
            (Id::AgentsMd, Wanted::Word(word)) => {
                if word == "on" { "read" } else { "ignored" }.to_string()
            }
            (Id::AgentsMd, Wanted::Default) => "read".to_string(),
            (Id::SpendCap | Id::ProviderCap, Wanted::Decimal(amount)) => exact_dollars(*amount),
            (_, Wanted::Price(input, output)) => price_shown(*input, *output),
            (
                Id::SpendCap | Id::ProviderCap | Id::TokenCap | Id::SignInCap | Id::Price,
                Wanted::Default,
            ) => "none".to_string(),
            (Id::Window | Id::AnswerLimit | Id::TokenCap | Id::SignInCap, Wanted::Whole(count)) => {
                format!("{} tokens", grouped(*count))
            }
            (Id::ToolRounds, Wanted::Whole(count)) => format!("{} a turn", grouped(*count)),
            (Id::RepeatedRounds, Wanted::Whole(count)) => crate::config::list::repeats(*count),
            (Id::RepeatedRounds, Wanted::Default) => crate::config::list::repeats(
                u64::try_from(crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS).unwrap_or(u64::MAX),
            ),
            (Id::ToolRounds, Wanted::Default) => {
                format!("{} a turn", crate::prompt::DEFAULT_MAX_TOOL_ROUNDS)
            }
            (Id::RecordsLimit | Id::ChangesLimit, Wanted::Whole(limit)) => {
                crate::config::list::mebibytes(*limit)
            }
            (Id::RecordsLimit, Wanted::Default) => {
                crate::config::list::mebibytes(crate::record::DEFAULT_RECORDS_LIMIT_MB)
            }
            (Id::ChangesLimit, Wanted::Default) => {
                crate::config::list::mebibytes(crate::kept_files::DEFAULT_KEPT_LIMIT_MB)
            }
            (
                Id::KeepChanges | Id::Suggestions | Id::Notify | Id::DateLine | Id::Releases,
                Wanted::Default,
            ) => "on".to_string(),
            (Id::Unpriced, Wanted::Default) => "off".to_string(),
            (Id::Effort, Wanted::Default) => "the model's own".to_string(),
            (Id::Window, Wanted::Default) => "the model's own".to_string(),
            (Id::Summaries, Wanted::Default) => "on for a known window".to_string(),
            (_, Wanted::Default) => "the provider's own".to_string(),
            (_, Wanted::Word(word)) => word.clone(),
            (_, Wanted::Whole(count)) => grouped(*count),
            (_, Wanted::Decimal(amount)) => number(*amount),
        };
        (value, shown)
    }

    /// What a launch would refuse, found now instead of at the next start.
    fn would_break(&self, entry: &Entry, value: Option<&str>) -> Result<(), Refusal> {
        let context = &self.context;
        let unpriced = context.unpriced(context.saved_sign_in_cap.is_some());
        if matches!(entry.id, Id::SpendCap | Id::ProviderCap)
            && value.is_some()
            && !context.allow_unpriced
            && !unpriced.is_empty()
        {
            let theirs = unpriced.join(" and ");
            // The list has a row for the price of the provider in use.
            let how = if unpriced
                .iter()
                .all(|name| context.on_sign_in.contains(*name))
            {
                // A plan has no price to give.
                "Set `sign-in-cap` first, such as 2000000: it holds your ChatGPT plan in tokens."
                    .to_string()
            } else if unpriced == [context.provider.as_str()] {
                "Set its `price` first, such as 3/15 for $3 a million tokens in and $15 out."
                    .to_string()
            } else {
                let tables: Vec<String> = unpriced
                    .iter()
                    .map(|name| format!("[providers.{name}.pricing]"))
                    .collect();
                format!(
                    "Add input_per_mtok and output_per_mtok under {} first.",
                    tables.join(" and ")
                )
            };
            return Err(Refusal::WouldBreak {
                name: entry.name,
                why: format!(
                    "A cap is counted with the prices in the configuration, and {theirs} {} \
                     none, so the next chat would refuse to start. {how}",
                    if unpriced.len() == 1 { "has" } else { "have" },
                ),
            });
        }
        if entry.id == Id::Unpriced
            && value != Some("on")
            && context.capped()
            && !unpriced.is_empty()
        {
            return Err(Refusal::WouldBreak {
                name: entry.name,
                why: format!(
                    "The configuration has a cap in dollars, and {} no prices to count it with \
                     and no cap in tokens. This setting is what lets a chat start. Give prices \
                     or a cap in tokens first.",
                    if unpriced.len() == 1 {
                        format!("{} has", unpriced[0])
                    } else {
                        format!("{} have", unpriced.join(" and "))
                    },
                ),
            });
        }
        // Taken away from under a cap in dollars, it leaves nothing to
        // count the cap with.
        if entry.id == Id::Price
            && value.is_none()
            && context.capped()
            && context.saved_token_cap.is_none()
            && !context.under_sign_in_cap()
            && !context.allow_unpriced
        {
            return Err(Refusal::WouldBreak {
                name: entry.name,
                why: format!(
                    "The configuration has a cap in dollars, which is counted with prices, and \
                     {} has no cap in tokens. Take the cap away first, or give another price.",
                    context.provider,
                ),
            });
        }
        // Providers on the sign-in that only its cap lets past a dollar
        // cap.
        if entry.id == Id::SignInCap
            && value.is_none()
            && context.capped()
            && !context.allow_unpriced
        {
            let left: Vec<&str> = context
                .unpriced(false)
                .into_iter()
                .filter(|name| context.on_sign_in.contains(*name))
                .collect();
            if !left.is_empty() {
                return Err(Refusal::WouldBreak {
                    name: entry.name,
                    why: format!(
                        "The configuration has a cap in dollars, and {} no prices to count it \
                         with. This cap is what lets a chat start. Lower or raise it, or take \
                         the cap in dollars away first.",
                        if left.len() == 1 {
                            format!("{} has", left[0])
                        } else {
                            format!("{} have", left.join(" and "))
                        },
                    ),
                });
            }
        }
        // A provider with no prices is let past a dollar cap only by a
        // cap in tokens, its own or the one on its sign-in.
        if entry.id == Id::TokenCap
            && value.is_none()
            // A cap on the whole run or on any one provider.
            && context.capped()
            && context.no_price.contains(&context.provider)
            && !context.under_sign_in_cap()
            && !context.allow_unpriced
        {
            let known = context
                .providers
                .iter()
                .find(|it| it.name == context.provider);
            let service = known.map_or(&context.provider, |it| &it.service);
            return Err(Refusal::WouldBreak {
                name: entry.name,
                why: format!(
                    "The configuration has a cap in dollars, and {provider} has no \
                     prices to count it with. Its token cap is what lets a chat on it \
                     start. Lower or raise the cap, or add input_per_mtok and \
                     output_per_mtok under {table} first.",
                    provider = context.provider,
                    table = crate::config::models::price_table(service, &context.provider),
                ),
            });
        }
        Ok(())
    }

    /// Whether the change loosens what holds the model back, and what a
    /// person is told before they confirm it.
    fn loosening(
        &self,
        entry: &Entry,
        value: Option<&str>,
        to: &str,
        keep: Keep,
    ) -> Option<Loosening> {
        let context = &self.context;
        let kept = match (keep, self.in_chat) {
            (Keep::ThisChat, _) => "For this chat only. Nothing is saved.".to_string(),
            // Said before the person has confirmed, so nothing is saved yet.
            (Keep::Saved, true) if entry.when == When::AtOnce && value.is_some() => {
                "Once you confirm, it counts in this chat and is saved for every chat after it."
                    .to_string()
            }
            (Keep::Saved, true) => "Once you confirm, it is saved for your next chat. This chat \
                                    keeps what it started with."
                .to_string(),
            (Keep::Saved, false) => {
                "Once you confirm, it is saved for every chat from now on.".to_string()
            }
        };
        if entry.id == Id::Provider {
            return self.moving(value?, keep);
        }
        // A saved mode replaces the one in the file, so it is measured
        // against that one: a chat put on `auto` for the session, over a
        // file that says `deny`, loosens the file by saving `ask`.
        let strictness = |mode: &str| match mode {
            "deny" => 0,
            "auto" => 2,
            _ => 1,
        };
        let in_file = context.saved_approval.as_deref().unwrap_or("ask");
        let means = match (entry.id, value) {
            (Id::Approval, Some(mode))
                if mode != "auto"
                    && keep == Keep::Saved
                    && strictness(mode) > strictness(in_file) =>
            {
                vec![format!(
                    "The configuration file has approval {in_file}, which refuses every tool \
                     that can change something. Saved as {mode}, every new chat can let the \
                     model change things once you say yes."
                )]
            }
            (Id::Approval, Some("auto")) => {
                let sandbox = match (context.sandboxed, &context.workspace) {
                    (true, Some(workspace)) if cfg!(target_os = "linux") => format!(
                        "The sandbox stays on: a command still cannot write outside {workspace}."
                    ),
                    (true, _) if cfg!(target_os = "linux") => {
                        "The sandbox stays on: a command still cannot write outside the \
                         workspace."
                            .to_string()
                    }
                    (true, _) => "The sandbox stays on, but on this system it does not stop a \
                                  command from writing outside the workspace."
                        .to_string(),
                    (false, _) => {
                        "The sandbox is off too, so nothing else holds a command back.".to_string()
                    }
                };
                vec![
                    "The model will run shell commands and write files without showing you first."
                        .to_string(),
                    sandbox,
                ]
            }
            (Id::Sandbox, Some("off")) => vec![
                "Commands the model runs will be able to write anywhere you can, and will see \
                 your environment, API keys included."
                    .to_string(),
            ],
            (Id::Unpriced, Some("on")) if !context.allow_unpriced => vec![
                "A provider without prices may be used, and no cap in dollars counts what it \
                 costs."
                    .to_string(),
            ],
            (Id::Price, _) => {
                let capped = context.saved_cap.is_some() || context.saved_provider_cap.is_some();
                let old = context.saved_price.filter(|_| capped)?;
                let price = value.and_then(price_from);
                if price.is_some_and(|new| new.0 >= old.0 && new.1 >= old.1) {
                    return None;
                }
                vec![price_down(&context.provider, old, price).1]
            }
            (Id::SpendCap, None) if context.saved_cap.is_some() => {
                vec!["Nothing will stop a run on what it has spent.".to_string()]
            }
            (Id::ProviderCap, None) if context.saved_provider_cap.is_some() => {
                vec![format!(
                    "Nothing will stop a run on what it has spent on {}.",
                    context.provider
                )]
            }
            (Id::ProviderCap, Some(new)) => {
                let before = context.saved_provider_cap?;
                let after: f64 = new.parse().ok()?;
                if after <= before {
                    return None;
                }
                vec![format!(
                    "A run may spend up to {to} on {} before it is stopped.",
                    context.provider
                )]
            }
            (Id::TokenCap, None) if context.saved_token_cap.is_some() => {
                vec![format!(
                    "Nothing will stop a run on the tokens it has used on {}.",
                    context.provider
                )]
            }
            (Id::TokenCap, Some(new)) => {
                let before = context.saved_token_cap?;
                let after: u64 = new.parse().ok()?;
                if after <= before {
                    return None;
                }
                vec![format!(
                    "A run may use up to {to} on {} before it is stopped.",
                    context.provider
                )]
            }
            (Id::SignInCap, None) if context.saved_sign_in_cap.is_some() => {
                vec![
                    "Nothing will stop a run on the tokens your ChatGPT plan's providers have \
                     used together."
                        .to_string(),
                ]
            }
            (Id::SignInCap, Some(new)) => {
                let before = context.saved_sign_in_cap?;
                let after: u64 = new.parse().ok()?;
                if after <= before {
                    return None;
                }
                vec![format!(
                    "The providers on your ChatGPT plan may use up to {to} together before a \
                     run is stopped."
                )]
            }
            (Id::SpendCap, Some(new)) => {
                // Against the cap the file holds, which is the one being
                // replaced: a chat that is running may have another.
                let before = context.saved_cap?;
                let after: f64 = new.parse().ok()?;
                if after <= before {
                    return None;
                }
                vec![format!("A run may spend up to {to} before it is stopped.")]
            }
            _ => return None,
        };
        Some(Loosening {
            means: means.into_iter().chain([kept]).collect::<Vec<_>>().into(),
            word: value.unwrap_or("none").to_string().into(),
        })
    }
}

fn toml_value(wanted: &Wanted) -> toml::Value {
    match wanted {
        Wanted::Default => toml::Value::String(String::new()),
        Wanted::Word(word) => toml::Value::String(word.clone()),
        Wanted::Whole(count) => toml::Value::Integer(i64::try_from(*count).unwrap_or(i64::MAX)),
        Wanted::Decimal(amount) => toml::Value::Float(*amount),
        Wanted::Price(input, output) => crate::config::SettingKind::price(*input, *output),
    }
}

/// What a value does to a running chat, for the settings a chat can take.
fn live(id: Id, value: Option<&str>) -> Option<Live> {
    match id {
        Id::Approval => value?.parse().ok().map(Live::Approval),
        Id::Provider => value.map(|name| Live::Provider(name.to_string())),
        Id::Effort => match value {
            None => Some(Live::Effort(None)),
            Some(level) => ReasoningEffort::from_name(level).map(|level| Live::Effort(Some(level))),
        },
        Id::Temperature => match value {
            None => Some(Live::Temperature(None)),
            Some(number) => number.parse().ok().map(|n| Live::Temperature(Some(n))),
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::catalog::tests::{running, sheet_of, FILE};
    use super::*;
    use crate::config::config_file::edited;

    fn in_chat() -> Sheet {
        sheet_of(FILE, Some(&running()))
    }

    /// A change is saved when the person does not say where to keep it.
    /// What loosens, a move to another provider, and `default` for a
    /// value the session set itself stay with the chat.
    #[test]
    fn a_change_is_saved_unless_it_belongs_to_the_chat() {
        let mut sheet = in_chat();
        assert_eq!(sheet.keeps("temperature", "0.2"), Keep::Saved);
        assert_eq!(sheet.keeps("context", "65536"), Keep::Saved);
        assert_eq!(sheet.keeps("approval", "deny"), Keep::Saved);
        assert_eq!(sheet.keeps("approval", "auto"), Keep::ThisChat);
        // Where there is no sandbox unless the file sets one up, "off"
        // loosens nothing: the change is refused when it is proposed.
        let sandbox_off = if crate::safe_defaults::SANDBOX_BY_DEFAULT {
            Keep::ThisChat
        } else {
            Keep::Saved
        };
        assert_eq!(sheet.keeps("sandbox", "off"), sandbox_off);
        assert_eq!(sheet.keeps("provider", "claude"), Keep::ThisChat);

        // The file's own value is taken out of the file.
        assert_eq!(sheet.keeps("temperature", "default"), Keep::Saved);
        let own = sheet
            .propose("temperature", "0.2", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&own, Keep::ThisChat);
        assert_eq!(sheet.keeps("temperature", "default"), Keep::ThisChat);
    }

    /// The file refuses every tool that can change something. `ask` is
    /// looser than that, so it stays with the chat unless the person asks
    /// for it to be saved, and saving it waits for its word. The measure
    /// is the file, not the chat: a session on `auto` over the same file
    /// loosens the file just as much by saving `ask`.
    #[test]
    fn a_mode_looser_than_the_files_is_not_saved_without_being_asked() {
        let strict = FILE.replace("approval = \"ask\"", "approval = \"deny\"");
        let mut chat = running();
        chat.approval = crate::config::ApprovalMode::Deny;
        let mut sheet = sheet_of(&strict, Some(&chat));

        assert_eq!(sheet.keeps("approval", "ask"), Keep::ThisChat);
        let here = sheet
            .propose("approval", "ask", Keep::ThisChat)
            .expect("a valid change");
        assert_eq!(here.loosens, None, "the chat only asks before it acts");
        let saved = sheet
            .propose("approval", "ask", Keep::Saved)
            .expect("a valid change");
        let loosens = saved.loosens.expect("the file is loosened");
        assert_eq!(loosens.word, "ask");
        assert!(loosens.means[0].contains("approval deny"), "{loosens:?}");

        // The session goes to `auto`, and then back to `ask`.
        let auto = sheet
            .propose("approval", "auto", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&auto, Keep::ThisChat);
        assert_eq!(sheet.keeps("approval", "ask"), Keep::ThisChat);
        let back = sheet
            .propose("approval", "ask", Keep::ThisChat)
            .expect("a valid change");
        assert_eq!(back.loosens, None);
        assert!(sheet
            .propose("approval", "ask", Keep::Saved)
            .expect("a valid change")
            .loosens
            .is_some());
        // What the file already says is saved freely.
        assert_eq!(sheet.keeps("approval", "deny"), Keep::Saved);
    }

    /// The file holds a spend cap and this run was started without it,
    /// with `--unset`. Taking the cap out of the file still loosens.
    #[test]
    fn taking_the_files_cap_away_loosens_whatever_this_run_started_with() {
        use super::super::catalog::tests::origins;
        use super::super::catalog::{sheet, Flags, Launch};
        let capped = format!("{FILE}\n[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n");
        let run = format!("{FILE}\n[budget]\nallow_unpriced = true\n");
        let config = crate::config::from_str(&run).expect("a configuration");
        let origins = origins(&capped, &[&["budget", "total_usd"]]);
        let sheet = sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: None,
            },
            Some(&running()),
        )
        .expect("a sheet");

        assert_eq!(sheet.keeps("spend cap", "none"), Keep::ThisChat);
        let gone = sheet
            .propose("spend cap", "none", Keep::Saved)
            .expect("a valid change");
        assert!(gone.loosens.is_some(), "{gone:?}");
        let higher = sheet
            .propose("spend cap", "10", Keep::Saved)
            .expect("a valid change");
        assert!(higher.loosens.is_some(), "{higher:?}");
    }

    /// The chat was started with a temperature from the file. Saving the
    /// default takes it out of the file, and says why this chat goes on
    /// sending it.
    #[test]
    fn a_saved_value_that_is_not_in_use_says_what_comes_first() {
        let sheet = in_chat();
        let saved = sheet
            .propose("temperature", "default", Keep::Saved)
            .expect("a valid change");
        assert_eq!(saved.live, None);
        let why = saved.comes_first.expect("said");
        assert!(why.contains("started with temperature 0.7"), "{why}");

        // A value the chat takes at once has nothing in its way.
        let taken = sheet
            .propose("temperature", "0.2", Keep::Saved)
            .expect("a valid change");
        assert_eq!(taken.comes_first, None);
    }

    /// Moving a running chat to another provider is said before it is
    /// done when it does more than change who answers: the conversation
    /// leaves the machine, the window gets smaller, or a setting of the
    /// session's is not sent any more.
    #[test]
    fn a_move_to_another_provider_says_what_it_means_first() {
        use super::super::catalog::tests::relist;
        let relist = relist();
        let mut sheet = sheet_of(FILE, Some(&relist.on("local")));
        let provider = sheet.entry(Id::Provider).expect("listed");
        assert_eq!(provider.when, When::AtOnce);

        let moving = sheet
            .propose("provider", "claude", Keep::ThisChat)
            .expect("a configured provider");
        assert_eq!(moving.live, Some(Live::Provider("claude".to_string())));
        let said = moving.loosens.expect("it is said first");
        assert_eq!(said.word, "claude");
        assert_eq!(said.means.len(), 3, "{:#?}", said.means);
        assert!(
            said.means[0].contains("sends this whole conversation to api.anthropic.com"),
            "{}",
            said.means[0]
        );
        assert!(
            said.means[1].contains("room for 64,000 tokens, less than the 131,072"),
            "{}",
            said.means[1]
        );
        assert!(said.means[2].contains("This session remembers the choice"));

        // By its model's name too, when only one provider has it.
        let by_model = sheet
            .propose("provider", "claude-opus-5-6", Keep::ThisChat)
            .expect("the model names its provider");
        assert_eq!(by_model.value.as_deref(), Some("claude"));

        // An effort the session set that the next model lacks is said
        // before the move.
        let minimal = sheet
            .propose("effort", "minimal", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&minimal, Keep::ThisChat);
        let said = sheet
            .propose("provider", "claude", Keep::ThisChat)
            .expect("a configured provider")
            .loosens
            .expect("it is said first");
        assert!(
            said.means
                .iter()
                .any(|line| line.contains("claude-opus-5-6 has no `minimal`. It takes low")),
            "{:#?}",
            said.means
        );

        // Outside a chat nothing moves: it is a saved default like any other.
        let outside = sheet_of(FILE, None);
        let saved = outside
            .propose("provider", "claude", Keep::Saved)
            .expect("a configured provider");
        assert_eq!((saved.live, saved.loosens), (None, None));
    }

    /// A session can bring an effort to a model that takes none. Its
    /// messages are refused, so the person must be able to drop it.
    #[test]
    fn an_effort_brought_to_a_model_without_any_can_be_dropped() {
        use super::super::catalog::tests::relist;
        let file = FILE.replace("claude-opus-5-6", "claude-haiku-4-5");
        let relist = relist();
        let mut chat = relist.on("claude");
        chat.remembered = crate::config::conversation::ConversationSettings::read(Some(
            r#"{"provider":"claude","reasoning_effort":"high"}"#,
        ));
        let sheet = sheet_of(&file, Some(&chat));
        assert_eq!(sheet.entry(Id::Effort).expect("listed").shown, "high");
        let dropped = sheet
            .propose("effort", "default", Keep::ThisChat)
            .expect("it can be dropped");
        assert_eq!(dropped.live, Some(Live::Effort(None)));
        assert_eq!(
            sheet
                .propose("effort", "low", Keep::ThisChat)
                .expect_err("the model takes none")
                .said(),
            "reasoning effort takes only `default` here."
        );
    }

    /// A ChatGPT plan takes no temperature. A chat that sends its own is told
    /// before it moves there, and can drop it once it has.
    #[test]
    fn a_temperature_brought_to_a_plan_is_said_first_and_can_be_dropped() {
        use super::super::catalog::tests::relist;
        let file = FILE
            .replace("type = \"anthropic\"", "type = \"chatgpt\"")
            .replace("api_key = \"sk-ant-not-a-real-key\"\n", "");
        assert_ne!(file, FILE);
        let mut relist = relist();
        relist.config = crate::config::from_str(&file).expect("a configuration");
        let mut sheet = sheet_of(&file, Some(&relist.on("local")));
        let moving = |sheet: &Sheet| {
            sheet
                .propose("provider", "claude", Keep::ThisChat)
                .expect("a configured provider")
                .loosens
                .expect("it is said first")
                .means
                .join("\n")
        };
        assert!(!moving(&sheet).contains("temperature"));
        let own = sheet
            .propose("temperature", "0.2", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&own, Keep::ThisChat);
        let said = moving(&sheet);
        assert!(
            said.contains("is on a ChatGPT plan, which takes none"),
            "{said}"
        );
        assert!(said.contains("/settings temperature default"), "{said}");

        let mut chat = relist.on("claude");
        chat.remembered = crate::config::conversation::ConversationSettings::read(Some(
            r#"{"provider":"claude","temperature":0.2}"#,
        ));
        let there = sheet_of(&file, Some(&chat));
        let dropped = there
            .propose("temperature", "default", Keep::ThisChat)
            .expect("it can be dropped");
        assert_eq!(dropped.live, Some(Live::Temperature(None)));
        assert_eq!(
            there
                .propose("temperature", "0.3", Keep::ThisChat)
                .expect_err("the plan takes none")
                .said(),
            "temperature takes only `default` here."
        );
    }

    /// From a hosted model to one on this machine, with room to spare,
    /// there is nothing to warn of.
    #[test]
    fn a_move_that_only_changes_who_answers_needs_no_word() {
        use super::super::catalog::tests::relist;
        let relist = relist();
        let mut chat = relist.on("claude");
        chat.remembered = crate::config::conversation::ConversationSettings::read(Some(
            r#"{"provider":"claude"}"#,
        ));
        let sheet = sheet_of(FILE, Some(&chat));
        let provider = sheet.entry(Id::Provider).expect("listed");
        assert_eq!(
            (provider.shown.as_str(), provider.source.shown().as_str()),
            ("claude", "this session")
        );
        let back = sheet
            .propose("provider", "local", Keep::ThisChat)
            .expect("a configured provider");
        assert_eq!(back.loosens, None);
        assert_eq!(back.live, Some(Live::Provider("local".to_string())));
    }

    /// The file after a proposal's edits.
    fn saved(proposal: &Proposal) -> String {
        edited(FILE, &proposal.edits).expect("the edits fit the file")
    }

    #[test]
    fn a_value_is_checked_against_what_the_setting_takes() {
        let sheet = in_chat();
        let refused = |named: &str, raw: &str| {
            sheet
                .propose(named, raw, Keep::Saved)
                .expect_err("not a value")
                .said()
        };

        assert_eq!(
            refused("temperature", "warm"),
            "temperature takes a number from 0 to 2, or `default`."
        );
        assert_eq!(refused("temperature", "2.5"), refused("temperature", "NaN"));
        assert_eq!(
            refused("effort", "extreme"),
            "reasoning effort takes one of none, minimal, low, medium, high, xhigh, max, or `default`."
        );
        assert_eq!(
            refused("approval", "sometimes"),
            "approval takes one of ask, auto, deny."
        );
        assert!(refused("context", "12").contains("from 1,024 to"));
        assert!(refused("cap", "-3").contains("above zero"));
        assert!(refused("cap", "0").contains("above zero"));
        assert!(refused("model", "two words").contains("without spaces"));
        assert!(refused("provider", "nobody").contains("one of claude, local"));
        assert!(refused("volume", "11").contains("`volume` is not a setting"));
        assert!(refused("key", "sk-123").contains("never typed here"));
        assert!(refused("workspace", "/tmp").contains("chosen when a chat starts"));
    }

    #[test]
    fn a_value_can_be_typed_the_ways_people_type_it() {
        let sheet = in_chat();
        let to = |named: &str, raw: &str| {
            sheet
                .propose(named, raw, Keep::Saved)
                .unwrap_or_else(|refusal| panic!("{named} {raw}: {}", refusal.said()))
                .to
        };

        assert_eq!(to("context", "65,536"), "65,536 tokens");
        assert_eq!(to("context", "65_536"), "65,536 tokens");
        let priced = sheet_of(PRICED, None);
        let small = priced
            .propose("cap", "0.0005", Keep::Saved)
            .expect("an amount");
        assert_eq!(small.to, "$0.0005");
        assert_eq!(small.value.as_deref(), Some("0.0005"));
        let cap = |raw: &str| priced.propose("cap", raw, Keep::Saved).map(|p| p.to);
        assert_eq!(cap("$2.50").as_deref(), Ok("$2.50"));
        assert_eq!(cap("7").as_deref(), Ok("$7.00"));
        assert_eq!(cap("1,000").as_deref(), Ok("$1,000.00"));
        assert_eq!(to("effort", "HIGH"), "high");
        assert_eq!(to("summaries", "false"), "off");
        assert_eq!(to("agents", "no"), "ignored");
        assert_eq!(to("temperature", "default"), "the provider's own");
        assert_eq!(to("approval", "deny"), "refuses changes");
    }

    #[test]
    fn what_is_already_so_is_not_changed_again() {
        let sheet = in_chat();
        assert_eq!(
            sheet
                .propose("approval", "ask", Keep::ThisChat)
                .expect_err("already ask")
                .said(),
            "approval is unchanged (asks before changes)."
        );
        assert!(matches!(
            sheet.propose("temperature", "0.70", Keep::Saved),
            Err(Refusal::Unchanged { .. })
        ));
        // Nothing sets the effort, so `default` changes nothing.
        assert!(matches!(
            sheet.propose("effort", "default", Keep::Saved),
            Err(Refusal::Unchanged { .. })
        ));
    }

    #[test]
    fn a_value_only_this_chat_has_can_still_be_saved() {
        let mut sheet = in_chat();
        let here = sheet
            .propose("effort", "high", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&here, Keep::ThisChat);

        assert!(matches!(
            sheet.propose("effort", "high", Keep::ThisChat),
            Err(Refusal::Unchanged { .. })
        ));
        let kept = sheet
            .propose("effort", "high", Keep::Saved)
            .expect("the file does not hold it yet");
        assert!(saved(&kept).contains("reasoning_effort = \"high\""));
    }

    #[test]
    fn a_setting_read_at_the_start_is_never_said_to_change_a_running_chat() {
        let sheet = in_chat();

        let refusal = sheet
            .propose("context", "65536", Keep::ThisChat)
            .expect_err("a chat cannot take it");
        assert!(refusal.said().contains("read when a chat starts"));

        let proposal = sheet
            .propose("context", "65536", Keep::Saved)
            .expect("saving it is fine");
        assert_eq!(proposal.when, When::NextChat);
        assert_eq!(proposal.live, None);
        assert!(saved(&proposal).contains("context_window_tokens = 65536"));
    }

    #[test]
    fn the_settings_a_chat_can_take_say_what_to_do_to_it() {
        let sheet = in_chat();
        let live = |named: &str, raw: &str| {
            sheet
                .propose(named, raw, Keep::ThisChat)
                .expect("a valid change")
                .live
        };

        assert_eq!(
            live("approval", "deny"),
            Some(Live::Approval(ApprovalMode::Deny))
        );
        assert_eq!(
            live("effort", "low"),
            Some(Live::Effort(Some(ReasoningEffort::Low)))
        );
        assert_eq!(live("temperature", "0"), Some(Live::Temperature(Some(0.0))));

        // Outside a chat there is nothing for a change to take effect in.
        let outside = sheet_of(FILE, None);
        let proposal = outside
            .propose("effort", "low", Keep::Saved)
            .expect("a valid change");
        assert_eq!(proposal.live, None);
    }

    /// The provider sends what it was started with on every request that
    /// names nothing else. So a chat can drop a value it gave itself, and
    /// cannot drop one the configuration gave its provider.
    #[test]
    fn a_chat_goes_back_to_the_default_only_where_its_provider_holds_no_value() {
        let mut sheet = in_chat();

        // Nothing in the file sets the effort: what this chat set, it can
        // take back.
        let high = sheet
            .propose("effort", "high", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&high, Keep::ThisChat);
        let back = sheet
            .propose("effort", "default", Keep::ThisChat)
            .expect("the chat set it, so the chat can drop it");
        assert_eq!(back.live, Some(Live::Effort(None)));

        // The file sets the temperature, and the provider was started
        // with it.
        let refused = sheet
            .propose("temperature", "default", Keep::ThisChat)
            .expect_err("the provider would go on sending 0.7");
        assert_eq!(
            refused,
            Refusal::StartedWith {
                name: "temperature",
                held: "0.7".to_string()
            }
        );
        assert!(refused.said().contains("started with temperature 0.7"));
        // After the session has given itself another value, dropping that
        // uncovers 0.7, and the change says so.
        let cooler = sheet
            .propose("temperature", "0.2", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&cooler, Keep::ThisChat);
        let listed = sheet.entry(Id::Temperature).expect("listed");
        assert_eq!(listed.source.shown(), "this session");
        let back = sheet
            .propose("temperature", "default", Keep::ThisChat)
            .expect("the session set it, so the session can drop it");
        assert_eq!((back.from.as_str(), back.to.as_str()), ("0.2", "0.7"));
        assert_eq!(back.live, Some(Live::Temperature(None)));
        assert!(back.edits.is_empty(), "nothing is written to the file");
        let mut dropped = sheet.clone();
        dropped.accept(&back, Keep::ThisChat);
        let listed = dropped.entry(Id::Temperature).expect("listed");
        assert_eq!(listed.shown, "0.7");
        assert_eq!(listed.source.shown(), "config file");

        // Saved, it comes out of the file for the next chat, and this
        // chat is told nothing and keeps what it has.
        let saved_default = sheet
            .propose("temperature", "default", Keep::Saved)
            .expect("a valid change");
        assert_eq!(saved_default.live, None);
        assert!(!saved(&saved_default).contains("temperature"));
        sheet.accept(&saved_default, Keep::Saved);
        let temperature = sheet.entry(Id::Temperature).expect("listed");
        assert_eq!(temperature.shown, "0.2", "this chat still sends 0.2");
        assert_eq!(temperature.next.as_deref(), Some("the provider's own"));

        // Outside a chat nothing is running to hold a value.
        let outside = sheet_of(FILE, None);
        assert!(outside
            .propose("temperature", "default", Keep::Saved)
            .is_ok());
    }

    #[test]
    fn a_cap_is_compared_with_the_one_saved_not_the_one_running() {
        const CAPPED: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

[providers.local.pricing]
input_per_mtok = 1.0
output_per_mtok = 2.0

[budget]
total_usd = 5.0
"#;
        let mut sheet = sheet_of(CAPPED, Some(&running()));
        let lower = sheet
            .propose("cap", "1", Keep::Saved)
            .expect("a valid change");
        assert_eq!(lower.loosens, None, "a lower cap loosens nothing");
        sheet.accept(&lower, Keep::Saved);

        // The chat still runs with 5, but the file now says 1: going back
        // to 5 raises it.
        let raised = sheet
            .propose("cap", "5", Keep::Saved)
            .expect("a valid change");
        assert!(raised.loosens.is_some(), "{raised:?}");
    }

    #[test]
    fn saving_writes_the_key_the_setting_is_kept_under() {
        let sheet = in_chat();
        let file = |named: &str, raw: &str| {
            saved(
                &sheet
                    .propose(named, raw, Keep::Saved)
                    .unwrap_or_else(|refusal| panic!("{}", refusal.said())),
            )
        };

        assert!(file("provider", "claude").contains("default_provider = \"claude\""));
        assert!(file("model", "gemma-4").contains("model = \"gemma-4\"\nbase_url"));
        assert!(file("approval", "deny").contains("[cli]\napproval = \"deny\""));
        assert!(file("summaries", "off").contains("[context]\nauto_compact = false"));
        assert!(file("agents", "off").contains("agents_md = false"));
        assert!(file("rounds", "80").contains("[defaults]\nmax_tool_rounds = 80"));
        assert!(file("max-tokens", "4096").contains("max_tokens = 4096"));
        // Back to the default takes the key out.
        assert!(!file("temperature", "default").contains("temperature"));
    }

    // Where there is no sandbox by default there is none to switch off.
    #[cfg(unix)]
    #[test]
    fn the_sandbox_is_switched_off_with_one_key_and_on_by_removing_it() {
        let sheet = in_chat();
        let off = sheet
            .propose("sandbox", "off", Keep::Saved)
            .expect("a valid change");
        let without = saved(&off);
        assert!(
            without.ends_with("\n[sandbox]\nenabled = false\n"),
            "{without}"
        );

        let off_file = sheet_of(&without, None);
        let on = off_file
            .propose("sandbox", "on", Keep::Saved)
            .expect("a valid change");
        assert_eq!(on.loosens, None, "switching it on loosens nothing");
        // No `[sandbox]` section is left to replace the CLI's own profile.
        assert_eq!(edited(&without, &on.edits).as_deref(), Ok(FILE));
    }

    #[test]
    fn loosening_what_holds_the_model_back_asks_for_a_typed_word() {
        let sheet = in_chat();
        let loosens = |named: &str, raw: &str, keep| {
            sheet
                .propose(named, raw, keep)
                .unwrap_or_else(|refusal| panic!("{}", refusal.said()))
                .loosens
        };

        let auto = loosens("approval", "auto", Keep::ThisChat).expect("it loosens");
        assert_eq!(auto.word, "auto");
        assert!(auto.means[0].contains("without showing you first"));
        assert!(auto.means[1].contains("sandbox stays on"));
        assert_eq!(
            auto.means.last().map(String::as_str),
            Some("For this chat only. Nothing is saved.")
        );

        // Where there is no sandbox by default there is none to switch off.
        if cfg!(unix) {
            let off = loosens("sandbox", "off", Keep::Saved).expect("it loosens");
            assert_eq!(off.word, "off");
            assert!(off.means[0].contains("API keys included"));
            assert!(off.means[1].contains("This chat keeps what it started with"));
        }

        // Tightening, and changes that hold nothing back, need no word.
        assert_eq!(loosens("approval", "deny", Keep::ThisChat), None);
        assert_eq!(loosens("effort", "high", Keep::ThisChat), None);
        assert_eq!(loosens("rounds", "500", Keep::Saved), None);
    }

    #[test]
    fn with_the_sandbox_off_auto_approval_says_nothing_else_holds_a_command() {
        let mut exposed = running();
        exposed.sandboxed = false;
        let sheet = sheet_of(FILE, Some(&exposed));

        let auto = sheet
            .propose("approval", "auto", Keep::ThisChat)
            .expect("a valid change")
            .loosens
            .expect("it loosens");
        assert!(auto.means[1].contains("nothing else holds a command back"));
    }

    const PRICED: &str = r#"
[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

[providers.local.pricing]
input_per_mtok = 1.0
output_per_mtok = 2.0

[budget]
total_usd = 5.0
"#;

    #[test]
    fn raising_or_removing_the_cap_loosens_and_lowering_it_does_not() {
        let sheet = sheet_of(PRICED, None);
        let loosens = |raw: &str| {
            sheet
                .propose("cap", raw, Keep::Saved)
                .unwrap_or_else(|refusal| panic!("{}", refusal.said()))
                .loosens
        };

        let raised = loosens("20").expect("it loosens");
        assert_eq!(raised.word, "20");
        assert!(raised.means[0].contains("$20.00"));
        let removed = loosens("none").expect("it loosens");
        assert_eq!(removed.word, "none");
        assert!(removed.means[0].contains("Nothing will stop a run"));
        assert_eq!(loosens("2"), None);
    }

    #[test]
    fn a_cap_the_next_chat_could_not_start_with_is_refused_now() {
        // No provider in this file has prices.
        let sheet = sheet_of(FILE, None);
        let refusal = sheet
            .propose("cap", "5", Keep::Saved)
            .expect_err("unpriced providers");

        let said = refusal.said();
        assert!(said.contains("claude and local have none"), "{said}");
        assert!(said.contains("[providers.local.pricing]"), "{said}");

        // Priced, the same cap is fine, and a first cap loosens nothing.
        let priced = sheet_of(&PRICED.replace("[budget]\ntotal_usd = 5.0\n", ""), None);
        let proposal = priced
            .propose("cap", "5", Keep::Saved)
            .expect("every provider is priced");
        assert_eq!(proposal.loosens, None);
    }

    /// A first cap in a running chat says that it counts what was spent
    /// before it was set. Outside a chat there is nothing to say.
    #[test]
    fn a_first_cap_says_what_it_counts() {
        let running = crate::cli::settings::Running {
            caps_live: true,
            ..crate::cli::settings::catalog::tests::running()
        };
        let uncapped = PRICED.replace("[budget]\ntotal_usd = 5.0\n", "");
        for name in ["cap", "token-cap"] {
            let first = sheet_of(&uncapped, Some(&running))
                .propose(name, "5", Keep::Saved)
                .expect("every provider is priced");
            assert_eq!(first.live, Some(Live::Caps));
            let said = first.comes_first.expect("it says what it counts");
            assert!(said.contains("since you last opened this chat"), "{said}");
        }
        let outside = sheet_of(&uncapped, None).propose("cap", "5", Keep::Saved);
        assert_eq!(outside.expect("allowed").comes_first, None);
    }

    /// A price is typed as two amounts. One alone is not taken, and
    /// neither is one below zero.
    #[test]
    fn a_price_is_two_amounts() {
        let running = crate::cli::settings::Running {
            caps_live: true,
            ..crate::cli::settings::catalog::tests::running()
        };
        let uncapped = PRICED.replace("[budget]\ntotal_usd = 5.0\n", "");
        let sheet = sheet_of(&uncapped, Some(&running));
        for typed in ["3/15", "$3/$15", "3 15", "3 / 15.0"] {
            let priced = sheet
                .propose("price", typed, Keep::Saved)
                .unwrap_or_else(|refusal| panic!("{typed}: {}", refusal.said()));
            assert_eq!(priced.to, "$3.00 in, $15.00 out per million tokens");
            assert_eq!(priced.live, Some(Live::Caps));
            assert_eq!(priced.loosens, None, "no cap counts with it");
            let said = priced.comes_first.expect("it says what it counts");
            assert!(said.contains("since you last opened it"), "{said}");
        }
        for typed in ["3", "3/", "-1/2", "1/2/3", "nan/1", "cheap"] {
            let refusal = sheet
                .propose("price", typed, Keep::Saved)
                .expect_err("not a price")
                .said();
            assert!(refusal.contains("input and then output"), "{refusal}");
        }

        // Under a cap in dollars a lower price waits for its word, in the
        // chat as from the shell, and is not saved unless that is asked.
        let capped = sheet_of(PRICED, Some(&running));
        assert_eq!(capped.keeps("price", "0/2"), Keep::ThisChat);
        let lower = capped.propose("price", "0/2", Keep::Saved).expect("fits");
        let loosens = lower.loosens.expect("it loosens");
        assert_eq!(loosens.word, "0/2");
        assert!(loosens.means[0].contains("counts for less"), "{loosens:?}");
        let higher = capped.propose("price", "1/3", Keep::Saved).expect("fits");
        assert_eq!(higher.loosens, None);

        // And it has to stay.
        let refusal = sheet_of(PRICED, Some(&running))
            .propose("price", "none", Keep::Saved)
            .expect_err("the cap needs it")
            .said();
        assert!(refusal.contains("Take the cap away first"), "{refusal}");
    }

    /// The switch for providers without prices is listed beside a cap in
    /// dollars. On is a loosening, and off is refused while a provider
    /// would be left that no cap counts.
    #[test]
    fn providers_without_prices_are_let_past_a_cap_by_a_switch() {
        assert!(sheet_of(FILE, None).entry(Id::Unpriced).is_none());

        let priced = "[providers.local.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n";
        let base = "default_provider = \"local\"\n[providers.local]\ntype = \"ollama\"\n\
                    model = \"a\"\n";
        let mut sheet = sheet_of(&format!("{base}{priced}[budget]\ntotal_usd = 5.0\n"), None);
        let row = sheet.entry(Id::Unpriced).expect("listed");
        assert_eq!((row.word, row.shown.as_str()), ("unpriced", "off"));
        let on = sheet.propose("unpriced", "on", Keep::Saved).expect("fits");
        let means = &on.loosens.as_ref().expect("it loosens").means;
        assert!(means[0].contains("without prices"), "{means:?}");
        assert_eq!(
            on.edits,
            [Edit::set(
                ["budget", "allow_unpriced"].map(String::from),
                true
            )]
        );
        sheet.accept(&on, Keep::Saved);
        let off = sheet.propose("unpriced", "off", Keep::Saved).expect("fits");
        assert_eq!(off.loosens, None);

        let open = format!("{base}[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n");
        let sheet = sheet_of(&open, None);
        for value in ["off", "default"] {
            let refused = sheet.propose("unpriced", value, Keep::Saved);
            let said = refused.expect_err("the next chat could not start").said();
            assert!(said.contains("local has no prices"), "{said}");
        }
    }

    /// The cap on the sign-in is listed where a provider uses it, lets a
    /// provider's own token cap go, and cannot go itself while a cap in
    /// dollars has nothing else to count a plan with.
    #[test]
    fn the_cap_on_the_sign_in_stands_in_for_a_providers_own() {
        assert!(sheet_of(FILE, None).entry(Id::SignInCap).is_none());

        let plan = |budget: &str| {
            format!(
                "default_provider = \"fast\"\n\
                 [providers.fast]\ntype = \"chatgpt\"\nmodel = \"a\"\n\
                 [providers.careful]\ntype = \"chatgpt\"\nmodel = \"b\"\n{budget}"
            )
        };
        let mut sheet = sheet_of(&plan(""), None);
        assert_eq!(sheet.entry(Id::SignInCap).expect("listed").shown, "none");
        let said = sheet
            .propose("cap", "5", Keep::Saved)
            .expect_err("a plan has no price")
            .said();
        assert!(said.contains("`sign-in-cap` first"), "{said}");
        let first = sheet
            .propose("sign-in-cap", "2,000,000", Keep::Saved)
            .expect("an amount");
        assert_eq!(first.loosens, None);
        sheet.accept(&first, Keep::Saved);
        assert!(sheet.propose("cap", "5", Keep::Saved).is_ok());
        let more = sheet.propose("sign-in-cap", "3000000", Keep::Saved);
        let means = more.expect("fits").loosens.expect("it loosens").means;
        assert!(means[0].contains("3,000,000 tokens together"), "{means:?}");

        let both = "[budget]\ntotal_usd = 5.0\nchatgpt_tokens = 1000\n\
                    [budget.provider_tokens]\nfast = 10\n";
        let mut sheet = sheet_of(&plan(both), None);
        let own = sheet.propose("token-cap", "none", Keep::Saved);
        let own = own.expect("the sign-in's cap covers it");
        assert!(own.loosens.is_some());
        let refused = |sheet: &Sheet| {
            sheet
                .propose("sign-in-cap", "none", Keep::Saved)
                .expect_err("the next chat could not start")
                .said()
        };
        assert!(refused(&sheet).contains("careful has no prices"));
        sheet.accept(&own, Keep::Saved);
        assert!(refused(&sheet).contains("careful and fast have no prices"));

        // Where the sign-in has no cap, the provider's own still has to stay.
        let alone = both.replace("chatgpt_tokens = 1000\n", "");
        let sheet = sheet_of(&plan(&alone), None);
        assert!(sheet.propose("token-cap", "none", Keep::Saved).is_err());
    }

    /// A first cap over a model with no price names the row that sets one,
    /// and is taken once it is set, in the same chat.
    #[test]
    fn a_first_cap_follows_the_price_it_asked_for() {
        let start = PRICED.find("[providers.local.pricing]").expect("priced");
        let mut sheet = sheet_of(&PRICED[..start], None);
        let refusal = sheet
            .propose("cap", "5", Keep::Saved)
            .expect_err("no price")
            .said();
        assert!(refusal.contains("Set its `price` first"), "{refusal}");

        let price = sheet
            .propose("price", "3/15", Keep::Saved)
            .expect("a price");
        sheet.accept(&price, Keep::Saved);
        sheet
            .propose("cap", "5", Keep::Saved)
            .expect("counted with the new price");
        let none = sheet
            .propose("price", "none", Keep::Saved)
            .expect("no cap is set");
        sheet.accept(&none, Keep::Saved);
        sheet
            .propose("cap", "5", Keep::Saved)
            .expect_err("the price is gone");
    }

    /// In a chat whose runtime follows the configuration's caps, a saved
    /// cap counts from the next request and is said to. It is still not
    /// one a chat keeps to itself.
    #[test]
    fn a_cap_changes_under_a_chat_whose_runtime_follows_it() {
        let running = crate::cli::settings::Running {
            caps_live: true,
            ..crate::cli::settings::catalog::tests::running()
        };
        let sheet = sheet_of(PRICED, Some(&running));
        assert_eq!(
            sheet.entry(Id::SpendCap).expect("listed").when,
            When::AtOnce
        );

        let lowered = sheet.propose("cap", "2", Keep::Saved).expect("allowed");
        assert_eq!(lowered.live, Some(Live::Caps));
        assert!(matches!(
            sheet.propose("cap", "2", Keep::ThisChat),
            Err(Refusal::NeedsSaving { .. })
        ));

        assert_eq!(lowered.comes_first, None, "a cap was there before");

        // Where the program set the caps, the file's is for the next chat.
        let sheet = sheet_of(
            PRICED,
            Some(&crate::cli::settings::catalog::tests::running()),
        );
        assert_eq!(
            sheet.entry(Id::SpendCap).expect("listed").when,
            When::NextChat
        );
        assert_eq!(
            sheet
                .propose("cap", "2", Keep::Saved)
                .expect("allowed")
                .live,
            None
        );
    }

    #[test]
    fn a_cap_on_the_provider_is_changed_like_the_spend_cap() {
        let text = format!("{PRICED}providers = {{ local = 2.0 }}\n");
        let mut sheet = sheet_of(&text, None);
        let entry = sheet.entry(Id::ProviderCap).expect("listed");
        assert_eq!(entry.shown, "$2.00");
        assert_eq!(entry.key_shown().as_deref(), Some("budget.providers.local"));
        let propose = |sheet: &Sheet, raw: &str| sheet.propose("provider-cap", raw, Keep::Saved);
        let higher = propose(&sheet, "3").expect("an amount");
        let means = higher.loosens.expect("it loosens").means;
        assert_eq!(
            means[0],
            "A run may spend up to $3.00 on local before it is stopped."
        );
        assert!(propose(&sheet, "none").expect("fits").loosens.is_some());
        let lower = propose(&sheet, "1").expect("an amount");
        assert_eq!(lower.loosens, None);
        sheet.accept(&lower, Keep::Saved);
        assert!(propose(&sheet, "1.5").expect("fits").loosens.is_some());

        // Without the cap on the run, the provider's still needs prices.
        let only_here = sheet_of(&text.replace("total_usd = 5.0\n", ""), None);
        assert!(only_here.propose("price", "none", Keep::Saved).is_err());
        assert!(sheet_of(FILE, None)
            .propose("provider-cap", "1", Keep::Saved)
            .is_err());
    }

    /// A plan paid for by the month has no prices: a cap in tokens holds
    /// it. The cap is a setting like the others, raising it loosens, and
    /// it cannot be taken away from under a dollar cap that needs it.
    #[test]
    fn a_token_cap_is_changed_like_the_spend_cap() {
        let plan = format!("{FILE}\n[budget.provider_tokens]\nlocal = 1000\n");
        let sheet = sheet_of(&plan, None);
        let entry = sheet.entry(Id::TokenCap).expect("listed");
        assert_eq!(entry.shown, "1,000 tokens");
        assert_eq!(
            entry.key_shown().as_deref(),
            Some("budget.provider_tokens.local")
        );
        assert_eq!(
            sheet.find("token-cap").map(|found| found.id),
            Some(Id::TokenCap)
        );
        let propose = |raw: &str| {
            sheet
                .propose("token-cap", raw, Keep::Saved)
                .unwrap_or_else(|refusal| panic!("{}", refusal.said()))
        };

        let raised = propose("5,000");
        assert_eq!(raised.to, "5,000 tokens");
        let loosens = raised.loosens.expect("it loosens");
        assert_eq!(loosens.word, "5000");
        assert!(
            loosens.means[0].contains("5,000 tokens on local"),
            "{loosens:?}"
        );
        assert_eq!(propose("500").loosens, None);
        let removed = propose("none");
        assert_eq!(removed.to, "none");
        assert!(removed.loosens.expect("it loosens").means[0].contains("Nothing will stop"));
        assert!(sheet.propose("token-cap", "0", Keep::Saved).is_err());

        // Beside a dollar cap, the token cap is what lets a provider
        // without prices start.
        let both = format!("{plan}\n[budget]\ntotal_usd = 5.0\n")
            .replace("[providers.claude]", "[providers.claude.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n\n[providers.claude]");
        let sheet = sheet_of(&both, None);
        let refusal = sheet
            .propose("token-cap", "none", Keep::Saved)
            .expect_err("the next chat could not start");
        let said = refusal.said();
        assert!(said.contains("local has no prices"), "{said}");
        assert!(sheet.propose("token-cap", "2000", Keep::Saved).is_ok());

        // A dollar cap on one provider alone asks the same of the others.
        let one = both.replace(
            "[budget]\ntotal_usd = 5.0",
            "[budget.providers]\nclaude = 5.0",
        );
        let sheet = sheet_of(&one, None);
        assert!(sheet.propose("token-cap", "none", Keep::Saved).is_err());
    }
}
