//! Whether opening a saved chat would send it to somebody new.

use super::{AnsweredBy, Sent};

/// Where the next message of a saved chat would take the whole chat, when
/// it is not known to have been there. The person is asked before anything
/// is sent.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NewPlace {
    /// What would answer, and where it is.
    pub answering: AnsweredBy,
    /// Where the chat's latest question went. `None` when the chat does not
    /// say, so that it may have been at the new place before.
    pub last: Option<Sent>,
}

impl NewPlace {
    /// Whether a yes to `asked` is a yes to this. It was given for the place
    /// that `asked` named. What answers can have changed since, and then the
    /// person is asked again.
    #[must_use]
    pub fn is_settled_by(&self, asked: &Self) -> bool {
        let (now, then) = (&self.answering, &asked.answering);
        match now.place {
            // Two such places can only be told apart by who is there.
            Sent::Unknown => then.place == Sent::Unknown && now.provider == then.provider,
            _ => now.place == then.place,
        }
    }
}

/// The place a saved chat would be sent to with its next message, if
/// `answering` goes on with it. `None` when the chat reaches nobody new.
///
/// `last` is where its latest question went, from [`latest`](super::latest).
/// With a model on this machine nothing leaves. With any other the whole
/// chat goes to that model's place, and that is new unless the latest
/// question went there too. An earlier question's place does not count: what
/// was said after it may never have been there.
#[must_use]
pub fn new_place(answering: &AnsweredBy, last: Option<&Sent>) -> Option<NewPlace> {
    let stays = matches!(answering.place, Sent::Here | Sent::BuiltIn);
    let was_there = last.is_some_and(|last| last.is(&answering.place));
    (!stays && !was_there).then(|| NewPlace {
        answering: answering.clone(),
        last: last.filter(|last| **last != Sent::Unknown).cloned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(provider: &str, place: Sent) -> AnsweredBy {
        AnsweredBy::new(provider, "a-model", place)
    }

    fn host(name: &str) -> Sent {
        Sent::Host(name.to_string())
    }

    #[test]
    fn a_chat_reaches_nobody_new_here_or_where_it_was_last() {
        let service = at("far", host("api.example.com"));
        for last in [
            None,
            Some(Sent::Here),
            Some(Sent::Unknown),
            Some(host("a.b")),
        ] {
            assert_eq!(new_place(&at("near", Sent::Here), last.as_ref()), None);
            assert_eq!(new_place(&at("own", Sent::BuiltIn), last.as_ref()), None);
            let new = new_place(&service, last.as_ref()).expect("it was not there last");
            assert_eq!(new.answering, service);
            // Nothing known is said as nothing known.
            assert_eq!(new.last, last.filter(|last| *last != Sent::Unknown));
        }
        assert_eq!(new_place(&service, Some(&host("api.example.com"))), None);
        // One nobody can name is never known to be the same.
        let somewhere = at("odd", Sent::Unknown);
        assert!(new_place(&somewhere, Some(&Sent::Unknown)).is_some());
        // The plan and the service are two places.
        assert!(new_place(
            &at("plan", Sent::ChatGptPlan),
            Some(&host("api.openai.com"))
        )
        .is_some());
    }

    #[test]
    fn a_yes_counts_for_the_place_it_named() {
        let new = |provider, place| new_place(&at(provider, place), None).expect("a new place");
        let asked = new("far", host("api.example.com"));

        assert!(new("another", host("api.example.com")).is_settled_by(&asked));
        assert!(!new("far", host("api.example.org")).is_settled_by(&asked));
        let odd = new("odd", Sent::Unknown);
        assert!(odd.is_settled_by(&odd));
        assert!(!new("other", Sent::Unknown).is_settled_by(&odd));
        assert!(!odd.is_settled_by(&asked));
    }
}
