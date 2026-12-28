//! Whether opening a saved chat would send it to somebody new.

use super::{AnsweredBy, Kept, Sent};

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
    /// The last place the chat is known to have been sent to. It is
    /// [`last`](Self::last) when that is known. When it is not, as after an
    /// exchange that was kept in the chat with no note, it is that of an
    /// earlier question, once [`knowing`](Self::knowing) has the notes.
    pub known: Option<Sent>,
    /// The chat's own provider, when that is gone and what answers stands in
    /// for it. Nobody has picked that for this chat, so the person is asked
    /// also when it is where the latest question went.
    pub instead_of: Option<String>,
}

impl NewPlace {
    /// The same, with what the chat's notes say of its earlier questions.
    #[must_use]
    pub fn knowing(mut self, notes: &[Kept]) -> Self {
        let mut places = notes.iter().rev().filter_map(|kept| {
            let by = kept.note.answered_by.as_ref();
            by.map(|by| &by.place)
                .filter(|place| **place != Sent::Unknown)
        });
        let last = self.last.clone().filter(|last| *last != Sent::Unknown);
        self.known = last.or_else(|| places.next().cloned());
        self
    }

    /// The place the chat is known to have been at, when it would leave it
    /// for another. For a run that has nobody to ask, this is what to refuse
    /// by: when it is `None`, nothing says that the chat was ever anywhere
    /// else.
    #[must_use]
    pub fn leaves(&self) -> Option<&Sent> {
        self.known
            .as_ref()
            .filter(|known| !known.is(&self.answering.place))
    }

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
    let last = last.filter(|last| **last != Sent::Unknown);
    (!stays && !was_there).then(|| NewPlace {
        answering: answering.clone(),
        last: last.cloned(),
        known: last.cloned(),
        instead_of: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::note::{Ending, Note};
    use crate::types::TurnId;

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
    fn an_earlier_question_says_where_the_chat_was_when_the_last_does_not() {
        let kept = |question, place| {
            let mut note = Note::ended(Ending::Complete);
            note.answered_by = Some(at("some", place));
            Kept::new(question, TurnId::new(), note)
        };
        let service = at("far", host("api.example.com"));
        let new = || new_place(&service, None).expect("a new place");
        assert_eq!(new().leaves(), None);

        let notes = [kept(0, Sent::Here), kept(1, Sent::Unknown)];
        // A last answer that came from nowhere known does not count.
        let mut unsure = new();
        unsure.last = Some(Sent::Unknown);
        assert_eq!(unsure.knowing(&notes).leaves(), Some(&Sent::Here));

        let known = new().knowing(&notes);
        assert_eq!(
            (known.last.as_ref(), known.leaves()),
            (None, Some(&Sent::Here))
        );

        // It was there before, whatever has been kept in it since.
        let notes = [kept(0, Sent::Here), kept(1, host("api.example.com"))];
        assert_eq!(new().knowing(&notes).leaves(), None);
        // The latest question counts before any other.
        let last = new_place(&service, Some(&Sent::Here)).expect("a new place");
        assert_eq!(last.knowing(&notes).leaves(), Some(&Sent::Here));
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
