//! The messages that wait for their turn.

use std::sync::Arc;

use crate::types::MessageId;

/// A message that waits.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Waiting<I = MessageId> {
    /// Names it, for whoever takes it back.
    pub id: I,
    /// What the person wrote.
    pub text: Arc<str>,
}

impl<I> Waiting<I> {
    /// A message under a name of the front end's own, such as that of the
    /// row it gets when it goes.
    #[must_use]
    pub fn new(id: I, text: impl Into<Arc<str>>) -> Self {
        Self {
            id,
            text: text.into(),
        }
    }
}

/// The messages that wait, and what they wait for.
///
/// One thing runs at a time in a conversation. What the person sends
/// meanwhile waits here, oldest first, and goes when what runs has ended:
///
/// - An answer that arrived, or one the person stopped, lets the next
///   message go.
/// - An answer that failed holds all of them. With a provider that is down
///   each would fail in its turn. The person sends the next one, and the
///   rest follow when it is answered.
/// - A command of the person's own changes neither.
/// - A message that waits can be taken back, to be changed or dropped.
///
/// An application that has to start another runtime to change the model
/// [pauses](Self::pause) the messages between two turns, and moves them
/// with the conversation: see [`hand_over`](Self::hand_over).
///
/// It is cheap to clone, so that it can be part of what an actor publishes
/// for a window to draw: the messages are shared.
///
/// ```
/// use acton_ai::input::MessageQueue;
///
/// let mut queue = MessageQueue::default();
/// queue.write("run the tests");
/// queue.write("then commit");
///
/// // The answer before them failed: nothing goes by itself.
/// queue.answered(true);
/// assert!(queue.pop().is_none());
/// let next = queue.send_next().expect("the person sends it");
/// assert_eq!(&*next.text, "run the tests");
///
/// queue.answered(false);
/// assert_eq!(&*queue.pop().expect("it goes").text, "then commit");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageQueue<I = MessageId> {
    waiting: Arc<[Waiting<I>]>,
    held: bool,
    paused: bool,
    handed_over: bool,
    taken: Option<Waiting<I>>,
}

impl<I> Default for MessageQueue<I> {
    fn default() -> Self {
        Self {
            waiting: Arc::from(Vec::new()),
            held: false,
            paused: false,
            handed_over: false,
            taken: None,
        }
    }
}

impl MessageQueue {
    /// Puts what the person wrote behind the others, under a new name.
    pub fn write(&mut self, text: impl Into<Arc<str>>) {
        self.push(Waiting::new(MessageId::new(), text));
    }
}

impl<I: Clone + PartialEq> MessageQueue<I> {
    /// The messages, in the order they will go.
    #[must_use]
    pub fn waiting(&self) -> &[Waiting<I>] {
        &self.waiting
    }

    /// Whether nothing waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// Whether the messages wait for the person to send the next one, and
    /// not only for something to end.
    #[must_use]
    pub const fn is_held(&self) -> bool {
        self.held
    }

    /// Whether the messages wait for another model to take over.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Whether the messages are ready to be moved to another runtime:
    /// everything that was sent before the request for it is here.
    #[must_use]
    pub const fn is_handed_over(&self) -> bool {
        self.handed_over
    }

    /// The messages as another runtime takes them: they wait there until
    /// they are let go, and one that was taken back stays behind. With no
    /// message there is nothing to keep, and the next one goes at once.
    #[must_use]
    pub fn carried(&self) -> Self {
        Self {
            waiting: Arc::clone(&self.waiting),
            held: self.held,
            paused: !self.is_empty(),
            handed_over: false,
            taken: None,
        }
    }

    /// The message that was taken back last. It stays here so that
    /// whoever asked for it by its name finds it, however late they look.
    #[must_use]
    pub const fn taken(&self) -> Option<&Waiting<I>> {
        self.taken.as_ref()
    }

    /// The same messages, held. For a session that was started again: what
    /// became of the turn before is not known.
    #[must_use]
    pub fn held(self) -> Self {
        Self { held: true, ..self }
    }

    /// Puts a message behind the others.
    pub fn push(&mut self, message: Waiting<I>) {
        self.waiting = self.waiting.iter().cloned().chain([message]).collect();
    }

    /// An answer ended. One that failed holds what waits.
    pub const fn answered(&mut self, failed: bool) {
        self.held = failed;
    }

    /// Keeps the messages until another model has taken over.
    pub const fn pause(&mut self) {
        self.paused = true;
    }

    /// Lets the messages go again. Held ones stay held.
    pub const fn resume(&mut self) {
        self.paused = false;
        self.handed_over = false;
    }

    /// Keeps the messages where they are, to be moved to another runtime.
    pub const fn hand_over(&mut self) {
        self.paused = true;
        self.handed_over = true;
    }

    /// Holds the messages until the person sends the next one.
    pub const fn hold(&mut self) {
        self.held = true;
    }

    /// The next message, if one may go now.
    pub fn pop(&mut self) -> Option<Waiting<I>> {
        if self.held || self.paused {
            return None;
        }
        let (next, rest) = self.waiting.split_first()?;
        let next = next.clone();
        self.waiting = Arc::from(rest);
        Some(next)
    }

    /// The person sends the next message although it was held.
    pub fn send_next(&mut self) -> Option<Waiting<I>> {
        if self.is_empty() || self.paused {
            return None;
        }
        self.held = false;
        self.pop()
    }

    /// Takes the last message back, to be changed or dropped.
    pub fn take_back_last(&mut self) -> Option<Waiting<I>> {
        let id = self.waiting.last()?.id.clone();
        self.take_back(&id)
    }

    /// Takes the message named `id` back. `None` when it has gone.
    pub fn take_back(&mut self, id: &I) -> Option<Waiting<I>> {
        let found = self
            .waiting
            .iter()
            .find(|message| &message.id == id)?
            .clone();
        self.taken = Some(found.clone());
        self.waiting = self
            .waiting
            .iter()
            .filter(|message| &message.id != id)
            .cloned()
            .collect();
        Some(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(text: &str) -> Waiting {
        Waiting {
            id: MessageId::new(),
            text: Arc::from(text),
        }
    }

    fn queue(texts: &[&str]) -> MessageQueue {
        let mut queue = MessageQueue::default();
        for text in texts {
            queue.push(message(text));
        }
        queue
    }

    fn texts(queue: &MessageQueue) -> Vec<&str> {
        queue.waiting().iter().map(|one| &*one.text).collect()
    }

    fn goes(message: Option<Waiting>) -> Option<String> {
        message.map(|message| message.text.to_string())
    }

    #[test]
    fn messages_go_in_the_order_they_were_written() {
        let mut queue = queue(&["one", "two"]);

        assert_eq!(goes(queue.pop()).as_deref(), Some("one"));
        assert_eq!(texts(&queue), ["two"]);
        assert_eq!(goes(queue.pop()).as_deref(), Some("two"));
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn a_failed_answer_holds_them_until_the_person_sends_the_next() {
        let mut queue = queue(&["one", "two"]);
        queue.answered(true);

        assert!(queue.is_held());
        assert_eq!(queue.pop(), None);
        assert_eq!(goes(queue.send_next()).as_deref(), Some("one"));
        // The rest follow when that one is answered, and not when it fails
        // too.
        queue.answered(true);
        assert_eq!(queue.pop(), None);
        queue.answered(false);
        assert_eq!(goes(queue.pop()).as_deref(), Some("two"));
    }

    #[test]
    fn sending_the_next_of_none_leaves_the_hold() {
        let mut queue = MessageQueue::<MessageId>::default().held();

        assert_eq!(queue.send_next(), None);
        assert!(queue.is_held());
    }

    #[test]
    fn a_pause_keeps_them_whatever_else_happens() {
        let mut queue = queue(&["one"]);
        queue.pause();
        queue.answered(false);

        assert_eq!(queue.pop(), None);
        assert_eq!(queue.send_next(), None);
        queue.resume();
        assert_eq!(goes(queue.pop()).as_deref(), Some("one"));
    }

    #[test]
    fn a_pause_that_ends_does_not_send_what_is_held() {
        let mut queue = queue(&["one"]);
        queue.pause();
        queue.hold();
        queue.resume();

        assert_eq!(queue.pop(), None);
        assert_eq!(texts(&queue), ["one"]);
    }

    #[test]
    fn messages_that_were_handed_over_wait_for_the_next_runtime() {
        let mut queue = queue(&["one", "two"]);
        queue.take_back(&queue.waiting()[1].id.clone());
        queue.hand_over();
        assert!(queue.is_handed_over());

        let mut carried = queue.carried();
        assert!(!carried.is_handed_over());
        assert_eq!(carried.taken(), None);
        assert_eq!(carried.pop(), None);
        carried.resume();
        assert_eq!(goes(carried.pop()).as_deref(), Some("one"));
    }

    #[test]
    fn a_chat_that_moves_with_nothing_waiting_is_not_kept() {
        let mut queue = MessageQueue::<MessageId>::default();
        queue.hand_over();

        assert_eq!(queue.carried(), MessageQueue::default());
    }

    #[test]
    fn a_message_is_taken_back_by_its_name() {
        let mut queue = queue(&["one", "two", "three"]);
        let two = queue.waiting()[1].clone();
        assert_eq!(queue.take_back(&two.id), Some(two.clone()));

        assert_eq!(texts(&queue), ["one", "three"]);
        assert_eq!(queue.taken(), Some(&two));
    }

    #[test]
    fn a_message_that_has_gone_is_not_taken_back() {
        let mut queue = queue(&["one"]);
        let gone = queue.pop().expect("one goes");
        assert_eq!(queue.take_back(&gone.id), None);
        assert_eq!(queue.take_back_last(), None);
        assert_eq!(queue.taken(), None);
    }
}
