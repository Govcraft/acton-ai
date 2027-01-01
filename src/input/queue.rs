//! The messages that wait for their turn.

use std::sync::Arc;

use crate::messages::Image;
use crate::skills::StartedSkill;
use crate::types::MessageId;

/// When a message that waits may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Goes {
    /// Into the running turn at its next pause, or as the next message when
    /// the turn ends without one.
    #[default]
    AtTheNextPause,
    /// Once what runs has ended. For something to do after the work at
    /// hand, and for a command of the front end's own, which a turn cannot
    /// take in.
    AfterTheTurn,
    /// Into the running turn at its next pause, ahead of everything that
    /// waits, also when the rest is held or paused. For an answer to what
    /// the turn itself asked, which means little to another one.
    IntoThisTurn,
}

/// A message that waits.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Waiting<I = MessageId> {
    /// Names it, for whoever takes it back.
    pub id: I,
    /// What the person wrote.
    pub text: Arc<str>,
    /// The images that go with it.
    pub images: Arc<[Image]>,
    /// The skill it starts.
    pub skill: Option<Arc<StartedSkill>>,
    /// When it may go.
    pub goes: Goes,
    /// Whether the front end does it, and it is not for the model. See
    /// [`Errand`](crate::session::errand::Errand).
    pub errand: bool,
    /// Whether nothing of the chat goes on beside that.
    pub(crate) alone: bool,
}

impl<I> Waiting<I> {
    /// A message under a name of the front end's own, such as that of the
    /// row it gets when it goes.
    #[must_use]
    pub fn new(id: I, text: impl Into<Arc<str>>) -> Self {
        Self {
            id,
            text: text.into(),
            images: Arc::default(),
            skill: None,
            goes: Goes::default(),
            errand: false,
            alone: false,
        }
    }

    /// The same message with these images.
    #[must_use]
    pub fn with_images(mut self, images: impl Into<Arc<[Image]>>) -> Self {
        self.images = images.into();
        self
    }

    /// The same message, starting this skill.
    #[must_use]
    pub fn with_skill(mut self, skill: Option<Arc<StartedSkill>>) -> Self {
        self.skill = skill;
        self
    }

    /// The same, as something the front end does itself. A turn cannot take
    /// it in.
    #[must_use]
    pub fn as_errand(self) -> Self {
        Self {
            errand: true,
            goes: Goes::AfterTheTurn,
            ..self
        }
    }

    /// The same, and nothing of the chat goes on beside it.
    #[must_use]
    pub(crate) const fn alone(mut self, alone: bool) -> Self {
        self.alone = alone;
        self
    }

    /// The same message, going when `goes` says.
    #[must_use]
    pub fn going(self, goes: Goes) -> Self {
        Self { goes, ..self }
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
///   rest follow when it is answered. What is written after the failure is
///   not held, and goes ahead of what is.
/// - A command of the person's own changes neither.
/// - A message that waits can be taken back, to be changed or dropped.
///
/// A turn that was begun with
/// [`TurnOptions::add_from`](crate::conversation::TurnOptions::add_from)
/// takes messages in while it runs. When it asks,
/// [`hand_in`](Self::hand_in) gives it what may go. Those messages stay
/// here, on their way, until [`went_in`](Self::went_in) hears that the turn
/// has them, so that one the turn never took is sent when it is over. No
/// message overtakes another: one that goes after the turn holds back
/// those behind it.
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
    /// How many of them, from the first, a running turn was handed.
    on_the_way: usize,
    /// How many of them, from the first, an answer that failed holds.
    held: usize,
    /// All of them are held, whatever is answered meanwhile.
    kept: bool,
    paused: bool,
    handed_over: bool,
    taken: Option<Waiting<I>>,
}

impl<I> Default for MessageQueue<I> {
    fn default() -> Self {
        Self {
            waiting: Arc::from(Vec::new()),
            on_the_way: 0,
            held: 0,
            kept: false,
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

    /// Whether any of the messages wait for the person to send the next
    /// one, and not only for something to end. After an answer that failed,
    /// one that was written since goes by itself. After
    /// [`hold`](Self::hold) none does.
    #[must_use]
    pub const fn is_held(&self) -> bool {
        self.kept || self.held > 0
    }

    /// How many of them, from the first, are held.
    fn stay(&self) -> usize {
        if self.kept {
            self.waiting.len()
        } else {
            self.held
        }
    }

    /// The message that [`pop`](Self::pop) would take if nothing is paused:
    /// the first that is not held.
    #[must_use]
    pub fn next(&self) -> Option<&Waiting<I>> {
        self.waiting.get(self.stay())
    }

    /// Takes out what `goes` says, in order. The others stay, those that
    /// are held too.
    fn take_out(&mut self, goes: impl Fn(&Waiting<I>) -> bool) -> Vec<Waiting<I>> {
        let held = self.waiting.iter().take(self.held);
        self.held = held.filter(|message| !goes(message)).count();
        let (gone, rest): (Vec<_>, Vec<_>) = self.waiting.iter().cloned().partition(goes);
        self.waiting = Arc::from(rest);
        self.kept &= !self.is_empty();
        gone
    }

    /// Whether the messages were [held](Self::hold) on purpose, because the
    /// model they were meant for did not take over, and not only since an
    /// answer failed.
    #[must_use]
    pub const fn is_kept(&self) -> bool {
        self.kept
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
            on_the_way: 0,
            held: self.held,
            kept: self.kept,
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
        let held = self.waiting.len();
        Self { held, ..self }
    }

    /// Puts a message behind the others, or before them when it goes
    /// [into the running turn](Goes::IntoThisTurn).
    pub fn push(&mut self, message: Waiting<I>) {
        if message.goes != Goes::IntoThisTurn {
            self.waiting = self.waiting.iter().cloned().chain([message]).collect();
            return;
        }
        // Those that are held are counted from the first.
        self.held += usize::from(self.held > 0);
        let mut waiting = self.waiting.to_vec();
        waiting.insert(self.for_this_turn(), message);
        self.waiting = Arc::from(waiting);
    }

    /// How many of the messages, from the first, are for the running turn
    /// alone.
    fn for_this_turn(&self) -> usize {
        let first = self.waiting.iter();
        first
            .take_while(|message| message.goes == Goes::IntoThisTurn)
            .count()
    }

    /// The running turn was stopped, and with it what it had asked. What
    /// was said in answer to that goes nowhere.
    pub fn stopped(&mut self) {
        self.take_out(|message| message.goes == Goes::IntoThisTurn);
    }

    /// What a running turn may take in now, in order, for the answer to
    /// its [`AnythingToAdd`](crate::conversation::AnythingToAdd).
    ///
    /// The messages stay here until [`went_in`](Self::went_in) names them.
    /// One that was handed in before and not named since is handed in
    /// again: the turn had stopped waiting for the answer.
    pub fn hand_in(&mut self) -> Vec<Waiting<I>> {
        if self.is_held() || self.paused {
            return self.hand_in_answers();
        }
        self.handed(|goes| goes != Goes::AfterTheTurn)
    }

    /// The same, with nothing but what goes
    /// [into this turn](Goes::IntoThisTurn). For when the rest is meant for
    /// another model.
    pub fn hand_in_answers(&mut self) -> Vec<Waiting<I>> {
        self.handed(|goes| goes == Goes::IntoThisTurn)
    }

    fn handed(&mut self, may_go: impl Fn(Goes) -> bool) -> Vec<Waiting<I>> {
        let waiting = self.waiting.iter();
        let handed: Vec<_> = waiting
            .take_while(|message| may_go(message.goes))
            .cloned()
            .collect();
        self.on_the_way = handed.len();
        handed
    }

    /// The running turn has the messages named in `ids`. Gives them back,
    /// in order, to be shown where they went in.
    ///
    /// Call it for each [`Added`](crate::conversation::Added), and for
    /// [`TurnEnded::added`](crate::conversation::TurnEnded::added) before
    /// [`answered`](Self::answered). A name that is not here any more is
    /// passed over, so naming a message twice does no harm.
    pub fn went_in(&mut self, ids: &[I]) -> Vec<Waiting<I>> {
        let gone = self.take_out(|message| ids.contains(&message.id));
        self.on_the_way = self.on_the_way.saturating_sub(gone.len());
        gone
    }

    /// Whether the message named `id` was handed to the running turn, which
    /// has not said yet that it has it. It cannot be taken back meanwhile.
    #[must_use]
    pub fn is_on_the_way(&self, id: &I) -> bool {
        self.waiting
            .iter()
            .take(self.on_the_way)
            .any(|message| &message.id == id)
    }

    /// An answer ended. One that failed holds what waits now. What was on
    /// its way to the turn waits again.
    pub fn answered(&mut self, failed: bool) {
        self.held = if failed { self.waiting.len() } else { 0 };
        self.on_the_way = 0;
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

    /// Holds the messages until the person sends the next one, also when
    /// an answer arrives before that. One that is written behind them waits
    /// with them. With none there is nothing to hold.
    pub fn hold(&mut self) {
        self.kept = !self.is_empty();
    }

    /// The next message, if one may go now.
    pub fn pop(&mut self) -> Option<Waiting<I>> {
        if self.paused {
            return None;
        }
        let next = self.next()?.clone();
        self.take_out(|message| message.id == next.id);
        self.on_the_way = self.on_the_way.saturating_sub(1);
        Some(next)
    }

    /// The person sends the next message although it was held.
    pub fn send_next(&mut self) -> Option<Waiting<I>> {
        if self.is_empty() || self.paused {
            return None;
        }
        self.let_go();
        self.pop()
    }

    /// Holds none of the messages any more. The next one goes with
    /// [`pop`](Self::pop).
    pub(crate) const fn let_go(&mut self) {
        self.held = 0;
        self.kept = false;
    }

    /// Takes the last message back, to be changed or dropped.
    pub fn take_back_last(&mut self) -> Option<Waiting<I>> {
        let id = self.waiting.last()?.id.clone();
        self.take_back(&id)
    }

    /// Takes the message named `id` back. `None` when it has gone, or is on
    /// its way to the running turn.
    pub fn take_back(&mut self, id: &I) -> Option<Waiting<I>> {
        if self.is_on_the_way(id) {
            return None;
        }
        let found = self.take_out(|message| &message.id == id).pop()?;
        self.taken = Some(found.clone());
        Some(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(text: &str) -> Waiting {
        Waiting::new(MessageId::new(), text)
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

    /// A stop takes the question down, and what was said to it too: no turn
    /// begins with it.
    #[test]
    fn words_with_a_no_go_nowhere_once_the_turn_is_stopped() {
        let mut queue = MessageQueue::default();
        queue.write("next");
        let answer = message("medium is enough");
        queue.push(answer.going(Goes::IntoThisTurn));
        assert_eq!(&*queue.waiting()[0].text, "medium is enough");
        queue.stopped();
        queue.answered(false);
        assert_eq!(&*queue.pop().expect("it goes").text, "next");
        assert!(queue.is_empty());
    }

    #[test]
    fn an_answer_for_this_turn_goes_in_though_the_rest_is_held() {
        let mut queue = MessageQueue::default();
        queue.push(message("two"));
        queue.answered(true);
        queue.push(message("medium is enough").going(Goes::IntoThisTurn));
        queue.push(message("or low").going(Goes::IntoThisTurn));

        let handed = queue.hand_in();
        let texts: Vec<_> = handed.iter().map(|message| &*message.text).collect();
        assert_eq!(texts, ["medium is enough", "or low"]);
        assert!(queue.is_on_the_way(&handed[1].id));
        queue.went_in(&[handed[0].id.clone(), handed[1].id.clone()]);
        assert!(queue.is_held(), "the other still waits for the person");
        assert!(queue.pop().is_none());

        // One the turn never took is the first to go after it.
        queue.push(message("low").going(Goes::IntoThisTurn));
        queue.answered(false);
        assert_eq!(&*queue.pop().expect("it goes").text, "low");
        assert_eq!(&*queue.pop().expect("it goes").text, "two");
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
    fn a_hold_on_purpose_is_told_from_one_after_a_failed_answer() {
        let mut queue = queue(&["one", "two"]);
        queue.answered(true);
        assert!(queue.is_held() && !queue.is_kept());
        queue.hold();
        queue.answered(false);
        assert!(queue.is_held() && queue.is_kept());
        assert_eq!(goes(queue.send_next()).as_deref(), Some("one"));
        assert!(!queue.is_held() && !queue.is_kept());
    }

    #[test]
    fn what_is_written_after_a_failed_answer_is_not_held_by_it() {
        let mut none = MessageQueue::<MessageId>::default().held();
        assert_eq!(none.send_next(), None);
        assert!(!none.is_held());
        none.answered(true);
        none.write("one");
        assert_eq!(goes(none.pop()).as_deref(), Some("one"));

        // It goes ahead of what is.
        let mut queue = queue(&["one", "two", "three"]);
        queue.answered(true);
        queue.write("four");
        queue.take_back(&queue.waiting()[1].id.clone());
        assert_eq!(goes(queue.pop()).as_deref(), Some("four"));
        assert_eq!(queue.pop(), None);
        assert!(queue.is_held());
        assert_eq!(goes(queue.send_next()).as_deref(), Some("one"));
        assert_eq!(goes(queue.pop()).as_deref(), Some("three"));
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
    fn a_turn_is_handed_what_may_go_and_nothing_overtakes() {
        let mut queue = queue(&["one", "two"]);
        queue.push(message("!ls").going(Goes::AfterTheTurn));
        queue.push(message("three"));

        let handed: Vec<_> = queue.hand_in();
        let ids: Vec<_> = handed.iter().map(|one| one.id.clone()).collect();
        assert_eq!(handed.len(), 2);
        assert_eq!(texts(&queue), ["one", "two", "!ls", "three"]);
        // The turn did not take them in time and asks again.
        assert_eq!(queue.hand_in(), handed);

        assert_eq!(queue.went_in(&ids), handed);
        assert_eq!(queue.went_in(&ids), []);
        assert_eq!(texts(&queue), ["!ls", "three"]);
        assert_eq!(queue.hand_in(), []);
        assert_eq!(goes(queue.pop()).as_deref(), Some("!ls"));
    }

    #[test]
    fn a_message_on_its_way_is_not_taken_back_and_waits_again_when_not_taken() {
        let mut queue = queue(&["one"]);
        let one = queue.hand_in().remove(0);
        assert!(queue.is_on_the_way(&one.id));
        assert_eq!(queue.take_back_last(), None);

        // Written after the turn asked, so not on its way.
        queue.push(message("two"));
        assert_eq!(goes(queue.take_back_last()).as_deref(), Some("two"));

        queue.answered(false);
        assert!(!queue.is_on_the_way(&one.id));
        assert_eq!(queue.pop(), Some(one));
    }

    #[test]
    fn a_turn_is_handed_nothing_that_is_held_or_paused() {
        let mut held = queue(&["one"]).held();
        assert_eq!(held.hand_in(), []);
        let mut paused = queue(&["one"]);
        paused.pause();
        assert_eq!(paused.hand_in(), []);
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
