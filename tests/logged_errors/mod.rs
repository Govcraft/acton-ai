//! What is logged as an error, for tests that expect nothing to be.

use std::sync::Arc;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id};
use tracing_subscriber::layer::Context;
use tracing_subscriber::registry::LookupSpan;

/// Counts what is logged as an error while it is the thread's subscriber.
///
/// acton-reactive sends a message in a span that names the message's type.
/// An error of such a send ends with it, as `message_type="…"`.
///
/// For tests that run on one thread, where every actor's task logs to it.
#[derive(Clone, Default)]
pub struct Errors(Arc<std::sync::Mutex<Vec<String>>>);

impl Errors {
    pub fn seen(&self) -> Vec<String> {
        self.0.lock().expect("the list is not poisoned").clone()
    }
}

/// The fields of an event, one after the other.
struct Text(String);

impl Visit for Text {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.push_str(&format!("{}={value:?} ", field.name()));
    }
}

/// The type of the message a span sends.
struct Sent(String);

impl Visit for Sent {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message_type" {
            self.0 = format!("{value:?}");
        }
    }
}

impl<S: tracing::Subscriber + for<'a> LookupSpan<'a>> tracing_subscriber::Layer<S> for Errors {
    fn on_new_span(&self, attributes: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let mut sent = Sent(String::new());
        attributes.record(&mut sent);
        if let Some(span) = ctx.span(id).filter(|_| !sent.0.is_empty()) {
            span.extensions_mut().insert(sent);
        }
    }

    fn on_event(&self, event: &tracing::Event<'_>, ctx: Context<'_, S>) {
        if *event.metadata().level() == tracing::Level::ERROR {
            let mut text = Text(String::new());
            event.record(&mut text);
            let mut around = ctx.event_scope(event).into_iter().flatten();
            let sent = around.find_map(|span| span.extensions().get::<Sent>().map(|s| s.0.clone()));
            if let Some(sent) = sent {
                text.0.push_str(&format!("message_type={sent} "));
            }
            self.0
                .lock()
                .expect("the list is not poisoned")
                .push(text.0);
        }
    }
}
