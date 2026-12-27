//! What is logged as an error, for tests that expect nothing to be.

use std::sync::Arc;

/// Counts what is logged as an error while it is the thread's subscriber.
///
/// For tests that run on one thread, where every actor's task logs to it.
#[derive(Clone, Default)]
pub struct Errors(Arc<std::sync::Mutex<Vec<String>>>);

impl Errors {
    pub fn seen(&self) -> Vec<String> {
        self.0.lock().expect("the list is not poisoned").clone()
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Errors {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.push_str(&format!("{}={value:?} ", field.name()));
            }
        }
        if *event.metadata().level() == tracing::Level::ERROR {
            let mut text = Text(String::new());
            event.record(&mut text);
            self.0
                .lock()
                .expect("the list is not poisoned")
                .push(text.0);
        }
    }
}
