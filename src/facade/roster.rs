//! The providers of a runtime, as of one moment.
//!
//! A runtime starts with the providers of its configuration, and takes
//! further models of them while it runs. One actor owns which there are,
//! the [registry](super::registry), and publishes them as a snapshot that
//! everything else reads. A provider that is in a snapshot is in every later
//! one, and is the same there.

use crate::providers::ProviderFacts;
use acton_reactive::prelude::ActorHandle;
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::watch;

/// One provider that runs: what a request to it needs besides its limits.
#[derive(Debug)]
pub(crate) struct Running {
    /// The actor that sends its requests.
    pub(crate) handle: ActorHandle,
    /// The model it serves.
    pub(crate) model: String,
    /// The entry it belongs to: its own name, unless it is one of an entry's
    /// further models.
    pub(crate) service: String,
    /// Where it sends a conversation, and what its requests can carry.
    pub(crate) facts: ProviderFacts,
    /// The providers that take over from it, in order. Empty when none do.
    pub(crate) failover: Vec<String>,
}

/// Every provider that runs, by the name a conversation calls it.
#[derive(Debug, Clone, Default)]
pub(crate) struct Roster {
    running: BTreeMap<String, Arc<Running>>,
}

impl Roster {
    pub(crate) fn get(&self, name: &str) -> Option<&Arc<Running>> {
        self.running.get(name)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&String, &Arc<Running>)> {
        self.running.iter()
    }

    pub(crate) fn names(&self) -> impl Iterator<Item = &String> {
        self.running.keys()
    }

    pub(crate) fn len(&self) -> usize {
        self.running.len()
    }

    /// This roster with `one` in it as well.
    pub(crate) fn with(&self, name: String, one: Running) -> Self {
        let mut next = self.clone();
        next.running.insert(name, Arc::new(one));
        next
    }
}

impl FromIterator<(String, Running)> for Roster {
    fn from_iter<I: IntoIterator<Item = (String, Running)>>(all: I) -> Self {
        Self {
            running: all
                .into_iter()
                .map(|(name, one)| (name, Arc::new(one)))
                .collect(),
        }
    }
}

/// Where the roster of a runtime is read.
#[derive(Debug, Clone)]
pub(crate) struct RosterView(watch::Receiver<Arc<Roster>>);

impl RosterView {
    pub(crate) const fn new(published: watch::Receiver<Arc<Roster>>) -> Self {
        Self(published)
    }

    /// The providers there are now.
    pub(crate) fn now(&self) -> Arc<Roster> {
        self.0.borrow().clone()
    }

    /// The provider called `name`, when there is one now.
    pub(crate) fn get(&self, name: &str) -> Option<Arc<Running>> {
        self.0.borrow().get(name).cloned()
    }
}
