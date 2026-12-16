use super::{
    checkpoint::Checkpoint,
    client::{Client, Push, REQUEST_TIMEOUT},
    list_events,
    webhook::{self, Webhook},
    EventDescriptor, EventError, EventMode, EventOccurrence, EventSubscription, EventUpdate,
    McpEvent,
};
use crate::{McpError, McpServerConfig, McpService};
use futures::future::join_all;
use rmcp::model::GetMeta;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashSet, VecDeque},
    fmt,
    future::Future,
    sync::Arc,
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::AbortHandle,
    time::{sleep, sleep_until, timeout, Instant},
};

/// The configured subscriptions and their acknowledged positions. Reuse this
/// plan when a supervised server reconnects. Run only one session at a time.
#[derive(Clone)]
pub struct EventPlan {
    server: String,
    targets: Vec<Target>,
}

impl fmt::Debug for EventPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventPlan")
            .field("server", &self.server)
            .field("subscriptions", &self.targets.len())
            .finish()
    }
}

#[derive(Clone)]
struct Target {
    server: String,
    alias: String,
    sub: EventSubscription,
    checkpoint: Checkpoint,
}

impl Target {
    fn message(&self, update: EventUpdate) -> McpEvent {
        McpEvent {
            server: self.server.clone(),
            subscription: self.alias.clone(),
            name: self.sub.name.clone(),
            update,
        }
    }
}

impl EventPlan {
    /// Validate trusted subscription settings before starting any I/O.
    ///
    /// # Errors
    /// Returns a configuration error on ambiguous names, duplicate checkpoint
    /// files, unsafe webhook routes, or a missing HTTP webhook principal.
    pub fn new(server: &str, config: &McpServerConfig) -> Result<Self, McpError> {
        let mut paths = HashSet::new();
        let mut ports = HashSet::new();
        let mut routes = HashSet::new();
        let mut targets = Vec::new();
        if !config.events.is_empty() {
            super::validate_endpoint(server, config)?;
        }
        for (alias, sub) in &config.events {
            let invalid = |reason: &str| {
                McpError::invalid_config(server, format!("event '{alias}': {reason}"))
            };
            if [alias, &sub.name]
                .iter()
                .any(|s| s.trim().is_empty() || s.trim() != s.as_str() || s.contains('*'))
            {
                return Err(invalid("use an exact, nonblank event name and alias"));
            }
            if let Some(file) = &sub.cursor_file {
                if file.as_os_str().is_empty() || !paths.insert(file) {
                    return Err(invalid("use a separate cursor file per subscription"));
                }
            }
            if (sub.mode == EventMode::Webhook) != sub.webhook.is_some() {
                return Err(invalid(
                    "webhook mode requires webhook settings and vice versa",
                ));
            }
            if let Some(webhook) = &sub.webhook {
                let route = webhook.endpoint().map_err(|_| {
                    invalid("use an HTTPS callback URL and a loopback listener with a port")
                })?;
                if !ports.insert(webhook.listen) || !routes.insert(route) {
                    return Err(invalid(
                        "webhooks require distinct listeners and callback URLs",
                    ));
                }
                if config.url.is_some() && config.auth_token_env.is_none() {
                    return Err(invalid(
                        "webhook registration requires an authenticated MCP server",
                    ));
                }
            }
            targets.push(Target {
                server: server.to_owned(),
                alias: alias.clone(),
                sub: sub.clone(),
                checkpoint: Checkpoint::new(server, config, alias, sub),
            });
        }
        Ok(Self {
            server: server.to_owned(),
            targets,
        })
    }

    /// Discover and activate every configured subscription before returning.
    /// The callback runs independently for each subscription, in arrival order.
    /// Acknowledge with `true` only after forwarding or storing the update.
    ///
    /// # Errors
    /// On startup failure, already opened subscriptions are cancelled.
    pub async fn start<F, Fut>(
        &self,
        service: &McpService,
        deliver: F,
    ) -> Result<RunningEvents, EventError>
    where
        F: Fn(McpEvent) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = bool> + Send + 'static,
    {
        if self.targets.is_empty() {
            return Err(EventError::InvalidParams);
        }
        let catalog = list_events(service.peer()).await?;
        let prepared = join_all(
            self.targets
                .iter()
                .map(|target| Driver::open(service, target, &catalog)),
        )
        .await;
        let mut drivers = Vec::new();
        let mut failed = None;
        for result in prepared {
            match result {
                Ok(driver) => drivers.push(driver),
                Err(error) => failed = failed.or(Some(error)),
            }
        }
        if let Some(error) = failed {
            join_all(drivers.iter_mut().map(Driver::close)).await;
            return Err(error);
        }
        let (stop, _) = watch::channel(());
        let (done, failures) = mpsc::channel(drivers.len());
        let deliver = Arc::new(deliver);
        let mut tasks = Vec::new();
        for mut driver in drivers {
            let mut shutdown = stop.subscribe();
            let mut grace = shutdown.clone();
            let sink = deliver.clone();
            let report = done.clone();
            let task = tokio::spawn(async move {
                let failure = tokio::select! {
                    biased;
                    // Stop waiting for new frames immediately. Allow an
                    // in-flight consumer to acknowledge and save its cursor.
                    _ = async {
                        let _ = grace.changed().await;
                        sleep(Duration::from_secs(1)).await;
                    } => None,
                    error = driver.run(&*sink, &mut shutdown) => error,
                };
                driver.close().await;
                if let Some(error) = failure {
                    let _ = report.send(error).await;
                }
                drop(shutdown);
            });
            tasks.push(task.abort_handle());
        }
        Ok(RunningEvents {
            stop,
            tasks,
            failures,
        })
    }
}

/// Owned event workers. Shut them down before closing the underlying rmcp
/// service so the peer can receive cancellation and webhook unsubscription.
#[derive(Debug)]
pub struct RunningEvents {
    stop: watch::Sender<()>,
    tasks: Vec<AbortHandle>,
    failures: mpsc::Receiver<EventError>,
}

impl RunningEvents {
    /// Wait for a subscription to end. Other subscriptions continue.
    pub async fn failure(&mut self) -> Option<EventError> {
        self.failures.recv().await
    }

    /// Cancel delivery and await bounded protocol cleanup.
    pub async fn shutdown(&self) {
        self.stop.send_replace(());
        if timeout(Duration::from_secs(5), self.stop.closed())
            .await
            .is_err()
        {
            for task in &self.tasks {
                task.abort();
            }
        }
    }
}

impl Drop for RunningEvents {
    fn drop(&mut self) {
        self.stop.send_replace(());
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Batch {
    #[serde(default)]
    truncated: bool,
    cursor: Option<String>,
    events: Vec<EventOccurrence>,
    has_more: bool,
    next_poll_ms: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Active {
    #[serde(default)]
    truncated: bool,
    cursor: Option<String>,
    heartbeat_ms: Option<u64>,
}

enum Step {
    Advance {
        events: Vec<EventOccurrence>,
        cursor: Option<String>,
        gap: bool,
    },
    Report(EventError),
    End(EventError),
    Webhook(webhook::Delivery),
}

impl Step {
    fn position(cursor: Option<String>, gap: bool) -> Self {
        Self::Advance {
            events: Vec::new(),
            cursor,
            gap,
        }
    }
}

// Retain hashes rather than arbitrarily large IDs supplied by a remote peer.
#[derive(Default)]
struct Recent(VecDeque<[u8; 32]>);
impl Recent {
    fn contains(&self, id: &str) -> bool {
        self.0.contains(&Sha256::digest(id).into())
    }
    fn add(&mut self, id: &str) {
        if self.0.len() == 1024 {
            self.0.pop_front();
        }
        self.0.push_back(Sha256::digest(id).into());
    }
}

struct Driver {
    client: Client,
    target: Target,
    push: Option<Push>,
    webhook: Option<Webhook>,
    heartbeat: Duration,
    poll_at: Instant,
    pending: VecDeque<Step>,
    terminated: bool,
    events: Recent,
    deliveries: Recent,
}

impl Driver {
    async fn open(
        service: &McpService,
        target: &Target,
        catalog: &[EventDescriptor],
    ) -> Result<Self, EventError> {
        let client = Client::for_subscription(service.peer(), &target.sub, catalog)?;
        target.checkpoint.restore().await?;
        let mut driver = Self {
            client,
            target: target.clone(),
            push: None,
            webhook: None,
            heartbeat: REQUEST_TIMEOUT,
            poll_at: Instant::now(),
            pending: VecDeque::new(),
            terminated: false,
            events: Recent::default(),
            deliveries: Recent::default(),
        };
        if let Some(config) = &target.sub.webhook {
            driver.webhook = Some(Webhook::bind(&target.sub.name, config).await?);
        }
        match driver.activate().await {
            Ok(step) => {
                driver.pending.push_front(step);
                Ok(driver)
            }
            Err(error) => {
                driver.close().await;
                Err(error)
            }
        }
    }

    async fn activate(&mut self) -> Result<Step, EventError> {
        match self.client.mode {
            EventMode::Poll => self.poll().await,
            EventMode::Webhook => self.renew().await,
            EventMode::Push => {
                let first = self.activate_push().await;
                if matches!(first, Err(EventError::HeaderMismatch)) {
                    self.client.refresh_catalog().await?;
                    self.activate_push().await
                } else {
                    first
                }
            }
            EventMode::Auto => Err(EventError::Unsupported),
        }
    }

    async fn close(&mut self) {
        if let Some(push) = self.push.take() {
            push.close().await;
        }
        if let Some(hook) = self.webhook.as_mut() {
            hook.close(&mut self.client, !self.terminated).await;
        }
    }

    async fn poll(&mut self) -> Result<Step, EventError> {
        let current = self.target.checkpoint.current();
        let mut params = self.client.params(current.as_deref());
        if let Some(max) = self.target.sub.max_events {
            params["maxEvents"] = json!(max);
        }
        let page: Batch = self.client.call("events/poll", params, None).await?;
        for event in &page.events {
            event.validate(&self.target.sub.name)?;
        }
        let more = page.has_more && page.cursor.is_some() && page.cursor != current;
        let wait = if more {
            0
        } else {
            page.next_poll_ms.max(self.target.sub.poll_floor_ms.get())
        };
        self.poll_at = Instant::now()
            .checked_add(Duration::from_millis(wait))
            .ok_or(EventError::InvalidResponse)?;
        Ok(Step::Advance {
            events: page.events,
            cursor: page.cursor,
            gap: page.truncated,
        })
    }

    async fn activate_push(&mut self) -> Result<Step, EventError> {
        if let Some(push) = self.push.take() {
            push.close().await;
        }
        self.push = Some(
            self.client
                .stream(self.target.checkpoint.current().as_deref())
                .await?,
        );
        self.heartbeat = REQUEST_TIMEOUT;
        self.frame(true).await
    }

    async fn frame(&mut self, first: bool) -> Result<Step, EventError> {
        let invalid = EventError::InvalidResponse;
        let mut frame = self
            .push
            .as_mut()
            .ok_or(invalid)?
            .next(self.heartbeat)
            .await?;
        let body = frame.params.take().ok_or(invalid)?;
        match frame.method.as_str() {
            "notifications/events/active" => {
                let active: Active = serde_json::from_value(body).map_err(|_| invalid)?;
                // A later active frame can announce a gap without replacing
                // the stream. Keep the original grant if it only has a cursor.
                match active.heartbeat_ms {
                    Some(0) => return Err(invalid),
                    Some(ms) => self.heartbeat = Duration::from_millis(ms.saturating_mul(3)),
                    None if !first && active.truncated => {}
                    None => return Err(invalid),
                }
                Ok(Step::position(active.cursor, active.truncated))
            }
            _ if first => Err(invalid),
            "notifications/events/heartbeat" => Ok(Step::position(
                serde_json::from_value(body["cursor"].clone()).map_err(|_| invalid)?,
                false,
            )),
            "notifications/events/event" => {
                let mut event: EventOccurrence =
                    serde_json::from_value(body).map_err(|_| invalid)?;
                // rmcp stores notification metadata outside params. Keep
                // application metadata separate from the transport's stream id.
                let mut meta = std::mem::take(&mut frame.get_meta_mut().0).0;
                meta.remove("io.modelcontextprotocol/subscriptionId");
                if !meta.is_empty() {
                    event.meta = Some(meta);
                }
                event.validate(&self.target.sub.name)?;
                Ok(Step::Advance {
                    cursor: event.cursor.clone(),
                    events: vec![event],
                    gap: false,
                })
            }
            "notifications/events/error" | "notifications/events/terminated" => {
                let problem: rmcp::ErrorData =
                    serde_json::from_value(body["error"].clone()).map_err(|_| invalid)?;
                let error = EventError::from_rpc(problem);
                if frame.method.ends_with("/terminated") {
                    Ok(Step::End(error))
                } else {
                    Ok(Step::Report(error))
                }
            }
            _ => Err(invalid),
        }
    }

    async fn renew(&mut self) -> Result<Step, EventError> {
        let hook = self.webhook.as_mut().ok_or(EventError::InvalidParams)?;
        let grant = hook
            .subscribe(
                &mut self.client,
                self.target.checkpoint.current().as_deref(),
            )
            .await?;
        if grant.suspended() {
            self.pending
                .push_back(Step::position(grant.cursor, grant.truncated));
            return Ok(Step::Report(EventError::Callback));
        }
        Ok(Step::position(grant.cursor, grant.truncated))
    }

    async fn next(&mut self, retry: bool) -> Result<Step, EventError> {
        if self.terminated {
            // A schema change or removed type invalidates this subscription.
            // Re-read the contract before opening a replacement. If the type
            // is gone, refresh_catalog returns NotFound and we stop.
            if let Some(push) = self.push.take() {
                push.close().await;
            }
            sleep(Duration::from_secs(1)).await;
            self.client.refresh_catalog().await?;
            self.terminated = false;
            return self.activate().await;
        }
        if retry {
            return self.activate().await;
        }
        if let Some(step) = self.pending.pop_front() {
            return Ok(step);
        }
        if let Some(hook) = self.webhook.as_mut() {
            tokio::select! {
                biased;
                _ = async { if let Some(at) = hook.refresh { sleep_until(at).await; } else { std::future::pending().await } } => self.renew().await,
                message = hook.messages.recv() => message.map(Step::Webhook).ok_or(EventError::Callback),
            }
        } else if self.push.is_some() {
            self.frame(false).await
        } else {
            sleep_until(self.poll_at).await;
            self.poll().await
        }
    }
}

impl Driver {
    async fn run<F, Fut>(
        &mut self,
        deliver: &F,
        shutdown: &mut watch::Receiver<()>,
    ) -> Option<EventError>
    where
        F: Fn(McpEvent) -> Fut + Sync,
        Fut: Future<Output = bool> + Send,
    {
        let target = self.target.clone();
        let send = |update| deliver(target.message(update));
        let mut failures = 0u32;
        loop {
            let peer = self.client.peer.clone();
            let result = tokio::select! {
                biased;
                _ = shutdown.changed() => return None,
                result = self.next(failures > 0) => result,
                _ = async {
                    while !peer.is_transport_closed() { sleep(Duration::from_secs(1)).await; }
                } => Err(EventError::Disconnected),
            };
            match result {
                Ok(step) => {
                    failures = 0;
                    if let Err(error) = self.accept(step, &send).await {
                        if !self.terminated && error != EventError::Delivery {
                            send(EventUpdate::Error {
                                error,
                                retryable: false,
                            })
                            .await;
                        }
                        return Some(error);
                    }
                }
                Err(error) => {
                    if !send(EventUpdate::Error {
                        error,
                        retryable: error.is_retryable(),
                    })
                    .await
                    {
                        return Some(EventError::Delivery);
                    }
                    if !error.is_retryable() || error == EventError::Disconnected {
                        return Some(error);
                    }
                    if let Some(push) = self.push.take() {
                        push.close().await;
                    }
                    let delay = 1000_u64 << failures.min(5);
                    let jitter = u64::from(getrandom::u32().unwrap_or_default()) % 500;
                    tokio::select! {
                        _ = shutdown.changed() => return None,
                        _ = sleep(Duration::from_millis(delay + jitter)) => {}
                    }
                    failures = failures.saturating_add(1);
                }
            }
        }
    }

    async fn accept<F, Fut>(&mut self, step: Step, send: &F) -> Result<(), EventError>
    where
        F: Fn(EventUpdate) -> Fut + Sync,
        Fut: Future<Output = bool> + Send,
    {
        let mut receipt: Option<(String, oneshot::Sender<()>)> = None;
        let step = if let Step::Webhook(webhook::Delivery { id, body, accepted }) = step {
            if self.deliveries.contains(&id) {
                let _ = accepted.send(());
                return Ok(());
            }
            receipt = Some((id, accepted));
            match body {
                webhook::Body::Gap(cursor) => Step::position(cursor, true),
                webhook::Body::Terminated(error) => Step::End(error),
                webhook::Body::Event(event) => Step::Advance {
                    cursor: event.cursor.clone(),
                    events: vec![event],
                    gap: false,
                },
            }
        } else {
            step
        };
        let mut end = None;
        match step {
            Step::Advance {
                events,
                cursor,
                gap,
            } => {
                if gap && cursor.is_some() && !send(EventUpdate::Gap).await {
                    return Err(EventError::Delivery);
                }
                for event in events {
                    if self.events.contains(&event.event_id) {
                        continue;
                    }
                    let id = event.event_id.clone();
                    if !send(EventUpdate::Occurrence(event)).await {
                        return Err(EventError::Delivery);
                    }
                    self.events.add(&id);
                }
                self.target.checkpoint.save(cursor).await?;
            }
            Step::Report(error) | Step::End(error) => {
                self.terminated = matches!(step, Step::End(_));
                let retryable = !self.terminated || error.needs_catalog();
                if !send(EventUpdate::Error { error, retryable }).await {
                    return Err(EventError::Delivery);
                }
                if !retryable {
                    end = Some(error);
                }
            }
            Step::Webhook(_) => return Err(EventError::InvalidResponse),
        }
        if let Some((id, accepted)) = receipt {
            self.deliveries.add(&id);
            let _ = accepted.send(());
        }
        end.map_or(Ok(()), Err)
    }
}
