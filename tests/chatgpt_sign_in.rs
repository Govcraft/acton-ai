//! Sign in with ChatGPT, end to end, against a stand-in for OpenAI's
//! sign-in service on this machine.
//!
//! The stand-in enforces what OpenAI's documentation says the real service
//! enforces: the registration client ID on a first sign-in, the PKCE proof
//! at the token endpoint, a rotating refresh token that works once, and a
//! signed ID token. The "browser" is an HTTP client that follows the
//! redirect back to the app's address on 127.0.0.1.
//!
//! Nothing here reaches OpenAI.

#![cfg(any(feature = "tls-ring", feature = "fips"))]

use acton_ai::chatgpt::{
    AccessToken, ChatGpt, ChatGptApp, ChatGptErrorKind, Endpoints, SessionStatus, SignIn,
};
use acton_ai::clock::{EventTime, TimeSource};
use acton_ai::llm::{ClientRequest, LLMClient, LLMErrorKind, LLMStreamEvent, ProviderConfig};
use acton_ai::messages::Message;
use acton_ai::prelude::ActorHost;
use acton_ai_testkit::chatgpt::{browse, Person, Refresh, Service, StandIn, ISSUED_CLIENT};
use acton_reactive::prelude::*;
use chrono::{Duration as ChronoDuration, Utc};
use futures::StreamExt;
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;

const APP_NAME: &str = "Stand-in Test App";
/// The stand-in, an app pointed at it, and the folder its credentials are
/// kept in.
struct Rig {
    stand_in: StandIn,
    base: String,
    dir: TempDir,
    time: TimeSource,
    runtime: ActorRuntime,
    _host: ActorHost,
}

impl Rig {
    async fn start() -> Self {
        let stand_in = StandIn::start(APP_NAME).await;
        let (host, runtime) = ActorHost::launch().await.expect("the actors start");
        Self {
            base: stand_in.base.clone(),
            stand_in,
            dir: tempfile::tempdir().unwrap(),
            // Driven, starting now, so that a test can let an hour pass.
            time: TimeSource::driven(EventTime::from_utc(Utc::now())),
            runtime,
            _host: host,
        }
    }

    fn with<T>(&self, change: impl FnOnce(&mut Service) -> T) -> T {
        self.stand_in.with(change)
    }

    /// The app as a fresh process would start it, on the same folder.
    async fn app(&mut self) -> ChatGpt {
        self.app_waiting(Duration::from_secs(300)).await
    }

    /// The app, giving the person `patience` to finish a sign-in.
    async fn app_waiting(&mut self, patience: Duration) -> ChatGpt {
        let app = ChatGptApp::new(APP_NAME, self.dir.path())
            .with_endpoints(Endpoints::stand_in(&self.base))
            .with_sign_in_patience(patience)
            .with_time_source(self.time.clone());
        ChatGpt::start(&mut self.runtime, app)
            .await
            .expect("the sign-in service starts")
    }

    fn pass(&self, seconds: i64) {
        let later = self.time.now().as_utc() + ChronoDuration::seconds(seconds);
        self.time.advance_to(EventTime::from_utc(later)).unwrap();
    }

    fn config(&self) -> ProviderConfig {
        ProviderConfig::chatgpt_plan("gpt-test").with_base_url(format!("{}/v1", self.base))
    }

    /// Everything saved in the credential folder, as text.
    fn saved(&self) -> String {
        fn read(dir: &Path, into: &mut String) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    read(&path, into);
                } else {
                    into.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
                }
            }
        }
        let mut all = String::new();
        read(self.dir.path(), &mut all);
        all
    }

    async fn stop(mut self) {
        self.runtime.shutdown_all().await.unwrap();
    }
}

/// The person opens the page and the app waits for them, at once.
async fn complete(
    sign_in: SignIn,
) -> Result<acton_ai::chatgpt::AccountStatus, acton_ai::chatgpt::ChatGptError> {
    let url = sign_in.url().to_owned();
    let (outcome, _page) = tokio::join!(sign_in.finished(), browse(&url));
    outcome
}

async fn signed_in(rig: &mut Rig) -> ChatGpt {
    let chatgpt = rig.app().await;
    complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .expect("the sign-in succeeds");
    chatgpt
}

async fn current(chatgpt: &ChatGpt) -> Result<String, LLMErrorKind> {
    chatgpt
        .access_tokens()
        .current()
        .await
        .map(|token| token.expose().to_owned())
        .map_err(|error| error.kind)
}

fn account(status: &SessionStatus) -> &acton_ai::chatgpt::AccountStatus {
    status.account.as_ref().expect("a saved account")
}

#[tokio::test]
async fn nobody_signed_in_is_a_state_and_not_a_failure() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;

    let status = chatgpt.status().await.unwrap();
    assert_eq!(status.account, None);
    assert!(!status.can_use_plan());
    assert!(matches!(
        current(&chatgpt).await,
        Err(LLMErrorKind::SignInRequired { .. })
    ));
    let out = chatgpt.sign_out().await.unwrap();
    assert!(!out.was_signed_in);
    rig.stop().await;
}

#[tokio::test]
async fn a_first_sign_in_registers_the_app_and_keeps_what_it_was_issued() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;

    let account = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .expect("the sign-in succeeds");

    assert_eq!(account.email.as_deref(), Some("user-1@example.com"));
    assert!(account.signed_in && account.plan_enabled && account.first_time);
    assert!(chatgpt.status().await.unwrap().can_use_plan());
    assert_eq!(current(&chatgpt).await.unwrap(), "access-2");

    let first = rig.with(|service| service.authorize_queries[0].clone());
    assert_eq!(first["client_id"], "dynamic_agent_client");
    assert!(!first.contains_key("id_token_hint"));
    let saved = rig.saved();
    assert!(
        saved.contains(ISSUED_CLIENT),
        "the issued client ID is kept"
    );
    assert!(
        !saved.contains("dynamic_agent_client"),
        "the registration client ID is never saved"
    );
    rig.stop().await;
}

#[cfg(unix)]
#[tokio::test]
async fn credentials_are_readable_by_their_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    fn check(dir: &Path) {
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(dir), 0o700, "{}", dir.display());
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                check(&path);
            } else {
                assert_eq!(mode(&path), 0o600, "{}", path.display());
            }
        }
    }
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    // A renewal rewrites the account file.
    let old = AccessToken::new(current(&chatgpt).await.unwrap());
    chatgpt.access_tokens().replace(&old).await.unwrap();

    check(rig.dir.path());
    rig.stop().await;
}

#[tokio::test]
async fn a_restart_keeps_the_sign_in_and_signs_in_again_as_the_same_registration() {
    let mut rig = Rig::start().await;
    let token = current(&signed_in(&mut rig).await).await.unwrap();

    let restarted = rig.app().await;
    let status = restarted.status().await.unwrap();
    assert!(status.can_use_plan());
    assert_eq!(current(&restarted).await.unwrap(), token);

    complete(restarted.begin_sign_in().await.unwrap())
        .await
        .expect("signing in again succeeds");
    let again = rig.with(|service| service.authorize_queries[1].clone());
    assert_eq!(again["client_id"], ISSUED_CLIENT);
    assert!(
        !again.contains_key("id_token_hint"),
        "no token in the address"
    );
    assert_eq!(again["login_hint"], "user-1@example.com");
    assert!(!again.contains_key("agent_name_hint"));
    rig.stop().await;
}

#[tokio::test]
async fn a_refused_token_is_renewed_once_for_everyone_waiting() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let refused = AccessToken::new(current(&chatgpt).await.unwrap());
    let tokens = chatgpt.access_tokens();

    let (a, b, c) = tokio::join!(
        tokens.replace(&refused),
        tokens.replace(&refused),
        tokens.replace(&refused)
    );

    let renewed = a.unwrap().expose().to_owned();
    assert_ne!(renewed, refused.expose());
    assert_eq!(b.unwrap().expose(), renewed);
    assert_eq!(c.unwrap().expose(), renewed);
    assert_eq!(rig.with(|service| service.refreshes), 1);
    assert_eq!(current(&chatgpt).await.unwrap(), renewed);
    rig.stop().await;
}

#[tokio::test]
async fn an_expired_token_is_renewed_before_it_is_handed_out() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let first = current(&chatgpt).await.unwrap();

    rig.pass(2 * 3600);

    let second = current(&chatgpt).await.unwrap();
    assert_ne!(second, first);
    assert_eq!(
        rig.with(|service| service.access_token.clone()),
        Some(second)
    );
    rig.stop().await;
}

#[tokio::test]
async fn another_process_that_already_renewed_is_followed_not_raced() {
    let mut rig = Rig::start().await;
    let one = signed_in(&mut rig).await;
    let two = rig.app().await;
    let shared = AccessToken::new(current(&one).await.unwrap());

    let renewed = one.access_tokens().replace(&shared).await.unwrap();
    // The second one still holds the old tokens in memory. Using its old
    // refresh token would end the session for both.
    let followed = two.access_tokens().replace(&shared).await.unwrap();

    assert_eq!(followed.expose(), renewed.expose());
    assert_eq!(rig.with(|service| service.refreshes), 1);
    rig.stop().await;
}

#[tokio::test]
async fn a_sign_in_that_ended_asks_for_a_new_one_and_keeps_the_registration() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let refused = AccessToken::new(current(&chatgpt).await.unwrap());
    rig.with(|service| service.refresh = Refresh::SessionOver);

    let error = chatgpt.access_tokens().replace(&refused).await.unwrap_err();

    assert!(matches!(error.kind, LLMErrorKind::SignInRequired { .. }));
    let status = chatgpt.status().await.unwrap();
    assert!(!account(&status).signed_in);
    let saved = rig.saved();
    assert!(!saved.contains("access-") && !saved.contains("refresh-"));
    assert!(saved.contains(ISSUED_CLIENT));
    // It does not keep asking the service with a token that is over.
    assert!(current(&chatgpt).await.is_err());
    assert_eq!(rig.with(|service| service.refreshes), 1);

    rig.with(|service| service.refresh = Refresh::Works);
    complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap();
    let again = rig.with(|service| service.authorize_queries[1].clone());
    assert_eq!(again["client_id"], ISSUED_CLIENT);
    assert!(chatgpt.status().await.unwrap().can_use_plan());
    rig.stop().await;
}

#[tokio::test]
async fn a_renewal_that_fails_for_now_leaves_a_working_token_in_use() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let token = current(&chatgpt).await.unwrap();
    rig.with(|service| service.refresh = Refresh::Unavailable);

    // Half a minute left: due for renewal, and still good.
    rig.pass(3600 - 30);
    assert_eq!(current(&chatgpt).await.unwrap(), token);
    assert!(chatgpt.status().await.unwrap().can_use_plan());

    // Once it has expired there is nothing to hand out, and the person is
    // still signed in: the service may be back in a minute.
    rig.pass(60);
    assert!(matches!(
        current(&chatgpt).await,
        Err(LLMErrorKind::Network { .. })
    ));
    assert!(account(&chatgpt.status().await.unwrap()).signed_in);

    rig.with(|service| service.refresh = Refresh::Works);
    assert_ne!(current(&chatgpt).await.unwrap(), token);
    rig.stop().await;
}

#[tokio::test]
async fn signing_out_ends_the_session_at_the_service_and_clears_this_machine() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;

    let out = chatgpt.sign_out().await.unwrap();

    assert!(out.was_signed_in && out.revoked);
    assert_eq!(rig.with(|service| service.revoked.clone()), ["refresh-2"]);
    let saved = rig.saved();
    assert!(!saved.contains("access-") && !saved.contains("refresh-"));
    assert!(saved.contains(ISSUED_CLIENT), "the registration is kept");
    assert!(matches!(
        current(&chatgpt).await,
        Err(LLMErrorKind::SignInRequired { .. })
    ));
    assert!(!rig.app().await.status().await.unwrap().can_use_plan());
    assert!(!chatgpt.sign_out().await.unwrap().was_signed_in);
    rig.stop().await;
}

#[tokio::test]
async fn a_sign_in_nobody_finishes_ends_as_timed_out_and_closes_its_address() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app_waiting(Duration::from_millis(200)).await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();

    let error = sign_in.finished().await.unwrap_err();

    assert_eq!(error.kind, ChatGptErrorKind::TimedOut);
    let _ = reqwest::get(&url).await;
    assert_eq!(rig.with(|service| service.access_token.clone()), None);
    assert_eq!(chatgpt.status().await.unwrap().account, None);
    rig.stop().await;
}

/// Half a minute is how long a question to an actor waits unless told
/// otherwise, and a person reading a consent page takes longer than that.
/// This one test really waits, because that default is what it is about.
#[tokio::test]
async fn a_person_may_take_longer_than_half_a_minute() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();

    let (outcome, page) = tokio::join!(sign_in.finished(), async {
        tokio::time::sleep(Duration::from_secs(32)).await;
        browse(&url).await
    });

    assert!(outcome.expect("the sign-in succeeds").signed_in);
    assert!(page.contains("Signed in with ChatGPT"), "{page}");
    rig.stop().await;
}

#[tokio::test]
async fn the_browser_page_says_how_the_sign_in_really_ended() {
    let mut rig = Rig::start().await;
    rig.with(|service| service.wrong_nonce = true);
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();

    // The code came back, and the ID token then failed its check.
    let (outcome, page) = tokio::join!(sign_in.finished(), browse(&url));

    assert!(outcome.is_err());
    assert!(page.contains("Not signed in"), "{page}");
    assert!(!page.contains("Signed in with ChatGPT"), "{page}");
    rig.stop().await;
}

#[tokio::test]
async fn signing_out_covers_every_account_that_signed_in() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    rig.with(|service| service.subject = "user-2".into());
    complete(chatgpt.begin_sign_in_as_another_account().await.unwrap())
        .await
        .expect("the other account signs in");
    assert_eq!(
        rig.saved().matches("\"refresh_token\": \"refresh-").count(),
        2
    );

    let out = chatgpt.sign_out().await.unwrap();

    assert!(out.was_signed_in && out.revoked);
    let mut revoked = rig.with(|service| service.revoked.clone());
    revoked.sort();
    assert_eq!(
        revoked,
        ["refresh-2", "refresh-4"],
        "both sessions are ended"
    );
    let saved = rig.saved();
    assert!(
        !saved.contains("access-") && !saved.contains("refresh-"),
        "{saved}"
    );
    rig.stop().await;
}

#[tokio::test]
async fn signing_out_during_a_renewal_ends_the_session_the_renewal_made() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let refused = AccessToken::new(current(&chatgpt).await.unwrap());
    let hold = acton_ai_testkit::chatgpt::Hold::new();
    rig.with(|service| service.refresh_hold = Some(hold.clone()));
    let tokens = chatgpt.access_tokens();

    // The renewal is at the service, proven by the hold and not by a
    // delay, when the sign-out is asked for. Had the sign-out come first
    // it would end the old session and the renewal would never be sent,
    // which is right too and is not what this test is about.
    let renewal = tokio::spawn(async move { tokens.replace(&refused).await });
    hold.reached().await;
    // The renewal is let go only once the session has taken the sign-out,
    // which its status shows. Each turn of the loop is a question the
    // session answers, so this waits on the session and not on a clock.
    let released = async {
        while chatgpt
            .status()
            .await
            .unwrap()
            .account
            .is_some_and(|account| account.signed_in)
        {
            tokio::task::yield_now().await;
        }
        hold.release();
    };
    let (out, ()) = tokio::join!(chatgpt.sign_out(), released);
    let renewal = renewal.await.expect("the renewal task ends");

    assert!(
        renewal.is_err(),
        "nobody gets a token from a session that is over"
    );
    let out = out.unwrap();
    assert!(out.was_signed_in && out.revoked);
    // The token the renewal was given is the one that was revoked, so the
    // service holds no live session.
    assert_eq!(rig.with(|service| service.revoked.clone()), ["refresh-3"]);
    assert_eq!(rig.with(|service| service.refresh_token.clone()), None);
    let saved = rig.saved();
    assert!(
        !saved.contains("access-") && !saved.contains("refresh-"),
        "{saved}"
    );
    assert!(current(&chatgpt).await.is_err());
    rig.stop().await;
}

#[tokio::test]
async fn signing_in_again_to_allow_the_plan_asks_for_consent() {
    let mut rig = Rig::start().await;
    rig.with(|service| service.person = Person::ApprovesWithoutPlan);
    let chatgpt = rig.app().await;
    complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap();
    rig.with(|service| service.person = Person::Approves);

    let account = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap();

    assert!(account.plan_enabled);
    let queries = rig.with(|service| service.authorize_queries.clone());
    assert!(!queries[0].contains_key("prompt"));
    assert_eq!(queries[1]["prompt"], "consent");
    rig.stop().await;
}

#[tokio::test]
async fn declining_in_the_browser_signs_nobody_in() {
    let mut rig = Rig::start().await;
    rig.with(|service| service.person = Person::Declines);
    let chatgpt = rig.app().await;

    let error = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap_err();

    assert_eq!(error.kind, ChatGptErrorKind::Declined);
    assert_eq!(chatgpt.status().await.unwrap().account, None);
    rig.stop().await;
}

#[tokio::test]
async fn a_callback_that_is_not_this_attempts_is_ignored() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = url::Url::parse(sign_in.url()).unwrap();
    let callback = url
        .query_pairs()
        .find(|(name, _)| name == "redirect_uri")
        .map(|(_, value)| value.into_owned())
        .unwrap();

    // Someone else on this machine guesses the address.
    let forged = format!("{callback}?code=stolen&state=not-ours&client_id=oaiapp_evil");
    let page = browse(&forged).await;
    assert!(!page.is_empty());
    assert_eq!(
        rig.with(|service| service.issued),
        0,
        "no code was exchanged"
    );

    // The real answer still gets through afterwards.
    let account = complete(sign_in).await.expect("the real sign-in succeeds");
    assert!(account.signed_in);
    assert!(rig.saved().contains(ISSUED_CLIENT));
    assert!(!rig.saved().contains("oaiapp_evil"));
    rig.stop().await;
}

#[tokio::test]
async fn an_id_token_for_another_attempt_signs_nobody_in() {
    let mut rig = Rig::start().await;
    rig.with(|service| service.wrong_nonce = true);
    let chatgpt = rig.app().await;

    let error = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap_err();

    assert!(matches!(error.kind, ChatGptErrorKind::IdToken { .. }));
    assert_eq!(chatgpt.status().await.unwrap().account, None);
    assert!(!rig.saved().contains("access-"));
    rig.stop().await;
}

#[tokio::test]
async fn a_sign_in_without_plan_permission_makes_no_requests() {
    let mut rig = Rig::start().await;
    rig.with(|service| service.person = Person::ApprovesWithoutPlan);
    let chatgpt = rig.app().await;

    let account = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .expect("the person did sign in");

    assert!(account.signed_in && !account.plan_enabled);
    assert!(!chatgpt.status().await.unwrap().can_use_plan());
    assert!(matches!(
        current(&chatgpt).await,
        Err(LLMErrorKind::SignInRequired { .. })
    ));
    rig.stop().await;
}

#[tokio::test]
async fn signing_in_again_as_someone_else_is_refused() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let token = current(&chatgpt).await.unwrap();
    rig.with(|service| service.subject = "user-2".into());

    let error = complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .unwrap_err();

    assert_eq!(error.kind, ChatGptErrorKind::AccountMismatch);
    let status = chatgpt.status().await.unwrap();
    assert_eq!(
        account(&status).email.as_deref(),
        Some("user-1@example.com")
    );
    assert_eq!(current(&chatgpt).await.unwrap(), token);

    // Asked for by name, another account registers apart from the first.
    complete(chatgpt.begin_sign_in_as_another_account().await.unwrap())
        .await
        .expect("the other account signs in");
    let status = chatgpt.status().await.unwrap();
    assert_eq!(
        account(&status).email.as_deref(),
        Some("user-2@example.com")
    );
    let last = rig.with(|service| service.authorize_queries.last().cloned().unwrap());
    assert_eq!(last["client_id"], "dynamic_agent_client");
    rig.stop().await;
}

#[tokio::test]
async fn a_sign_in_can_be_cancelled_while_something_waits_for_it() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();
    let cancel = sign_in.canceller();

    // As a Cancel button does, beside a screen that waits.
    let (outcome, ()) = tokio::join!(sign_in.finished(), cancel.cancel());

    assert_eq!(outcome.unwrap_err().kind, ChatGptErrorKind::Cancelled);
    // Every sign-in asks for the same port first, so another test's
    // attempt may answer there by now. Whatever does, nobody is signed in
    // and no code is exchanged.
    let _ = reqwest::get(&url).await;
    assert_eq!(chatgpt.status().await.unwrap().account, None);
    assert_eq!(rig.with(|service| service.access_token.clone()), None);
    // Pressing it again, after the attempt is over, does nothing.
    cancel.cancel().await;
    rig.stop().await;
}

#[tokio::test]
async fn a_sign_in_cancelled_during_its_last_step_keeps_nothing() {
    let mut rig = Rig::start().await;
    let hold = acton_ai_testkit::chatgpt::Hold::new();
    rig.with(|service| service.exchange_hold = Some(hold.clone()));
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();
    let cancel = sign_in.canceller();

    // The person approved, and the code is at OpenAI being exchanged.
    let browser = tokio::spawn(async move { browse(&url).await });
    hold.reached().await;
    cancel.cancel().await;
    let outcome = sign_in.finished().await;
    assert_eq!(outcome.unwrap_err().kind, ChatGptErrorKind::Cancelled);

    // OpenAI issues the tokens all the same.
    hold.release();
    browser.await.unwrap();
    rig.runtime.shutdown_all().await.unwrap();

    // Nothing was saved, so the next start is signed out as well, and
    // what was issued was handed back.
    let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let app =
        ChatGptApp::new(APP_NAME, rig.dir.path()).with_endpoints(Endpoints::stand_in(&rig.base));
    let restarted = ChatGpt::start(&mut runtime, app).await.unwrap();
    assert_eq!(restarted.status().await.unwrap().account, None);
    assert!(restarted.tokens_to_scrub().await.is_empty());
    assert_eq!(rig.with(|service| service.revoked.len()), 1);
    assert_eq!(rig.with(|service| service.refresh_token.clone()), None);
    runtime.shutdown_all().await.unwrap();
    drop(host);
}

#[tokio::test]
async fn a_cancelled_sign_in_closes_its_address() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();

    sign_in.cancel().await;

    // The person approves after all, and the browser is sent back to an
    // address this attempt no longer answers on. Every sign-in asks for
    // the same port first, so another test's attempt may answer there by
    // now: whatever does, nobody is signed in and no code is exchanged.
    let _ = reqwest::get(&url).await;
    assert_eq!(chatgpt.status().await.unwrap().account, None);
    assert_eq!(rig.with(|service| service.access_token.clone()), None);
    rig.stop().await;
}

#[tokio::test]
async fn a_chat_round_is_sent_with_the_sign_ins_token_and_survives_a_renewal() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let client = chatgpt.client(&rig.config()).expect("a client");
    let messages = [Message::user("Say hello")];
    let text = |events: Vec<LLMStreamEvent>| -> String {
        events
            .into_iter()
            .filter_map(|event| match event {
                LLMStreamEvent::Token { text } => Some(text),
                _ => None,
            })
            .collect()
    };
    let round = || async {
        let stream = client
            .send_streaming_request(ClientRequest::new(&messages))
            .await?;
        let events: Vec<_> = stream.collect().await;
        events.into_iter().collect::<Result<Vec<_>, _>>()
    };

    assert_eq!(text(round().await.unwrap()), "Hello from the plan.");

    // The service stops accepting the token early. The client asks the
    // session for another and sends the round again, once.
    let stale = rig.with(|service| service.access_token.replace("rotated-elsewhere".into()));
    assert_eq!(text(round().await.unwrap()), "Hello from the plan.");
    let bearers = rig.with(|service| service.bearers.clone());
    assert_eq!(bearers.len(), 3);
    assert_eq!(Some(&bearers[1]), stale.as_ref());
    assert_ne!(bearers[2], bearers[1]);
    rig.stop().await;
}

#[tokio::test]
async fn a_token_is_never_sent_to_an_address_that_is_not_openais() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;

    let elsewhere =
        ProviderConfig::chatgpt_plan("gpt-test").with_base_url("https://example.com/v1");
    let Err(error) = chatgpt.client(&elsewhere) else {
        panic!("a token would be sent to example.com");
    };
    assert!(error.to_string().contains("example.com"), "{error}");

    let plain = ProviderConfig::chatgpt_plan("gpt-test").with_base_url("http://api.openai.com/v1");
    assert!(chatgpt.client(&plain).is_err(), "not without TLS");
    // Not to a proxy on this machine either: only to the API the sign-in
    // is for.
    let proxy = ProviderConfig::chatgpt_plan("gpt-test").with_base_url("http://127.0.0.1:9/v1");
    assert!(chatgpt.client(&proxy).is_err());
    assert!(chatgpt.client(&rig.config()).is_ok());
    assert!(chatgpt
        .client(&ProviderConfig::chatgpt_plan("gpt-test"))
        .is_ok());

    let app = ChatGptApp::new(APP_NAME, rig.dir.path())
        .with_endpoints(Endpoints::stand_in("https://auth.example.com"));
    let refused = ChatGpt::start(&mut rig.runtime, app).await.err();
    assert!(matches!(
        refused.map(|error| error.kind),
        Some(ChatGptErrorKind::Endpoint { .. })
    ));
    rig.stop().await;
}

#[tokio::test]
async fn one_sign_in_outlives_the_runtimes_that_use_it() {
    let mut rig = Rig::start().await;
    let chatgpt = rig.app().await;
    let sign_in = chatgpt.begin_sign_in().await.unwrap();
    let url = sign_in.url().to_owned();
    let (outcome, _) = tokio::join!(sign_in.finished(), browse(&url));
    outcome.unwrap();
    let workspace = tempfile::tempdir().unwrap();

    // Two engines, one after the other, as an app restarts one.
    for _ in 0..2 {
        let ai = acton_ai::prelude::ActonAI::builder()
            .app_name("acton-ai-tests")
            .provider_named("plan", ProviderConfig::chatgpt_plan("gpt-stand-in"))
            .chatgpt_service(chatgpt.clone())
            .workspace(workspace.path())
            .launch()
            .await
            .expect("an engine starts on the running sign-in");
        let reply = ai.prompt("Hello").collect().await.expect("a reply");
        assert!(!reply.text.is_empty());
        ai.shutdown().await.unwrap();
    }

    // The sign-in is still there, and was never asked for again.
    assert!(chatgpt.status().await.unwrap().account.is_some());
    assert_eq!(rig.stand_in.with(|service| service.refreshes), 0);
    assert_eq!(
        rig.stand_in.with(|service| service.authorize_queries.len()),
        1
    );
    assert_eq!(rig.stand_in.with(|service| service.bearers.len()), 2);
    rig.stop().await;
}

/// A runtime beside another one uses its sign-in. The sign-in stops with
/// the runtime that started it: then a request fails, and no token leaves.
#[tokio::test]
async fn a_runtime_beside_another_uses_its_sign_in_while_that_runs() {
    let mut rig = Rig::start().await;
    signed_in(&mut rig).await;
    let app = ChatGptApp::new(APP_NAME, rig.dir.path())
        .with_endpoints(Endpoints::stand_in(&rig.base))
        .with_time_source(rig.time.clone());
    // Without books, so that it is the sign-in that ends the second request.
    let builder = || {
        acton_ai::prelude::ActonAI::builder()
            .app_name("acton-ai-tests")
            .provider_named("plan", ProviderConfig::chatgpt_plan("gpt-stand-in"))
            .usage_tracking(false)
    };
    let home = builder().chatgpt(app).launch().await.expect("it starts");
    let one = builder().beside(&home).launch().await;
    let one = one.expect("it starts on the other's sign-in");
    let ask = || one.prompt("Hello").collect();
    ask().await.expect("a reply");
    let sent = || rig.stand_in.with(|service| service.bearers.len());
    assert_eq!(sent(), 1);

    home.shutdown().await.unwrap();

    ask().await.expect_err("the sign-in has stopped");
    assert_eq!(sent(), 1);
    one.shutdown().await.unwrap();
    rig.stop().await;
}

/// A second model of the plan joins a runtime that is running. It uses the
/// same sign-in, and the cap on it counts both from the first request.
#[tokio::test]
async fn a_plan_model_added_while_running_counts_under_the_sign_ins_cap() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let config = acton_ai::config::from_str(
        "[providers.plan]\ntype = \"chatgpt\"\nmodel = \"gpt-stand-in\"\n\
         [budget]\ntotal_usd = 5.0\nchatgpt_tokens = 1\n",
    )
    .expect("the config must parse");
    let ai = acton_ai::prelude::ActonAI::builder()
        .app_name("acton-ai-tests")
        .apply_config(config)
        .expect("the config must apply")
        .chatgpt_service(chatgpt.clone())
        .launch()
        .await
        .expect("launch");

    let added = ai
        .add_model("plan", "gpt-other")
        .await
        .expect("the cap in tokens sees it beside the one in dollars");
    let ask = |provider: &'static str| ai.prompt("Hello").provider(provider).collect();
    assert_eq!(added.name, "plan/gpt-other");
    ask("plan/gpt-other").await.expect("nothing is used yet");
    ai.runtime()
        .broker()
        .ask(FlushBroadcasts)
        .await
        .expect("the broker answers a flush");
    for provider in ["plan", "plan/gpt-other"] {
        let error = ask(provider).await.expect_err("the plan's cap is reached");
        assert_eq!(
            error.cap_setting().expect("a cap"),
            ["budget", "chatgpt_tokens"],
            "{provider}: {error}"
        );
    }
    assert_eq!(rig.stand_in.with(|service| service.bearers.len()), 1);
    ai.shutdown().await.unwrap();
    rig.stop().await;
}

/// An added model of the plan needs the sign-in of its provider, by that
/// provider's name.
#[tokio::test]
async fn an_added_plan_model_without_a_sign_in_names_its_provider() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let ai = acton_ai::prelude::ActonAI::builder()
        .app_name("acton-ai-tests")
        .provider_named("plan", ProviderConfig::chatgpt_plan("gpt-stand-in"))
        .chatgpt_service(chatgpt.clone())
        .launch()
        .await
        .expect("launch");
    ai.add_model("plan", "gpt-other").await.expect("it joins");

    // The plan says what it has, without what it hides, and asking for a
    // further model of it is asking for the plan's.
    let answer = ai.list_models("plan/gpt-other").await.expect("an answer");
    assert_eq!(answer.provider, "plan");
    let list = answer.listed.expect("somebody is signed in");
    let names: Vec<&str> = list.models.iter().map(|one| one.name.as_str()).collect();
    assert_eq!(names, ["gpt-stand-in"]);

    chatgpt.sign_out().await.expect("signed out");
    let answer = ai.list_models("plan").await.expect("an answer");
    let none = answer.listed.expect_err("nobody is signed in");
    assert!(none.remedy.is_some(), "{none:?}");
    assert_eq!(none.last, Some(list));
    let error = ai
        .prompt("Hello")
        .provider("plan/gpt-other")
        .collect()
        .await
        .expect_err("nobody is signed in");
    let provider = "plan".to_string();
    assert_eq!(
        error.remedies(),
        [acton_ai::prelude::Remedy::SignIn { provider }],
        "{error}"
    );
    ai.shutdown().await.unwrap();
    rig.stop().await;
}

#[tokio::test]
async fn the_file_tools_refuse_the_sign_in_inside_their_workspace() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    let folder = chatgpt.credential_dir().to_path_buf();
    let saved = std::fs::read_dir(&folder)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.is_file())
        .expect("a saved file");
    // A workspace that holds the sign-in, and a link to it by another name.
    let workspace = folder.clone();
    let link = workspace.join("notes");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&saved, &link).unwrap();

    // Any provider at all: the folder is kept out because it is a sign-in.
    let ai = acton_ai::prelude::ActonAI::builder()
        .app_name("acton-ai-tests")
        .provider_named("plan", ProviderConfig::chatgpt_plan("gpt-stand-in"))
        .chatgpt_service(chatgpt.clone())
        .workspace(&workspace)
        .with_builtin_tools(&["read_file"])
        .launch()
        .await
        .expect("an engine starts beside the sign-in");

    let read = ai.builtin_executor_in("read_file", &workspace).unwrap();
    let mut names = vec![saved.clone()];
    if link.exists() {
        names.push(link.clone());
    }
    for path in names {
        let refused = read
            .call(serde_json::json!({ "path": path }))
            .await
            .expect_err("the sign-in was read");
        assert!(refused.to_string().contains("sign-in is kept"), "{refused}");
    }
    ai.shutdown().await.unwrap();
    rig.stop().await;
}

/// What the launch said about its safeguards.
fn safeguards() -> (
    impl Fn(acton_ai::launch::LaunchEvent) + Send + Sync + 'static,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
) {
    let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let hears = said.clone();
    let reporter = move |event| {
        if let acton_ai::launch::LaunchEvent::Safeguard { text } = event {
            hears.lock().unwrap().push(text);
        }
    };
    (reporter, said)
}

#[tokio::test]
async fn a_sign_in_made_after_launch_is_covered_by_what_the_launch_decided() {
    let rig = Rig::start().await;
    // Nobody has signed in: the folder a sign-in would be saved to is
    // inside the workspace and does not exist yet. There is no sandbox.
    let workspace = tempfile::tempdir().unwrap();
    let folder = workspace.path().join("config").join("sign-in");
    let app = || ChatGptApp::new(APP_NAME, &folder).with_endpoints(Endpoints::stand_in(&rig.base));
    let engine = |asked| {
        acton_ai::prelude::ActonAI::builder()
            .app_name("acton-ai-tests")
            .provider_named("plan", rig.config())
            .chatgpt(app())
            .workspace(workspace.path())
            .with_builtin_tools(&["bash"])
            .shell_asked_each_time(asked)
    };

    // Commands that run unasked could read what a sign-in saves there
    // later, so such a runtime does not start.
    let refused = engine(false).launch().await.expect_err("it started");
    assert!(refused.to_string().contains("where a sign-in"), "{refused}");

    // A host that asks about each command starts, and is told to keep
    // asking, before anyone has signed in.
    let (reporter, said) = safeguards();
    let ai = engine(true)
        .launch_reporter(reporter)
        .launch()
        .await
        .expect("a host that asks starts");
    assert!(ai.shell_needs_asking());
    assert!(
        said.lock()
            .unwrap()
            .iter()
            .any(|text| text.contains("every shell command will be asked about")),
        "{said:?}"
    );
    // The folder is there for the decision to have been about, for its
    // owner alone. Nobody has signed in.
    assert!(folder.is_dir());
    assert!(ai
        .chatgpt()
        .unwrap()
        .status()
        .await
        .unwrap()
        .account
        .is_none());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&folder).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }
    ai.shutdown().await.unwrap();
    rig.stop().await;
}

#[tokio::test]
async fn a_host_that_asks_is_still_told_what_no_sandbox_means_for_a_sign_in() {
    let mut rig = Rig::start().await;
    let chatgpt = signed_in(&mut rig).await;
    // The sign-in is outside the workspace, and there is no sandbox.
    let workspace = tempfile::tempdir().unwrap();
    let engine = |asked| {
        acton_ai::prelude::ActonAI::builder()
            .app_name("acton-ai-tests")
            .provider_named("plan", rig.config())
            .chatgpt_service(chatgpt.clone())
            .workspace(workspace.path())
            .with_builtin_tools(&["bash"])
            .shell_asked_each_time(asked)
    };

    for (asked, words) in [
        (true, "one allowed always is not asked about again"),
        (false, "commands run without being asked about"),
    ] {
        let (reporter, said) = safeguards();
        let ai = engine(asked)
            .launch_reporter(reporter)
            .launch()
            .await
            .expect("the runtime starts");
        // No question is forced outside the workspace: the host decides.
        assert!(!ai.shell_needs_asking());
        let said = said.lock().unwrap().clone();
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("The sandbox is off"), "{said:?}");
        assert!(said[0].contains(words), "{said:?}");
        ai.shutdown().await.unwrap();
    }
    rig.stop().await;
}

/// A person can paste a token into what they write with a no, and a command
/// of theirs can print one. The tokens
/// of someone who signs in after the start are looked for, and so are the
/// ones that replace them.
#[tokio::test]
async fn a_token_in_a_no_or_a_command_is_taken_out_whenever_the_sign_in_came() {
    use acton_ai::approval::desk::{Answer, Answered, Approvals, Question};
    use acton_ai::config::tool::{ProposalAnswer, ProposalAnswered, ProposeSetting, SettingsTool};
    use acton_ai::policy::{ApprovalDecision, ToolInvocation};
    use acton_ai::session::{self, chat::Submit, sessions::OpenSession, sessions::Sessions};
    use acton_ai::shell::ShellOptions;
    use acton_ai::tools::ToolExecutorTrait;
    use acton_ai::types::{CorrelationId, ProposalId, TurnId};
    use serde_json::json;
    use tokio::sync::mpsc;

    /// Hands each question and each proposed setting to the test.
    #[acton_actor]
    struct Asked {
        calls: Option<mpsc::UnboundedSender<(u64, OutboundEnvelope)>>,
        settings: Option<mpsc::UnboundedSender<ProposalId>>,
    }

    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let rig = Rig::start().await;
    let workspace = tempfile::tempdir().unwrap();
    let approvals = Approvals::as_configured();
    let defaults = acton_ai::safe_defaults::SafeDefaults::new(workspace.path());
    let app =
        ChatGptApp::new(APP_NAME, rig.dir.path()).with_endpoints(Endpoints::stand_in(&rig.base));
    let config = "default_provider = \"near\"\n[providers.near]\n\
                  type = \"openai-compatible\"\nmodel = \"small\"\n\
                  base_url = \"http://127.0.0.1:9/v1\"\n";
    let config = toml::from_str(config).unwrap();
    let ai = acton_ai::prelude::ActonAI::builder()
        .app_name("acton-ai-tests")
        .with_safe_defaults(config, defaults.ask_through(&approvals))
        .unwrap()
        .provider_named("plan", rig.config())
        .chatgpt(app)
        .launch()
        .await
        .expect("it launches with nobody signed in");

    let (calls, mut asked) = mpsc::unbounded_channel();
    let (settings, mut proposed) = mpsc::unbounded_channel();
    let mut person = ai.runtime().clone().new_actor::<Asked>();
    person.model.calls = Some(calls);
    person.model.settings = Some(settings);
    person.mutate_on_sync::<Question>(|actor, ctx| {
        let question = (ctx.message().ticket, ctx.reply_envelope());
        actor.model.calls.as_ref().unwrap().send(question).unwrap();
    });
    person.mutate_on_sync::<ProposeSetting>(|actor, ctx| {
        let id = ctx.message().id.clone();
        actor.model.settings.as_ref().unwrap().send(id).unwrap();
    });
    let person = person.start().await;
    approvals.staff(&person).await;
    let tool = SettingsTool::for_runtime(&ai).asker(person.clone());
    let tool = tool.start().await;

    // Everything was started before anyone signed in.
    let chatgpt = ai.chatgpt().unwrap().clone();
    complete(chatgpt.begin_sign_in().await.unwrap())
        .await
        .expect("the sign-in succeeds");
    let first = current(&chatgpt).await.unwrap();
    let renewed = chatgpt
        .access_tokens()
        .replace(&AccessToken::new(first.clone()))
        .await
        .unwrap()
        .expose()
        .to_owned();
    assert_ne!(first, renewed);
    let words = format!("not with {renewed}, please");

    let arguments = json!({ "command": "make" });
    let ids = (CorrelationId::new(), TurnId::new());
    let call = ToolInvocation::new("bash", arguments, "call_1", ids.0, ids.1);
    let mut call = Box::pin(approvals.decide(call));
    let (ticket, desk) = tokio::select! {
        decision = &mut call => panic!("nobody was asked: {decision:?}"),
        question = asked.recv() => question.unwrap(),
    };
    desk.send(Answered::new(ticket, Answer::No).saying(words.as_str()))
        .await;
    let decision = call.await;
    let cleaned = "not with [redacted], please";
    let words_kept = Some(cleaned.to_string());
    assert_eq!(decision, ApprovalDecision::Declined { words: words_kept });

    let mut proposal = tool.executor().execute(json!({"propose": {
        "setting": "temperature", "value": "0.2", "reason": "steadier"
    }}));
    let id = tokio::select! {
        answer = &mut proposal => panic!("nobody was asked: {answer:?}"),
        id = proposed.recv() => id.unwrap(),
    };
    let mut no = ProposalAnswered::new(id, ProposalAnswer::Declined);
    no.words = Some(words);
    tool.proposals().send(no).await;
    let answer = proposal.await;
    let answer = answer.unwrap().to_string();
    assert!(answer.contains(cleaned), "{answer}");

    // Nor does the model read one that the person's own command printed.
    let conversation = ai.conversation().build().await;
    let session = OpenSession::new(&ai, &conversation).with_commands(ShellOptions::new());
    let sessions = Sessions::start(&ai).await;
    let session = session.ask(&sessions).await.unwrap();
    let run = Submit::new(session::row::Question::new(format!("!echo {renewed}")));
    session.running().await.unwrap().send(run).await;
    let mut view = session.watch();
    let over = view.wait_for(|view| view.command.is_none() && !view.rows.is_empty());
    let over = tokio::time::timeout(Duration::from_secs(30), over).await;
    drop(over.expect("it ends").unwrap());
    let history = conversation.history();
    let told = history[0].text();
    assert!(told.contains("$ echo [redacted]"), "{told}");
    assert!(!told.contains(&renewed), "{told}");

    tool.stop().await;
    ai.shutdown().await.unwrap();
    rig.stop().await;
}
