//! `/sessions` and `/new` at the line prompt, where there is no panel.
//!
//! The list is text, a chat is named to change to it, and the question where
//! it goes is answered on the next line. Nothing runs while the prompt
//! waits, so leaving the open chat costs nothing and is not asked about.

use std::time::Duration;

use acton_reactive::prelude::*;

use super::Next;
use crate::cli::chat_ui::chats::{
    Agree, AgreedTo, Another, AnotherReady, Finding, LetGoOfAnother, ListThem, OpenAnother,
    OtherChats, Ready,
};
use crate::cli::chat_ui::chats_view::{place_said, Panel};
use crate::session::open::STORE_REPLY;

/// How wide a row of the list is.
const ROOM: usize = 80;

/// How long a chat takes to be opened at most: it is claimed, read and
/// looked at, and each of these can wait for the store.
const OPENING: Duration = Duration::from_secs(STORE_REPLY.as_secs() * 4);

/// The other chats, as the line prompt reaches them.
pub(in crate::cli::chat_ui) struct LineChats {
    others: ActorHandle,
    /// The chat that waits for the person's yes to where it goes.
    asked: Option<Ready>,
}

impl LineChats {
    pub(in crate::cli::chat_ui) async fn start(
        runtime: &mut ActorRuntime,
        finding: Option<Finding>,
    ) -> Self {
        Self {
            others: OtherChats::start(runtime, finding, None).await,
            asked: None,
        }
    }

    pub(in crate::cli::chat_ui) const fn handle(&self) -> &ActorHandle {
        &self.others
    }

    /// Whether the next line answers a question.
    pub(in crate::cli::chat_ui) const fn asks(&self) -> bool {
        self.asked.is_some()
    }

    /// `/sessions`: prints the list.
    pub(in crate::cli::chat_ui) async fn list(&self) {
        let found = self
            .others
            .ask_with_timeout(ListThem { asked: 0 }, OPENING)
            .await;
        let (project, chats) = match found {
            Ok(found) => match found.result {
                Ok(chats) => (found.project, chats),
                Err(why) => return println!("{why}"),
            },
            Err(error) => return println!("The chats could not be listed: {error}."),
        };
        let now = chrono::Local::now().fixed_offset();
        for line in Panel::new(chats, project, now).lines(ROOM) {
            println!("{}", line.text());
        }
        println!("  /sessions NAME changes to one, /new starts another.");
    }

    /// Opens another chat, and changes to it when there is nothing to ask.
    /// [`Next::Exit`] means that this chat is to be closed for it.
    pub(in crate::cli::chat_ui) async fn open(&mut self, which: Another) -> Next {
        let open = OpenAnother { asked: 0, which };
        match self.others.ask_with_timeout(open, OPENING).await {
            Ok(AnotherReady {
                result: Ok(ready), ..
            }) if ready.new_place.is_some() => self.ask(ready),
            Ok(AnotherReady { result: Ok(_), .. }) => self.agree().await,
            Ok(AnotherReady {
                result: Err(why), ..
            }) => self.stays(&why).await,
            Err(error) => {
                self.stays(&format!("The chat was not opened: {error}."))
                    .await
            }
        }
    }

    /// The person answered the question with `line`. Only a yes goes on.
    pub(in crate::cli::chat_ui) async fn answered(&mut self, line: &str) -> Next {
        self.asked = None;
        if matches!(line.to_lowercase().as_str(), "y" | "yes") {
            self.agree().await
        } else {
            self.stays("You are in the chat you were in.").await
        }
    }

    fn ask(&mut self, ready: Ready) -> Next {
        if let Some(place) = &ready.new_place {
            for said in place_said(&ready.name, place) {
                println!("{said}");
            }
            println!("Type y to open it. Anything else stays here.");
        }
        self.asked = Some(ready);
        Next::Prompt
    }

    async fn agree(&mut self) -> Next {
        let agreed = self
            .others
            .ask_with_timeout(Agree { asked: 0 }, OPENING)
            .await;
        match agreed.map(|agreed| agreed.to) {
            Ok(AgreedTo::It) => Next::Exit,
            Ok(AgreedTo::Elsewhere(ready)) => self.ask(ready),
            Ok(AgreedTo::Nothing(why)) => self.stays(&why).await,
            Err(error) => {
                self.stays(&format!("The chat was not opened: {error}."))
                    .await
            }
        }
    }

    async fn stays(&self, why: &str) -> Next {
        self.others.send(LetGoOfAnother).await;
        println!("{why}");
        Next::Prompt
    }
}
