//! A project's `AGENTS.md` in an interactive chat: shown first, then used
//! or left out as the person says.
//!
//! Which files are in force is the library's to know, in the
//! [`InstructionFiles`] actor. Here is what the chat's loop does around it:
//! before each message it looks whether a file waits for an answer, puts
//! the question on the screen, passes the answer on, and gives the model
//! what is in force then.

use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::{ActorHandle, ActorHandleInterface as _, ActorRuntime};

use super::text::Line;
use crate::agreements::{Agreements, Answer, FileShown};
use crate::approval::make_safe;
use crate::audit::ContextSource;
use crate::cli::settings::tilde;
use crate::conversation::Conversation;
use crate::instructions::{
    AnswerAbout, AnswerError, DecideLater, InForceNow, InstructionFile, InstructionFiles,
    InstructionFilesConfig, InstructionsView, LeftOutInstructions, LeftOutTold, LookNow, Standing,
};
use crate::memory::MemoryTold;

/// How long a look at the files gets. They are small and on this machine.
const LOOK_WAIT: Duration = Duration::from_secs(5);

/// The most lines of a file its question shows, and the most characters.
const SHOWN_LINES: usize = 20;
const SHOWN_CHARS: usize = 2_000;

/// Said under a file that the question shows only the start of.
pub(super) const SHORTENED: &str = "This is not all of it. Ctrl+O opens the whole file.";
/// What Ctrl+O opens at a shortened question.
pub(super) const WHOLE_FILE: &str = "the whole file";

/// What the person said about a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Said {
    /// Use it, until it changes.
    Use,
    /// Leave it out, until it changes.
    LeaveOut,
    /// Nothing for now. It is left out of this chat, and asked about again
    /// in the next one.
    Later,
}

/// A file as the person is asked about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileQuestion {
    /// Why it is asked.
    pub why: &'static str,
    /// Where the file is, and where that leads when it is a link.
    pub places: Vec<String>,
    /// The start of what it says.
    pub text: Vec<String>,
    /// All of what it says, when that is more.
    pub whole: Option<Vec<String>>,
    /// Whether an answer about the file stands, which deciding later leaves
    /// as it is.
    pub answered: bool,
}

impl FileQuestion {
    /// The question about `file`. Everything in it was written by whoever
    /// wrote the project, so it is made safe to draw.
    fn about(file: &InstructionFile) -> Self {
        let why = match file.standing {
            Standing::Changed { was: Answer::Use } => "has changed since you agreed to it",
            Standing::Changed {
                was: Answer::LeaveOut,
            } => "has changed since you left it out",
            Standing::Unread => "is here, and your earlier answers could not be read",
            Standing::Answered(Answer::Use) => "is in use, as you said",
            Standing::Answered(Answer::LeaveOut) => "is left out, as you said",
            _ => "from this project has instructions for the model",
        };
        let place = |path: &Path| super::printable(&tilde(path));
        let mut places = vec![place(&file.shown.path)];
        if let Some(target) = &file.shown.leads_to {
            places.push(format!("a link to {}", place(target)));
        }
        let all: Vec<String> = make_safe(&file.text).lines().map(String::from).collect();
        let text = start_of(&all);
        let whole = (text != all).then_some(all);
        Self {
            why,
            places,
            text,
            whole,
            answered: matches!(file.standing, Standing::Answered(_)),
        }
    }
}

/// The first lines of `all` that a question has room for. The last of them
/// can be the start of a line.
fn start_of(all: &[String]) -> Vec<String> {
    let mut room = SHOWN_CHARS;
    let mut shown = Vec::new();
    for line in all.iter().take(SHOWN_LINES) {
        let long = line.chars().count();
        if long > room {
            if room > 0 {
                shown.push(line.chars().take(room).collect());
            }
            break;
        }
        room -= long;
        shown.push(line.clone());
    }
    shown
}

/// What stands before the project's files in the system prompt, and after.
#[derive(Debug)]
pub(crate) struct Around {
    /// The chat's own prompt.
    pub prompt: String,
    /// What the model was told of the project's memory when the chat began.
    pub memory: Option<MemoryTold>,
}

/// The instruction files of one chat, as its loop holds them.
pub struct AgentsDesk {
    files: ActorHandle,
    around: Around,
}

impl AgentsDesk {
    /// Starts the actors for a chat in `folder`, with the person's answers
    /// kept in `answers`.
    pub(crate) async fn open(
        runtime: &mut ActorRuntime,
        folder: &Path,
        answers: PathBuf,
        around: Around,
    ) -> Self {
        let agreements = Agreements::spawn(runtime, answers).await;
        let mut config = InstructionFilesConfig::new(agreements).for_folder(folder);
        if let Some(own) = crate::instructions::own_file() {
            config = config.with_own_file(own);
        }
        Self {
            files: InstructionFiles::start(runtime, config).await,
            around,
        }
    }

    /// The files as they are, or a line that says why nobody knows.
    async fn look(&self) -> Result<InstructionsView, String> {
        let looked = self.files.ask_with_timeout(LookNow, LOOK_WAIT).await;
        let view = looked.map_err(|error| not_looked_at(&error.to_string()))?;
        match &view.view.trouble {
            Some(trouble) if view.view.files.is_empty() => Err(not_looked_at(trouble)),
            _ => Ok(view.view),
        }
    }

    /// How many files the model is given as things stand.
    pub(crate) async fn in_force(&self) -> usize {
        let view = self.look().await.unwrap_or_default();
        let files = view.files.iter();
        files.filter(|file| file.standing.in_force()).count()
    }

    /// The file to ask the person about before the next message goes out.
    /// `None` when none waits; the model then gets what is in force.
    pub(crate) async fn next(&self) -> Option<(FileShown, FileQuestion)> {
        // What went wrong is said with the message, by `give`.
        let view = self.look().await.ok()?;
        let file = view.next()?;
        Some((file.shown.clone(), FileQuestion::about(file)))
    }

    /// Every file of the project, for a person who wants to look at their
    /// answers again.
    pub(crate) async fn all(&self) -> Result<Vec<(FileShown, FileQuestion)>, String> {
        let view = self.look().await?;
        Ok(view
            .files
            .iter()
            .filter(|file| file.standing != Standing::Own)
            .map(|file| (file.shown.clone(), FileQuestion::about(file)))
            .collect())
    }

    /// Passes on what the person said. Returns a line for them when it did
    /// not take.
    pub(crate) async fn answered(&self, shown: FileShown, said: Said) -> Option<String> {
        let answer = match said {
            Said::Use => Answer::Use,
            Said::LeaveOut => Answer::LeaveOut,
            Said::Later => {
                self.files.send(DecideLater { shown }).await;
                return None;
            }
        };
        let about = AnswerAbout {
            shown: shown.clone(),
            answer,
        };
        let why = match self.files.ask_with_timeout(about, LOOK_WAIT).await {
            Ok(taken) => match taken.result {
                Ok(_) => return None,
                Err(AnswerError::NotAsShown) => {
                    return Some("The file changed while you read it.".to_string());
                }
                Err(error) => error.to_string(),
            },
            Err(error) => error.to_string(),
        };
        // Asking again would go the same way.
        self.files.send(DecideLater { shown }).await;
        Some(format!(
            "AGENTS.md is left out of this chat: {}",
            super::printable(&why)
        ))
    }

    /// The actor that keeps them.
    pub(crate) const fn files(&self) -> &ActorHandle {
        &self.files
    }

    /// What the person was not told yet of files that are there and cannot
    /// be used, one line each. They count as told from here on.
    pub(crate) async fn left_out(&self) -> Vec<String> {
        // That nobody could look is said with the turn.
        let Ok(view) = self.look().await else {
            return Vec::new();
        };
        let news = view.news;
        if news.is_empty() {
            return Vec::new();
        }
        let mut said: Vec<String> = news
            .trouble
            .as_deref()
            .map(not_looked_at)
            .into_iter()
            .collect();
        said.extend(news.files.iter().map(left_out));
        self.files.send(LeftOutTold { news }).await;
        said
    }

    /// Gives the model what is in force, for the message sent next. Returns
    /// the names of those files, and what the person has to know.
    pub(crate) async fn give(&self, conv: &Conversation) -> (Vec<ContextSource>, Vec<String>) {
        let mut said = Vec::new();
        let given = match self.files.ask_with_timeout(InForceNow, LOOK_WAIT).await {
            Ok(given) => given.in_force,
            Err(error) => {
                said.push(not_looked_at(&error.to_string()));
                Default::default()
            }
        };
        let mut prompt = given.after(&self.around.prompt);
        if let Some(memory) = &self.around.memory {
            prompt = memory.after(&prompt);
        }
        conv.set_system_prompt(prompt).await;

        said.extend(given.news.trouble.as_deref().map(not_looked_at));
        said.extend(given.news.files.iter().map(left_out));
        if !given.news.is_empty() {
            self.files.send(LeftOutTold { news: given.news }).await;
        }
        (given.sources, said)
    }
}

pub(super) fn not_looked_at(why: &str) -> String {
    format!(
        "AGENTS.md files were left out, because they could not be looked at: {}",
        super::printable(why)
    )
}

/// One line for the person about a file that is there and cannot be used. A
/// project chooses where its link leads, so the path is made safe to print.
pub(crate) fn left_out(file: &LeftOutInstructions) -> String {
    let why = crate::cli::runtime::why_left_out(&file.reason);
    let said = format!("{} {why}", file.path.display());
    format!("Left out of the instructions: {}", super::printable(&said))
}

/// What `/agents` says when the folder has no such file.
pub(super) const NO_FILES: &str =
    "No AGENTS.md applies to this folder, other than your own in ~/.agents.";

/// What `/agents` says in a chat that uses no such files at all.
pub(super) const NOT_USED: &str =
    "This chat uses no AGENTS.md files: agents_md is off under [cli] in your config.";

/// What the question says happened, for the line under it.
pub(super) const fn outcome(said: Said, answered: bool) -> &'static str {
    match said {
        Said::Later if answered => "left as it was",
        Said::Use => "used in chats here, until it changes",
        Said::LeaveOut => "left out, until it changes. /agents asks again",
        Said::Later => "left out of this chat. /agents asks again",
    }
}

/// Lines as the pinned chat keeps them for its view.
pub(super) fn plain(lines: &[String]) -> Vec<Line> {
    lines.iter().map(Line::plain).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(text: &str, standing: Standing) -> InstructionFile {
        InstructionFile {
            shown: FileShown::new("/work/api/AGENTS.md", text),
            text: text.into(),
            standing,
            put_off: false,
        }
    }

    #[test]
    fn a_question_shows_where_a_link_leads_and_draws_nothing_the_file_smuggles_in() {
        let mut linked = file("Be \u{1b}[2Jbrief.\u{202e}", Standing::New);
        linked.shown = linked.shown.leading_to("/work/api/.env");

        let question = FileQuestion::about(&linked);

        assert_eq!(
            question.places,
            ["/work/api/AGENTS.md", "a link to /work/api/.env"]
        );
        let text = question.text.join("\n");
        assert!(!text.contains(['\u{1b}', '\u{202e}']), "{text:?}");
        assert!(text.contains("brief."));
        assert_eq!(question.whole, None);
    }

    #[test]
    fn a_long_file_is_shown_in_part_and_kept_whole() {
        let lines: Vec<String> = (0..60).map(|n| format!("rule {n}")).collect();
        let question = FileQuestion::about(&file(&lines.join("\n"), Standing::New));
        assert_eq!(question.text, lines[..SHOWN_LINES]);
        assert_eq!(question.whole, Some(lines));

        // One endless line is no way around it.
        let question = FileQuestion::about(&file(&"x".repeat(9_000), Standing::New));
        assert_eq!(question.text, ["x".repeat(SHOWN_CHARS)]);
        assert_eq!(question.whole, Some(vec!["x".repeat(9_000)]));
    }

    #[test]
    fn a_question_says_what_the_person_said_before() {
        let why = |standing| FileQuestion::about(&file("Be brief.", standing)).why;
        assert!(why(Standing::Changed { was: Answer::Use }).contains("since you agreed"));
        assert!(why(Standing::Changed {
            was: Answer::LeaveOut
        })
        .contains("since you left it out"));
        assert!(why(Standing::New).contains("this project"));
    }
}
