//! The `settings` command: what `/settings` lists in a chat, from the shell.
//!
//! It reads the same list as the chat does, so the two cannot disagree
//! about what a setting is called, what it takes, or where its value came
//! from. A change made here is always saved: there is no chat for it to be
//! kept in. It goes through the same check and the same writer as a change
//! saved from a chat, which keeps the file's comments and layout.
//!
//! No actor is started for this. One process reads a file, checks one
//! change and writes it; nothing else can change the list while it does.
//!
//! A change that loosens what the model may do is made only by a person
//! who types its word at a terminal. Run with its input redirected, which
//! is how a model would run it, the command refuses.

use std::io::{BufRead as _, IsTerminal as _, Write as _};

use serde::Serialize;

use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::settings::{self, tilde, Flags, Keep, Kind, Launch, Proposal, Sheet, When};
use crate::cli::trust::TrustArgs;
use crate::cli::ConfigSource;
use crate::config::config_file;
use crate::config::records::ConfigRecords;

/// Options for the settings command.
#[derive(Debug, clap::Args)]
pub struct SettingsArgs {
    /// What to do. Lists the settings when left out.
    #[command(subcommand)]
    pub action: Option<SettingsAction>,
}

/// What the settings command does.
#[derive(Debug, clap::Subcommand)]
pub enum SettingsAction {
    /// List each setting, its value and where the value comes from.
    List,
    /// Save a value for a setting in the configuration file.
    #[command(
        long_about = "Save a value for a setting in the configuration file. The value is \
                      checked first, and the file keeps its comments and layout. A change \
                      that loosens what the model may do (approval to auto, the sandbox \
                      off, a higher or removed spend cap) asks you to type a word, and is \
                      refused when nobody is at a terminal to type it."
    )]
    Set {
        /// The setting, as `settings` lists it: its name or its key.
        name: String,
        /// The value. `default` takes the setting out of the file.
        value: String,
    },
    /// Take a setting out of the configuration file, back to its default.
    Unset {
        /// The setting, as `settings` lists it: its name or its key.
        name: String,
    },
}

/// One setting, as `--json` reports it. The API key's entry says only
/// whether a key is set.
#[derive(Debug, Serialize)]
struct Listed {
    name: &'static str,
    /// The short word `set` takes for it.
    word: &'static str,
    /// Its key in the configuration file, when it has one.
    key: Option<String>,
    /// The value as it would be typed. `null` when it is the default.
    value: Option<String>,
    shown: String,
    from: String,
    /// What `set` accepts, or why it cannot be changed here.
    takes: String,
    changeable: bool,
    /// Whether a running chat can take a change to it.
    changes_a_running_chat: bool,
}

#[derive(Debug, Serialize)]
struct Report {
    schema_version: u32,
    file: String,
    file_exists: bool,
    settings: Vec<Listed>,
    /// Settings of the folder's own file that are held back until the
    /// person agrees to it. They are not among `settings`.
    held_back: Vec<crate::config::project_config::Held>,
}

#[derive(Debug, Serialize)]
struct Saved {
    schema_version: u32,
    name: &'static str,
    key: Option<String>,
    from: String,
    to: String,
    saved_to: String,
}

/// Runs the settings command.
///
/// # Errors
///
/// Fails when the configuration cannot be read, the change is refused, or
/// the file cannot be written.
pub async fn execute<'a>(
    args: &SettingsArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider: Option<&str>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    let source = config_path.into();
    // Looking is always allowed. A change is made on the whole file, so it
    // stops as a run does while settings are held back.
    let only_looking = matches!(args.action, None | Some(SettingsAction::List));
    let (mut config, held_back) = if only_looking {
        let (config, _, held) = source.listed()?;
        (config, held)
    } else {
        (source.load()?.0, Vec::new())
    };
    let provider_from = config
        .providers
        .is_empty()
        .then(|| crate::cli::first_run::provider_a_run_would_use(&mut config))
        .flatten();
    let origins = source.origins()?;
    let sheet = settings::sheet(
        Launch {
            config: &config,
            origins: &origins,
            provider_flag: provider,
            approval_flag: trust.approval,
            flags: Flags::default(),
            provider_from,
        },
        None,
    )?;

    match &args.action {
        None | Some(SettingsAction::List) => list(output, &sheet, held_back),
        Some(SettingsAction::Set { name, value }) => {
            let asker = Terminal;
            change(output, &source.records(), &sheet, name, value, &asker).await
        }
        Some(SettingsAction::Unset { name }) => {
            let asker = Terminal;
            change(output, &source.records(), &sheet, name, "default", &asker).await
        }
    }
}

fn list(
    output: &OutputWriter,
    sheet: &Sheet,
    held_back: Vec<crate::config::project_config::Held>,
) -> Result<(), CliError> {
    match output.mode() {
        OutputMode::Json => output.write_json(&Report {
            held_back,
            ..report(sheet)
        })?,
        OutputMode::Plain => {
            for row in table(sheet, terminal_width()) {
                output.write_line(&row)?;
            }
            if !held_back.is_empty() {
                output.write_line("")?;
                output.write_line(&crate::config::project_config::note_for_a_listing(
                    &held_back,
                ))?;
            }
        }
    }
    Ok(())
}

fn report(sheet: &Sheet) -> Report {
    Report {
        schema_version: 1,
        file: sheet.file.display().to_string(),
        file_exists: sheet.file_exists,
        held_back: Vec::new(),
        settings: sheet
            .entries
            .iter()
            .map(|entry| Listed {
                name: entry.name,
                word: entry.word,
                key: entry.key_shown(),
                value: entry.value.clone(),
                shown: entry.shown.clone(),
                from: entry.source.shown(),
                takes: match &entry.kind {
                    Kind::Fixed(why) => why.clone(),
                    _ => entry.takes(),
                },
                changeable: !matches!(entry.kind, Kind::Fixed(_)),
                changes_a_running_chat: entry.when == When::AtOnce,
            })
            .collect(),
    }
}

/// How wide the terminal the list is printed on is. `None` when it goes
/// to a file or a pipe, where nothing has to fit.
fn terminal_width() -> Option<usize> {
    if !std::io::stdout().is_terminal() {
        return None;
    }
    crossterm::terminal::size()
        .ok()
        .map(|(columns, _)| usize::from(columns))
}

/// Text in rows of at most `room` columns, each behind `indent`.
fn wrapped(text: &str, indent: &str, room: usize) -> Vec<String> {
    let mut rows: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match rows.last_mut() {
            Some(row) if row.chars().count() + 1 + word.chars().count() <= room => {
                row.push(' ');
                row.push_str(word);
            }
            _ => rows.push(format!("{indent}{word}")),
        }
    }
    rows
}

/// The width of the longest key a narrow terminal is shown in full, as
/// `budget.provider_tokens.…` is shown.
const LONGEST_SHORT_KEY: usize = 24;

/// The list as rows of text: where it is saved, then a row a setting.
///
/// On a terminal too narrow for the keys in full, the keys of the
/// provider's table, and of its token cap, lose its name, which the
/// `provider` row gives, and a key longer than those keeps only its last
/// part.
fn table(sheet: &Sheet, room: Option<usize>) -> Vec<String> {
    let cells = |short: bool| -> Vec<[String; 4]> {
        sheet
            .entries
            .iter()
            .map(|entry| {
                let key = match &entry.key {
                    Some(key) if short && key.len() >= 3 && key[0] == "providers" => {
                        format!("….{}", key[key.len() - 1])
                    }
                    // A cap kept under the provider's name loses it the
                    // same way.
                    Some(key) if short && key.len() == 3 && key[1] == "provider_tokens" => {
                        format!("{}.{}.…", key[0], key[1])
                    }
                    // No longer than the keys above are when shortened.
                    Some(key)
                        if short
                            && key.len() == 2
                            && key[0].len() + key[1].len() >= LONGEST_SHORT_KEY =>
                    {
                        format!("….{}", key[1])
                    }
                    _ => entry.key_shown().unwrap_or_default(),
                };
                [
                    entry.name.to_string(),
                    entry.shown.clone(),
                    entry.source.shown(),
                    key,
                ]
            })
            .collect()
    };
    // The table is as wide as its widest cell in each column.
    let widest = |cells: &[[String; 4]]| {
        8 + (0..4)
            .map(|column| {
                cells
                    .iter()
                    .map(|row| row[column].chars().count())
                    .max()
                    .unwrap_or(0)
            })
            .sum::<usize>()
    };
    let full = cells(false);
    let cells = match room {
        Some(room) if widest(&full) > room => cells(true),
        _ => full,
    };
    let head = ["setting", "value", "from", "key"];
    let wide = |column: usize| {
        cells
            .iter()
            .map(|row| row[column].chars().count())
            .chain([head[column].len()])
            .max()
            .unwrap_or(0)
    };
    let (name, value, from) = (wide(0), wide(1), wide(2));
    let row = |cells: [&str; 4]| {
        format!(
            "  {:name$}  {:value$}  {:from$}  {}",
            cells[0], cells[1], cells[2], cells[3]
        )
        .trim_end()
        .to_string()
    };

    let file = tilde(&sheet.file);
    let mut rows = vec![
        String::new(),
        if sheet.file_exists {
            format!("  saved in {file}")
        } else {
            format!("  no configuration file yet: `set` creates {file}")
        },
        String::new(),
        row(head),
    ];
    rows.extend(
        cells
            .iter()
            .map(|cells| row([&cells[0], &cells[1], &cells[2], &cells[3]])),
    );
    let program = crate::cli::program_name();
    rows.push(String::new());
    rows.extend(wrapped(
        &format!(
            "Change one with `{program} settings set NAME VALUE`, where NAME is a setting \
             in quotes or its key. `/settings` does the same inside a chat."
        ),
        "  ",
        room.unwrap_or(80).min(80),
    ));
    rows
}

/// Who is asked to confirm a change that loosens what the model may do.
trait Asker {
    /// Whether a person is there to be asked.
    fn is_there(&self) -> bool;
    /// Shows `lines`, and returns what was typed under them.
    fn ask(&self, lines: &[String]) -> std::io::Result<String>;
}

/// The person at the terminal this command was typed in.
struct Terminal;

impl Asker for Terminal {
    fn is_there(&self) -> bool {
        std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
    }

    fn ask(&self, lines: &[String]) -> std::io::Result<String> {
        let mut screen = std::io::stderr().lock();
        for line in lines {
            writeln!(screen, "{line}")?;
        }
        write!(screen, "  › ")?;
        screen.flush()?;
        let mut typed = String::new();
        std::io::stdin().lock().read_line(&mut typed)?;
        Ok(typed)
    }
}

async fn change(
    output: &OutputWriter,
    records: &ConfigRecords,
    sheet: &Sheet,
    name: &str,
    value: &str,
    asker: &dyn Asker,
) -> Result<(), CliError> {
    let proposal = sheet
        .propose(name, value, Keep::Saved)
        .map_err(|refusal| CliError::request(format!("{} Nothing was changed.", refusal.said())))?;
    confirm(&proposal, asker)?;
    let note = config_file::apply(records, &sheet.file, &proposal.edits).await?;
    if let Some(note) = note {
        output.status(&format!("warning: {note}"))?;
    }

    let file = tilde(&sheet.file);
    match output.mode() {
        OutputMode::Json => output.write_json(&Saved {
            schema_version: 1,
            name: proposal.name,
            key: sheet
                .entry(proposal.id)
                .and_then(settings::Entry::key_shown),
            from: proposal.from.clone(),
            to: proposal.to.clone(),
            saved_to: sheet.file.display().to_string(),
        })?,
        OutputMode::Plain => {
            output.write_line(&format!(
                "  ✓ {}  {} → {}  · saved to {file}",
                proposal.name, proposal.from, proposal.to
            ))?;
            output.write_line("    A chat that is already open keeps what it started with.")?;
        }
    }
    Ok(())
}

/// Has a person type the word of a change that loosens what the model may
/// do. A change that loosens nothing needs no word.
fn confirm(proposal: &Proposal, asker: &dyn Asker) -> Result<(), CliError> {
    let Some(loosening) = &proposal.loosens else {
        return Ok(());
    };
    if !asker.is_there() {
        return Err(CliError::request(format!(
            "Changing {} from {} to {} loosens what the model may do, so a person has to \
             confirm it at a terminal. Nothing was changed.",
            proposal.name, proposal.from, proposal.to
        )));
    }
    let mut lines = vec![
        String::new(),
        format!("  ! {}  {} → {}", proposal.name, proposal.from, proposal.to),
        String::new(),
    ];
    for sentence in loosening.means.iter() {
        lines.extend(wrapped(sentence, "    ", 78));
    }
    lines.push(String::new());
    lines.push(format!(
        "  Type {} and press Enter to confirm. Anything else leaves it as it is.",
        loosening.word.as_str()
    ));
    let typed = asker
        .ask(&lines)
        .map_err(|error| CliError::request(format!("could not read the answer: {error}")))?;
    if typed.trim() == loosening.word.as_str() {
        Ok(())
    } else {
        Err(CliError::request(format!(
            "{} stays {}. Nothing was changed.",
            proposal.name, proposal.from
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::settings::Source;
    use std::cell::RefCell;
    use std::path::Path;

    const FILE: &str = r#"# My setup.
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"   # runs on archie
base_url = "http://127.0.0.1:1/v1"
api_key = "sk-not-to-be-shown"

[cli]
approval = "ask"
"#;

    /// A person who types `typed`, or nobody at all.
    struct Scripted {
        there: bool,
        typed: &'static str,
        asked: RefCell<Vec<String>>,
    }

    impl Scripted {
        fn types(typed: &'static str) -> Self {
            Self {
                there: true,
                typed,
                asked: RefCell::default(),
            }
        }

        fn nobody() -> Self {
            Self {
                there: false,
                typed: "",
                asked: RefCell::default(),
            }
        }
    }

    impl Asker for Scripted {
        fn is_there(&self) -> bool {
            self.there
        }

        fn ask(&self, lines: &[String]) -> std::io::Result<String> {
            self.asked.borrow_mut().extend(lines.iter().cloned());
            Ok(format!("{}\n", self.typed))
        }
    }

    /// The sheet of the configuration in `folder`, as the command reads it.
    fn sheet_in(folder: &Path) -> Sheet {
        let file = folder.join("acton-ai.toml");
        std::fs::write(&file, FILE).expect("written");
        let source = ConfigSource::from(Some(&file));
        let (config, _) = source.load().expect("it loads");
        let origins = source.origins().expect("it reads");
        settings::sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: None,
            },
            None,
        )
        .expect("a sheet")
    }

    /// Where these tests keep locks and agreements: not the person's own folders.
    fn records() -> ConfigRecords {
        ConfigRecords::kept_in(&std::env::temp_dir().join("acton-ai-test-config-records"))
    }

    fn quiet() -> OutputWriter {
        OutputWriter::new(OutputMode::Plain).with_quiet(true)
    }

    /// A help text written over several lines has each line end in a
    /// backslash. Without it the indentation becomes part of the sentence.
    #[test]
    fn the_help_reads_as_sentences() {
        use clap::CommandFactory as _;

        let cli = crate::cli::Cli::command();
        let settings = cli
            .find_subcommand("settings")
            .expect("the command is there");
        let helps = std::iter::once(settings)
            .chain(settings.get_subcommands())
            .filter_map(|command| command.get_long_about().map(ToString::to_string));
        let mut seen = 0;
        for help in helps {
            assert!(!help.contains("  "), "a run of spaces in: {help}");
            seen += 1;
        }
        assert_eq!(seen, 2, "`settings` and `settings set` say more");
    }

    #[test]
    fn the_list_names_each_setting_its_source_and_its_key_and_no_secret() {
        let folder = tempfile::tempdir().expect("a folder");
        let sheet = sheet_in(folder.path());

        let rows = table(&sheet, None);
        let model = rows
            .iter()
            .find(|row| row.contains("gemma"))
            .expect("listed");
        assert!(model.contains("config file"), "{model}");
        assert!(model.ends_with("providers.local.model"), "{model}");
        let whole = rows.join("\n");
        assert!(!whole.contains("sk-not-to-be-shown"), "{whole}");

        let json = serde_json::to_string(&report(&sheet)).expect("it serializes");
        assert!(!json.contains("sk-not-to-be-shown"), "{json}");
        assert!(json.contains(r#""key":"cli.approval""#), "{json}");

        // A narrow terminal gets the provider's keys without its name.
        let narrow = table(&sheet, Some(80));
        // The row that names the file is as long as the file's path.
        assert!(
            narrow
                .iter()
                .filter(|row| !row.contains("acton-ai.toml"))
                .all(|row| row.chars().count() <= 80),
            "{narrow:#?}"
        );
        assert!(
            narrow.iter().any(|row| row.ends_with("….latest_release")),
            "{narrow:#?}"
        );
        assert!(
            narrow.iter().any(|row| row.ends_with("….model")),
            "{narrow:#?}"
        );
    }

    /// A program that names a folder for them gets the locks of a command
    /// there, not in the person's own.
    #[tokio::test]
    async fn the_command_keeps_its_lock_where_it_is_told_to() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = sheet_in(folder.path()).file;
        let records = folder.path().join("records");
        let overrides = crate::cli::overrides::ConfigOverrides {
            config_records: Some(records.clone()),
            ..Default::default()
        };
        let args = SettingsArgs {
            action: Some(SettingsAction::Set {
                name: "temperature".to_string(),
                value: "0.2".to_string(),
            }),
        };

        let source = ConfigSource::new(Some(&file), &overrides);
        execute(&args, &quiet(), source, None, &TrustArgs::default())
            .await
            .expect("saved");

        let locks = std::fs::read_dir(records.join("config-locks")).expect("the folder of locks");
        assert_eq!(locks.count(), 1);
    }

    #[tokio::test]
    async fn a_change_is_checked_and_saved_with_the_comments_kept() {
        let folder = tempfile::tempdir().expect("a folder");
        let sheet = sheet_in(folder.path());

        let refused = change(
            &quiet(),
            &records(),
            &sheet,
            "temperature",
            "hot",
            &Scripted::nobody(),
        )
        .await
        .expect_err("not a number");
        assert!(refused.to_string().contains("takes a number"), "{refused}");
        assert_eq!(std::fs::read_to_string(&sheet.file).expect("there"), FILE);

        change(
            &quiet(),
            &records(),
            &sheet,
            "temperature",
            "0.2",
            &Scripted::nobody(),
        )
        .await
        .expect("saved");
        let text = std::fs::read_to_string(&sheet.file).expect("there");
        assert!(text.contains("temperature = 0.2"), "{text}");
        assert!(text.contains("# My setup."), "{text}");
        assert!(text.contains("# runs on archie"), "{text}");
    }

    #[tokio::test]
    async fn loosening_is_refused_when_nobody_is_at_a_terminal() {
        let folder = tempfile::tempdir().expect("a folder");
        let sheet = sheet_in(folder.path());

        // Where there is no sandbox by default there is none to switch off.
        let sandbox = cfg!(unix).then_some(("sandbox", "off"));
        for (name, value) in [("approval", "auto")].into_iter().chain(sandbox) {
            let refused = change(
                &quiet(),
                &records(),
                &sheet,
                name,
                value,
                &Scripted::nobody(),
            )
            .await
            .expect_err("nobody to confirm it");
            assert!(
                refused
                    .to_string()
                    .contains("a person has to confirm it at a terminal"),
                "{refused}"
            );
        }
        assert_eq!(std::fs::read_to_string(&sheet.file).expect("there"), FILE);
        // Tightening needs nobody.
        change(
            &quiet(),
            &records(),
            &sheet,
            "approval",
            "deny",
            &Scripted::nobody(),
        )
        .await
        .expect("saved");
    }

    #[tokio::test]
    async fn loosening_takes_its_word_typed_and_nothing_else() {
        let folder = tempfile::tempdir().expect("a folder");
        let sheet = sheet_in(folder.path());

        let person = Scripted::types("yes");
        let refused = change(&quiet(), &records(), &sheet, "approval", "auto", &person)
            .await
            .expect_err("not the word");
        assert!(refused.to_string().contains("stays asks before changes"));
        assert!(
            person
                .asked
                .borrow()
                .iter()
                .any(|line| line.contains("Type auto and press Enter")),
            "{:#?}",
            person.asked
        );
        assert_eq!(std::fs::read_to_string(&sheet.file).expect("there"), FILE);

        change(
            &quiet(),
            &records(),
            &sheet,
            "approval",
            "auto",
            &Scripted::types("auto"),
        )
        .await
        .expect("saved");
        let text = std::fs::read_to_string(&sheet.file).expect("there");
        assert!(text.contains(r#"approval = "auto""#), "{text}");
    }

    #[tokio::test]
    async fn unsetting_takes_the_line_out_of_the_file_and_leaves_the_rest() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("acton-ai.toml");
        let sheet = sheet_in(folder.path());
        assert_eq!(sheet.find("approval").expect("listed").source, Source::File);
        change(
            &quiet(),
            &records(),
            &sheet,
            "effort",
            "high",
            &Scripted::nobody(),
        )
        .await
        .expect("saved");
        let with_effort = std::fs::read_to_string(&file).expect("there");
        assert!(
            with_effort.contains(r#"reasoning_effort = "high""#),
            "{with_effort}"
        );

        // What `settings unset effort` does, on the file as it now is.
        let source = ConfigSource::from(Some(&file));
        let (config, _) = source.load().expect("it loads");
        let origins = source.origins().expect("it reads");
        let sheet = settings::sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: None,
            },
            None,
        )
        .expect("a sheet");
        change(
            &quiet(),
            &records(),
            &sheet,
            "effort",
            "default",
            &Scripted::nobody(),
        )
        .await
        .expect("saved");

        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);
    }
}
