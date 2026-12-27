//! Startup banner and exit summary for the interactive chat REPL.
//!
//! Output goes to stderr so stdout remains a clean stream of assistant text
//! suitable for piping. Both are left out when stderr is not a terminal or
//! the caller asked for quiet output. `NO_COLOR` takes the colours away and
//! leaves the words.
//!
//! The banner opens with the product's name in block letters two rows
//! high, in the violet of the logo on the website.

use std::path::Path;
use std::time::Duration;

use unicode_width::UnicodeWidthStr;

use crate::cli::chat_ui::style::Theme;
use crate::cli::output::OutputWriter;

/// Compact package version pulled from the crate so the banner stays accurate
/// without touching build scripts.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The product's name as the banner shows it, whatever the binary is called.
const NAME: &str = "acton-ai";

/// The logo's violet, `#8B5CF6` on the website. Colour 99 of the 256 is
/// `#875FFF`, and unlike a 24-bit colour every terminal that has colours
/// has it. It reads on a dark background and on a light one.
const BRAND: &str = "\x1b[38;5;99m";
const BRAND_STRONG: &str = "\x1b[1;38;5;99m";
const STRONG: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// The name in block letters, two rows of half blocks: "ACTON" in the
/// brand's colour and "AI" in the terminal's own. Each row of a word is as
/// wide as the other.
const ACTON: [&str; 2] = ["▄▀█ █▀▀ ▀█▀ █▀█ █▄ █", "█▀█ █▄▄  █  █▄█ █ ▀█"];
const AI: [&str; 2] = ["▄▀█ █", "█▀█ █"];

/// The space between the two words, and between the name and the version.
const LETTER_GAP: &str = "  ";

/// The size assumed for a terminal that does not say how large it is.
const USUAL_SIZE: (usize, usize) = (80, 24);

/// The fewest rows a window has for the block letters to get an empty row
/// above and below them. A shorter window needs its rows for the
/// conversation.
const ROOMY_HEIGHT: usize = 16;

/// Information the banner needs from the caller. Kept as plain data so the
/// banner remains trivially testable and free of runtime dependencies.
#[derive(Debug, Clone)]
pub struct BannerInfo<'a> {
    pub session: &'a str,
    /// "created" or "resumed" — matches the log origin used at
    /// `src/cli/commands/chat.rs:87-96`.
    pub origin: &'a str,
    pub provider: &'a str,
    /// Number of messages already in the conversation history.
    pub history_len: usize,
    /// Total number of providers configured (1 when only the default is set).
    pub provider_count: usize,
    /// The directory the file and shell tools are confined to.
    pub workspace: &'a std::path::Path,
    /// What happens when the model asks for a tool that can change something.
    pub approval: crate::config::ApprovalMode,
    /// Whether shell commands and file writes run in the process sandbox.
    pub sandboxed: bool,
    /// How many `AGENTS.md` files joined the system prompt.
    pub instruction_files: usize,
}

/// Says what the sandbox does on this build, not what was asked of it.
fn sandbox_label(sandboxed: bool) -> &'static str {
    match (
        sandboxed,
        cfg!(all(target_os = "linux", feature = "sandbox-hardening")),
    ) {
        (false, _) => "off",
        (true, true) => "on",
        (true, false) => "on (no kernel enforcement on this platform)",
    }
}

/// What a piece of the banner is for. It becomes a colour, or nothing when
/// colours are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ink {
    Plain,
    /// Labels, separators and counts.
    Dim,
    /// The values the eye should find.
    Strong,
    /// The name in block letters.
    Brand,
    /// The name in ordinary letters.
    BrandStrong,
}

impl Ink {
    fn open(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Dim => DIM,
            Self::Strong => STRONG,
            Self::Brand => BRAND,
            Self::BrandStrong => BRAND_STRONG,
        }
    }
}

/// One line of the banner, as pieces that each have one ink.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Row(Vec<(Ink, String)>);

impl Row {
    fn with(mut self, ink: Ink, text: impl Into<String>) -> Self {
        self.0.push((ink, text.into()));
        self
    }

    fn append(&mut self, other: Self) {
        self.0.extend(other.0);
    }

    /// Columns the row takes on the terminal.
    fn width(&self) -> usize {
        self.0.iter().map(|(_, text)| text.width()).sum()
    }

    fn render(&self, colors: bool) -> String {
        let mut line = String::new();
        for (ink, text) in &self.0 {
            if colors && *ink != Ink::Plain {
                line.push_str(ink.open());
                line.push_str(text);
                line.push_str(RESET);
            } else {
                line.push_str(text);
            }
        }
        line
    }
}

/// The characters the banner is drawn with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Glyphs {
    /// Block characters for the name, which terminal fonts have and most
    /// terminals draw themselves.
    Blocks,
    /// For a terminal that calls itself `dumb`: nothing outside ASCII.
    Ascii,
}

impl Glyphs {
    fn for_terminal(term: Option<&str>) -> Self {
        match term {
            Some("dumb") => Self::Ascii,
            _ => Self::Blocks,
        }
    }

    fn separator(self) -> &'static str {
        match self {
            Self::Blocks => " · ",
            Self::Ascii => " | ",
        }
    }
}

/// The name in block letters with the version after it, when the window
/// has the columns for it and the terminal the characters.
fn block_name(glyphs: Glyphs, width: usize) -> Option<[Row; 2]> {
    let [acton_top, acton_bottom] = ACTON;
    let [ai_top, ai_bottom] = AI;
    let top = Row::default()
        .with(Ink::Brand, acton_top)
        .with(Ink::Plain, LETTER_GAP)
        .with(Ink::Plain, ai_top)
        .with(Ink::Plain, LETTER_GAP)
        .with(Ink::Dim, VERSION);
    let bottom = Row::default()
        .with(Ink::Brand, acton_bottom)
        .with(Ink::Plain, LETTER_GAP)
        .with(Ink::Plain, ai_bottom);
    (glyphs == Glyphs::Blocks && top.width() <= width).then_some([top, bottom])
}

/// The workspace as the banner names it: under the home directory it starts
/// with `~`.
fn shown_path(path: &Path, home: Option<&Path>) -> String {
    match home.and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display()),
        None => path.display().to_string(),
    }
}

/// The facts under the name, in the two groups they are read in: which
/// conversation with which model, and what it may touch.
fn facts(info: &BannerInfo<'_>, workspace: &str) -> [Vec<Row>; 2] {
    let session = Row::default()
        .with(Ink::Dim, "session ")
        .with(Ink::Strong, info.session)
        .with(
            Ink::Dim,
            format!(" ({}, {} msg)", info.origin, info.history_len),
        );
    let mut provider = Row::default()
        .with(Ink::Dim, "provider ")
        .with(Ink::Strong, info.provider);
    if info.provider_count > 1 {
        provider = provider.with(Ink::Dim, format!(" (+{} more)", info.provider_count - 1));
    }

    let mut limits = vec![
        Row::default().with(Ink::Plain, workspace),
        Row::default()
            .with(Ink::Dim, "approval ")
            .with(Ink::Plain, info.approval.to_string()),
        Row::default()
            .with(Ink::Dim, "sandbox ")
            .with(Ink::Plain, sandbox_label(info.sandboxed)),
    ];
    match info.instruction_files {
        0 => {}
        1 => limits.push(Row::default().with(Ink::Plain, "AGENTS.md")),
        n => limits.push(Row::default().with(Ink::Plain, format!("AGENTS.md x{n}"))),
    }
    [vec![session, provider], limits]
}

/// Puts the items of one group on as few rows of `width` columns as they
/// fit on, with the separator between neighbours. An item wider than a row
/// has a row to itself, and the terminal wraps it.
fn flow(items: Vec<Row>, separator: &str, width: usize) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    for item in items {
        match rows.last_mut() {
            Some(row) if row.width() + separator.width() + item.width() <= width => {
                row.0.push((Ink::Dim, separator.to_string()));
                row.append(item);
            }
            _ => rows.push(item),
        }
    }
    rows
}

/// The banner's lines for a terminal of `width` columns and `height` rows:
/// the name, the facts in their two groups, and where to find the commands.
///
/// The block letters stand clear of what is above and below them by an
/// empty row each, unless the window is short. A window too narrow for them
/// gets the name in ordinary letters, and so does a terminal that could not
/// draw them.
fn startup_lines(
    info: &BannerInfo<'_>,
    workspace: &str,
    glyphs: Glyphs,
    (width, height): (usize, usize),
    colors: bool,
) -> Vec<String> {
    let mut rows = name_rows(glyphs, (width, height));
    for group in facts(info, workspace) {
        rows.extend(flow(group, glyphs.separator(), width));
    }
    let hint = vec![
        Row::default()
            .with(Ink::Dim, "Type ")
            .with(Ink::Plain, "/help")
            .with(Ink::Dim, " for commands"),
        Row::default().with(Ink::Dim, "Ctrl+D to exit."),
    ];
    rows.extend(flow(hint, ", ", width));

    rows.iter().map(|row| row.render(colors)).collect()
}

/// The name as the banner opens with it.
fn name_rows(glyphs: Glyphs, (width, height): (usize, usize)) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    match block_name(glyphs, width) {
        Some(name) if height >= ROOMY_HEIGHT => {
            rows.push(Row::default());
            rows.extend(name);
            rows.push(Row::default());
        }
        Some(name) => rows.extend(name),
        None => rows.push(
            Row::default()
                .with(Ink::BrandStrong, NAME)
                .with(Ink::Plain, " ")
                .with(Ink::Dim, VERSION),
        ),
    }
    rows
}

/// What a first run opens with, above the question of which model to use.
fn welcome_lines(glyphs: Glyphs, (width, height): (usize, usize), colors: bool) -> Vec<String> {
    let mut rows = name_rows(glyphs, (width, height));
    let said = [
        "Welcome. No model is set up yet, so the chat starts by asking which to use.",
        "Your answer goes in a settings file. API keys stay in your environment.",
    ];
    for sentence in said {
        let words = sentence
            .split(' ')
            .map(|word| Row::default().with(Ink::Dim, word))
            .collect();
        rows.extend(flow(words, " ", width));
    }
    rows.push(Row::default());
    rows.iter().map(|row| row.render(colors)).collect()
}

/// The line that says which model was chosen and where that is written.
fn chosen_line(model: &str, provider: &str, file: &str, glyphs: Glyphs, colors: bool) -> String {
    let mark = match glyphs {
        Glyphs::Blocks => "✓ ",
        Glyphs::Ascii => "ok: ",
    };
    Row::default()
        .with(Ink::Strong, mark)
        .with(Ink::Strong, model)
        .with(Ink::Dim, " on ")
        .with(Ink::Plain, provider)
        .with(Ink::Dim, glyphs.separator())
        .with(Ink::Dim, "saved in ")
        .with(Ink::Plain, file)
        .render(colors)
}

fn window() -> (usize, usize) {
    match crossterm::terminal::size() {
        Ok((width, height)) if width > 0 && height > 0 => (usize::from(width), usize::from(height)),
        _ => USUAL_SIZE,
    }
}

fn glyphs() -> Glyphs {
    Glyphs::for_terminal(std::env::var("TERM").ok().as_deref())
}

/// Print what a first run opens with, on stderr like the banner.
pub fn print_welcome() {
    for line in welcome_lines(glyphs(), window(), OutputWriter::use_colors()) {
        eprintln!("{line}");
    }
}

/// Print which model a first run settled on and the file that now says so.
pub fn print_chosen(model: &str, provider: &str, file: &str) {
    eprintln!(
        "{}",
        chosen_line(model, provider, file, glyphs(), OutputWriter::use_colors())
    );
}

/// What someone who left a first run's question without choosing is told.
fn left_lines(program: &str, width: usize, colors: bool) -> Vec<String> {
    let said = format!(
        "No model chosen, so there is no chat yet. Run `{program} chat` to choose again, or \
         `{program} init --help` to write the settings yourself."
    );
    said_lines(&said, width, colors)
}

/// A sentence as dim lines no wider than the window.
fn said_lines(said: &str, width: usize, colors: bool) -> Vec<String> {
    let words = said
        .split(' ')
        .map(|word| Row::default().with(Ink::Dim, word))
        .collect();
    flow(words, " ", width)
        .iter()
        .map(|row| row.render(colors))
        .collect()
}

/// What a launch says while the chat waits for it, and `None` for what
/// the chat keeps to itself.
///
/// That an MCP server is started without a key of ours is true of every
/// local server whenever a key is in the environment, and most servers
/// never need one. It is not said at the top of every chat: it comes with
/// the error when such a server does not start or its first call fails.
fn launch_text(event: &crate::launch::LaunchEvent) -> Option<&str> {
    use crate::launch::LaunchEvent;
    match event {
        LaunchEvent::Waiting { text, .. }
        | LaunchEvent::Notice { text, .. }
        | LaunchEvent::Safeguard { text }
        | LaunchEvent::BudgetNotice { text }
        | LaunchEvent::McpServerFailed { text, .. }
        | LaunchEvent::SkillPathFailed { text, .. } => Some(text),
        LaunchEvent::McpNotice { .. } => None,
    }
}

/// Print what a launch has to say, above the banner and in its style: that
/// a local server is still loading the model, or what context window the
/// model ended up with. Without this the same words come as a log line.
pub fn print_launch(event: &crate::launch::LaunchEvent) {
    let Some(text) = launch_text(event) else {
        return;
    };
    for line in said_lines(text, window().0, OutputWriter::use_colors()) {
        eprintln!("{line}");
    }
}

/// Print what someone who left a first run without choosing is told.
pub fn print_left(program: &str) {
    for line in left_lines(program, window().0, OutputWriter::use_colors()) {
        eprintln!("{line}");
    }
}

/// A path as the person would write it: under their home directory it
/// starts with `~`.
pub(crate) fn from_home(path: &Path) -> String {
    shown_path(path, dirs::home_dir().as_deref())
}

/// Whether the banner and the exit summary have a reader: a terminal on
/// stderr (or colours forced on), and nobody asked for quiet.
fn shown(output: &OutputWriter) -> bool {
    use std::io::IsTerminal as _;

    !output.is_quiet() && (std::io::stderr().is_terminal() || OutputWriter::use_colors())
}

/// Print the banner on stderr. Suppressed when stderr is not a TTY or the
/// caller has asked for quiet output.
pub fn print_startup(info: &BannerInfo<'_>, output: &OutputWriter, theme: &Theme) {
    if !shown(output) {
        return;
    }

    let workspace = shown_path(info.workspace, dirs::home_dir().as_deref());
    for line in startup_lines(info, &workspace, glyphs(), window(), theme.colors_enabled) {
        eprintln!("{line}");
    }
}

/// Print the exit summary on stderr. Shown on clean exit, suppressed when
/// quiet or stderr is not a TTY.
pub fn print_exit_summary(
    session: &str,
    history_len: usize,
    elapsed: Duration,
    output: &OutputWriter,
) {
    if !shown(output) {
        return;
    }

    let summary = exit_summary(&crate::cli::program_name(), session, history_len, elapsed);
    if OutputWriter::use_colors() {
        eprintln!("{DIM}{summary}{RESET}");
    } else {
        eprintln!("{summary}");
    }
}

/// The exit summary's words: what was saved, and the command that picks
/// the session up again in the program that was just left.
fn exit_summary(program: &str, session: &str, history_len: usize, elapsed: Duration) -> String {
    format!(
        "Session '{session}' saved ({history_len} messages, {dur}). \
         Resume with: {program} chat --session {session}",
        dur = format_duration(elapsed),
    )
}

/// Human-friendly duration rendering for the exit summary.
fn format_duration(d: Duration) -> String {
    let total = d.as_secs();
    if total < 60 {
        format!("{total}s")
    } else if total < 3600 {
        format!("{}m{:02}s", total / 60, total % 60)
    } else {
        format!("{}h{:02}m", total / 3600, (total % 3600) / 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(workspace: &Path) -> BannerInfo<'_> {
        BannerInfo {
            session: "dev",
            origin: "resumed",
            provider: "gemma",
            history_len: 46,
            provider_count: 1,
            workspace,
            approval: crate::config::ApprovalMode::Ask,
            sandboxed: false,
            instruction_files: 1,
        }
    }

    /// The banner without colours in a window `width` columns wide and too
    /// short for the empty rows around the block letters.
    fn plain(width: usize, glyphs: Glyphs) -> Vec<String> {
        plain_in((width, ROOMY_HEIGHT - 1), glyphs)
    }

    fn plain_in(size: (usize, usize), glyphs: Glyphs) -> Vec<String> {
        startup_lines(
            &info(Path::new("/work/acton-ai")),
            "~/code/acton-ai",
            glyphs,
            size,
            false,
        )
    }

    #[test]
    fn the_name_is_in_block_letters_above_the_facts() {
        assert_eq!(
            plain(80, Glyphs::Blocks),
            [
                format!("▄▀█ █▀▀ ▀█▀ █▀█ █▄ █  ▄▀█ █  {VERSION}"),
                "█▀█ █▄▄  █  █▄█ █ ▀█  █▀█ █".to_string(),
                "session dev (resumed, 46 msg) · provider gemma".to_string(),
                "~/code/acton-ai · approval ask · sandbox off · AGENTS.md".to_string(),
                "Type /help for commands, Ctrl+D to exit.".to_string(),
            ]
        );
    }

    #[test]
    fn the_block_letters_have_an_empty_row_above_and_below_in_a_window_with_room() {
        let short = plain(80, Glyphs::Blocks);
        let roomy = plain_in((80, ROOMY_HEIGHT), Glyphs::Blocks);

        assert_eq!(roomy[0], "");
        assert_eq!(roomy[1..3], short[..2]);
        assert_eq!(roomy[3], "");
        assert_eq!(roomy[4..], short[2..]);
    }

    #[test]
    fn the_name_in_ordinary_letters_has_no_empty_rows_around_it() {
        for glyphs in [Glyphs::Blocks, Glyphs::Ascii] {
            let lines = plain_in((30, 50), glyphs);
            assert_eq!(lines[0], format!("acton-ai {VERSION}"));
            assert!(lines.iter().all(|line| !line.is_empty()), "{lines:?}");
        }
    }

    #[test]
    fn both_rows_of_each_word_are_equally_wide() {
        assert_eq!(ACTON[0].width(), ACTON[1].width());
        assert_eq!(AI[0].width(), AI[1].width());
    }

    #[test]
    fn facts_that_do_not_fit_on_a_row_continue_on_the_next() {
        let lines = plain(40, Glyphs::Blocks);

        assert_eq!(
            lines[2..],
            [
                "session dev (resumed, 46 msg)",
                "provider gemma",
                "~/code/acton-ai · approval ask",
                "sandbox off · AGENTS.md",
                "Type /help for commands, Ctrl+D to exit.",
            ]
        );
        assert!(lines[0].starts_with(ACTON[0]), "{lines:?}");
        assert!(lines.iter().all(|line| line.width() <= 40), "{lines:?}");
    }

    #[test]
    fn a_window_too_narrow_for_the_block_letters_gets_ordinary_ones() {
        let fits = ACTON[0].width() + AI[0].width() + 2 * LETTER_GAP.width() + VERSION.width();

        assert!(plain(fits, Glyphs::Blocks)[0].starts_with(ACTON[0]));
        let lines = plain(fits - 1, Glyphs::Blocks);
        assert_eq!(lines[0], format!("acton-ai {VERSION}"));
        assert_eq!(lines[1], "session dev (resumed, 46 msg)");
        assert_eq!(
            lines[lines.len() - 2..],
            ["Type /help for commands", "Ctrl+D to exit."]
        );
        assert!(
            lines.iter().all(|line| !line.contains('█')),
            "no half of the name: {lines:?}"
        );
    }

    #[test]
    fn a_dumb_terminal_gets_nothing_outside_ascii() {
        let lines = plain(80, Glyphs::Ascii);

        assert_eq!(
            lines[..3],
            [
                format!("acton-ai {VERSION}"),
                "session dev (resumed, 46 msg) | provider gemma".to_string(),
                "~/code/acton-ai | approval ask | sandbox off | AGENTS.md".to_string(),
            ]
        );
        assert!(lines.iter().all(|line| line.is_ascii()), "{lines:?}");
        assert_eq!(Glyphs::for_terminal(Some("dumb")), Glyphs::Ascii);
        assert_eq!(Glyphs::for_terminal(Some("xterm-256color")), Glyphs::Blocks);
        assert_eq!(Glyphs::for_terminal(None), Glyphs::Blocks);
    }

    #[test]
    fn without_colours_the_banner_has_no_escape_codes() {
        for width in [20, 40, 80, 200] {
            let lines = plain(width, Glyphs::Blocks);
            assert!(lines.iter().all(|line| !line.contains('\x1b')), "{lines:?}");
        }
    }

    /// Colours must not move anything: a terminal shows the coloured banner
    /// in the same cells as the plain one, with "ACTON" in the logo's violet
    /// and "AI" in the terminal's own colour.
    #[test]
    fn colours_change_the_ink_and_not_the_place() {
        // A terminal 80 columns wide, shown a banner laid out for `width`.
        let coloured = |width: usize| {
            let lines = startup_lines(
                &info(Path::new("/work/acton-ai")),
                "~/code/acton-ai",
                Glyphs::Blocks,
                (width, ROOMY_HEIGHT - 1),
                true,
            );
            let mut terminal = vt100::Parser::new(12, 80, 0);
            terminal.process(lines.join("\r\n").as_bytes());
            (terminal, lines.len())
        };
        for width in [24, 40, 80] {
            let (terminal, count) = coloured(width);
            let shown: Vec<String> = terminal.screen().rows(0, 80).take(count).collect();
            assert_eq!(shown, plain(width, Glyphs::Blocks));
        }

        let (terminal, _) = coloured(80);
        let screen = terminal.screen();
        for row in 0..2 {
            let acton = screen.cell(row, 2).expect("a cell of ACTON");
            assert_eq!(acton.contents(), "█");
            assert_eq!(acton.fgcolor(), vt100::Color::Idx(99));
            let ai = screen.cell(row, 26).expect("the I of AI");
            assert_eq!(ai.contents(), "█");
            assert_eq!(ai.fgcolor(), vt100::Color::Default);
        }
        let session = screen.cell(2, 8).expect("the session's name");
        assert_eq!(session.contents(), "d");
        assert!(session.bold());

        let (terminal, _) = coloured(24);
        let name = terminal.screen().cell(0, 0).expect("the name");
        assert_eq!(name.contents(), "a");
        assert_eq!(name.fgcolor(), vt100::Color::Idx(99));
        assert!(name.bold());
    }

    #[test]
    fn more_providers_and_more_instruction_files_are_counted() {
        let mut several = info(Path::new("/work/acton-ai"));
        several.provider_count = 3;
        several.instruction_files = 2;

        let lines = startup_lines(&several, "/work/acton-ai", Glyphs::Blocks, (100, 10), false);

        assert!(lines[2].ends_with("provider gemma (+2 more)"), "{lines:?}");
        assert!(lines[3].ends_with("AGENTS.md x2"), "{lines:?}");
    }

    #[test]
    fn a_workspace_under_the_home_directory_starts_with_a_tilde() {
        let home = Path::new("/home/ada");
        let sep = std::path::MAIN_SEPARATOR;

        assert_eq!(shown_path(Path::new("/home/ada"), Some(home)), "~");
        assert_eq!(
            shown_path(&home.join("code").join("acton-ai"), Some(home)),
            format!("~{sep}code{sep}acton-ai")
        );
        assert_eq!(shown_path(Path::new("/srv/work"), Some(home)), "/srv/work");
        assert_eq!(shown_path(Path::new("/home/ada"), None), "/home/ada");
    }

    #[test]
    fn the_exit_summary_names_the_program_that_was_running() {
        let summary = exit_summary("acton-ai-dev", "work", 12, Duration::from_secs(95));

        assert_eq!(
            summary,
            "Session 'work' saved (12 messages, 1m35s). \
             Resume with: acton-ai-dev chat --session work"
        );
    }

    #[test]
    fn duration_under_a_minute_renders_seconds() {
        assert_eq!(format_duration(Duration::from_secs(0)), "0s");
        assert_eq!(format_duration(Duration::from_secs(42)), "42s");
    }

    #[test]
    fn duration_minutes_zero_pad_seconds() {
        assert_eq!(format_duration(Duration::from_secs(60)), "1m00s");
        assert_eq!(format_duration(Duration::from_secs(135)), "2m15s");
    }

    #[test]
    fn duration_hours_are_rendered() {
        assert_eq!(format_duration(Duration::from_secs(3600)), "1h00m");
        assert_eq!(format_duration(Duration::from_secs(3720)), "1h02m");
    }
    #[test]
    fn a_first_run_is_welcomed_under_the_name_in_lines_that_fit() {
        let lines = welcome_lines(Glyphs::Blocks, (100, 32), false);
        assert_eq!(lines[0], "");
        assert!(lines[1].starts_with("▄▀█"), "{lines:?}");
        assert_eq!(
            lines[4],
            "Welcome. No model is set up yet, so the chat starts by asking which to use."
        );
        assert_eq!(lines.last().map(String::as_str), Some(""));

        let narrow = welcome_lines(Glyphs::Blocks, (30, 32), false);
        assert!(narrow[0].starts_with("acton-ai "), "{narrow:?}");
        for line in &narrow {
            assert!(line.width() <= 30, "{line:?}");
        }
        assert!(narrow.len() > lines.len() - 3, "the sentences wrap");
    }

    #[test]
    fn the_choice_is_named_with_its_file_and_without_colors_when_they_are_off() {
        assert_eq!(
            chosen_line(
                "qwen3:4b",
                "Ollama",
                "./acton-ai.toml",
                Glyphs::Blocks,
                false
            ),
            "✓ qwen3:4b on Ollama · saved in ./acton-ai.toml"
        );
        assert_eq!(
            chosen_line("m", "OpenAI", "~/c.toml", Glyphs::Ascii, false),
            "ok: m on OpenAI | saved in ~/c.toml"
        );
        assert!(chosen_line("m", "OpenAI", "f", Glyphs::Blocks, true).contains("\x1b[1m"));
    }

    #[test]
    fn leaving_a_first_run_says_how_to_come_back() {
        let lines = left_lines("acton-ai-dev", 60, false);
        assert!(lines.len() > 1);
        let said = lines.join(" ");
        assert!(said.contains("`acton-ai-dev chat`"), "{said}");
        assert!(said.contains("`acton-ai-dev init --help`"), "{said}");
    }
    #[test]
    fn what_a_launch_says_is_wrapped_to_the_window_without_a_log_prefix() {
        use crate::launch::LaunchEvent;

        let waiting = LaunchEvent::Waiting {
            provider: "ollama".to_string(),
            model: "qwen3".to_string(),
            text: "Waiting for the server to load the model, which can take a minute.".to_string(),
        };
        let text = launch_text(&waiting).expect("a wait is said");
        let lines = said_lines(text, 40, false);
        assert!(lines.len() > 1);
        assert!(lines.iter().all(|line| line.width() <= 40), "{lines:?}");
        assert_eq!(lines.join(" "), text);
        assert!(said_lines(text, 40, true)[0].starts_with(DIM));

        let notice = LaunchEvent::Notice {
            provider: "ollama".to_string(),
            text: "A smaller window was loaded.".to_string(),
        };
        assert_eq!(launch_text(&notice), Some("A smaller window was loaded."));

        let kept_back = LaunchEvent::McpNotice {
            server: "docs".to_string(),
            text: "MCP server 'docs' is started without A_KEY.".to_string(),
        };
        assert_eq!(launch_text(&kept_back), None);
    }
}
