//! What the input box holds and was not sent, so that it is there again
//! when the chat is opened after its window was closed.

use std::path::Path;
use std::time::Instant;

use super::{Block, Effect, Line, Screen, NOTICE};
use crate::input::{DroppedPicture, SavedUnsent, Unsent};
use crate::mention::ReadPaste;

/// What to say to a person whose words come back.
pub(in crate::cli::chat_ui) const BACK: &str = "What you had not sent is back in the box.";

/// What is different about words that came back from how they were written,
/// a sentence for each. The chat is open in `workspace`.
pub(in crate::cli::chat_ui) fn differences(
    saved: &SavedUnsent,
    workspace: Option<&Path>,
) -> Vec<String> {
    let SavedUnsent { unsent, lost, .. } = saved;
    let mut said = Vec::new();
    if lost.keys {
        said.push("A key was taken out of what you had not sent.".to_string());
    }
    if !lost.pictures.is_empty() {
        let names = lost.pictures.join(", ");
        said.push(format!("Too large to be kept, so add it again: {names}"));
    }
    // The names behind an @ are looked up from here.
    let elsewhere = unsent
        .folder
        .as_deref()
        .filter(|_| unsent.text.contains('@'));
    if let Some(folder) = elsewhere.filter(|folder| Some(*folder) != workspace) {
        let folder = folder.display();
        said.push(format!(
            "What you had not sent was written in {folder}. A name after an @ may be of a file there."
        ));
    }
    said
}

impl Screen {
    /// The message the person has begun, with the pictures beside it. What
    /// the box holds instead for a moment is no part of it: the word that
    /// confirms a setting, and what goes with a no.
    pub(in crate::cli::chat_ui) fn unsent(&self) -> Unsent {
        let saying = self.asking.front().filter(|asking| asking.saying);
        let text = match saying {
            Some(asking) => asking.aside.text(),
            None if self.settings.is_confirming() => "",
            None => self.composer.text(),
        };
        let mut unsent = Unsent::new(text);
        unsent.pictures = self.beside.images().cloned().collect();
        unsent.dropped = self.drops.unread().collect();
        unsent.folder.clone_from(&self.facts.workspace);
        unsent
    }

    /// Puts back what was not sent when the chat was last open.
    pub(in crate::cli::chat_ui) fn bring_back(&mut self, saved: &SavedUnsent, now: Instant) {
        for said in differences(saved, self.facts.workspace.as_deref()) {
            self.aside(Block::Note, Line::dim(format!("  {said}")), 2);
        }
        let unsent = &saved.unsent;
        self.composer.set(&unsent.text);
        self.beside.put_back(unsent.pictures.iter().cloned(), now);
        for DroppedPicture { at, pasted, .. } in &unsent.dropped {
            let still = at.filter(|at| self.composer.text()[*at..].starts_with(pasted));
            if let Some((at, paste)) = still.zip(ReadPaste::new(pasted)) {
                self.drops.wait_for(at, &paste);
                self.effects.push(Effect::ReadPaste(paste));
            }
        }
        self.notice = Some((BACK.to_string(), now + 2 * NOTICE));
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::KeyCode;

    use super::super::tests::{press, screen, shown, type_text};
    use super::*;
    use crate::cli::chat_ui::clipboard::tests::copied;
    use crate::input::NotWritten;
    use crate::mention::PasteRead;

    fn saved(unsent: Unsent) -> SavedUnsent {
        SavedUnsent::new(unsent, NotWritten::default())
    }

    #[test]
    fn what_was_in_the_box_is_there_again() {
        let (mut before, now) = (screen(), Instant::now());
        before.points_at_files();
        type_text(&mut before, "see ", now);
        before.pasted("/x/a.png ", now);
        before.copied_read(&Ok(copied("shot")), now);
        let unsent = before.unsent();

        let mut after = screen();
        after.points_at_files();
        after.bring_back(&saved(unsent.clone()), now);
        assert_eq!(after.unsent(), unsent);
        let rows = shown(&after, now).join("\n");
        assert!(rows.contains(BACK) && rows.contains("+ shot"), "{rows}");
        // The path that nobody had read yet becomes a picture after all.
        let read = PasteRead {
            text: "/x/a.png ".to_string(),
            mentions: vec!["@/x/a.png".to_string()],
        };
        let asked = after.take_effects();
        assert!(asked.contains(&Effect::ReadPaste(
            ReadPaste::new("/x/a.png ").expect("a path")
        )));
        after.paste_read(&read, now);
        after.key(press(KeyCode::Enter), now);
        let sent = after.take_effects();
        assert!(
            sent.contains(&Effect::Submit("see @/x/a.png ".to_string())),
            "{sent:?}"
        );
        assert!(after.unsent().is_empty());
    }

    #[test]
    fn what_is_missing_is_said() {
        let mut unsent = Unsent::new("look at @a.rs");
        unsent.folder = Some("/there".into());
        let lost = NotWritten::new(true, vec!["big.png".to_string()]);
        let saved = SavedUnsent::new(unsent, lost);
        let here = Some(Path::new("/here"));
        let said = differences(&saved, here);
        assert_eq!(said.len(), 3, "{said:?}");
        assert!(said[1].ends_with(": big.png") && said[2].contains("/there"));
        assert_eq!(differences(&saved, Some(Path::new("/there"))).len(), 2);
    }
}
