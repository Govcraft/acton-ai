#!/usr/bin/env python3
"""Tests for fold-changelog.py, on a copy of the files it changes."""

import importlib.util
import io
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = pathlib.Path(__file__).resolve().parent

GUIDE = """---
title: Upgrading to 1.3
---

An introduction.

## Instruction files

Files.

## Approvals

Desk.

```toml
## not a heading
```

### A part

Of approvals.

## Saved sessions

Sessions.
"""


class Fold(unittest.TestCase):
    def setUp(self):
        # A fresh module each time, since a test points its paths elsewhere.
        spec = importlib.util.spec_from_file_location("fold", HERE / "fold-changelog.py")
        self.fold = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fold)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name).resolve()
        self.fold.ROOT = root
        self.fold.CHANGELOG = root / "CHANGELOG.md"
        self.fold.ENTRIES = root / "changelog.d"
        self.guide = root / "docs/src/app/docs/upgrading-to-1-3/page.md"
        self.guide.parent.mkdir(parents=True)
        self.fold.ENTRIES.mkdir()
        self.write(self.guide, GUIDE)
        self.write(root / "Cargo.toml", '[package]\nversion = "1.3.0-dev"\n')
        self.write(self.fold.CHANGELOG, "# Changelog\n\n## Unreleased\n\n## 1.2.0 - 2026-01-01\n")

    def write(self, path, text):
        path.write_text(text, encoding="utf-8")

    def entry(self, name, text):
        self.write(self.fold.ENTRIES / name, text)

    def run_quietly(self, action, *args):
        with redirect_stdout(io.StringIO()):
            action(*args)

    def assert_refused(self, words):
        with self.assertRaises(self.fold.Problem) as raised:
            self.run_quietly(self.fold.check)
        self.assertIn(words, str(raised.exception))

    def test_a_release_takes_the_entries_and_the_guide_sections(self):
        self.entry("7.md", "### Added\n\n- Seven.\n")
        self.entry("7.guide.md", "## MCP servers\n\nNew servers.\n")
        self.entry("8.guide.md", "## `approvals`\n\nMore desk.\n\n### Another part\n\nToo.\n")
        self.entry("9.guide.md", "## MCP servers\n\nMore servers.\n")

        self.run_quietly(self.fold.check)
        self.assertEqual(self.guide.read_text(encoding="utf-8"), GUIDE)
        self.run_quietly(self.fold.fold, "1.3.0")

        self.assertEqual(list(self.fold.ENTRIES.iterdir()), [])
        self.assertIn("### Added\n\n- Seven.\n", self.fold.CHANGELOG.read_text(encoding="utf-8"))
        expected = GUIDE.replace(
            "```\n\n### A part\n\nOf approvals.\n",
            "```\n\nMore desk.\n\n### A part\n\nOf approvals.\n\n### Another part\n\nToo.\n"
            "\n## MCP servers\n\nNew servers.\n\nMore servers.\n",
        )
        self.assertEqual(self.guide.read_text(encoding="utf-8"), expected)

    def test_a_guide_file_that_cannot_be_folded_is_refused(self):
        for text, words in [
            ("", "start the file with the heading"),
            ("Text first.\n\n## Approvals\n\nMore.\n", "start the file with the heading"),
            ("## Approvals\n", "has nothing under it"),
            ("## Approvals\n\nOne.\n\n## Approvals\n\nTwo.\n", "appears twice"),
            ("## Approvals\n\n# Title\n\nText.\n", "the page's own title"),
        ]:
            with self.subTest(text=text):
                self.entry("7.guide.md", text)
                self.assert_refused(words)

    def test_a_guide_file_needs_the_page_of_the_version(self):
        self.entry("7.guide.md", "## Approvals\n\nMore.\n")
        self.guide.unlink()
        self.assert_refused("upgrading-to-1-3/page.md")

    def test_a_guide_file_left_over_stops_a_release(self):
        self.run_quietly(self.fold.fold, None)
        self.entry("7.guide.md", "## Approvals\n\nMore.\n")
        with self.assertRaises(self.fold.Problem):
            self.run_quietly(self.fold.check_release, "1.2.0")


if __name__ == "__main__":
    unittest.main()
