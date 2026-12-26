#!/usr/bin/env python3
"""Fold the entries in changelog.d/ into CHANGELOG.md.

A pull request does not edit CHANGELOG.md: every pull request would change
the same lines, and each merge would then conflict with all the others. It
adds changelog.d/<PR number>.md, and this script moves those entries into
the changelog when a release is prepared. See changelog.d/README.md.

    scripts/fold-changelog.py --check            entries are well formed
    scripts/fold-changelog.py                    fold into "## Unreleased"
    scripts/fold-changelog.py --version 1.2.3    fold, then name the release
    scripts/fold-changelog.py --check-release 1.2.3
                                                 nothing left to fold, and
                                                 the changelog has 1.2.3

It needs Python 3.8 or newer and nothing else.
"""

import argparse
import datetime
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
ENTRIES = ROOT / "changelog.d"
UNRELEASED = "## Unreleased"

# The order sections take in a release. A section an entry file may use.
SECTIONS = [
    "Breaking",
    "Upgrading",
    "Added",
    "Changed",
    "Behavior",
    "Fixed",
    "Removed",
    "Internal",
]

NAME = re.compile(r"^[0-9]+(-[a-z0-9]+)*\.md$")


class Problem(Exception):
    """Something a person has to fix, said in one line."""


def entry_files():
    """The entry files, lowest pull request number first."""
    if not ENTRIES.is_dir():
        return []
    files = [p for p in ENTRIES.iterdir() if p.name != "README.md"]
    for path in files:
        if not path.is_file() or not NAME.match(path.name):
            raise Problem(
                f"{rel(path)}: name an entry file after its pull request, "
                "such as 96.md or 96-windows.md"
            )
    return sorted(files, key=lambda p: (int(p.name.split(".")[0].split("-")[0]), p.name))


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read_entry(path):
    """Returns {section: text} for one entry file."""
    found = {}
    section = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            match = re.match(r"^### (\S.*?)\s*$", line)
            if not match or match.group(1) not in SECTIONS:
                raise Problem(
                    f"{rel(path)}:{number}: a heading must be one of "
                    + ", ".join(f"'### {s}'" for s in SECTIONS)
                )
            section = match.group(1)
            if section in found:
                raise Problem(f"{rel(path)}:{number}: '### {section}' appears twice")
            found[section] = []
        elif section is None:
            if line.strip():
                raise Problem(
                    f"{rel(path)}:{number}: start the file with a section "
                    "heading, such as '### Fixed'"
                )
        else:
            found[section].append(line)

    entries = {}
    for section, lines in found.items():
        text = "\n".join(lines).strip("\n")
        if not text.lstrip().startswith("- "):
            raise Problem(
                f"{rel(path)}: '### {section}' must hold a list, each entry "
                "starting with '- '"
            )
        entries[section] = text
    if not entries:
        raise Problem(f"{rel(path)}: the file holds no entry")
    return entries


def read_all():
    """Returns ({section: [text, ...]}, [files])."""
    files = entry_files()
    merged = {}
    for path in files:
        for section, text in read_entry(path).items():
            merged.setdefault(section, []).append(text)
    return merged, files


def split_changelog():
    """Returns (before, unreleased body, after) of CHANGELOG.md, as lines."""
    lines = CHANGELOG.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index(UNRELEASED)
    except ValueError:
        raise Problem(f"CHANGELOG.md has no '{UNRELEASED}' heading") from None
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return lines[: start + 1], lines[start + 1 : end], lines[end:]


def fold_into(body, merged):
    """Adds each section's entries at the end of that section in `body`."""
    sections = {}
    order = []
    current = None
    for line in body:
        match = re.match(r"^### (.+?)\s*$", line)
        if match:
            current = match.group(1)
            sections[current] = []
            order.append(current)
        elif current is not None:
            sections[current].append(line)
        elif line.strip():
            raise Problem(
                f"CHANGELOG.md: text under '{UNRELEASED}' before its first "
                "'### ' heading; move it under one"
            )

    for section, texts in merged.items():
        if section not in sections:
            sections[section] = []
            order.append(section)
        kept = "\n".join(sections[section]).strip("\n")
        sections[section] = "\n".join(([kept] if kept else []) + texts).splitlines()

    def rank(section):
        return SECTIONS.index(section) if section in SECTIONS else len(SECTIONS)

    # Sections the changelog already has keep their order; a new one goes
    # where the usual order puts it.
    new = [s for s in order if s in merged and s not in body_sections(body)]
    old = [s for s in order if s not in new]
    for section in sorted(new, key=rank):
        at = next((i for i, s in enumerate(old) if rank(s) > rank(section)), len(old))
        old.insert(at, section)

    out = [""]
    for section in old:
        text = "\n".join(sections[section]).strip("\n")
        out += [f"### {section}", ""] + text.splitlines() + [""]
    return out


def body_sections(body):
    return [m.group(1) for m in (re.match(r"^### (.+?)\s*$", l) for l in body) if m]


def fold(version):
    merged, files = read_all()
    before, body, after = split_changelog()
    if version and any(l.startswith(f"## {version} ") or l == f"## {version}" for l in after):
        raise Problem(f"CHANGELOG.md already has a '## {version}' section")
    if merged:
        body = fold_into(body, merged)
    if version:
        if not any(l.strip() for l in body):
            raise Problem("there is nothing unreleased to put in a release")
        today = datetime.date.today().isoformat()
        before = before + ["", f"## {version} - {today}"]
    CHANGELOG.write_text("\n".join(before + body + after) + "\n", encoding="utf-8")
    for path in files:
        path.unlink()
    print(f"Folded {len(files)} entry file(s) into CHANGELOG.md.")
    if version:
        print(f"Unreleased is now {version}.")


def check():
    _, files = read_all()
    print(f"{len(files)} changelog entry file(s), all well formed.")


def check_release(version):
    files = entry_files()
    if files:
        names = ", ".join(rel(p) for p in files[:5]) + (" ..." if len(files) > 5 else "")
        raise Problem(
            f"{len(files)} changelog entry file(s) are not folded in ({names}). "
            f"Run scripts/fold-changelog.py --version {version}, commit, and "
            "tag that commit."
        )
    lines = CHANGELOG.read_text(encoding="utf-8").splitlines()
    if not any(l == f"## {version}" or l.startswith(f"## {version} ") for l in lines):
        raise Problem(
            f"CHANGELOG.md has no '## {version}' section. Run "
            f"scripts/fold-changelog.py --version {version}, commit, and tag "
            "that commit."
        )
    print(f"CHANGELOG.md has {version} and no entry file is left.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="only check the entry files")
    group.add_argument("--version", help="fold, then turn Unreleased into this release")
    group.add_argument("--check-release", metavar="VERSION", help="fail unless VERSION is ready to tag")
    args = parser.parse_args()
    try:
        if args.check:
            check()
        elif args.check_release:
            check_release(args.check_release.lstrip("v"))
        else:
            fold(args.version.lstrip("v") if args.version else None)
    except Problem as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
