# Changelog entries

A pull request does not edit `CHANGELOG.md` or the upgrade guide of the next
release. It adds files here, named after its number, and they are folded into
the changelog and the guide when a release is prepared.

Why: every pull request used to add its text at the same places, so each
merge put all the other open pull requests in conflict, and their checks
started over.

## Adding an entry

Create `changelog.d/<PR number>.md`, for example `changelog.d/96.md`. Write
the entry as it should read in the changelog, under the heading of the
section it belongs to:

```markdown
### Fixed

- `acton-ai chat` no longer waits for a server that has gone away. A second
  line of the same entry is indented by two spaces.
```

- The headings are `### Breaking`, `### Upgrading`, `### Added`,
  `### Changed`, `### Behavior`, `### Fixed`, `### Removed` and
  `### Internal`. A file may use several, each once.
- Every entry starts with `- `.
- Links are written as they would be in `CHANGELOG.md`, relative to the
  repository root: `[Settings](docs/reference/cli.md#settings)`.
- You don't know the number before the pull request is open: open it, then
  add the file. A second file for the same pull request is named
  `96-windows.md`.
- A change that needs no entry needs no file.

## Adding to the upgrade guide

When a person has to change something, or a new API deserves more than its
changelog entry, create `changelog.d/<PR number>.guide.md` beside the entry.
Write it as it should read in the guide:

```markdown
## Saved sessions

**Breaking.** `SessionInfo` is `#[non_exhaustive]`. Build one with
`SessionInfo::new`.
```

- The file starts with a `## ` heading. It may hold several sections.
- If the guide has a section with that title, or another file does, the text
  goes at the end of it, above its `### ` parts. Otherwise the section is new,
  and is put in its alphabetical place.
- Links are written as they would be in the guide.
- The guide is the page of the version in `Cargo.toml`:
  `docs/src/app/docs/upgrading-to-0-45/page.md` for `0.45.0-dev`. Text that is
  already there is corrected there.

The quick check runs `scripts/fold-changelog.py --check`, which reads the
files and changes nothing.

## Preparing a release

1. A release candidate needs nothing here. Tag `v1.2.3-rc.1` with the entry
   files in place.
2. For the release, on a branch from main:

   ```shell
   scripts/fold-changelog.py --version 1.2.3
   ```

   That moves every entry to the end of its section under `## Unreleased` and
   every guide section into the upgrade guide, removes the files, and turns
   the changelog's section into `## 1.2.3 - <today>` below a new, empty
   `## Unreleased`. Read the changelog and the guide,
   bump the crate versions, and merge it.
3. Tag the merged commit `v1.2.3`. The release workflow fails within a
   minute, and publishes nothing, if a file is left here or `CHANGELOG.md`
   has no `## 1.2.3` section.

`scripts/fold-changelog.py` with no arguments folds the files the same way
and names no release.
