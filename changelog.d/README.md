# Changelog entries

A pull request does not edit `CHANGELOG.md`. It adds one file here, named
after its number, and the entries are folded into the changelog when a
release is prepared.

Why: every pull request used to add its entry at the same place in
`CHANGELOG.md`, so each merge put all the other open pull requests in
conflict, and their checks started over.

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

The quick check runs `scripts/fold-changelog.py --check`, which reads the
files and changes nothing.

## Preparing a release

1. A release candidate needs nothing here. Tag `v1.2.3-rc.1` with the entry
   files in place.
2. For the release, on a branch from main:

   ```shell
   scripts/fold-changelog.py --version 1.2.3
   ```

   That moves every entry to the end of its section under `## Unreleased`,
   removes the entry files, and turns the section into
   `## 1.2.3 - <today>` below a new, empty `## Unreleased`. Read the result,
   bump the crate versions, and merge it.
3. Tag the merged commit `v1.2.3`. The release workflow fails within a
   minute, and publishes nothing, if an entry file is left or `CHANGELOG.md`
   has no `## 1.2.3` section.

`scripts/fold-changelog.py` with no arguments folds the entries into
`## Unreleased` and names no release.
