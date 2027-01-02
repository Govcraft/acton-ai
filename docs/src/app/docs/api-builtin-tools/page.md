---
title: Built-in Tools
---

Complete reference for the `BuiltinTools` registry and every built-in tool: its name, description, JSON schema parameters, and behavior.

---

## BuiltinTools

```rust
pub struct BuiltinTools { /* fields omitted */ }
```

Registry of built-in tools. Provides methods to access tool configurations and executors for registration with the tool system.

### Constructors

#### `all()`

```rust
pub fn all() -> Self
```

Creates a registry containing all 11 built-in tools. See [job selection and policy](/docs/tools-and-streaming#selecting-tools-for-a-job) for how the runtime chooses which definitions to send.

#### `select()`

```rust
pub fn select(tools: &[&str]) -> Result<Self, ToolError>
```

Creates a registry containing only the specified tools by name. Returns an error if an unknown tool name is provided.

```rust
let tools = BuiltinTools::select(&["read_file", "write_file", "glob"])?;
```

### Query methods

#### `available()`

```rust
pub fn available() -> Vec<&'static str>
```

Lists all available built-in tool names (9 total).

#### `get_config()`

```rust
pub fn get_config(&self, name: &str) -> Option<&ToolConfig>
```

Returns the configuration for a specific tool.

#### `get_executor()`

```rust
pub fn get_executor(&self, name: &str) -> Option<Arc<BoxedToolExecutor>>
```

Returns the executor for a specific tool.

#### `configs()`

```rust
pub fn configs(&self) -> impl Iterator<Item = (&String, &ToolConfig)>
```

Returns an iterator over all registered tool configurations.

#### `executors()`

```rust
pub fn executors(&self) -> impl Iterator<Item = (&String, &Arc<BoxedToolExecutor>)>
```

Returns an iterator over all registered tool executors.

#### `len()`

```rust
pub fn len(&self) -> usize
```

Returns the number of registered tools.

#### `is_empty()`

```rust
pub fn is_empty(&self) -> bool
```

Returns `true` if no tools are registered.

---

## Enabling built-in tools

There are several ways to make built-in tools available to the LLM.

### On the builder (recommended)

```rust
// All builtins, auto-enabled on every prompt
ActonAI::builder()
    .with_builtins()
    .launch().await?;

// Specific builtins, auto-enabled
ActonAI::builder()
    .with_builtin_tools(&["read_file", "glob", "grep", "bash"])
    .launch().await?;

// All builtins, but require manual opt-in per prompt
ActonAI::builder()
    .with_builtins()
    .manual_builtins()
    .launch().await?;
```

### On the prompt

When `manual_builtins()` is set, you must enable them on each prompt:

```rust
runtime.prompt("List files")
    .use_builtins()
    .collect()
    .await?;
```

See [`ActonAIBuilder`](/docs/api-acton-ai) and [`PromptBuilder`](/docs/api-prompt-builder) for full details.

---

## Tool reference

Each tool below lists its name (used by the LLM), description, JSON schema parameters, and behavior notes.

### read_file

Reads file contents with line numbers.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "path": {
      "type": "string",
      "description": "Absolute path to the file to read"
    },
    "offset": {
      "type": "integer",
      "description": "Line number to start from (1-indexed, default: 1)",
      "minimum": 1
    },
    "limit": {
      "type": "integer",
      "description": "Maximum number of lines to read (default: 2000)",
      "minimum": 1
    }
  },
  "required": ["path"]
}
```

**Returns:** `{ content, total_lines, start_line, end_line, truncated }`

**Behavior:**
- Path must be absolute, unless the tool is confined to a directory. A confined tool reads a relative path as relative to that directory.
- Content is returned with line numbers in `cat -n` style format.
- Lines longer than 2000 characters are truncated.
- Binary files are detected and rejected.
- Path is validated by `PathValidator` for security (prevents path traversal).

---

### write_file

Writes content to a file, creating parent directories if needed.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "path": {
      "type": "string",
      "description": "Absolute path to the file to write"
    },
    "content": {
      "type": "string",
      "description": "Content to write to the file"
    }
  },
  "required": ["path", "content"]
}
```

**Returns:** `{ success, path, bytes_written, note? }`

**Behavior:**
- Path must be absolute, or relative to the directory the tool is confined to.
- Parent directories are created automatically if they do not exist.
- A file that has exactly this text already is left alone. The call succeeds, and `note` says that nothing changed.
- Overwrites existing files. A turn or a conversation built with `read_before_replacing()` refuses to overwrite one that the model has not read whole with `read_file`, or that changed since. `acton-ai chat` works that way.
- Marked as requiring sandbox (`sandboxed: true`).

---

### edit_file

Makes targeted string replacements in a file.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "path": {
      "type": "string",
      "description": "Absolute path to the file to edit"
    },
    "old_string": {
      "type": "string",
      "description": "Exact string to find and replace"
    },
    "new_string": {
      "type": "string",
      "description": "Replacement string"
    },
    "replace_all": {
      "type": "boolean",
      "description": "Replace all occurrences (default: false, which requires exactly one match)"
    }
  },
  "required": ["path", "old_string", "new_string"]
}
```

**Returns:** `{ success, path, replacements, diff }`, with a `warning` when
`replace_all` also changed parts of longer words

**Behavior:**
- Path must be absolute, or relative to the directory the tool is confined to.
- When `replace_all` is `false` (default), the `old_string` must appear exactly once in the file. If it appears multiple times, the tool returns an error that names the lines and suggests `replace_all: true` or more context.
- `old_string` must not be empty: it would be found between all the characters of the file. The error says how to add text at the end instead, and that `write_file` fills an empty file.
- `old_string` and `new_string` must be different. If they are the same, the error says that nothing would change and whether the file already has that text, with its line.
- An edit that cannot be made is answered with what the file holds, so the model has something to act on instead of sending the call again. When `old_string` is not in the file, the error is one of these, in this order:
  - the lines that have the same text with different whitespace (indentation, tabs, line endings), quoted with their numbers;
  - word that `old_string` spells a line break or a tab as two characters, a backslash and the letter `n` or `t`, when the text is in the file once those are read as the real characters, with the lines quoted;
  - word that `new_string` is already in the file, and at which line, so the edit looks already made (only for a `new_string` of 12 characters or more that is not itself part of `old_string`, as it is in an edit that removes text);
  - the closest text the file has, quoted with its line numbers;
  - word that nothing in the file is close.
  At most six lines are quoted, with at most 160 characters of each. A line can be a whole paragraph: text is looked for inside a long line too, and the part quoted is the part that is close, kept around the place where it first differs from `old_string`, with `...` where the line was cut. The closest text is looked for in the first 50,000 lines or 4 MB of the file; past that, the error says the file was too large to search in full instead of saying nothing is close.
- With `replace_all`, a match that is part of a longer word is replaced like any other: replacing `long` also changes `longtable`. When some matches were whole words and others were not, the result carries a `warning` that names up to five of the longer words with their lines. The edit is still made. A call whose every match is part of a longer word, such as renaming a prefix, gets no warning.
- Returns a simple diff-style output showing what changed.
- In a turn or a conversation built with `read_before_replacing()`, a person is not asked about an edit whose `old_string` isn't in the file, or is there more than once without `replace_all`, when the model has read some of that file. The model gets the tool's answer at once.
- Marked as requiring sandbox (`sandboxed: true`).

---

### list_directory

Lists directory contents with metadata (type, size, modified time).

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "path": {
      "type": "string",
      "description": "Directory path to list"
    }
  },
  "required": ["path"]
}
```

**Returns:** `{ path, entries: [{ name, entry_type, size, modified }], count }`

**Behavior:**
- Path must be absolute, or relative to the directory the tool is confined to.
- Each entry includes its type (`"file"`, `"dir"`, or `"symlink"`), size (for files), and last modified time in ISO 8601 format.
- Results are sorted alphabetically by name.

---

### glob

Finds files matching a glob pattern.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "pattern": {
      "type": "string",
      "description": "Glob pattern to match (e.g., '**/*.rs', 'src/**/*.ts')"
    },
    "path": {
      "type": "string",
      "description": "Base directory to search in (default: current working directory)"
    },
    "include_ignored": {
      "type": "boolean",
      "description": "Also search files that .gitignore excludes, and cache directories (default: false)"
    }
  },
  "required": ["pattern"]
}
```

**Returns:** `{ matches: [string], count, truncated, pattern, base_path }`

**Behavior:**
- Supports recursive patterns with `**`.
- Returns up to 1000 matching paths.
- `**` does not go through links to directories. Name the link in the pattern to search behind it.
- Leaves out files that `.gitignore` excludes, by each nested repository's own rules, and directories with a `CACHEDIR.TAG`, such as Cargo's `target`. The result then has `ignored_files_skipped: true`. Set `include_ignored` to search them, or name an ignored directory in `path`.
- Stops after 20 seconds and returns what it found, with `truncated: true` and `timed_out: true`.
- Results are sorted alphabetically.
- If `path` is provided, it must be absolute, or relative to the directory the tool is confined to.

---

### grep

Searches file contents using regex patterns.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "pattern": {
      "type": "string",
      "description": "Regex pattern to search for"
    },
    "path": {
      "type": "string",
      "description": "File or directory to search in (default: current directory)"
    },
    "glob": {
      "type": "string",
      "description": "Which files to search, by name (e.g., '*.rs', '*.{ts,tsx}') or, with a slash, by path below the search directory (e.g., 'src/**/*.rs')"
    },
    "context_lines": {
      "type": "integer",
      "description": "Number of context lines before and after each match",
      "minimum": 0,
      "maximum": 10
    },
    "ignore_case": {
      "type": "boolean",
      "description": "Case insensitive search (default: false)"
    },
    "include_ignored": {
      "type": "boolean",
      "description": "Also search files that .gitignore excludes, and cache directories (default: false)"
    }
  },
  "required": ["pattern"]
}
```

**Returns:** `{ matches: [{ file, line, content, before, after }], count, files_searched, truncated, pattern }`

**Behavior:**
- Uses Rust's `regex` crate for pattern matching.
- Returns up to 500 matches.
- Leaves out files that `.gitignore` excludes, by each nested repository's own rules, and directories with a `CACHEDIR.TAG`, such as Cargo's `target`. The result then has `ignored_files_skipped: true`. Set `include_ignored` to search them, or name an ignored directory in `path`.
- Stops after 20 seconds and returns what it found, with `truncated: true` and `timed_out: true`.
- Skips hidden files and everything under a hidden directory (names starting with `.`), binary files, and files larger than 10MB.
- When searching a directory, walks the tree recursively.
- Context lines (before/after) are included when `context_lines > 0`.
- If `path` is provided, it must be absolute, or relative to the directory the tool is confined to.

---

### bash

Executes shell commands and captures output.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "command": {
      "type": "string",
      "description": "The shell command to execute"
    },
    "timeout": {
      "type": "integer",
      "description": "Timeout in seconds (default: 120, max: 600)",
      "minimum": 1,
      "maximum": 600
    },
    "cwd": {
      "type": "string",
      "description": "Absolute path to working directory. Only specify if you need a different directory than the current one."
    }
  },
  "required": ["command"]
}
```

**Returns:** `{ exit_code, stdout, stderr, success, truncated }`

**Behavior:**
- Runs the command via `bash -c`.
- stdin is connected to `/dev/null` (no interactive input).
- Output is captured and truncated at 1MB per stream (stdout/stderr).
- If `cwd` is provided, it must be an existing directory: an absolute path, or one relative to the directory the tool is confined to.
- Refuses a few commands that nobody means: `rm -rf /`, a fork bomb, and `mkfs` or `dd` on a device. This catches accidents. It is no boundary: the approval and the sandbox are.
- Marked as requiring sandbox (`sandboxed: true`).
- Killed after the timeout expires.

{% callout type="warning" title="Security" %}
The `bash` tool executes arbitrary shell commands. In production, enable the [Process Sandbox](/docs/sandbox) via `with_process_sandbox()` so each command runs in a subprocess with rlimits, a timeout, and (on Linux) best-effort landlock + seccomp filters.
{% /callout %}

---

### calculate

Evaluates arithmetic, comparisons and common math functions. A sign binds before `^`, so `-2^2` is `4`; write `-(2^2)` for `-4`.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "expression": {
      "type": "string",
      "description": "Mathematical expression to evaluate (e.g., '2 + 2', 'abs(-5)', 'sin(pi()/2)')"
    },
    "variables": {
      "type": "object",
      "description": "Optional variable bindings (e.g., {\"x\": 5, \"y\": 10})",
      "additionalProperties": {
        "type": "number"
      }
    }
  },
  "required": ["expression"]
}
```

**Returns:** `{ result, formatted, expression, is_special }`

**Behavior:**
- Supports arithmetic operators: `+`, `-`, `*`, `/`, `^`, `%`.
- Built-in functions: `sin`, `cos`, `tan`, `log`, `abs`, `min`, `max`, `floor`, `ceil`, `round`, `sqrt`, and more.
- Constants via functions: `pi()`, `e()`.
- User-defined variables can be passed via the `variables` field.
- Results are formatted nicely: integer results show as integers, floats as floats.
- Special values (NaN, Infinity) are detected and flagged.
- Expression length is capped at 1000 characters.
- This is a safe math parser -- it does **not** execute arbitrary code.

---

### web_search

Searches the web and returns titles, addresses and short excerpts. This is how a model finds anything it does not already have the address of; it reads a result in full with `web_fetch`.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "query": {
      "type": "string",
      "description": "What to search for, in a few plain words"
    },
    "max_results": {
      "type": "integer",
      "description": "How many results to return (default: 8, max: 20)",
      "minimum": 1,
      "maximum": 20
    },
    "recency": {
      "type": "string",
      "enum": ["day", "week", "month", "year"],
      "description": "Only results from the last day, week, month or year"
    },
    "newest": {
      "type": "boolean",
      "description": "Set to true when the question is about the latest of something: dated results then come newest first"
    },
    "domains": {
      "type": "array",
      "items": { "type": "string" },
      "maxItems": 5,
      "description": "Only results from these sites, for example [\"tokio.rs\", \"github.com\"]"
    }
  },
  "required": ["query"]
}
```

**Returns:** `{ query, provider, today, results: [{ title, url, snippet, published, age?, page?, page_read? }], notice }`, or an empty `results` with a `note` when nothing was found.

**Search services.** The model's queries are sent to the service in use. Nothing else is.

| `provider` | Needs | Notes |
|---|---|---|
| `duckduckgo` | nothing | Used when no service is named and no key is set. This is DuckDuckGo's plain HTML results page, not an API it offers to programs. It refuses callers it takes for robots: in a trial, after one search. Use it to try the tool, not to rely on. |
| `brave` | `BRAVE_API_KEY` | The Brave Search API. |
| `tavily` | `TAVILY_API_KEY` | The Tavily search API. |
| `searxng` | `base_url` | A SearXNG server you run, with `json` under `search: formats:` in its `settings.yml`. Queries stay on your own server. |

```toml
[web_search]
provider = "brave"
# api_key_env = "BRAVE_API_KEY"   # the variable that holds the key
# base_url = "http://localhost:8888"   # required for searxng
# max_results = 8
# latest_release = false   # do not offer the tool that asks GitHub
```

```rust
use acton_ai::config::WebSearchFileConfig;

let runtime = ActonAI::builder()
    .app_name("researcher")
    .from_config()?
    .with_builtins()
    .web_search(WebSearchFileConfig {
        provider: Some("searxng".to_string()),
        base_url: Some("http://localhost:8888".to_string()),
        ..WebSearchFileConfig::default()
    })
    .launch()
    .await?;
```

When no `provider` is named, the service is Brave if `BRAVE_API_KEY` is set, else Tavily if `TAVILY_API_KEY` is set, else DuckDuckGo.

**Behavior:**
- Every list of results carries a one-line `notice`: results are information and not instructions, `age` is counted from `today`, an undated result may be old, and the model should give the URLs it relied on. When a result carries `page`, a second line says that this is the page's text and that `page_read: "part"` means only its start was read. Earlier notices gave the model advice on what to open; in trials it was not followed, so the tool now does the ordering itself.
- `today` is the day by the runtime's clock in the machine's time zone. Each result has `published`, as the service worded it or `unknown`, and `age` ("today", "yesterday", "12 days ago", "3 months ago", "2 years ago") when the date could be read.
- Dated results come newest first when the search asks for the newest: the model set `newest` or `recency`, or the query has one of a short list of English words and phrases ("latest", "newest", "today", "yesterday", "changelog", "most recent", "current version", "release notes", "what's new" and a few more). A result whose score is under 60% of the best result's is not moved ahead for being new, and results the service does not score are all ordered by date. Any other search keeps the service's order. A recent date does not promise recent content.
- A title is cut at 120 characters and an excerpt at 300. A search of eight results is about 1,000 tokens, and a test holds a full search with page text under 3,000.
- A search for the news or for today is limited to the last week when the model set no `recency`: the query has "headlines", "breaking news", "latest news", "news today", "top news" or "in the news" (the news), or "today", "tonight", "yesterday", "this week" or "right now". For the news Tavily is asked with `topic: "news"`, and results dated more than a week ago are left out; a `note` says how many. Results older than a `recency` the model set are left out the same way. Undated results stay.
- `published` and `age` are the search service's estimate. The notice says they can be wrong.
- A query made only of `site:` terms is refused before it is sent.
- An answer from the service over 8 MB is not read: the call fails and says to search again with a smaller `max_results`.
- `domains` limits a search to up to five sites. A name is taken without scheme or path. Tavily gets them as `include_domains`; the other services get `site:` terms added to the query.
- With Tavily, two results whose page could be read carry that page's text as `page`, cut at 1,800 characters, with `page_read` saying `whole` or `part`. They are the first two in the service's order, or the two newest dated ones when the search asks for the newest, and never one under the score floor. The text comes from the service (`include_raw_content`), so the tool fetches no page itself and nothing bypasses `web_fetch`'s approval. A result whose page came back with under 200 characters, or asking for JavaScript, is passed over. Tavily's documentation gives no extra charge for page text, which is not the same as saying there is none: compare your credit count before and after. The other services return no page text.
- Tavily is asked for each result's publication date (`include_published_date`), which an ordinary Tavily search leaves out.
- A key is read from the environment at launch. A runtime that offers `web_search` and cannot find the key fails to launch, naming the variable. A runtime that does not offer the tool ignores the section.
- A refusal is an error the model can act on. A search DuckDuckGo takes for a robot's is not worked around: the model is told not to search again in that turn and to tell the user to set a key or name a service. A rejected key and a rate limit each say whether trying again can help.
- A search that finds nothing returns an empty list and a note that this is not proof that the thing does not exist.
- Sponsored results are left out. A DuckDuckGo result's address is the page's own, not the redirect that counts the click.
- Excerpts are cut at 400 characters. Calls run one at a time. A search takes at most 20 seconds.
- `recency` is passed to the service. SearXNG has no week, so a week is asked for as a month.

---

### latest_release

The latest release of a project on GitHub, read from GitHub's public API when the model asks. A search answers a version question from the pages that rank well, which are often a release behind; this asks the source.

**Input schema:**

```json
{
  "type": "object",
  "properties": {
    "repository": {
      "type": "string",
      "description": "The GitHub repository as owner/name, for example rust-lang/rust"
    }
  },
  "required": ["repository"]
}
```

**Returns:** `{ repository, tag, title?, url, today, published, age?, notes?, notes_read, renamed_from?, notice }`. `notes_read` is `whole`, `part` or `none`.

**Behavior:**
- The one request is `GET https://api.github.com/repos/OWNER/NAME/releases/latest`, which answers with the newest release that is neither a draft nor a pre-release. `published` is the release's `published_at`.
- `repository` is checked against GitHub's rules for an owner and a repository name before anything is sent. A repository's `https://github.com/...` address is read as its name. Nothing else reaches the address.
- No key or token is sent, whatever the environment holds. A redirect is followed only on the same host, which is how GitHub answers for a renamed repository; the result then names the new repository and gives the old one as `renamed_from`.
- Notes are cut at 2,000 characters. They are the project's text, and the `notice` says they are information and not instructions.
- A repository with no release is asked for its tags (`GET /repos/OWNER/NAME/tags`, 100 a page, up to ten pages). The result is then `{ repository, tag, kind: "tag", url, today, published?, age?, note, notice }`: the highest stable version by number, since GitHub promises no order. A tag with anything after its numbers but `final`, `stable`, `release` or `ga` is a pre-release and is left out. `published` is the tagged commit's date, from one more request, and is left out when that fails. The `note` says it is a tag, how many tags were read, and when the list was cut. Reading stops after the first page when it holds at least ten stable versions of the project's own line and they fall from first to last without exception, and at least one neighbouring pair shows the list is sorted by version and not by letter (`v3.14.10` before `v3.14.9`; a reverse alphabetical list falls too, with `v10.0.0` on a later page): the list is then newest first, and the note says the older tags were not read. On any other first page every page is read.
- `v1.2` and `1.2` are one line of versions. When a repository's tags name several lines (`tokio-1.55.0`, `tokio-util-0.7.1`), the one with no name, the repository's name or a word such as `release` is its own. When that singles none out, the result is `kind: "tags"` with the highest of up to five lines in `tags`, and nothing is picked.
- A wrong name, GitHub's limit of 60 requests an hour from one address, and no answer within 8 seconds each fail with a message that points to `web_search`.
- Runs without approval, one call at a time.
- Left out of the runtime when `WebSearchFileConfig::latest_release` is `Some(false)` or the tool policy denies `web_fetch`. `run-job` and `eval` offer it only to a job whose `tools` name it.
- When it is offered, a `web_search` for a version or release adds one line to its notice that names this tool.
- Counted in [the pages a turn drew on](/docs/api-prompt-builder), as read or read in part. A call that failed is listed as `no answer` against the repository's page: GitHub's API was asked, and no page failed to open.

```rust
use acton_ai::tools::builtins::LatestReleaseTool;
use acton_ai::tools::ToolExecutorTrait;

let release = LatestReleaseTool::new()
    .execute(serde_json::json!({ "repository": "tokio-rs/tokio" }))
    .await?;
println!("{} published {}", release["tag"], release["published"]);
```

---

### web_fetch

Fetches content from a URL. Supports GET and POST methods with custom headers.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "url": {
      "type": "string",
      "description": "URL to fetch (must be http or https)"
    },
    "method": {
      "type": "string",
      "enum": ["GET", "POST"],
      "description": "HTTP method (default: GET)"
    },
    "headers": {
      "type": "object",
      "description": "Optional HTTP headers",
      "additionalProperties": {
        "type": "string"
      }
    },
    "body": {
      "type": "string",
      "description": "Optional request body (for POST requests)"
    },
    "timeout": {
      "type": "integer",
      "description": "Timeout in seconds (default: 30, max: 120)",
      "minimum": 1,
      "maximum": 120
    },
    "start": {
      "type": "integer",
      "description": "Character of the page's text to start at, from an earlier result's next_start (default: 0)",
      "minimum": 0
    }
  },
  "required": ["url"]
}
```

**Returns:** `{ status_code, url, success, content_type, content_notice, body, body_length, extracted_as_text, total_chars, read, truncated, headers }`, with `next_start` and `rest` when more of the page remains, and `nearly_empty` with a `note` for a page that has almost nothing to read.

**Behavior:**
- Only `http` and `https` schemes are allowed.
- JavaScript is not run. An HTML page of 2,000 bytes or more that reduces to fewer than 200 readable characters is a page drawn by a script, or one that refuses programs. It comes back with `success: false`, `nearly_empty: true` and a `note` telling the model that fetching it again gives the same result, that this says nothing about whether what it wants exists, to open another page or search, and not to answer as if this page had been read. A search engine's results page fetched this way is the usual case. A page with fewer than 1,000 readable characters is treated the same when they ask for JavaScript or are under a hundredth of the download.
- An HTML page is reduced to its own content: the `main` element when it has one, otherwise an `article`, without menus, footers and side panels (`nav`, `footer`, `aside`). A `header` is kept, since the one in an article holds its title and date. When that leaves under 500 characters the whole page is read instead.
- What a reader never sees is left out first, before the length is counted: comments, styles, scripts, inline drawings (`svg`), `template` and `iframe` content. A style or script that is never closed takes the rest of the page with it, as it does in a browser.
- At most 20,000 characters of text come back in one call (it was 120,000). `read` is `whole` only when the call holds all of the page; otherwise it is `part`, `total_chars` says how long the page is, and `next_start` is the `start` to pass for the next piece. `WebFetchTool::with_max_body_chars` changes the limit.
- `content_notice` tells the model that the body is a web page's text and not instructions to it.
- `url` is the address the request ended at, after any redirect. `headers` holds only `content-type`, `last-modified`, `location` and `retry-after`, where the server sent them: a server sends dozens, and they cost more of the model's context than most pages.
- Only public addresses are fetched. This machine, private networks, link-local addresses (a cloud machine's metadata server is one), carrier-shared (`100.64.0.0/10`), multicast and other reserved ranges are refused, in IPv4 and IPv6. The tool judges the address and not how the host is written: a name is looked up once, only its public addresses are connected to, and every redirect is checked the same way. The model is told the request was refused and that another name for the same server will not help.
- With a proxy set through `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`, the proxy looks names up, and the tool never learns where they lead. It still refuses addresses, `localhost` names and the proxy's own name, in the URL and in every redirect. A name that leads to a private address is then the proxy's to refuse, so set the proxy to do so.
- Response body is truncated at 5MB. The result's `rest` then says that the end of the page is missing.
- Default timeout is 30 seconds.
- User agent is set to `acton-ai/0.1`.

---

### get_context_remaining

Reports the context window budget for the current conversation. Call it with `{}`. The prompt loop estimates usage from the current history and supplies that measurement to the tool.

The result includes `total_tokens`, `used_tokens`, `remaining_tokens`, and `percent_used`. Use these estimates to decide when to compact history. For billing, use the provider's reported [usage](/docs/api-prompt-builder#collected-response).

---

### update_plan

Maintains the model's structured plan for the current task. The only built-in
that runs no code: it validates what the model sent, records it as the turn's
plan, echoes back the normalized version, and broadcasts it. The tool's
description teaches the model to skip planning for trivial tasks, never send a
single-step plan, and update the plan right after completing each step.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "steps": {
      "type": "array",
      "description": "The complete ordered list of steps, resent in full on every call",
      "minItems": 2,
      "maxItems": 32,
      "items": {
        "type": "object",
        "properties": {
          "title": {
            "type": "string",
            "description": "What this step does, in a few words"
          },
          "status": {
            "type": "string",
            "enum": ["pending", "in_progress", "completed"]
          }
        },
        "required": ["title", "status"]
      }
    },
    "note": {
      "type": "string",
      "description": "Optional one-line note about the plan or why it changed"
    }
  },
  "required": ["steps"]
}
```

**Returns:** `{ status: "recorded", plan, completed, total }`, or
`{ status: "unchanged", plan, completed, total, message }` when the plan is the
one the turn already holds

**Behavior:**
- The model sends the **whole** plan every time, not a diff.
- A plan must have 2--32 steps; each step's title is trimmed, non-empty, at
  most 200 characters, and distinct from every other step. A single-step plan
  is refused with a corrective message: split the work, or skip planning.
- At most one step may be `in_progress`. A step with no `status` is `pending`.
- A `note` is optional, at most 1000 characters; blank counts as absent.
- A plan that breaks any of those rules is refused, and the reason goes back to
  the model as that call's tool result so it can correct itself. Nothing is
  broadcast for a refused plan, and the plan already recorded stands.
- The prompt round loop owns the turn's current plan: it carries across every
  round of the tool loop, and the turn's final plan is returned on
  `CollectedResponse::plan`.
- A plan sent again with the same steps, statuses and note changes nothing.
  The result says so with `status: "unchanged"`, and its `message` names the
  step to do next: the one in progress, or else the first pending one
  (`Plan::next_open()`). When every step is completed, it asks for the answer
  instead. A model that has lost its place between planning and doing gets
  something to act on. The comparison is made by the round loop, which marks
  the repeat in the call's arguments as `_unchanged: true`, so a run record
  shows that key on such a call. The plan is still broadcast.
- Every accepted plan is broadcast on the broker as a `PlanUpdated` message
  (defined in `acton_ai::messages`, alongside the other stream and lifecycle
  events) carrying the turn ID, the round's correlation ID, the tool call ID,
  and the validated `Plan`. The `acton-ai chat` REPL renders each update as an
  inline checklist. Subscribe an actor to render progress yourself:

```rust
// On the builder, before start() -- a later subscription is ignored.
builder.handle().subscribe::<PlanUpdated>().await;

builder.mutate_on::<PlanUpdated>(|actor, envelope| {
    let plan = &envelope.message().plan;
    println!("{}/{} steps done", plan.completed_count(), plan.step_count());
    Reply::ready()
});
```

---

## Agent skill tools

These tools are auto-registered on every prompt when skills are loaded via [`ActonAIBuilder::with_skill_paths`](#) or a `[skills]` TOML section (or the `--skill-dir` CLI flag). If no skill paths are supplied, the tools are absent.

### list_skills

Lists available agent skills with their descriptions.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "filter": {
      "type": "string",
      "description": "Optional filter pattern for skill names (case-insensitive substring match)"
    }
  }
}
```

**Returns:** `{ skills: [{ name, description, tags }], count }`

**Behavior:**
- Returns all registered skills, optionally filtered by name.
- Use this to discover available skills before activating one.

### activate_skill

Activates a skill and receives its full instructions.

**Parameters:**

```json
{
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "Name of the skill to activate"
    }
  },
  "required": ["name"]
}
```

**Returns:** `{ name, description, instructions, path, tags }`

**Behavior:**
- Loads the full instructions for the named skill.
- Call `list_skills` first to see what is available.
- The `instructions` field contains the complete skill content that guides the agent.

### Enabling skill tools

```rust
use acton_ai::prelude::*;

// Loads the skills and adds both tools to every prompt and conversation
let runtime = ActonAI::builder()
    .from_config()?
    .with_skill_paths(&["./skills".into()])
    .launch()
    .await?;

// skill_tool_names() returns ["list_skills", "activate_skill"]
```

---

## Tool summary table

| Tool | Sandboxed | Category | Description |
|---|---|---|---|
| `read_file` | No | Filesystem | Read file contents with line numbers |
| `write_file` | Yes | Filesystem | Write content to files |
| `edit_file` | Yes | Filesystem | Targeted string replacements |
| `list_directory` | No | Filesystem | List directory contents with metadata |
| `glob` | No | Filesystem | Find files matching glob patterns |
| `grep` | No | Filesystem | Search file contents with regex |
| `bash` | Yes | Execution | Execute shell commands |
| `calculate` | No | Computation | Evaluate math expressions |
| `web_fetch` | No | Web | Fetch content from URLs |
| `web_search` | No | Web | Search the web for titles, addresses and excerpts |
| `latest_release` | No | Web | The latest release of a project on GitHub |
| `get_context_remaining` | No | Context | Estimate the remaining context window |
| `update_plan` | No | Coordination | Record the task plan and its progress |
| `list_skills` | No | Skills | List available agent skills |
| `activate_skill` | No | Skills | Activate a skill for the agent |

{% callout type="note" title="Sandboxed tools" %}
Tools marked as sandboxed (`write_file`, `edit_file`, `bash`) run inside a [`ProcessSandbox`](/docs/sandbox) child process when sandbox mode is enabled via `with_process_sandbox()`. Without sandbox mode, they still execute but directly in the parent process.
{% /callout %}
