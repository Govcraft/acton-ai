# Security

Acton AI runs what a model asks for, on your machine, so a way around its rules, its questions or its sandbox matters to us.

## Report a problem

[Report it privately on GitHub](https://github.com/Govcraft/acton-ai/security/advisories/new). Please don't open a public issue for it. Say which version you have (`acton-ai --version`, or the version of the crate), which system you are on, and what to do to see it.

These are the kind of thing to report privately:

- a tool that changes a file or runs a command that your rules refuse, without the question the command promises, or with other content than the question showed
- a file tool that reaches outside the workspace, or a shell command that writes outside it where the kernel enforces the sandbox
- a file in a cloned project, or text in an answer or a tool's result, that makes a run do something nobody agreed to
- an API key, a token or a ChatGPT sign-in that ends up in a log, a record, a saved session or a request it does not belong in

For the desktop app, [report it there](https://github.com/Govcraft/acton-ai-desktop/security/advisories/new). If you can't tell which of the two is at fault, either is right.

## What is fixed

Versions below 1.0 get no fixes of their own. A fix goes to `main` and into the next release, so please check that you have the [latest one](https://github.com/Govcraft/acton-ai/releases/latest).

## What the sandbox does not protect you from

These are known limits. [What a run may touch](docs/reference/cli.md#what-a-run-may-touch) says more about each:

- A shell command can read every file your account can read, and use the network.
- Only Linux, with Landlock in its kernel, refuses writes outside the workspace. On macOS and Windows your approval is the control.
- An MCP server that you configure is a program with your own rights. The sandbox does not hold it.
- A command you type yourself with `!` in a chat runs as you, outside the sandbox.
- A run record holds the conversation and the results of the tools as they were. Only the keys of the run's own providers are taken out, so treat the file as you would the conversation.
