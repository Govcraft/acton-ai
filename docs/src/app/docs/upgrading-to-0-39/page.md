---
title: Upgrading to 0.39
---

With acton-ai 0.39.0 you can give each job a different tool set and each provider a different reasoning budget. If you upgrade from 0.38, review existing `tools` lists and update Rust code that builds provider configs or handles model responses.

## Update Rust dependencies

Run the command for each crate your project uses directly. The runtime already includes the model client and accounting library.

```bash
cargo add acton-ai@0.39.0
cargo add acton-llm@0.2.0
cargo add acton-inference-accounting@0.2.0
cargo add acton-reactive@10.0.0
```

Use the same release series across your application when you pass `Usage` or actor handles between crates. If you use the CLI alone, install it with `cargo install acton-ai --version 0.39.0`.

## Review stream handling

The runtime starts one stream collector at launch and routes each round by correlation ID. Prompt callbacks run in the prompt future. If you subscribe to broker events directly, keep simultaneous rounds separate by correlation ID. Provider actors cancel unfinished HTTP requests at shutdown, so await any response you still need before calling `shutdown()`.

## Update struct literals and matches

| Rust API | What to change |
| --- | --- |
| `NamedProviderConfig` | Add `reasoning_effort: None` to inherit the model default. `Some(ReasoningEffort::None)` explicitly requests that reasoning be disabled. |
| `LLMClientResponse` | Add `reasoning: None` when constructing a response without provider-supplied reasoning. Continue reading the answer from `content`. |
| `LLMStreamEvent` | Handle `Reasoning { text }` in exhaustive matches. Append the fragments separately or ignore this variant for answer-only consumers. |
| `Usage` | Add `reasoning_tokens: 0` or use `..Usage::default()` where appropriate. Existing serialized usage records load with zero for the new field. |

For exhaustive struct patterns, bind the new field or add `..`. The provider already includes reasoning tokens in `output_tokens`. Adding the breakdown a second time would overstate both usage and cost.

## Check provider settings

Select `type = "openai-compatible"` for servers such as llama-server or vLLM. Anthropic, Ollama, and OpenAI-compatible servers receive `top_k` when you set it. The `openai` provider omits it even with a custom URL. The client applies these rules to both streamed and complete responses.

`ollama` and `openai-compatible` now have unlimited client-side requests by default. Keep any explicit `rate_limit` table you still need. Anthropic and OpenAI keep their 50-request-per-minute defaults, and the runtime still honors HTTP 429 responses.

See [provider settings](/docs/providers-and-configuration) for the supported `reasoning_effort` values and how to [read reasoning separately](/docs/providers-and-configuration#reading-provider-reasoning).

## Review job tools and policy

`run-job` now honors each job's `tools` list. Remove the key to keep all built-ins and configured skill and MCP tools, use `["*"]` for built-ins alone, or use `[]` to disable all tools. Check the spelling of tool names. Unknown names fail before the first model request.

The model sees only definitions allowed by the static policy. A cap or an approval hook can still refuse a visible tool at execution time. See [job tools and policy](/docs/tools-and-streaming#selecting-tools-for-a-job) for a working example.

On OpenAI-compatible streams, a second `finish_reason` on the usage chunk no longer causes the same tool calls to run twice. The client still reads the trailing usage data.
