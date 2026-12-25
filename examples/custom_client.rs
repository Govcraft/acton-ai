//! Plug your own model client into the runtime.
//!
//! Anything that can answer a request can be a provider: a vendor this crate
//! has no client for, a gateway with its own protocol, a recorded transcript,
//! or, as here, a scripted model that needs no network. Implement
//! [`LLMClient`], register it with
//! [`ActonAIBuilder::provider_client`], and use the runtime as usual.
//!
//! Run it with:
//!
//! ```sh
//! cargo run --example custom_client
//! ```

use acton_ai::prelude::*;
use std::sync::Arc;

/// A model that describes what it was sent instead of thinking about it.
///
/// A real client would turn the request into a call to its model here and
/// map the reply back. The runtime asks nothing else of it.
#[derive(Debug)]
struct DescribingClient;

#[async_trait]
impl LLMClient for DescribingClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        // The newest user message is the question. Its content is a list of
        // parts: text, and any images sent with it.
        let Some(question) = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == MessageRole::User)
        else {
            // Errors are the same type the built-in clients return, so the
            // runtime treats them the same way: an invalid request is not
            // retried, a rate limit with a retry-after is queued and retried.
            return Err(LLMError::invalid_request("there is no user message"));
        };

        let images = question.content.images().count();
        let tools = request.tools.map_or(0, <[ToolDefinition]>::len);
        let answer = format!(
            "You said \"{}\" and sent {images} image(s). {tools} tool(s) were on offer.",
            question.text()
        );

        // Report usage when you know it: budgets, cost and the run record
        // are computed from what the client reports.
        let usage = Usage {
            input_tokens: 12,
            output_tokens: 18,
            ..Usage::default()
        };
        Ok(LLMClientResponse::new(answer, StopReason::EndTurn).with_usage(usage))
    }

    // `send_streaming_request` has a default that calls `send_request` and
    // hands the whole answer over as one piece. Override it when your model
    // can stream.

    fn provider_name(&self) -> &'static str {
        "describing"
    }
}

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    let runtime = ActonAI::builder()
        .app_name("custom-client-example")
        // The configuration describes everything around the client: the
        // model name that usage and records show, rate limits, retries, the
        // circuit breaker, failover.
        .provider_client(
            "mine",
            ProviderConfig::custom("describing-1"),
            Arc::new(DescribingClient),
        )
        .launch()
        .await?;

    // Text alone.
    let response = runtime.prompt("Hello there").collect().await?;
    println!("{}", response.text);

    // Text with an image. `Image::from_file("chart.png")?` reads one from
    // disk; an address works too.
    let response = runtime
        .prompt("What does this show?")
        .image(Image::from_url("https://example.com/chart.png"))
        .collect()
        .await?;
    println!("{}", response.text);
    println!(
        "{} input and {} output tokens, as the client reported them",
        response.usage.input_tokens, response.usage.output_tokens
    );

    runtime.shutdown().await?;
    Ok(())
}
