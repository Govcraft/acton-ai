//! What an application says of its tools, as the model is sent it: true of
//! the tools that the request offers.

mod mock_llm;

use acton_ai::conversation::ToolPrompt;
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};

#[tokio::test]
async fn a_request_is_told_of_the_tools_it_offers() {
    let words = ToolPrompt::new("You are the assistant of a shop.")
        .tools_in("/work/shop")
        .when(["bash"], "Commands are shown to the person.");
    let system = format!("Be brief.\n\n{}\n\nThe shop sells tea.", words.whole());
    for (tools, is_whole) in [
        (&["read_file", "write_file", "edit_file", "bash"][..], true),
        (&["read_file", "calculate"], false),
    ] {
        let server = MockServer::start(vec![Round::text("ok")]).await;
        let provider = ProviderConfig::openai_compatible(server.base_url(), "mock-model");
        let ai = ActonAI::builder()
            .app_name("tool-prompt")
            .provider(provider)
            .with_builtin_tools(tools)
            .tool_prompt(words.clone())
            .launch()
            .await
            .expect("a runtime");
        let chat = ai.conversation().system(system.as_str()).build().await;
        chat.send("hello").await.expect("an answer");

        let requests = server.requests();
        let sent = requests[0]["messages"][0]["content"]
            .as_str()
            .expect("text");
        if is_whole {
            assert_eq!(sent, system);
        } else {
            assert!(
                sent.starts_with("Be brief.\n\nYou are the assistant"),
                "{sent}"
            );
            assert!(sent.ends_with("\n\nThe shop sells tea."), "{sent}");
            assert!(
                sent.contains("You can't change files or run commands."),
                "{sent}"
            );
            assert!(!sent.contains("Commands are shown"), "{sent}");
        }
        ai.shutdown().await.expect("shutdown");
    }
}
