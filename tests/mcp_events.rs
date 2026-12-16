//! Exercise the public builder, actor supervision and real stdio framing.
#![cfg(unix)]

use acton_ai::prelude::{
    ActonAI, EventMode, EventSubscription, EventUpdate, McpEvent, McpServerConfig, WebhookConfig,
};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::{sync::mpsc, time::timeout};

const LIMIT: Duration = Duration::from_secs(10);

// No network, model, or installed MCP server. The child rejects legacy
// initialization and refuses tools/list unless it advertised the capability.
const SERVER: &str = r#"
set -eu
while IFS= read -r line; do
    id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
    case "$line" in
        *'"method":"server/discover"'*)
            result='{"resultType":"complete","supportedVersions":["2026-07-28"],"ttlMs":0,"cacheScope":"private","capabilities":{"extensions":{"io.modelcontextprotocol/events":{}}'
            if [ "$TOOLS" = yes ]; then result="$result,"'"tools":{}'; fi
            result="$result}}"
            ;;
        *'"method":"events/list"'*)
            result='{"resultType":"complete","events":[{"name":"issue.opened","delivery":["poll","push","webhook"],"inputSchema":{"type":"object"},"payloadSchema":{"type":"object"}}]}'
            ;;
        *'"method":"events/subscribe"'*)
            case "$line" in *'"secret":"whsec_'*) echo subscribed >> "$LOG";; *) exit 12;; esac
            result='{"resultType":"complete","id":"sub_1","refreshBefore":"2099-01-01T00:00:00Z","truncated":true,"cursor":"gap"}'
            ;;
        *'"method":"events/unsubscribe"'*)
            case "$line" in *'"secret"'*) exit 13;; esac
            echo unsubscribed >> "$LOG"
            result='{"resultType":"complete"}'
            ;;
        *'"method":"events/poll"'*)
            result='{"resultType":"complete","events":[{"name":"issue.opened","eventId":"a","timestamp":"2026-12-16T01:02:03Z","data":{"issue":123}}],"cursor":"first","truncated":false,"hasMore":false,"nextPollMs":60000}'
            ;;
        *'"method":"events/stream"'*)
            printf '{"jsonrpc":"2.0","method":"notifications/events/active","params":{"heartbeatMs":30000,"cursor":"first","_meta":{"io.modelcontextprotocol/subscriptionId":%s}}}\n' "$id"
            case "$line" in
                *'"cursor":"resume-here"'*) event="resumed" ;;
                *) event="initial" ;;
            esac
            printf '{"jsonrpc":"2.0","method":"notifications/events/event","params":{"name":"issue.opened","eventId":"%s","timestamp":"2026-12-16T01:02:03Z","data":{"issue":321},"cursor":"resume-here","_meta":{"io.modelcontextprotocol/subscriptionId":%s}}}\n' "$event" "$id"
            continue
            ;;
        *'"method":"tools/list"'*)
            [ "$TOOLS" = yes ] || exit 10
            if [ "$FAIL_TOOLS" = yes ]; then
                printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32603,"message":"failed"}}\n' "$id"
                continue
            fi
            result='{"resultType":"complete","tools":[{"name":"echo","inputSchema":{"type":"object"}}]}'
            ;;
        *'"method":"tools/call"'*)
            case "$line" in *'"disconnect":true'*) exit 0;; esac
            result='{"resultType":"complete","content":[{"type":"text","text":"working"}]}'
            ;;
        *'"method":"notifications/cancelled"'*) exit 0 ;;
        *) exit 11 ;;
    esac
    printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$result"
done
"#;

async fn launch(mode: EventMode, tools: bool) -> (ActonAI, mpsc::UnboundedReceiver<McpEvent>) {
    let server = McpServerConfig::stdio("sh")
        .with_args(["-c", SERVER])
        .with_env_var("TOOLS", if tools { "yes" } else { "no" })
        .with_env_var("FAIL_TOOLS", "no")
        .with_event(
            "issues",
            EventSubscription::new("issue.opened").with_mode(mode),
        );
    let (tx, rx) = mpsc::unbounded_channel();
    let ai = ActonAI::builder()
        .app_name("test-mcp-events")
        .ollama("offline")
        .with_mcp_server("tracker", server)
        .on_mcp_event(move |event| {
            let _ = tx.send(event);
        })
        .launch();
    (timeout(LIMIT, ai).await.unwrap().unwrap(), rx)
}

async fn occurrence(rx: &mut mpsc::UnboundedReceiver<McpEvent>, id: &str) -> Value {
    let update = timeout(LIMIT, rx.recv()).await.unwrap().unwrap();
    assert_eq!(update.server, "tracker");
    assert_eq!(update.subscription, "issues");
    assert_eq!(update.name, "issue.opened");
    let EventUpdate::Occurrence(event) = update.update else {
        panic!("unexpected update {update:?}");
    };
    assert_eq!(event.event_id, id);
    Value::Object(event.data)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn event_only_server_skips_tool_discovery_and_preserves_initial_poll() {
    let (ai, mut rx) = launch(EventMode::Poll, false).await;
    assert!(ai.mcp().unwrap().is_empty());
    assert_eq!(occurrence(&mut rx, "a").await, json!({"issue":123}));
    timeout(LIMIT, ai.shutdown()).await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn webhook_is_removed_on_shutdown_and_on_late_launch_failure() {
    for fail_tools in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("subscriptions");
        let listen = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let hook = WebhookConfig {
            url: "https://hooks.example.org/issues".to_string(),
            listen,
            ttl_ms: None,
        };
        let server = McpServerConfig::stdio("sh")
            .with_args(["-c", SERVER])
            .with_env_var("TOOLS", "yes")
            .with_env_var("LOG", log.to_str().unwrap())
            .with_env_var("FAIL_TOOLS", if fail_tools { "yes" } else { "no" })
            .with_event(
                "issues",
                EventSubscription::new("issue.opened").with_webhook(hook),
            );
        let (tx, mut rx) = mpsc::unbounded_channel();
        let launch = ActonAI::builder()
            .app_name("test-webhook-shutdown")
            .ollama("offline")
            .with_mcp_server("tracker", server)
            .on_mcp_event(move |event| {
                let _ = tx.send(event.update);
            })
            .launch();
        let result = timeout(LIMIT, launch).await.unwrap();
        if fail_tools {
            assert!(result.is_err());
        } else {
            let ai = result.unwrap();
            assert_eq!(
                timeout(LIMIT, rx.recv()).await.unwrap(),
                Some(EventUpdate::Gap)
            );
            timeout(LIMIT, ai.shutdown()).await.unwrap().unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "subscribed\nunsubscribed\n"
        );
        assert!(std::net::TcpListener::bind(listen).is_ok());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_and_push_share_a_peer_and_reconnect_at_the_accepted_cursor() {
    let (ai, mut rx) = launch(EventMode::Push, true).await;
    assert_eq!(occurrence(&mut rx, "initial").await, json!({"issue":321}));
    let tool = ai
        .mcp()
        .unwrap()
        .get_executor("mcp__tracker__echo")
        .unwrap();
    assert_eq!(tool.execute(json!({})).await.unwrap(), json!("working"));
    assert!(timeout(LIMIT, tool.execute(json!({"disconnect":true})))
        .await
        .unwrap()
        .is_err());
    // The tool call and stream both observe EOF. Either can trigger the restart.
    let next = timeout(LIMIT, rx.recv()).await.unwrap().unwrap();
    match next.update {
        EventUpdate::Error {
            retryable: true, ..
        } => {
            assert_eq!(occurrence(&mut rx, "resumed").await, json!({"issue":321}));
        }
        EventUpdate::Occurrence(event) => assert_eq!(event.event_id, "resumed"),
        other => panic!("unexpected update {other:?}"),
    }
    assert_eq!(tool.execute(json!({})).await.unwrap(), json!("working"));
    timeout(LIMIT, ai.shutdown()).await.unwrap().unwrap();
}
