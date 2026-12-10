// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The terminal-escalation claim is made about the pool this request could actually use.
//!
//! `terminal_authorization` asks the boundary policy one question: is the primary pool
//! provably unable to serve THIS request, so a paid leg may be bought? Its own documentation
//! says `capable` is "the primary models this request could be dispatched to at all", and
//! that an empty capable set refuses the claim by construction.
//!
//! The execution path narrowed the lane before dispatch and then handed the authorization
//! step the UN-narrowed lane. A primary target excluded by the per-target gate was therefore
//! still counted as a member of the pool, and its absence from the attempt record read as a
//! gap in coverage rather than as the gate's own decision. Two failures follow:
//!
//! * an image request whose only vision-capable primary could not be reached was judged
//!   against a pool that included text-only members it could never have used, so the
//!   coverage arithmetic was done over the wrong set; and
//! * a pool consisting entirely of targets the request cannot reach was not empty, so the
//!   "nothing could serve this even with unlimited capacity" refusal never fired and the
//!   route escalated to buy a paid leg for a request the free pool had never had a chance
//!   at.
//!
//! These cases fix the observable consequence: whether the paid leg is called at all.

use serde_json::{Value, json};
use switchyard_protocol::{ContentBlock, ImageSource, Message, Request, Role, text_request};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn counter_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "switchyard-terminal-scope-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("counter directory");
    dir
}

fn completion(model: &str, content: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "fixture", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}]
    }))
}

/// A request carrying an inline image, so `vision = false` on a target refuses it.
///
/// Both spellings are supplied deliberately, for the same reason as the sibling gate suite:
/// the decoded request drives `unsupported_content`, the preserved body drives the media and
/// carrier scan. Filling only one would let the case pass for the wrong reason.
fn image_request() -> Request {
    let mut request = Request {
        llm_request: text_request(None, "Describe this screenshot."),
        ..Request::default()
    };
    request.llm_request.messages = vec![Message::new(
        Role::User,
        vec![
            ContentBlock::Text {
                text: "Describe this screenshot.".into(),
            },
            ContentBlock::Image {
                source: ImageSource::Base64 {
                    media_type: Some("image/png".into()),
                    data: "iVBORw0KGgo=".into(),
                },
            },
        ],
    )];
    request.raw_request = Some(json!({
        "model": "chat",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this screenshot."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ]
        }]
    }));
    request
}

async fn models_called(server: &MockServer) -> Vec<String> {
    server
        .received_requests()
        .await
        .expect("recorded requests")
        .iter()
        .map(|request| {
            let body: Value = serde_json::from_slice(&request.body).expect("provider JSON");
            body["model"].as_str().expect("provider model").to_owned()
        })
        .collect()
}

/// A text-only primary must not lend its exhaustion to an image request.
///
/// The primary pool declares one target. It cannot read an image, so the gate removes it and
/// the primary walk has no candidate at all. The boundary policy is `capacity`, whose whole
/// premise is that the legs it judges were *tried and failed*: a leg the gate withheld for
/// this request is not evidence about the pool's capacity for it.
///
/// The terminal leg answers any request it receives, including an image one, so a route that
/// escalates on the gate's own exclusion produces a successful call that should never have
/// been made. The assertion is on the paid leg's absence from the upstream record.
#[tokio::test]
async fn a_primary_target_the_gate_withheld_is_not_evidence_for_escalation() {
    let server = MockServer::start().await;
    let state = counter_dir("withheld-primary");
    let source = format!(
        r#"
schema_version = 1
[quota]
state_dir = "{state_dir}"
[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
failure_cooldown_ms = 0
[targets.blind_primary]
id = "vendor/blind-primary"
llm_client = "primary"
spend_tier = "free"
daily_request_limit = 5
vision = false
tool_calling = false
video = false
[targets.terminal_paid]
id = "vendor/terminal-model"
llm_client = "primary"
spend_tier = "paid"
quota_group = "terminal"
[routes.chat]
id = "chat"
type = "passthrough"
target = "blind_primary"
terminal_fallback = ["terminal_paid"]
terminal_policy = "capacity"
"#,
        endpoint = server.uri(),
        state_dir = state.display(),
    );

    // Both legs would answer an image request if one reached them. That is what makes the
    // absence of a call the only meaningful signal: a 200 from the paid leg is exactly the
    // outcome the gate exists to prevent.
    for model in ["vendor/blind-primary", "vendor/terminal-model"] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({"model": model})))
            .respond_with(completion(model, "an answer"))
            .mount(&server)
            .await;
    }

    let runner = Runner::from_toml(&source).expect("route loads");
    let route = runner.route("chat").expect("route");

    let outcome = route.execute(image_request(), None).await;
    assert!(
        outcome.is_err(),
        "the only primary target cannot read an image, so nothing was dispatched and the \
         pool is not provably exhausted — the request must fail rather than buy a paid leg"
    );
    let called = models_called(&server).await;
    assert_eq!(
        called,
        Vec::<String>::new(),
        "neither the text-only primary nor the paid terminal leg may be called for an image \
         request; observed upstream calls: {called:?}"
    );
}

/// The same gate, on the completion path's plain object form.
///
/// A `vision = true` primary exists so the image request is servable and the case cannot pass
/// merely by refusing everything. The primary is capacity-refused, which is real evidence, so
/// escalation is legitimate and the paid leg must answer. This is the control: it proves the
/// narrowing added for the case above did not make the boundary unreachable.
#[tokio::test]
async fn a_genuinely_failed_primary_still_authorizes_the_terminal_tier() {
    let server = MockServer::start().await;
    let state = counter_dir("failed-primary");
    let source = format!(
        r#"
schema_version = 1
[quota]
state_dir = "{state_dir}"
[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
failure_cooldown_ms = 0
[targets.seeing_primary]
id = "vendor/seeing"
llm_client = "primary"
spend_tier = "free"
daily_request_limit = 5
vision = true
tool_calling = false
video = false
[targets.terminal_paid]
id = "vendor/terminal-model"
llm_client = "primary"
spend_tier = "paid"
quota_group = "terminal"
[routes.chat]
id = "chat"
type = "passthrough"
target = "seeing_primary"
terminal_fallback = ["terminal_paid"]
terminal_policy = "capacity"
"#,
        endpoint = server.uri(),
        state_dir = state.display(),
    );

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "vendor/seeing"})))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "vendor/terminal-model"})))
        .respond_with(completion("vendor/terminal-model", "a terminal answer"))
        .mount(&server)
        .await;

    let runner = Runner::from_toml(&source).expect("route loads");
    let route = runner.route("chat").expect("route");

    let output = route
        .execute(image_request(), None)
        .await
        .expect("a capacity-refused primary authorizes the terminal tier");
    assert_eq!(output.selected_model, "terminal_paid");
    let called = models_called(&server).await;
    assert_eq!(
        called,
        vec!["vendor/seeing".to_owned(), "vendor/terminal-model".to_owned()],
        "the vision-capable primary is tried and fails, then the paid leg answers once; \
         observed upstream calls: {called:?}"
    );
}
