// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-target capability gate covers every name a route can physically dispatch to.
//!
//! The gate reads a map keyed by target name. A name absent from that map is treated as a
//! target that declared nothing — which is correct for a text request and admits it. That
//! default is only safe if the map is complete: a dispatched target that is missing from it
//! silently opts out of the modality protection the deployment declared for it.
//!
//! Three name sets were incomplete: eligibility alternatives (dispatched like any candidate),
//! terminal-tier members (reached by escalation), and the judge/coordinator targets a
//! routing-time call reaches. These cases fix the *observable consequence* — the wrong
//! upstream request is never made — rather than the map's internal shape.

use serde_json::{Value, json};
use switchyard_protocol::{
    ContentBlock, ImageSource, Message, Request, Role, text_request,
};
use switchyard_runner::{Runner, require_target_labels};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn counter_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "switchyard-capability-gate-{name}-{}",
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
/// Both spellings are supplied deliberately. The decoded request is what
/// `unsupported_content` reads; the preserved body is what `unsupported_preserved_content`
/// and the media/carrier scan read. A fixture that filled only one of them would pass for
/// the wrong reason once either reader changed.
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

fn text_only_target(name: &str, id: &str) -> String {
    format!(
        "[targets.{name}]\nid = {id:?}\nllm_client = \"primary\"\n\
         vision = false\ntool_calling = false\nvideo = false\n"
    )
}

fn vision_target(name: &str, id: &str) -> String {
    format!(
        "[targets.{name}]\nid = {id:?}\nllm_client = \"primary\"\n\
         vision = true\ntool_calling = false\nvideo = false\n"
    )
}

/// An eligibility alternative that cannot accept the request must not be dispatched to.
///
/// The alternative is never named in the algorithm: it is reached only through
/// `target_alternatives` when the request requires the labels it carries. Its capability
/// declaration therefore has to come from the alternative map, not from the algorithm, or the
/// candidate filter finds no entry for it, reads that as "declared nothing" and admits the
/// image. The assertion is on the recorded upstream models, so a dispatch to the text-only
/// peer fails the case even if its response would have been usable.
#[tokio::test]
async fn an_eligibility_alternative_cannot_bypass_the_modality_gate() {
    let server = MockServer::start().await;
    let source = format!(
        r#"
schema_version = 1
[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
failure_cooldown_ms = 0
{seeing}
[targets.approved_blind]
id = "vendor/approved-blind"
llm_client = "primary"
labels = ["private"]
vision = false
tool_calling = false
video = false
[routes.chat]
id = "chat"
type = "passthrough"
target = "seeing"
[routes.chat.eligibility]
scope = "request"
[routes.chat.eligibility.target_alternatives]
seeing = ["approved_blind"]
"#,
        endpoint = server.uri(),
        seeing = vision_target("seeing", "vendor/seeing"),
    );

    // Both the standard target and the alternative answer text. The alternative's mock is
    // mounted deliberately: without it, "nothing was called" could mean the gate worked or the
    // fixture had no responder. With it, the only reason `approved_blind` goes uncalled is the
    // capability gate.
    for model in ["vendor/seeing", "vendor/approved-blind"] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({"model": model})))
            .respond_with(completion(model, "an answer"))
            .mount(&server)
            .await;
    }

    let runner = Runner::from_toml(&source).expect("route loads");
    let route = runner.route("chat").expect("route");

    // The requirement selects `approved_blind` for the `seeing` port. That target is text-only,
    // so an image request must not reach it: the port has no member that can accept one.
    let mut request = image_request();
    require_target_labels(&mut request, ["private"]).expect("labels apply");
    let outcome = route.execute(request, None).await;

    assert!(
        outcome.is_err(),
        "the only bound target for an image request cannot accept an image, so the request \
         must fail rather than be dispatched to it"
    );
    let called = models_called(&server).await;
    assert!(
        called.is_empty(),
        "a text-only eligibility alternative must be filtered before dispatch, not after; \
         observed upstream calls: {called:?}"
    );
}

/// A terminal-tier member that cannot accept the request must not be dispatched to.
///
/// The primary is vision-capable and fails with 503, so the terminal tier is genuinely entered
/// on capacity evidence. The tier's only member is text-only. A tier reached by escalation must
/// apply the same per-target gate as the primary pool, or the escalation path becomes the way an
/// image request reaches a target that cannot read one.
///
/// The terminal leg answering 200 on TEXT is what makes this a real test: a fixture that only
/// asserted "no image request reached it" would also pass if the tier were never entered at all.
#[tokio::test]
async fn a_terminal_tier_member_cannot_bypass_the_modality_gate() {
    let server = MockServer::start().await;
    let state = counter_dir("terminal-tier");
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
{seeing}
{terminal}
[routes.chat]
id = "chat"
type = "passthrough"
target = "seeing"
terminal_fallback = ["blind_terminal"]
terminal_policy = "capacity"
"#,
        endpoint = server.uri(),
        state_dir = state.display(),
        seeing = vision_target("seeing", "vendor/seeing"),
        terminal = text_only_target("blind_terminal", "vendor/blind-terminal"),
    );

    // The primary is capacity-refused, so the tier is entered on real evidence.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "vendor/seeing"})))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;
    // The terminal leg would answer any request it received, including an image one.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "vendor/blind-terminal"})))
        .respond_with(completion("vendor/blind-terminal", "a terminal answer"))
        .mount(&server)
        .await;

    let runner = Runner::from_toml(&source).expect("route loads");
    let route = runner.route("chat").expect("route");

    let outcome = route.execute(image_request(), None).await;
    assert!(
        outcome.is_err(),
        "the terminal leg cannot accept an image, so the request must fail rather than be \
         escalated into a target that will refuse it"
    );
    let called = models_called(&server).await;
    assert_eq!(
        called,
        vec!["vendor/seeing".to_owned()],
        "the text-only terminal leg must be filtered before dispatch while the vision-capable \
         primary is still attempted; observed upstream calls: {called:?}"
    );
}

/// The routing-time path applies the same gate as the completion path.
///
/// The routing-time lane carries the classifier (`Category::Judge`) alongside the candidate
/// pools, so this asserts on a target that is only ever reached to *decide*: an `llm_classifier`
/// route whose judge cannot read images must not be handed one, even though its strong and weak
/// candidates can. The judge is in the algorithm's callable set, so a gate that only covered the
/// completion walk would still admit it here - the failure this pins is the judge call itself.
#[tokio::test]
async fn a_routing_time_call_applies_the_same_capability_gate() {
    let server = MockServer::start().await;
    let source = format!(
        r#"
schema_version = 1
[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
failure_cooldown_ms = 0
{judge}
{seeing}
{seeing2}
[routes.chat]
id = "chat"
type = "llm_classifier"
classifier_target = "blind_judge"
strong_target = "seeing"
weak_target = "seeing2"
base_threshold = 0.5
classify_trigger = "every_request"
"#,
        endpoint = server.uri(),
        judge = text_only_target("blind_judge", "vendor/blind-judge"),
        seeing = vision_target("seeing", "vendor/seeing"),
        seeing2 = vision_target("seeing2", "vendor/seeing-2"),
    );

    // Every target answers, including the judge. A judge call is therefore distinguishable only
    // by whether it was made at all.
    for model in ["vendor/blind-judge", "vendor/seeing", "vendor/seeing-2"] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({"model": model})))
            .respond_with(completion(model, "an answer"))
            .mount(&server)
            .await;
    }

    let runner = Runner::from_toml(&source).expect("route loads");
    let route = runner.route("chat").expect("route");

    let outcome = route.decide(image_request()).await;
    // `fail_open` recovers from a judge that was *called and failed*; it does not cover a
    // judge lane with no candidate left. The judge probe refuses an empty category before any
    // fail-open path is reachable, so the filtered lane fails closed. That is the correct
    // direction for this gate: falling back to the capable tier would serve the request, but
    // the routing promise is that the request is judged before it is routed, and a routing
    // decision made without consulting anyone is not one this route can claim.
    assert!(
        outcome.is_err(),
        "a judge lane with no target able to read the request must fail closed, not route \
         on an unjudged request"
    );
    let called = models_called(&server).await;
    assert!(
        called.iter().all(|model| model != "vendor/blind-judge"),
        "the routing path must not reach a judge declared unable to accept the request; \
         observed upstream calls: {called:?}"
    );
}
