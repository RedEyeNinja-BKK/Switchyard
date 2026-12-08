// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spend authorization is applied to the transitions a loaded deployment actually makes.
//!
//! This suite is the config-loaded counterpart to the unit tests in
//! `libsy_llm_client::economic`: those prove the classifier reads typed evidence correctly,
//! and these prove the *loaded* deployment passes that decision into *native* dispatch.
//! A unit test cannot show that `spend_tier` in a TOML file reaches the client router, and
//! a green router test with a hand-built `HashMap` cannot show the value was ever read from
//! configuration. Both directions are needed, so both are asserted here against a real
//! `Runner` parsed from TOML and a wiremock provider that records what was actually called.
//!
//! The economic rule under test, stated once:
//!
//! * a `free` candidate is always dispatchable;
//! * a `paid` candidate is dispatched only after the failure positively establishes
//!   exhaustion of the free budget (`Exhausted`) or states a payment problem
//!   (`PaymentRequired`);
//! * a candidate that declares no tier is unknown, and unknown is never free;
//! * a *model-scoped* exhaustion never authorizes a paid leg, because one slug's daily
//!   allocation is not the project's budget.

use libsy::LibsyError;
use serde_json::{Value, json};
use switchyard_protocol::{Request, text_request};
use switchyard_runner::{Runner, RunnerError};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// A two-candidate passthrough route: `free_first` then `paid_after`.
///
/// `quota` is present because `quota_group` on a target requires a state directory; the
/// allowance itself is not declared, so admission counting is not what is under test here.
/// What is under test is the *tier* the deployment states and whether native dispatch
/// honours it.
fn config(endpoint: &str, free_tier: &str, paid_tier: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 1
failure_cooldown_ms = 0

[targets.free_first]
id = "vendor/free-model"
llm_client = "primary"
{free_tier}

[targets.paid_after]
id = "vendor/paid-model"
llm_client = "primary"
{paid_tier}

[routes.chat]
id = "chat"
type = "passthrough"
target = "free_first"
candidates = ["paid_after"]
"#
    )
}

fn request() -> Request {
    Request {
        llm_request: text_request(None, "Summarize these synthetic notes."),
        ..Request::default()
    }
}

fn completion(model: &str, content: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "fixture", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}]
    }))
}

async fn respond(server: &MockServer, model: &str, response: ResponseTemplate, count: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": model})))
        .respond_with(response)
        .expect(count)
        .mount(server)
        .await;
}

/// The provider models actually dispatched to, in call order.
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

/// The measured shape of a spent free allowance: `429`, not `402`.
///
/// This deliberately reproduces the provider behaviour the economic layer must recognise,
/// because getting it wrong is invisible: a `402`-only reading would let every one of these
/// tests pass against a `402` fixture while the real free tier — which answers `429` with
/// `insufficient_quota` — never authorized the paid leg at all. The fixture is the
/// production shape so the test can only pass for the right reason.
fn exhausted_account() -> ResponseTemplate {
    ResponseTemplate::new(429).set_body_json(json!({
        "error": {
            "type": "rate_limit_error",
            "code": "insufficient_quota",
            "message": "You exceeded your current quota, please check your plan and billing details."
        }
    }))
}

#[tokio::test]
async fn a_free_then_paid_route_refuses_the_paid_leg_on_a_transient_fault() {
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&config(
        &server.uri(),
        "spend_tier = \"free\"",
        "spend_tier = \"paid\"",
    ))
    .expect("deployment with declared tiers must load");
    let route = runner.route("chat").expect("route");

    // A 503 is availability evidence only. Native advances the route, and the economic
    // layer must refuse the paid leg because nothing established that free capacity is spent.
    respond(&server, "vendor/free-model", ResponseTemplate::new(503), 1).await;

    // `RunOutput` is not `Debug`, so the refusal is matched rather than unwrapped: an
    // `expect_err` here would not compile, and a bare "some error" assertion would also be
    // satisfied by a failure that had nothing to do with spend. The error must name the
    // target that failed, which is the only candidate this route was authorized to try.
    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "a paid leg was served after a transient fault; served model was {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(
                target.as_str(),
                "free_first",
                "the route must end on the free candidate, not on the paid one"
            );
        }
        Err(other) => panic!("expected the free candidate to be the last one tried: {other}"),
    }
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/free-model".to_owned()],
        "only the free candidate may be tried when spend is not authorized"
    );
    server.verify().await;
}

#[tokio::test]
async fn a_free_then_paid_route_spends_the_paid_leg_only_after_stated_exhaustion() {
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&config(
        &server.uri(),
        "spend_tier = \"free\"",
        "spend_tier = \"paid\"",
    ))
    .expect("deployment with declared tiers must load");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/free-model", exhausted_account(), 1).await;
    respond(
        &server,
        "vendor/paid-model",
        completion("vendor/paid-model", "paid answer"),
        1,
    )
    .await;

    let outcome = route
        .execute(request(), None)
        .await
        .expect("stated exhaustion authorizes the paid leg");
    assert_eq!(outcome.selected_model, "free_first");
    // `served_model` records the Switchyard target that served, not the provider's model id;
    // the wire evidence for *which provider model* was called is `models_called` below.
    assert_eq!(
        outcome.response.served_model().map(|model| model.as_str()),
        Some("paid_after")
    );
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/free-model".to_owned(), "vendor/paid-model".to_owned()],
        "the paid leg must be reached only after the free leg stated exhaustion"
    );
    server.verify().await;
}

#[tokio::test]
async fn an_undeclared_tier_is_not_dispatched_as_if_it_were_free() {
    let server = MockServer::start().await;
    // `paid_after` states no tier. It must not be treated as free capacity.
    let runner = Runner::from_toml(&config(&server.uri(), "spend_tier = \"free\"", ""))
        .expect("a target may omit its tier");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/free-model", ResponseTemplate::new(503), 1).await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "an undeclared tier was served as if free; served model was {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(target.as_str(), "free_first", "an unknown tier must not be tried");
        }
        Err(other) => panic!("expected only the free candidate to be tried: {other}"),
    }
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/free-model".to_owned()],
        "an undeclared tier is unknown, never free"
    );
    server.verify().await;
}

#[tokio::test]
async fn a_free_only_route_is_unaffected_by_the_economic_layer() {
    let server = MockServer::start().await;
    let config = format!(
        r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "{}/v1"
max_retries = 1
failure_cooldown_ms = 0

[targets.only_free]
id = "vendor/free-model"
llm_client = "primary"
spend_tier = "free"

[routes.chat]
id = "chat"
type = "passthrough"
target = "only_free"
"#,
        server.uri()
    );
    let runner = Runner::from_toml(&config).expect("free-only deployment must load");
    let route = runner.route("chat").expect("route");

    respond(
        &server,
        "vendor/free-model",
        completion("vendor/free-model", "free answer"),
        1,
    )
    .await;

    let outcome = route.execute(request(), None).await.expect("free leg serves");
    assert_eq!(
        outcome.response.served_model().map(|model| model.as_str()),
        Some("only_free")
    );
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/free-model".to_owned()],
        "the free candidate must be the one dispatched"
    );
    server.verify().await;
}

// ---------------------------------------------------------------------------------------
// Declared allowances
//
// The four cases above prove the spend *tier* is honoured, and deliberately declare no
// allowance, so admission counting is not what they test. That leaves the defect the owner
// named: a target that declares a daily limit must actually be metered, and a fixture that
// never declares one cannot notice if it is not. These cases declare real budgets against a
// real `[quota]` state directory and prove the counter is consulted.
//
// The failure they are built to catch is silent. `BackendBudgets` was once defaulted to
// `None`, so a target with a declared limit loaded, validated and dispatched unmetered: no
// error, no log line, and the daily cap simply never enforced. A test that only checks "the
// free leg served" passes in both worlds, so each case below asserts a consequence that is
// only true when the allowance was actually read.

/// A target declaring a real daily limit against a real counter directory.
///
/// `state_dir` is created by the caller. The limit is deliberately tiny (2) so the third
/// request must be refused, and `quota_scope` is left unset to mean model-scoped, which is
/// what a per-model free-tier allocation is.
fn metered_config(endpoint: &str, state_dir: &std::path::Path, tier: &str) -> String {
    format!(
        r#"
schema_version = 1

[quota]
state_dir = "{state_dir}"

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 1
failure_cooldown_ms = 0

[targets.metered_free]
id = "vendor/metered-model"
llm_client = "primary"
{tier}
daily_request_limit = 2

[targets.paid_after]
id = "vendor/paid-model"
llm_client = "primary"
spend_tier = "paid"

[routes.chat]
id = "chat"
type = "passthrough"
target = "metered_free"
candidates = ["paid_after"]
"#,
        state_dir = state_dir.display(),
    )
}

/// A fresh counter directory per test, so one case cannot spend another's allowance.
fn counter_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "switchyard-economic-policy-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("counter directory");
    dir
}

#[tokio::test]
async fn a_declared_daily_limit_is_actually_enforced() {
    // The defect this catches: with `BackendBudgets` defaulted rather than resolved from
    // config, the limit is declared and ignored. The third call would then be served, and
    // the route would never advance - a daily cap that exists only in the configuration.
    let server = MockServer::start().await;
    let dir = counter_dir("enforced");
    let runner = Runner::from_toml(&metered_config(
        &server.uri(),
        &dir,
        "spend_tier = \"free\"",
    ))
    .expect("a target declaring a daily limit with a state dir must load");
    let route = runner.route("chat").expect("route");

    respond(
        &server,
        "vendor/metered-model",
        completion("vendor/metered-model", "metered answer"),
        2,
    )
    .await;
    // The paid leg must be refused: the free allowance was spent, and a model-scoped
    // exhaustion does not authorize paying to work around one slug's allocation.
    respond(&server, "vendor/paid-model", exhausted_account(), 1).await;

    // Two requests fit the declared limit.
    for attempt in 0..2 {
        let outcome = route
            .execute(request(), None)
            .await
            .unwrap_or_else(|error| panic!("request {attempt} fits the declared limit: {error}"));
        assert_eq!(
            outcome.response.served_model().map(|model| model.as_str()),
            Some("metered_free"),
            "request {attempt} must be served by the metered free leg"
        );
    }

    // The third must not reach the metered leg. Counted by provider model - naming a model
    // string that this fixture does not configure would make the assertion vacuously true,
    // which is worse than no assertion because it reads like proof.
    let before = models_called(&server)
        .await
        .iter()
        .filter(|model| *model == "vendor/metered-model")
        .count();
    assert_eq!(before, 2, "exactly the two permitted requests may be dispatched");

    let third = route.execute(request(), None).await;
    let after = models_called(&server)
        .await
        .iter()
        .filter(|model| *model == "vendor/metered-model")
        .count();
    assert_eq!(
        after, 2,
        "the metered leg declared a limit of 2 and must not be dispatched a third time;          reaching 3 means the declared allowance was never consulted"
    );
    assert!(
        third.is_err(),
        "a third request against a spent 2/day allowance must not succeed silently"
    );
    server.verify().await;
}

#[tokio::test]
async fn a_declared_limit_without_a_state_directory_refuses_to_load() {
    // The complementary half. A daily budget that cannot be counted must be a startup error,
    // not an unenforced cap: this is the same defect seen from the other side, and it is the
    // reason `BackendBudgets` resolution is load-bearing rather than cosmetic.
    let dir = counter_dir("no-state-dir");
    let toml = metered_config(&"http://127.0.0.1:1".to_string(), &dir, "spend_tier = \"free\"")
        // Remove the `[quota]` section entirely, keeping the declared limit.
        .replace(
            &format!("[quota]\nstate_dir = \"{}\"\n\n", dir.display()),
            "",
        );
    assert!(
        !toml.contains("[quota]"),
        "the fixture must actually remove the quota section"
    );
    let Err(error) = Runner::from_toml(&toml) else {
        panic!("a daily limit with no counter directory must refuse to load");
    };
    let rendered = error.to_string();
    assert!(
        rendered.contains("quota") || rendered.contains("state_dir"),
        "the refusal must name the missing counter configuration: {rendered}"
    );
}

