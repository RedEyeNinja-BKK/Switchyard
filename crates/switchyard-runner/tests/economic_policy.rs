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
# No retry: the cases using this fixture assert the exact sequence of provider models called,
# and a retried 503 would enter that sequence twice. Which leg is tried next is the question.
max_retries = 0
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
    let state_dir_display = state_dir.display();
    format!(
        r#"
schema_version = 1

[quota]
state_dir = "{state_dir_display}"

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
# No retry: the assertions below count the provider calls the economic gate authorized, and a
# retried attempt on a target that declares an allowance would appear as a second call to the
# same leg. Retry policy is not what this file tests.
max_retries = 0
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
    // exhaustion does not authorize paying to work around one slug's allocation. `expect(0)`
    // makes that a verified fact. It was `expect(1)`, which asserted the opposite of the
    // sentence above it and could only pass if the rule under test were broken.
    respond(&server, "vendor/paid-model", exhausted_account(), 0).await;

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

// ---------------------------------------------------------------------------------------------
// The terminal tier, loaded from TOML.
//
// Everything above is about *transitions inside one candidate walk*. A terminal tier is a
// different question asked at a different boundary: the primary walk has already finished and
// failed, and the route may enter a separate pool only when the primary pool's own attempt
// record proves it could not serve. The unit tests in `libsy_llm_client::economic` prove the
// decision table reads evidence correctly; these prove `Route::execute` actually consults it,
// enters the right lane on the right evidence, and — the case that matters most — preserves the
// primary error when it refuses.
// ---------------------------------------------------------------------------------------------

/// A route whose primary pool is one metered free target and whose terminal leg is a paid one.
///
/// `fallback` and `policy` are injected as literal TOML lines so one fixture can exercise the
/// flat and tiered declaration forms and each boundary policy without a second builder.
fn terminal_config(
    endpoint: &str,
    state_dir: &std::path::Path,
    policy: &str,
    fallback: &str,
) -> String {
    let state_dir_display = state_dir.display();
    // The terminal target exists only when the case declares a terminal leg. A target the route
    // never references is refused at load, so a builder that always emitted it would make
    // "drop the declaration to burn the counter" unloadable -- which is how the allowance-burn
    // helper failed, not for anything the case was measuring.
    let terminal_target = if fallback.trim() == "[]" {
        ""
    } else {
        r#"
[targets.terminal_paid]
id = "vendor/terminal-model"
llm_client = "primary"
spend_tier = "paid"
# Its own budget identity. The daily ledger is keyed by (quota group, counter model), and
# `quota_scope` defaults to account, so a paid leg left on the free leg's group would inherit
# the free leg's account-wide counter: the escalation gate would spend that counter, authorize
# this leg, and then dispatch would refuse it on the same spent counter. A paid provider grants
# no daily request allowance at all, so it must not be joined to a free tier's budget.
quota_group = "terminal"
"#
    };
    format!(
        r#"
schema_version = 1

[quota]
state_dir = "{state_dir_display}"

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
# No retry, for the same reason as the metered fixture above.
max_retries = 0
failure_cooldown_ms = 0

[targets.primary_free]
id = "vendor/primary-model"
llm_client = "primary"
spend_tier = "free"
daily_request_limit = 2
{terminal_target}
[routes.chat]
id = "chat"
type = "passthrough"
target = "primary_free"
terminal_fallback = {fallback}
terminal_policy = "{policy}"
"#
    )
}

/// Drain the primary target's daily allowance to zero.
///
/// Driven through a **terminal-free** deployment on purpose. Burning the counter through the
/// fixture under test would cross the terminal boundary during setup: on the second call the
/// counter reaches zero, and with a terminal declared that call becomes authorized and the
/// assertion afterwards would be measuring the setup rather than the case.
///
/// The loop is bounded by the counter's own answer, not by a hard-coded count, so a change to
/// the reservation rules cannot silently leave the allowance unspent and turn the positive test
/// into a tautology.
async fn spend_primary_allowance(state_dir: &std::path::Path) {
    // A dead endpoint, deliberately not the `MockServer` the case asserts against. Wiremock
    // journals unmatched requests too, so burning the counter through the shared server would
    // put setup traffic into the recorded call order. Reservation happens before the request
    // leaves, so an unreachable provider still spends the budget.
    let source = terminal_config("http://127.0.0.1:1", state_dir, "allowance_only", "[]")
        .lines()
        .filter(|line| !line.starts_with("terminal_policy"))
        .collect::<Vec<_>>()
        .join("\n")
        // `terminal_fallback = []` is refused at load (it names no target), so drop the whole
        // declaration: this fixture exists only to spend the counter.
        .replace("terminal_fallback = []", "");
    assert!(
        !source.contains("terminal_"),
        "the burn fixture must declare no terminal leg"
    );
    let runner = Runner::from_toml(&source).expect("burn deployment must load");
    let route = runner.route("chat").expect("route");

    // No provider is mounted, so every attempt fails at transport after the reservation is
    // taken. A reservation is never refunded by design, which is what makes this faithful.
    for _ in 0..8 {
        let _ = route.execute(request(), None).await;
        let counters = std::fs::read_dir(state_dir)
            .expect("counter directory")
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_file());
        let mut spent = false;
        for entry in counters {
            let Ok(text) = std::fs::read_to_string(entry.path()) else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            if value.get("spent").and_then(Value::as_u64) == Some(2) {
                spent = true;
            }
        }
        if spent {
            return;
        }
    }
    panic!("the primary allowance was never spent; the fixture would test nothing");
}

#[tokio::test]
async fn a_terminal_tier_serves_once_the_primary_pool_is_proven_exhausted() {
    // The positive case the whole seam exists for. The primary target's daily counter is spent,
    // so the free pool is provably unable to serve, and the paid terminal leg may answer.
    let server = MockServer::start().await;
    let dir = counter_dir("terminal-serves");
    spend_primary_allowance(&dir).await;

    let runner = Runner::from_toml(&terminal_config(
        &server.uri(),
        &dir,
        "allowance_only",
        r#"["terminal_paid"]"#,
    ))
    .expect("deployment must load");
    let route = runner.route("chat").expect("route");

    // Only the terminal model answers. The primary is never even dispatched because its
    // counter is already at zero at admission time.
    respond(&server, "vendor/terminal-model", completion("terminal-model", "terminal answer"), 1)
        .await;

    let output = route
        .execute(request(), None)
        .await
        .expect("a proven-exhausted primary pool must let the terminal tier answer");
    assert_eq!(output.selected_model, "terminal_paid");
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/terminal-model".to_owned()],
        "the spent primary must not be dispatched and the terminal must answer exactly once"
    );
    server.verify().await;
}

#[tokio::test]
async fn a_refused_terminal_leg_returns_the_primary_error_not_a_terminal_one() {
    // The failure that matters most: when the evidence does not authorize the terminal leg, the
    // caller must see the failure the primary pool actually produced. Returning a terminal error
    // instead would report a call that was never made, and would hide a genuine primary failure
    // behind an unrelated one.
    let server = MockServer::start().await;
    let dir = counter_dir("terminal-refuses");

    let runner = Runner::from_toml(&terminal_config(
        &server.uri(),
        &dir,
        "allowance_only",
        r#"["terminal_paid"]"#,
    ))
    .expect("deployment must load");
    let route = runner.route("chat").expect("route");

    // A 503 is availability evidence, never allowance evidence. Under `allowance_only` the
    // terminal question is refused, so the primary error must surface.
    respond(&server, "vendor/primary-model", ResponseTemplate::new(503), 1).await;
    // The terminal model is mounted and must remain uncalled; `expect(0)` makes that a
    // verified fact rather than an absence.
    respond(&server, "vendor/terminal-model", completion("terminal-model", "must not serve"), 0)
        .await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "a 503 must not authorize a paid terminal leg; served {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(
                target.as_str(),
                "primary_free",
                "the error must name the primary target that actually failed"
            );
        }
        Err(other) => panic!("expected the primary candidate's own failure: {other}"),
    }
    server.verify().await;
}

#[tokio::test]
async fn an_allowance_only_route_with_no_declared_domains_still_reaches_its_terminal_tier() {
    // The defect this pins: resolving the primary counters only for *declared* domains builds
    // an empty map when a route declares none. Every `allowance_spent` answer is then `false`,
    // the strict policy can never be satisfied, and an `allowance_only` terminal tier loads
    // without error and silently never fires. The empty-domain form is the default and the one
    // a deployment that never grouped its targets actually uses, so this is the common case.
    let server = MockServer::start().await;
    let dir = counter_dir("terminal-empty-domains");
    spend_primary_allowance(&dir).await;

    let source = terminal_config(
        &server.uri(),
        &dir,
        "allowance_only",
        r#"["terminal_paid"]"#,
    );
    // Assert the DECLARATIONS, not the substring: `terminal_config` spells `allowance_only` and
    // its own comment says "domains", so `!source.contains("domains")` matched prose and could
    // never pass. A configuration key is `domains =` / `pool_groups =` at the start of a line.
    assert!(
        !source.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("domains =") || line.starts_with("pool_groups =")
        }),
        "the fixture must declare no allowance domains for this case to mean anything"
    );
    let runner = Runner::from_toml(&source).expect("deployment must load");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/terminal-model", completion("terminal-model", "served"), 1).await;

    let output = route.execute(request(), None).await.expect(
        "with no declared domains the capable set is one implicit domain, and a spent member \
         of it must authorize the terminal tier",
    );
    assert_eq!(output.selected_model, "terminal_paid");
    server.verify().await;
}

#[tokio::test]
async fn a_terminal_domain_naming_a_non_candidate_refuses_to_load() {
    // A declared domain is a claim about the primary pool. Naming a model the route does not
    // carry would widen the exhaustion claim beyond what the deployment stated, so it is a
    // load error rather than a silently ignored declaration.
    let dir = counter_dir("terminal-bad-domain");
    let toml = terminal_config(
        "http://127.0.0.1:1",
        &dir,
        "allowance_only",
        r#"["not_a_candidate"]"#,
    );
    let Err(error) = Runner::from_toml(&toml) else {
        panic!("a domain member outside the primary lane must refuse to load");
    };
    let rendered = error.to_string();
    assert!(
        rendered.contains("not_a_candidate"),
        "the refusal must name the offending member: {rendered}"
    );
}

#[tokio::test]
async fn a_route_without_a_terminal_tier_keeps_single_pool_semantics() {
    // Absence of the tier must remain native: the primary failure surfaces unchanged and no
    // second pool is consulted. This is the regression guard for every existing route.
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&config(
        &server.uri(),
        "spend_tier = \"free\"",
        "spend_tier = \"paid\"",
    ))
    .expect("deployment must load");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/free-model", ResponseTemplate::new(503), 1).await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "without a terminal tier a failed pool must not serve; served {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(target.as_str(), "free_first");
        }
        Err(other) => panic!("expected the free candidate's failure: {other}"),
    }
    server.verify().await;
}

/// A 503: availability evidence only. It is routable, so native walks on, but it states nothing
/// about money. Every case below uses it as the first failure deliberately - if a pool advances
/// through it, the advance was authorized by the *grant*, not by economic evidence.
fn unavailable() -> ResponseTemplate {
    ResponseTemplate::new(503)
}

/// Three mutually substitutable peers, all metered, each declaring its tier.
fn declared_pool(endpoint: &str, grant: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
# No retry: the assertions below state the exact call order, and a retried 503 would put the
# same leg in the list twice. Which peer is tried next is the question; how many times one peer
# is retried is not.
max_retries = 0
failure_cooldown_ms = 0

[targets.first]
id = "vendor/first-model"
llm_client = "primary"
spend_tier = "paid"

[targets.second]
id = "vendor/second-model"
llm_client = "primary"
spend_tier = "paid"

[targets.third]
id = "vendor/third-model"
llm_client = "primary"
spend_tier = "paid"

[routes.chat]
id = "chat"
type = "passthrough"
target = "first"
candidates = ["second", "third"]
{grant}
"#
    )
}

/// The same pool with no member declaring a tier - the shape the owner named.
fn undeclared_pool(endpoint: &str, grant: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "{endpoint}/v1"
# No retry: the assertions below state the exact call order, and a retried 503 would put the
# same leg in the list twice. Which peer is tried next is the question; how many times one peer
# is retried is not.
max_retries = 0
failure_cooldown_ms = 0

[targets.first]
id = "vendor/first-model"
llm_client = "primary"

[targets.second]
id = "vendor/second-model"
llm_client = "primary"

[targets.third]
id = "vendor/third-model"
llm_client = "primary"

[routes.chat]
id = "chat"
type = "passthrough"
target = "first"
candidates = ["second", "third"]
{grant}
"#
    )
}

// ---------------------------------------------------------------------------------------
// The positive case: an explicitly authorized paid pool advances through every leg
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn a_declared_paid_pool_advances_through_every_leg() {
    // Two failures, then the third peer answers. Without the grant the walk would stop on the
    // first unavailable peer and the caller would see a 503; with it, the deployment's own
    // statement that these three are peers is what carries the route to the leg that can serve.
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&declared_pool(
        &server.uri(),
        "paid_pool_authorized = true",
    ))
    .expect("a fully declared paid pool may carry the grant");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/first-model", unavailable(), 1).await;
    respond(&server, "vendor/second-model", unavailable(), 1).await;
    respond(
        &server,
        "vendor/third-model",
        completion("vendor/third-model", "third answer"),
        1,
    )
    .await;

    let output = route
        .execute(request(), None)
        .await
        .expect("an authorized paid pool must reach the peer that can serve");
    // `selected_model` is the candidate the algorithm opened with -- `selected_model_ids.first()`
    // -- so it is "first" even though a later peer answered. The leg that actually served is
    // `served_model`, which is what this assertion is about.
    assert_eq!(output.selected_model, "first");
    assert_eq!(
        output.response.served_model().map(|model| model.as_str()),
        Some("third"),
        "the route must end on the leg that actually answered"
    );
    assert_eq!(
        models_called(&server).await,
        vec![
            "vendor/first-model".to_owned(),
            "vendor/second-model".to_owned(),
            "vendor/third-model".to_owned(),
        ],
        "every peer of an authorized pool must be tried in declaration order"
    );
    server.verify().await;
}

#[tokio::test]
async fn an_undeclared_pool_advances_on_native_failover_without_authority() {
    // An undeclared pool is *unpriced*, not metered. Nobody stated that a request here costs
    // anything, so moving from one unpriced peer to the next introduces no spending claim and
    // native's own failover rule governs. No grant is involved and none is needed.
    //
    // This is the direction the live configuration depends on: it declares no `spend_tier` and
    // no `paid_pool_authorized` on any target while running twelve multi-leg routes, so an
    // all-undeclared pool that could not fail over would take failover down with it. The
    // contrast that carries the economic meaning is `declared_pool` (every peer `paid`), where
    // the absence of the grant *does* stop the walk -- see `declared_pool`'s cases below.
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&undeclared_pool(&server.uri(), ""))
        .expect("an undeclared pool loads; it simply carries no grant");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/first-model", unavailable(), 1).await;
    respond(
        &server,
        "vendor/second-model",
        completion("vendor/second-model", "second answer"),
        1,
    )
    .await;

    let output = route
        .execute(request(), None)
        .await
        .expect("an unpriced pool fails over on native's rule without any authority");
    assert_eq!(
        output.response.served_model().map(|model| model.as_str()),
        Some("second"),
        "the route must end on the peer that actually answered"
    );
    assert_eq!(
        models_called(&server).await,
        vec![
            "vendor/first-model".to_owned(),
            "vendor/second-model".to_owned(),
        ],
        "every unpriced peer is dispatchable; a 503 on the first must reach the second"
    );
    server.verify().await;
}

#[tokio::test]
async fn an_undeclared_pool_does_not_reach_a_paid_peer_without_authority() {
    // The boundary of the rule above. `Unknown` peers may follow one another, but a peer the
    // deployment declared `paid` is a purchase, and no failure on an unpriced leg establishes
    // authority to make it. The pool therefore advances through the unpriced leg and stops
    // there -- it does not skip past the paid peer to some later cheap one, and it does not
    // buy the paid one either.
    //
    // Without this case the rule above would be satisfied by a gate that simply never refused
    // anything, which is the failure mode the whole economic layer exists to prevent.
    let server = MockServer::start().await;
    let toml = undeclared_pool(&server.uri(), "").replace(
        "[targets.third]\nid = \"vendor/third-model\"\nllm_client = \"primary\"",
        "[targets.third]\nid = \"vendor/third-model\"\nllm_client = \"primary\"\nspend_tier = \"paid\"",
    );
    assert!(
        toml.contains("spend_tier = \"paid\""),
        "the fixture edit must have applied, or this test proves nothing"
    );
    let runner = Runner::from_toml(&toml).expect("a mixed pool loads");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/first-model", unavailable(), 1).await;
    respond(&server, "vendor/second-model", unavailable(), 1).await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "a paid peer was bought with no authority; served {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(
                target.as_str(),
                "second",
                "the route must stop on the last unpriced failure, not claim the paid peer ran"
            );
        }
        Err(other) => panic!("expected the second peer's failure: {other}"),
    }
    assert_eq!(
        models_called(&server).await,
        vec![
            "vendor/first-model".to_owned(),
            "vendor/second-model".to_owned(),
        ],
        "the paid peer must not be dispatched without paid authority"
    );
    server.verify().await;
}

#[tokio::test]
async fn an_absent_grant_is_not_authority_on_a_paid_pool() {
    // The third state of the same key. `paid_pool_authorized = true` advances a paid pool
    // (`a_declared_paid_pool_advances_through_every_leg`), `= false` refuses it
    // (`an_explicitly_false_grant_is_native_behaviour`), and this case covers the one that is
    // easiest to get wrong: omitted entirely. Absence must behave as a refusal, because a key a
    // deployment never wrote is not a statement that it consents to being billed.
    //
    // The pool is the declared one on purpose. On an unpriced pool the grant decides nothing --
    // no leg there is a purchase, so the walk advances either way -- and asserting a refusal
    // against that shape would be testing the wrong fixture.
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&declared_pool(&server.uri(), ""))
        .expect("a paid pool loads without the key; it simply carries no grant");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/first-model", unavailable(), 1).await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "an omitted grant authorized paid failover; served {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(
                target.as_str(),
                "first",
                "with no grant the route must end on the leg that actually failed"
            );
        }
        Err(other) => panic!("expected the first peer's failure: {other}"),
    }
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/first-model".to_owned()],
        "an omitted grant must not dispatch a second billed peer"
    );
    server.verify().await;
}

// ---------------------------------------------------------------------------------------
// The load-time refusal: a grant beside a free member is a contradiction
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn a_grant_beside_a_free_member_refuses_to_load() {
    // Free legs are already reachable. A grant over a pool containing one would let a metered
    // peer be bought before that pool's free allowance was tried at all, which is what free-first
    // and the free-exhaustion rule exist to prevent. The refusal must name the route and the
    // offending member: a silent weakening here changes when money is spent.
    let toml = r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
max_retries = 1
failure_cooldown_ms = 0

[targets.metered]
id = "vendor/metered-model"
llm_client = "primary"
spend_tier = "paid"

[targets.cheaper]
id = "vendor/free-model"
llm_client = "primary"
spend_tier = "free"

[routes.chat]
id = "chat"
type = "passthrough"
target = "metered"
candidates = ["cheaper"]
paid_pool_authorized = true
"#;
    let Err(error) = Runner::from_toml(&toml) else {
        panic!("a grant beside a free member must refuse to load");
    };
    let rendered = error.to_string();
    assert!(
        rendered.contains("chat"),
        "the refusal must name the route: {rendered}"
    );
    assert!(
        rendered.contains("cheaper"),
        "the refusal must name the offending member: {rendered}"
    );
}

#[tokio::test]
async fn a_grant_over_a_single_member_pool_refuses_to_load() {
    // A grant governing one target authorizes nothing: there is no peer to advance to. Loading
    // it would let a deployment carry a spending statement that reads as a guarantee and
    // provides none - the same shape `terminal_policy` refuses without a declared leg.
    let toml = r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
max_retries = 1
failure_cooldown_ms = 0

[targets.only]
id = "vendor/only-model"
llm_client = "primary"
spend_tier = "paid"

[routes.chat]
id = "chat"
type = "passthrough"
target = "only"
paid_pool_authorized = true
"#;
    let Err(error) = Runner::from_toml(&toml) else {
        panic!("a grant over a single-member pool must refuse to load");
    };
    let rendered = error.to_string();
    assert!(
        rendered.contains("chat") && rendered.contains("no peer"),
        "the refusal must say the grant governs no peer: {rendered}"
    );
}

#[tokio::test]
async fn an_explicitly_false_grant_is_native_behaviour() {
    // `false` is a deployment choosing native's rule in so many words, and must load and behave
    // exactly as an absent key. Asserting the absence of an effect is what proves the key is
    // read as a three-state option rather than a boolean that defaults to authorization.
    let server = MockServer::start().await;
    let runner = Runner::from_toml(&declared_pool(
        &server.uri(),
        "paid_pool_authorized = false",
    ))
    .expect("an explicit false grant must load");
    let route = runner.route("chat").expect("route");

    respond(&server, "vendor/first-model", unavailable(), 1).await;

    match route.execute(request(), None).await {
        Ok(output) => panic!(
            "an explicit false grant authorized a transition; served {:?}",
            output.response.served_model()
        ),
        Err(RunnerError::Algorithm(LibsyError::ClientCall { target, .. })) => {
            assert_eq!(target.as_str(), "first");
        }
        Err(other) => panic!("expected the first peer's failure: {other}"),
    }
    assert_eq!(
        models_called(&server).await,
        vec!["vendor/first-model".to_owned()],
        "a false grant is not a grant"
    );
    server.verify().await;
}
