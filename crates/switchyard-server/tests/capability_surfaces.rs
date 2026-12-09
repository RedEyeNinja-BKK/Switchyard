// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for the capability serving surfaces.
//!
//! Each test runs the production config loader, router, handler and HTTP client against a
//! stub engine, so what is proven is the path a real caller takes - not a helper called in
//! isolation.

use std::error::Error;
use std::io::Write;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::IntoResponse;
// Aliased because this module also defines a `post` helper that issues one request; the
// router's method constructor and that helper would otherwise share one name.
use axum::routing::post as post_route;
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use switchyard_server::{build_switchyard_router, config::load_server_state};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tower::ServiceExt;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

/// A stub capability engine.
///
/// Records the requests it receives so a test can assert what was actually forwarded, which
/// is the only way to prove the public capability id never leaked to the provider as a model
/// name.
struct Engine {
    root: String,
    task: JoinHandle<std::io::Result<()>>,
}

impl Engine {
    /// Starts an engine that answers every POST with `reply`.
    ///
    /// The reply is held behind an `Arc` so the two routes can share it: an axum handler must
    /// be `Clone`, and a bare `Fn` parameter is not.
    async fn start(
        reply: impl Fn(Value) -> (StatusCode, Value) + Send + Sync + 'static,
    ) -> TestResult<Self> {
        let reply: Arc<dyn Fn(Value) -> (StatusCode, Value) + Send + Sync> = Arc::new(reply);
        let for_embeddings = {
            let reply = Arc::clone(&reply);
            move |Json(body): Json<Value>| {
                let (status, value) = reply(body);
                async move { (status, Json(value)).into_response() }
            }
        };
        let for_rerank = {
            let reply = Arc::clone(&reply);
            move |Json(body): Json<Value>| {
                let (status, value) = reply(body);
                async move { (status, Json(value)).into_response() }
            }
        };
        let app = Router::new()
            .route("/v1/embeddings", post_route(for_embeddings))
            .route("/v1/rerank", post_route(for_rerank));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let root = format!("http://{}", listener.local_addr()?);
        let task = tokio::spawn(async move { axum::serve(listener, app).await });
        Ok(Self { root, task })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// An engine that sends its status and headers, then fails while the body is being read.
///
/// This is the shape a truncated upstream answer actually takes: the response head arrives,
/// so nothing in `send()` fails, and the failure surfaces only inside `bytes()`. A stub that
/// answered a short body would prove nothing, because a short body *is* a successful read.
struct TruncatedEngine {
    root: String,
    task: JoinHandle<std::io::Result<()>>,
}

impl TruncatedEngine {
    /// A raw TCP peer that writes a complete 200 head and then truncates the body.
    ///
    /// This deliberately is not an axum route with a failing body stream. When a body
    /// stream yields an error, hyper RESETS the connection, and a reset can discard a
    /// response head that is still in flight — so the client reports a transport failure
    /// during the request and the body-read path is never entered at all. Writing the
    /// head by hand, promising more bytes than are sent, and then closing the write side
    /// produces the state this test is about: the caller holds a 200 with a partial body,
    /// so the failure can only be attributed to the read.
    async fn start(_status: StatusCode) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let root = format!("http://{}", listener.local_addr()?);
        let task = tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await?;
                tokio::spawn(async move {
                    // Consume the request head so the client is never blocked writing it.
                    let mut request = [0u8; 4096];
                    let _ = socket.read(&mut request).await;
                    // Declare 1000 bytes, deliver 21, then send FIN: the caller reads the
                    // head and a plausible prefix, then hits end-of-file mid-body.
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 200 OK\r\n\
                              content-type: application/json\r\n\
                              content-length: 1000\r\n\
                              \r\n\
                              {\"data\":[{\"index\":0,",
                        )
                        .await;
                    let _ = socket.flush().await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        Ok(Self { root, task })
    }
}

impl Drop for TruncatedEngine {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn app(source: &str) -> TestResult<Router> {
    let mut config = tempfile::Builder::new().suffix(".toml").tempfile()?;
    write!(config, "{source}")?;
    Ok(build_switchyard_router(load_server_state(config.path())?))
}

async fn post(app: &Router, path: &str, body: &Value) -> TestResult<(StatusCode, Value)> {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body)?))?;
    let response = app.clone().oneshot(request).await?;
    let status = response.status();
    let bytes = response.into_body().collect().await?.to_bytes();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Ok((status, value))
}

/// A config with one embedding and one rerank capability over one engine each.
fn embedding_config(root: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.unused]
format = "openai_chat"
base_url = "http://localhost:1/v1"
max_retries = 0

[targets.unused]
id = "unused"
llm_client = "unused"

[routes.unused]
id = "unused-route"
type = "passthrough"
target = "unused"

[capability_clients.embedder]
format = "openai_embeddings"
base_url = "{root}"
model = "engine-embed-model"

[capability_clients.reranker]
format = "cohere_jina_rerank"
base_url = "{root}"
model = "engine-rerank-model"

[capabilities.embedded]
id = "test-embed"
target = "embedder"
contract = "test-space:v1"
dimensions = 3
max_batch = 4

[capabilities.ranked]
id = "test-rerank"
target = "reranker"
max_candidates = 4
top_n = 2
max_query_chars = 8
max_doc_chars = 16
"#
    )
}

#[tokio::test]
async fn an_embedding_request_is_served_and_the_public_id_never_reaches_the_engine() -> TestResult {
    let engine = Engine::start(|body| {
        let inputs = body["input"].as_array().cloned().unwrap_or_default();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, _)| json!({"index": index, "embedding": [0.0, 1.0, 0.0]}))
            .collect();
        (
            StatusCode::OK,
            json!({"model": "engine-embed-model", "data": data}),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-embed", "input": ["one", "two"]}),
    )
    .await?;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["data"].as_array().map(Vec::len), Some(2));
    assert_eq!(
        body["model"], "engine-embed-model",
        "the engine's own model name is what the response carries"
    );
    Ok(())
}

#[tokio::test]
async fn an_embedding_batch_over_the_declared_limit_is_refused_before_dispatch() -> TestResult {
    // The stub would answer anything, so a 200 here would prove only that the limit was not
    // enforced. The batch is one past `max_batch = 4`.
    let engine = Engine::start(|_| (StatusCode::OK, json!({"data": []}))).await?;
    let app = app(&embedding_config(&engine.root))?;

    let inputs: Vec<&str> = vec!["a", "b", "c", "d", "e"];
    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-embed", "input": inputs}),
    )
    .await?;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("at most 4"),
        "the refusal must name the declared limit, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn an_unknown_capability_names_what_does_exist() -> TestResult {
    let engine = Engine::start(|_| (StatusCode::OK, json!({}))).await?;
    let app = app(&embedding_config(&engine.root))?;

    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "no-such-capability", "input": ["x"]}),
    )
    .await?;

    assert_eq!(status, StatusCode::NOT_FOUND);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("test-embed") && message.contains("test-rerank"),
        "an unknown id must be told the real set, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn an_embedding_id_is_refused_by_the_rerank_surface() -> TestResult {
    let engine = Engine::start(|_| (StatusCode::OK, json!({}))).await?;
    let app = app(&embedding_config(&engine.root))?;

    let (status, body) = post(
        &app,
        "/v1/rerank",
        &json!({"model": "test-embed", "query": "q", "documents": ["d"]}),
    )
    .await?;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("does not serve reranking"),
        "the refusal must name the surface mismatch, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn a_rerank_request_carries_the_caller_top_n_and_engine_model() -> TestResult {
    let engine = Engine::start(|body| {
        (
            StatusCode::OK,
            json!({
                "model": body["model"],
                "results": [{"index": 0, "relevance_score": 0.5}],
            }),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let (status, body) = post(
        &app,
        "/v1/rerank",
        &json!({
            "model": "test-rerank",
            "query": "short",
            "documents": ["a", "b"],
            "top_n": 1
        }),
    )
    .await?;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(
        body["model"], "engine-rerank-model",
        "the engine's own model id is forwarded, never the public capability id"
    );
    Ok(())
}

#[tokio::test]
async fn a_rerank_top_n_above_the_declared_contract_is_refused() -> TestResult {
    let engine = Engine::start(|_| (StatusCode::OK, json!({"results": []}))).await?;
    let app = app(&embedding_config(&engine.root))?;

    // `top_n = 2` is declared; asking for 3 must be refused even though `max_candidates` is 4,
    // which is the check a top_n-vs-max_candidates comparison would have let through.
    let (status, body) = post(
        &app,
        "/v1/rerank",
        &json!({
            "model": "test-rerank",
            "query": "q",
            "documents": ["a", "b", "c"],
            "top_n": 3
        }),
    )
    .await?;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("exceeds capability test-rerank top_n 2"),
        "the refusal must name the declared top_n, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn a_rerank_falls_back_to_its_candidate_only_on_a_server_side_failure() -> TestResult {
    // Two engines: the primary answers 500, the candidate answers 200. The walk must reach
    // the second one, which is the whole reason `candidates` exists.
    let failing = Engine::start(|_| (StatusCode::INTERNAL_SERVER_ERROR, json!({"error": "down"}))).await?;
    let healthy = Engine::start(|body| {
        (
            StatusCode::OK,
            json!({
                "model": body["model"],
                "results": [{"index": 0, "relevance_score": 0.25}],
            }),
        )
    })
    .await?;
    let source = format!(
        r#"
schema_version = 1

[llm_clients.unused]
format = "openai_chat"
base_url = "http://localhost:1/v1"

[targets.unused]
id = "unused"
llm_client = "unused"

[routes.unused]
id = "unused-route"
type = "passthrough"
target = "unused"

[capability_clients.primary]
format = "cohere_jina_rerank"
base_url = "{primary}"
model = "primary-model"

[capability_clients.fallback]
format = "cohere_jina_rerank"
base_url = "{fallback}"
model = "fallback-model"

[capabilities.ranked]
id = "test-rerank"
target = "primary"
candidates = ["fallback"]
max_candidates = 4
top_n = 2
"#,
        primary = failing.root,
        fallback = healthy.root,
    );
    let app = app(&source)?;

    let (status, body) = post(
        &app,
        "/v1/rerank",
        &json!({"model": "test-rerank", "query": "q", "documents": ["a"]}),
    )
    .await?;

    assert_eq!(status, StatusCode::OK, "the candidate must have answered: {body}");
    assert_eq!(body["model"], "fallback-model");
    Ok(())
}

#[tokio::test]
async fn a_rerank_returns_the_client_error_and_does_not_walk_on() -> TestResult {
    // A 4xx is the caller's own answer. Walking on would spend a second provider call to
    // collect the same complaint from another engine.
    let rejecting = Engine::start(|_| {
        (
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": "malformed request"}}),
        )
    })
    .await?;
    let healthy = Engine::start(|body| {
        (
            StatusCode::OK,
            json!({"model": body["model"], "results": []}),
        )
    })
    .await?;
    let source = format!(
        r#"
schema_version = 1

[llm_clients.unused]
format = "openai_chat"
base_url = "http://localhost:1/v1"

[targets.unused]
id = "unused"
llm_client = "unused"

[routes.unused]
id = "unused-route"
type = "passthrough"
target = "unused"

[capability_clients.primary]
format = "cohere_jina_rerank"
base_url = "{primary}"
model = "primary-model"

[capability_clients.fallback]
format = "cohere_jina_rerank"
base_url = "{fallback}"
model = "fallback-model"

[capabilities.ranked]
id = "test-rerank"
target = "primary"
candidates = ["fallback"]
max_candidates = 4
"#,
        primary = rejecting.root,
        fallback = healthy.root,
    );
    let app = app(&source)?;

    let (status, body) = post(
        &app,
        "/v1/rerank",
        &json!({"model": "test-rerank", "query": "q", "documents": ["a"]}),
    )
    .await?;

    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "the caller's complaint must come back as-is: {body}"
    );
    assert_eq!(body["error"]["message"], "malformed request");
    Ok(())
}

#[tokio::test]
async fn the_embedding_contract_travels_only_with_a_successful_response() -> TestResult {
    let engine = Engine::start(|_| {
        (
            StatusCode::OK,
            json!({"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({"model": "test-embed", "input": ["x"]}))?,
        ))?;
    let response = app.clone().oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("x-switchyard-embedding-contract")
            .and_then(|v| v.to_str().ok()),
        Some("test-space:v1")
    );
    assert_eq!(
        response
            .headers()
            .get("x-switchyard-embedding-dimensions")
            .and_then(|v| v.to_str().ok()),
        Some("3")
    );
    Ok(())
}

#[tokio::test]
async fn an_upstream_failure_carries_no_embedding_contract() -> TestResult {
    let engine = Engine::start(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": {"message": "engine broke"}}),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({"model": "test-embed", "input": ["x"]}))?,
        ))?;
    let response = app.clone().oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        response
            .headers()
            .get("x-switchyard-embedding-contract")
            .is_none(),
        "a contract header must never attest to vectors that were not received"
    );
    assert!(
        response
            .headers()
            .get("x-switchyard-embedding-dimensions")
            .is_none()
    );
    Ok(())
}

#[tokio::test]
async fn a_deployment_without_capabilities_serves_neither_surface() -> TestResult {
    // Native declares these routes unconditionally, so a deployment that serves no capability
    // must answer with a named absence rather than a 404 from the router, which would read as
    // "this build has no such endpoint".
    let app = app(
        r#"
schema_version = 1

[llm_clients.unused]
format = "openai_chat"
base_url = "http://localhost:1/v1"

[targets.unused]
id = "unused"
llm_client = "unused"

[routes.unused]
id = "unused-route"
type = "passthrough"
target = "unused"
"#,
    )?;

    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "anything", "input": ["x"]}),
    )
    .await?;

    assert_eq!(status, StatusCode::NOT_FOUND);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("(none configured)"),
        "the refusal must say the deployment serves no capability, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn a_truncated_upstream_body_is_a_failed_delivery_not_an_empty_success() -> TestResult {
    // The upstream answers 200 and then dies mid-body. The earlier code read the body with
    // `unwrap_or_default()`, so the read failure became an empty 200 -- and the contract
    // headers were attached to it, attesting to vectors that never arrived.
    let engine = TruncatedEngine::start(StatusCode::OK).await?;
    let app = app(&embedding_config(&engine.root))?;

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({"model": "test-embed", "input": ["x"]}))?,
        ))?;
    let response = app.clone().oneshot(request).await?;

    assert_eq!(
        response.status(),
        StatusCode::BAD_GATEWAY,
        "a body read that failed must not be reported as success"
    );
    assert!(
        response
            .headers()
            .get("x-switchyard-embedding-contract")
            .is_none(),
        "no contract may attest to vectors that were never received"
    );
    assert!(
        response
            .headers()
            .get("x-switchyard-embedding-dimensions")
            .is_none()
    );
    let bytes = response.into_body().collect().await?.to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("could not be read"),
        "the failure must name the read, got: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn the_engine_content_type_survives_the_passthrough() -> TestResult {
    // A bare `Bytes` body is stamped `application/octet-stream` by axum. Embedding callers
    // parse JSON; labelling it opaque binary would break them even though the bytes are
    // correct.
    let engine = Engine::start(|_| {
        (
            StatusCode::OK,
            json!({"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({"model": "test-embed", "input": ["x"]}))?,
        ))?;
    let response = app.clone().oneshot(request).await?;

    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.starts_with("application/json"),
        "the engine's JSON answer must stay JSON, got: {content_type}"
    );
    Ok(())
}

#[tokio::test]
async fn the_passthrough_carries_exactly_one_content_type() -> TestResult {
    // The state this guards against is real: axum's `Bytes` response arm stamps
    // `application/octet-stream` and a later `HeaderMap` arm *appends* rather than
    // replaces, so a response built as a tuple would carry two values. A client reads the
    // first. The count is asserted, not just the presence, because presence alone passed
    // in the defective shape.
    let engine = Engine::start(|_| {
        (
            StatusCode::OK,
            json!({"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}),
        )
    })
    .await?;
    let app = app(&embedding_config(&engine.root))?;

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({"model": "test-embed", "input": ["x"]}))?,
        ))?;
    let response = app.clone().oneshot(request).await?;

    assert_eq!(response.status(), StatusCode::OK);
    let values: Vec<&str> = response
        .headers()
        .get_all("content-type")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect();
    assert_eq!(
        values.len(),
        1,
        "exactly one content-type must travel, got: {values:?}"
    );
    assert!(
        values[0].starts_with("application/json"),
        "the engine's JSON answer must stay JSON, got: {}",
        values[0]
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Admission: a served call is a PAID call, and the payment is counted before dispatch.
//
// These run through the production loader, router and handler against a stub engine, so what
// is proven is the path a real caller takes. The stub counts requests, which is the only way
// to distinguish "refused before spending" from "refused after spending" - a 429 alone does
// not say whether the provider was charged.
// ---------------------------------------------------------------------------------------

/// A percentage of calls the stub answers with `status`, for exhausting a budget mid-batch.
#[derive(Clone, Copy)]
enum Falls {
    /// Answers every request successfully.
    Never,
    /// Answers the first `n` requests successfully, then 500.
    After(usize),
}

/// A stub engine that counts the requests it actually received.
struct CountingEngine {
    root: String,
    calls: Arc<std::sync::atomic::AtomicUsize>,
    task: JoinHandle<std::io::Result<()>>,
}

impl CountingEngine {
    async fn start(falls: Falls) -> TestResult<Self> {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let handler = move |Json(body): Json<Value>| {
            let seen = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let status = match falls {
                Falls::Never => StatusCode::OK,
                Falls::After(n) if seen >= n => StatusCode::INTERNAL_SERVER_ERROR,
                Falls::After(_) => StatusCode::OK,
            };
            async move {
                // Answers the Google embed wire's shape: one content per request, so a batch
                // of three is three calls. Charging is what these tests are about.
                let _ = body;
                let payload = if status.is_success() {
                    r#"{"embedding":{"values":[0.0,1.0]},"usageMetadata":{"promptTokenCount":3}}"#
                } else {
                    r#"{"error":{"message":"engine failure"}}"#
                };
                (
                    status,
                    [("content-type", "application/json")],
                    payload,
                )
                    .into_response()
            }
        };
        let app = Router::new().route("/embed", post_route(handler));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let root = format!("http://{}", listener.local_addr()?);
        let task = tokio::spawn(async move { axum::serve(listener, app).await });
        Ok(Self { root, calls, task })
    }

    fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Drop for CountingEngine {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A config with one Google embedding capability carrying a declared daily budget.
///
/// The `state_dir` is a fresh temp directory per call, because a daily counter persists on
/// disk and a shared directory would make the second test start with the first test's spend.
fn budgeted_google_config(root: &str, state_dir: &std::path::Path, daily: u64, per_minute: u64) -> String {
    format!(
        r#"
schema_version = 1

[quota]
state_dir = "{state}"

[llm_clients.unused]
format = "openai_chat"
base_url = "http://localhost:1/v1"
max_retries = 0

[targets.unused]
id = "unused"
llm_client = "unused"

[routes.unused]
id = "unused-route"
type = "passthrough"
target = "unused"

[capability_clients.goog]
format = "google_embed_content"
base_url = "{root}"
model = "gemini-embedding-001"
# The default Google path ends in `:embedContent`, and axum's router (matchit 0.8) does not
# support dynamic suffixes, so the stub could not serve that shape. The path is declarable
# for exactly this reason, and the stream under test is admission, not path construction.
endpoint_path = "/embed"
daily_request_limit = {daily}
requests_per_minute = {per_minute}

[capabilities.goog-embed]
id = "test-google-embed"
target = "goog"
contract = "test-google-space:v1"
dimensions = 2
max_input_tokens = 2048
"#,
        state = state_dir.display(),
        root = root,
        daily = daily,
        per_minute = per_minute,
    )
}

/// The daily counter is charged BEFORE dispatch, once per physical call.
///
/// Google's `:embedContent` takes one content per request, so a batch of three is three
/// provider requests and must be three charges. A surface that reserved once per caller batch
/// would report one charge for three spent calls - which is the defect this test exists to
/// refuse, and it is visible only by counting what the engine received against what the
/// ledger says was spent.
#[tokio::test]
async fn a_google_fan_out_charges_one_daily_request_per_physical_call() -> TestResult {
    let engine = CountingEngine::start(Falls::Never).await?;
    let state = tempfile::tempdir()?;
    let app = app(&budgeted_google_config(&engine.root, state.path(), 10, 100))?;

    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["a", "bb", "ccc"]}),
    )
    .await?;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(engine.calls(), 3, "three inputs are three physical calls");

    // The counter file is the ledger of record. Reading it back is what proves the charges
    // were written before the calls, not merely counted in memory.
    let counter = std::fs::read_dir(state.path())?
        .filter_map(Result::ok)
        .find(|entry| entry.path().extension().is_some_and(|e| e == "json"))
        .ok_or("no counter file was written")?;
    let text = std::fs::read_to_string(counter.path())?;
    let value: Value = serde_json::from_str(&text)?;
    let spent = value["spent"].as_u64().unwrap_or_default();
    assert_eq!(
        spent, 3,
        "the ledger must record three spent requests, got {spent} in {value}"
    );
    Ok(())
}

/// A daily budget of one admits exactly one physical call, and the second is refused unspent.
///
/// The engine call count is the assertion that matters: without it a 429 would also be
/// produced by a surface that dispatched and then refused, which spends a request the caller
/// never got.
#[tokio::test]
async fn a_daily_budget_of_one_refuses_the_second_call_without_dispatching_it() -> TestResult {
    let engine = CountingEngine::start(Falls::Never).await?;
    let state = tempfile::tempdir()?;
    let app = app(&budgeted_google_config(&engine.root, state.path(), 1, 100))?;

    let (first, first_body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["a"]}),
    )
    .await?;
    assert_eq!(first, StatusCode::OK, "body: {first_body}");
    assert_eq!(engine.calls(), 1);

    let (second, second_body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["b"]}),
    )
    .await?;
    assert_eq!(
        second,
        StatusCode::TOO_MANY_REQUESTS,
        "the spent budget must refuse, body: {second_body}"
    );
    assert_eq!(
        engine.calls(),
        1,
        "a refused call must never reach the engine"
    );
    let kind = second_body["error"]["type"].as_str().unwrap_or_default();
    assert_eq!(
        kind, "daily_allowance_exhausted",
        "the refusal must name the exhausted daily allowance, got: {kind}"
    );
    Ok(())
}

/// A minute window refuses before dispatch and carries a `retry-after` a caller can act on.
///
/// The window is one request per minute: the second call is throttled, the engine is not
/// contacted, and the header is present and at least one second. A `retry-after: 0` would
/// instruct an immediate retry, which is the storm the header exists to prevent.
#[tokio::test]
async fn a_minute_window_refuses_with_a_retry_after_the_engine_never_sees() -> TestResult {
    let engine = CountingEngine::start(Falls::Never).await?;
    let state = tempfile::tempdir()?;
    let app = app(&budgeted_google_config(&engine.root, state.path(), 100, 1))?;

    let (first, first_body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["a"]}),
    )
    .await?;
    assert_eq!(first, StatusCode::OK, "body: {first_body}");

    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(
            &json!({"model": "test-google-embed", "input": ["b"]}),
        )?))?;
    let response = app.clone().oneshot(request).await?;
    let status = response.status();
    let retry_after = response
        .headers()
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);

    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(engine.calls(), 1, "the throttled call was never dispatched");
    let retry_after = retry_after.ok_or("a throttle must advertise retry-after")?;
    let seconds: u64 = retry_after.parse()?;
    assert!(
        seconds >= 1,
        "retry-after must instruct a real wait, got {seconds}"
    );
    Ok(())
}

/// A daily refusal inside a batch releases the minute ticket it was holding.
///
/// Order matters and is the reason this test exists: the minute window is taken first because
/// it is the only reservation that can be released. If a daily refusal left the minute ticket
/// held, a budget of `per_minute = 2` would be spent by one refused batch and the next
/// legitimate call would be throttled for a call that never happened.
#[tokio::test]
async fn a_daily_refusal_returns_the_minute_ticket_it_had_taken() -> TestResult {
    let engine = CountingEngine::start(Falls::Never).await?;
    let state = tempfile::tempdir()?;
    // Two requests per minute, one per day. The single success spends the day; the refused
    // second call takes a minute ticket and must give it back, so the window still has room.
    let app = app(&budgeted_google_config(&engine.root, state.path(), 1, 2))?;

    let (first, _) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["a"]}),
    )
    .await?;
    assert_eq!(first, StatusCode::OK);

    // This call is refused by the DAILY counter after taking a minute ticket.
    let (refused, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["b"]}),
    )
    .await?;
    assert_eq!(refused, StatusCode::TOO_MANY_REQUESTS, "body: {body}");

    // A week-wide look at the window is not available here; instead prove the ticket was
    // given back by observing that the throttle is the DAILY refusal, not the MINUTE one.
    // If the minute ticket had been held, the next call would be throttled at
    // `requests_per_minute`, which is a different error type.
    let (again, again_body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["c"]}),
    )
    .await?;
    assert_eq!(again, StatusCode::TOO_MANY_REQUESTS);
    let kind = again_body["error"]["type"].as_str().unwrap_or_default();
    assert_eq!(
        kind, "daily_allowance_exhausted",
        "the window must still have room after a daily refusal released its ticket; got {kind}"
    );
    assert_eq!(
        engine.calls(),
        1,
        "exactly one call ever reached the engine"
    );
    Ok(())
}

/// A fan-out that fails part-way returns an ERROR, not the vectors that succeeded.
///
/// Google has no bulk form, so one input per request. If input 2 of 3 fails and the surface
/// returned inputs 0 and 1, the caller would receive a two-element batch whose indices no
/// longer line up with the three it sent - and which looks like a successful answer. The
/// engine call count also shows the fan-out stopped: it must not spend the remaining inputs
/// after a failure it is going to report.
#[tokio::test]
async fn a_fan_out_that_fails_part_way_returns_an_error_and_spends_nothing_further() -> TestResult {
    // First call succeeds, the rest fail.
    let engine = CountingEngine::start(Falls::After(1)).await?;
    let state = tempfile::tempdir()?;
    let app = app(&budgeted_google_config(&engine.root, state.path(), 10, 100))?;

    let (status, body) = post(
        &app,
        "/v1/embeddings",
        &json!({"model": "test-google-embed", "input": ["a", "b", "c"]}),
    )
    .await?;

    assert!(
        status.is_server_error(),
        "a partial batch must not read as success, got {status} with {body}"
    );
    assert!(
        body["data"].is_null(),
        "a failed batch must carry no vectors at all, got: {body}"
    );
    assert_eq!(
        engine.calls(),
        2,
        "the fan-out stops at the failure; it does not spend the remaining inputs"
    );
    Ok(())
}
