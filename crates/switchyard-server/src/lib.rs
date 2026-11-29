// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust HTTP server for libsy algorithms.

mod capability_surfaces;
mod live_surface;
mod music_surface;
mod robotics_surface;
pub mod config;
pub mod decision_surface;
pub mod economics;
mod metrics;
mod observability;
mod redaction;
mod response;
mod routing_log;
mod shutdown;
mod sse;
mod stats;
mod usage_metrics;

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::future::Future;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{DefaultBodyLimit, Query, Request as HttpRequest, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use axum_server::tls_rustls::RustlsConfig;
use libsy::{LibsyError, RoutingOutcome};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use switchyard_llm_client::{AuxiliaryOperation, RunObservation, RunObserver, SelectionTrace};
use switchyard_protocol::{LlmClientError, Metadata, ModelId, Request, Usage};
use switchyard_runner::composition::Selection;
use switchyard_runner::{
    CallerAuthKind, DecisionTarget, Locality, ModelInfo, Route, RouteReasoningPolicy, RunOutput,
    Runner, RunnerError, context_shadow, request_fit,
};
use tokio::net::{TcpListener, TcpSocket};
use tokio::task;
use tracing::{Instrument, Level};

use switchyard_translation::{WireFormat, decode_request, encode_aggregated_response};

use crate::response::into_http_response;
use crate::stats::{StatsAccumulator, StatsSnapshot, prefix_probe, tracking_enabled_from_env};

pub use observability::{flush_observability, initialize_observability};

/// Default TCP listen backlog used by the Rust server.
pub const DEFAULT_LISTEN_BACKLOG: u32 = 65_535;

/// Default time allowed for active requests to finish during shutdown.
pub const DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum buffered JSON request size accepted by the LLM endpoints.
pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;

const HEADER_SELECTED_MODEL: &str = "x-model-router-selected-model";

const FORWARDED_UPSTREAM_HEADERS: &[&str] = &[
    "baggage",
    "openai-processing-ms",
    // Anthropic spells its correlation id without the `x-` prefix.
    "request-id",
    "traceparent",
    "tracestate",
    "x-litellm-response-cost",
    "x-request-id",
];
const FORWARDED_UPSTREAM_HEADER_PREFIXES: &[&str] =
    &["anthropic-ratelimit-", "x-ratelimit-", "x-upstream-"];
const MAX_ROUTING_HEADER_VALUE_LEN: usize = 512;

// Transport peer of the caller, captured from the accepted connection. This is the
// only caller attribute the inference surface can offer that a request cannot
// forge itself: Switchyard has no inbound authentication, so every header-derived
// identity (`session_id`, `agent_id`, a caller-supplied request id) is advisory.
// Recorded as a log field only; it is never used for authorization.
#[derive(Clone, Default)]
struct CallerPeer(String);

/// Whether an upstream header is safe and useful to expose downstream.
fn should_forward_upstream_header(name: &HeaderName) -> bool {
    let name = name.as_str();
    FORWARDED_UPSTREAM_HEADERS.contains(&name)
        || FORWARDED_UPSTREAM_HEADER_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}
/// Non-standard status used only in logs and metrics for a request whose
/// downstream client disconnected before any response was written.
const CLIENT_CLOSED_REQUEST: u16 = 499;
const STARTUP_BANNER_ART: &str = include_str!("../assets/startup_banner.txt");

/// Error returned while configuring or running the server.
#[derive(Debug)]
pub struct ServerError {
    message: String,
}

impl ServerError {
    /// Creates a server error with a user-facing message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for ServerError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for ServerError {}

impl From<RunnerError> for ServerError {
    fn from(error: RunnerError) -> Self {
        let mut message = error.to_string();
        let mut source = error.source();
        while let Some(error) = source {
            message.push_str(": ");
            message.push_str(&error.to_string());
            source = error.source();
        }
        Self::new(message)
    }
}

/// Result returned by server setup and lifecycle operations.
pub type ServerResult<T> = std::result::Result<T, ServerError>;

/// Decision result using the same selected/fallback order as libsy.
#[derive(Serialize)]
struct DecisionResponse {
    selected: DecisionTargetResponse,
    fallbacks: Vec<DecisionTargetResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<Value>,
}

/// Response view over one target's existing configuration.
#[derive(Serialize)]
struct DecisionTargetResponse {
    target: String,
    model: ModelId,
    llm_client: DecisionLlmClientResponse,
    extra_body: BTreeMap<String, Value>,
}

/// Non-secret client settings needed to call a selected model.
#[derive(Serialize)]
struct DecisionLlmClientResponse {
    format: WireFormat,
    base_url: String,
}

/// Shared server state used by all endpoint handlers.
#[derive(Clone)]
pub struct ServerState {
    runner: Arc<Runner>,
    redactor: Arc<redaction::Redactor>,
    fallback_http: reqwest::Client,
    metrics: prometheus::Registry,
    stats: StatsAccumulator,
    routing_log: Option<SharedRoutingLog>,
    track_cache_eligibility: bool,
    /// HTTP clients for capability engines, one per declared timeout.
    capability_http: capability_http::ClientSet,
    /// Public ids of the capability surfaces this deployment exposes.
    capability_ids: Vec<String>,
    /// The provider, route and cost classification derived from the deployment
    /// configuration, used to attribute usage in the economics metrics.
    classification: economics::DeploymentClassification,
    /// The Bangkok calendar-day counters.
    ///
    /// A rolling 24-hour window and a calendar day are different questions, so the
    /// calendar day is counted here rather than derived in PromQL, which cannot
    /// express a computed `@` timestamp.
    calendar: Arc<economics::CalendarWindow>,
}

#[derive(Clone)]
struct SharedRoutingLog {
    writer: Arc<Mutex<routing_log::RoutingLog>>,
    path: PathBuf,
}

impl SharedRoutingLog {
    fn new(path: PathBuf) -> ServerResult<Self> {
        Ok(Self {
            writer: Arc::new(Mutex::new(routing_log::RoutingLog::new(path.clone())?)),
            path,
        })
    }

    fn append(
        &self,
        context: routing_log::RoutingLogContext,
        model: &str,
        tier: Option<&str>,
        usage: &Usage,
    ) {
        self.append_inner(context, model, tier, usage, None);
    }

    fn append_composition(
        &self,
        context: routing_log::RoutingLogContext,
        model: &str,
        tier: Option<&str>,
        usage: &Usage,
        composition: &switchyard_runner::composition::CompositionMetadata,
    ) {
        self.append_inner(context, model, tier, usage, Some(composition));
    }

    fn append_inner(
        &self,
        context: routing_log::RoutingLogContext,
        model: &str,
        tier: Option<&str>,
        usage: &Usage,
        composition: Option<&switchyard_runner::composition::CompositionMetadata>,
    ) {
        if let Err(error) = self
            .writer
            .lock()
            .append_with(context, model, tier, usage, composition)
        {
            tracing::warn!(path = %self.path.display(), %error, "routing log append failed");
        }
    }

    fn append_decision(&self, context: routing_log::RoutingLogContext, trace: &SelectionTrace) {
        if let Err(error) = self.writer.lock().append_decision(context, trace) {
            tracing::warn!(
                path = %self.path.display(),
                %error,
                "routing decision append failed"
            );
        }
    }

    fn snapshot_session(
        &self,
        session_id: &str,
    ) -> std::io::Result<Option<routing_log::SessionStatsSnapshot>> {
        routing_log::snapshot(&self.path, session_id)
    }
}

impl ServerState {
    /// HTTP client for a capability engine with the declared deadline.
    fn capability_http(&self, timeout_seconds: Option<u64>) -> Result<reqwest::Client, String> {
        self.capability_http.get(timeout_seconds)
    }

    /// Creates HTTP-server state around an already configured runner.
    pub fn from_runner(runner: Runner) -> ServerResult<Self> {
        let metrics = metrics::registry().map_err(ServerError::new)?;
        let fallback_http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| ServerError::new(error.to_string()))?;
        let stats = StatsAccumulator::new(
            metrics.clone(),
            runner.models().map(|model| model.algorithm),
        );
        let redactor = redaction::Redactor::new(runner.provider_api_keys());
        let capability_ids: Vec<String> = runner.capabilities().keys().cloned().collect();
        let classification = economics::DeploymentClassification::from_runner(&runner);
        Ok(Self {
            redactor: Arc::new(redactor),
            runner: Arc::new(runner),
            fallback_http,
            metrics,
            stats,
            routing_log: None,
            track_cache_eligibility: tracking_enabled_from_env(),
            capability_http: capability_http::ClientSet::default(),
            capability_ids,
            classification,
            calendar: Arc::new(economics::CalendarWindow::new()),
        })
    }

    /// Enables durable per-request routing records at `path`.
    pub fn with_routing_log(mut self, path: impl Into<PathBuf>) -> ServerResult<Self> {
        self.routing_log = Some(SharedRoutingLog::new(path.into())?);
        Ok(self)
    }

    /// Returns the route model IDs served by the configured algorithms.
    pub fn models(&self) -> impl Iterator<Item = &str> {
        self.runner.models().map(|model| model.id.as_str())
    }

    /// Returns the caller credential family used by `model`, if any.
    pub fn caller_auth_kind(&self, model: &str) -> Option<&'static str> {
        self.runner
            .route(model)
            .and_then(|route| route.caller_auth())
            .map(|kind| kind.as_str())
    }

    fn route_for_model(&self, model: &str) -> Option<&Route> {
        self.runner.route(model)
    }

    fn decision_response(
        &self,
        route_model: &ModelId,
        outcome: &RoutingOutcome,
        response: Option<Value>,
    ) -> Option<DecisionResponse> {
        let description = self.runner.describe_decision(route_model, outcome)?;
        let convert = |target: DecisionTarget| DecisionTargetResponse {
            target: target.target,
            model: target.model,
            llm_client: DecisionLlmClientResponse {
                format: target.format,
                base_url: target.base_url,
            },
            extra_body: target.extra_body,
        };
        Some(DecisionResponse {
            selected: convert(description.selected),
            fallbacks: description.fallbacks.into_iter().map(convert).collect(),
            response,
        })
    }
}
/// Runtime options shared by server entry points.
#[derive(Clone, Debug)]
pub struct ServerRunOptions {
    /// Socket address to bind.
    pub addr: SocketAddr,
    /// TCP listen backlog.
    pub backlog: u32,
    /// Validate runtime construction without binding a socket.
    pub dry_run: bool,
    /// Maximum time active requests may drain after shutdown begins.
    pub shutdown_timeout: Duration,
    /// TLS certificate configuration, when HTTPS is enabled.
    pub tls: Option<TlsOptions>,
}

/// TLS certificate paths used by the server.
#[derive(Clone, Debug)]
pub struct TlsOptions {
    /// TLS certificate path in PEM format.
    pub cert: PathBuf,
    /// TLS private-key path in PEM format.
    pub key: PathBuf,
}

impl ServerRunOptions {
    fn is_tls(&self) -> bool {
        self.tls.is_some()
    }
}

/// Validates the runtime and starts the HTTP server unless `dry_run` is set.
pub async fn run_server(state: ServerState, options: ServerRunOptions) -> ServerResult<()> {
    if options.dry_run {
        println!("{}", dry_run_summary(&state));
        return Ok(());
    }

    let server = BoundServer::bind(state, options)?;
    println!("{}", server.startup_banner(std::io::stdout().is_terminal()));
    server.serve(shutdown::signal()).await
}

/// Starts the background economics collection for a deployment.
///
/// The provider credentials are read from the process environment with the variable
/// names the deployment itself declares, so a credential never passes through the
/// configuration, a log line or a metric label. A variable that is unset or empty
/// yields no credential, and that provider contributes no account reader.
fn start_economics(state: &ServerState) -> std::thread::JoinHandle<()> {
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    economics::runtime::start(
        state.runner.deployment_facts(),
        Arc::clone(&state.calendar),
        &env,
        state.runner.daily_allowances(),
    )
}

/// A configured server with its listening socket already bound.
pub struct BoundServer {
    listener: TcpListener,
    router: Router,
    options: ServerRunOptions,
    state: ServerState,
    /// The background economics collection, alive for the life of the server.
    ///
    /// Held here so the threads are owned by the server rather than by a detached
    /// handle, and so exactly one collector starts per server.
    _economics: std::thread::JoinHandle<()>,
}

impl BoundServer {
    /// Binds the configured address and prepares the HTTP router.
    pub fn bind(state: ServerState, options: ServerRunOptions) -> ServerResult<Self> {
        let listener = bind_tcp_listener(options.addr, options.backlog)?;
        let addr = listener.local_addr().map_err(server_io_error)?;
        let economics = start_economics(&state);
        Ok(Self {
            listener,
            router: build_switchyard_router(state.clone()),
            options: ServerRunOptions { addr, ..options },
            state,
            _economics: economics,
        })
    }

    /// Returns the actual bound address, including an OS-selected port.
    pub fn local_addr(&self) -> SocketAddr {
        self.options.addr
    }

    /// Serves requests until the supplied shutdown future resolves.
    pub async fn serve(
        self,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> ServerResult<()> {
        let shutdown_timeout = self.options.shutdown_timeout;
        if let Some(tls) = self.options.tls {
            serve_tls(self.listener, self.router, tls, shutdown_timeout, shutdown).await
        } else {
            serve(self.listener, self.router, shutdown_timeout, shutdown).await
        }
    }

    fn startup_banner(&self, color: bool) -> String {
        startup_banner(&self.options, &self.state, color)
    }
}

async fn serve_tls(
    listener: TcpListener,
    router: Router,
    tls: TlsOptions,
    shutdown_timeout: Duration,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> ServerResult<()> {
    if let Err(error) = rustls::crypto::aws_lc_rs::default_provider().install_default() {
        tracing::debug!(?error, "TLS crypto provider was already installed");
    }

    let config = RustlsConfig::from_pem_file(tls.cert, tls.key)
        .await
        .map_err(server_io_error)?;
    let std_listener = listener.into_std().map_err(server_io_error)?;
    let server = axum_server::from_tcp_rustls(std_listener, config).map_err(server_io_error)?;
    let handle = axum_server::Handle::new();
    let server = server
        .handle(handle.clone())
        .serve(router.into_make_service_with_connect_info::<SocketAddr>());
    serve_until_shutdown(server, handle, shutdown_timeout, shutdown).await
}

async fn serve(
    listener: TcpListener,
    router: Router,
    shutdown_timeout: Duration,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> ServerResult<()> {
    let std_listener = listener.into_std().map_err(server_io_error)?;
    let server = axum_server::from_tcp(std_listener).map_err(server_io_error)?;
    let handle = axum_server::Handle::new();
    let server = server
        .handle(handle.clone())
        .serve(router.into_make_service_with_connect_info::<SocketAddr>());
    serve_until_shutdown(server, handle, shutdown_timeout, shutdown).await
}

/// Runs the server until it exits or shutdown begins, then drains active requests.
async fn serve_until_shutdown(
    server: impl Future<Output = std::io::Result<()>>,
    handle: axum_server::Handle<SocketAddr>,
    timeout: Duration,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> ServerResult<()> {
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => result.map_err(server_io_error),
        _ = shutdown => {
            tracing::info!(
                ?timeout,
                "shutdown signal received; draining active requests"
            );
            handle.graceful_shutdown(Some(timeout));
            server.await.map_err(server_io_error)
        }
    }
}

/// Ingress timestamp for one request, taken before any body is read.
#[derive(Clone, Copy)]
struct RequestStart(Instant);

/// Routing-log marker distinguishing classifier and judge calls from answer calls.
const CLASSIFIER_TIER: &str = "classifier";

/// Maps answer-call observations to backend stats, routing calls to classifier/judge
/// stats, and records routing overhead once the algorithm run completes.
///
/// Successful classifier/judge calls are also appended to `classifier_log` when one is
/// configured, so per-session routing snapshots account for judge token overhead. Routed
/// calls stay off this path: the served call is logged with its terminal usage in
/// [`usage_metrics::observe`], which would make a second append here a double count.
fn stats_observer(
    stats: StatsAccumulator,
    classifier_log: Option<(SharedRoutingLog, routing_log::RoutingLogContext)>,
    route_id: String,
    selection: Option<Arc<Mutex<Option<SelectionTrace>>>>,
) -> RunObserver {
    Arc::new(move |observation| match observation {
        RunObservation::Outcome(_) => {}
        // The record is emitted once per execution, on every exit path, and read after the
        // run returns: keeping it here means the handler does not need a second observer
        // layer competing with this one for the same terminology.
        RunObservation::Selection(trace) => {
            if let Some(selection) = selection.as_ref() {
                *selection.lock() = Some(*trace);
            }
        }
        RunObservation::ContextPressurePromotion {
            promoted,
            estimated_input_tokens,
        } => {
            metrics::record_context_pressure_promotion(
                &route_id,
                promoted.as_str(),
                estimated_input_tokens,
            );
        }
        RunObservation::AnswerCall(call) => {
            let latency_ms = call.duration.as_secs_f64() * 1_000.0;
            if call.is_success {
                stats.record_success(&call.selected_model, latency_ms);
            } else {
                stats.record_error(&call.selected_model);
            }
        }
        RunObservation::LlmCall(call) => {
            let latency_ms = call.duration.as_secs_f64() * 1_000.0;
            if call.is_success {
                if let (Some((log, context)), Some(usage)) =
                    (classifier_log.as_ref(), call.usage.as_ref())
                {
                    log.append(
                        context.clone(),
                        &call.selected_model,
                        Some(CLASSIFIER_TIER),
                        usage,
                    );
                }
                stats.record_classifier_success(
                    call.selected_model,
                    call.usage.as_ref().map(usage_metrics::token_usage),
                    latency_ms,
                );
            } else {
                stats.record_classifier_error(call.selected_model);
            }
        }
        RunObservation::RoutingOverhead(duration) => {
            stats.record_routing_overhead(duration.as_secs_f64() * 1_000.0);
        }
    })
}

/// Stamps the ingress instant into request extensions. Runs as a router layer,
/// so it executes before the handlers' `Json` extractor buffers the body —
/// request-latency measurements therefore include body read and decode.
async fn stamp_request_start(mut request: HttpRequest, next: Next) -> Response {
    request
        .extensions_mut()
        .insert(RequestStart(Instant::now()));
    // Captured here because the handlers receive only the header map. When the
    // listener was built without connect info the peer is unknown, not wrong.
    let peer = request
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|connect| connect.0.ip().to_string())
        .unwrap_or_default();
    request.extensions_mut().insert(CallerPeer(peer));
    next.run(request).await
}

/// Builds an Axum router containing only the primary LLM inference endpoints.
///
/// The registered paths are `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
/// The router excludes operational, discovery, auxiliary, and fallback proxy routes so an
/// embedding application can mount those capabilities under its own policies.
pub fn build_llm_router(state: ServerState) -> Router {
    finish_router(primary_llm_routes(), state)
}

/// Builds the full Axum router used by the standalone Switchyard server.
pub fn build_switchyard_router(state: ServerState) -> Router {
    let mut router = primary_llm_routes()
        .route("/v1/decision", post(decision))
        .route("/v1/decisions", post(decision_surface::decisions))
        .route("/v1/embeddings", post(capability_surfaces::embeddings))
        .route("/v1/rerank", post(capability_surfaces::rerank))
        .route("/v1/audio/speech", post(capability_surfaces::speech))
        .route(
            "/v1/audio/transcriptions",
            post(capability_surfaces::transcriptions),
        )
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/live/{capability}", get(live_surface::live_websocket))
        .route(
            "/v1/music/{capability}",
            get(music_surface::music_websocket),
        )
        .route("/v1/robotics/spatial", post(robotics_surface::spatial))
        .route(
            "/v1/responses/input_tokens",
            post(openai_responses_input_tokens),
        )
        .route("/v1/responses/compact", post(openai_responses_compact))
        .route("/v1/models", get(models))
        .route("/v1/stats", get(get_stats))
        .route("/v1/stats/reset", post(reset_stats))
        .route("/metrics", get(prometheus_metrics))
        .route("/health", get(health));
    if state.routing_log.is_some() {
        router = router.route("/v1/routing/session-stats", get(get_session_stats));
    }
    finish_router(router.fallback(proxy_unmatched), state)
}

// Keeps the embedded and standalone servers on the same primary route definitions.
fn primary_llm_routes() -> Router<ServerState> {
    Router::new()
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/responses", post(openai_responses))
}

// Applies the serving limits and request timing shared by both public router constructors.
fn finish_router(router: Router<ServerState>, state: ServerState) -> Router {
    router
        .layer(DefaultBodyLimit::max(DEFAULT_MAX_REQUEST_BODY_BYTES))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            redaction::redact_response,
        ))
        // `layer` only wraps routes registered before it, so this stays last.
        .layer(axum::middleware::from_fn(stamp_request_start))
        .with_state(state)
}

fn bind_tcp_listener(addr: SocketAddr, backlog: u32) -> ServerResult<TcpListener> {
    let socket = if addr.is_ipv4() {
        TcpSocket::new_v4()
    } else {
        TcpSocket::new_v6()
    }
    .map_err(server_io_error)?;

    socket.set_reuseaddr(true).map_err(server_io_error)?;
    socket.bind(addr).map_err(server_io_error)?;
    socket.listen(backlog).map_err(server_io_error)
}

fn server_io_error(error: std::io::Error) -> ServerError {
    ServerError::new(error.to_string())
}

async fn openai_chat_completions(
    State(state): State<ServerState>,
    Extension(started): Extension<RequestStart>,
    peer: Option<Extension<CallerPeer>>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    handle_endpoint(
        state,
        started,
        peer.map(|Extension(peer)| peer).unwrap_or_default(),
        headers,
        body,
        WireFormat::OpenAiChat,
    )
    .await
}

async fn anthropic_messages(
    State(state): State<ServerState>,
    Extension(started): Extension<RequestStart>,
    peer: Option<Extension<CallerPeer>>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    handle_endpoint(
        state,
        started,
        peer.map(|Extension(peer)| peer).unwrap_or_default(),
        headers,
        body,
        WireFormat::AnthropicMessages,
    )
    .await
}

async fn openai_responses(
    State(state): State<ServerState>,
    Extension(started): Extension<RequestStart>,
    peer: Option<Extension<CallerPeer>>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    handle_endpoint(
        state,
        started,
        peer.map(|Extension(peer)| peer).unwrap_or_default(),
        headers,
        body,
        WireFormat::OpenAiResponses,
    )
    .await
}

// Forwards unmatched requests unchanged to the configured API root.
async fn proxy_unmatched(State(state): State<ServerState>, request: HttpRequest) -> Response {
    let Some(base_url) = state.runner.fallback_base_url() else {
        return not_found().await;
    };
    let (mut parts, body) = request.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map_or_else(|| parts.uri.path().to_string(), ToString::to_string);
    strip_hop_by_hop_headers(&mut parts.headers);
    parts.headers.remove(axum::http::header::HOST);
    let url = match fallback_url(base_url, &path_and_query) {
        Ok(url) => url,
        Err(error) => {
            return error_response(
                StatusCode::BAD_GATEWAY,
                error,
                "upstream_error",
                "upstream_error",
            );
        }
    };
    let body = reqwest::Body::wrap_stream(body.into_data_stream());
    match state
        .fallback_http
        .request(parts.method, url)
        .headers(parts.headers)
        .body(body)
        .send()
        .await
    {
        Ok(response) => {
            let response: http::Response<reqwest::Body> = response.into();
            let (mut parts, body) = response.into_parts();
            strip_hop_by_hop_headers(&mut parts.headers);
            Response::from_parts(parts, Body::new(body))
        }
        Err(error) => error_response(
            StatusCode::BAD_GATEWAY,
            error.without_url().to_string(),
            "upstream_error",
            "upstream_error",
        ),
    }
}

fn fallback_url(base_url: &str, path_and_query: &str) -> Result<reqwest::Url, String> {
    let mut url = reqwest::Url::parse(base_url.trim())
        .map_err(|error| format!("invalid fallback base URL: {error}"))?;
    let base_query = url.query().map(str::to_owned);
    url.set_query(None);
    url.set_fragment(None);

    let base_path = url.path().trim_end_matches('/');
    let root_path = [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1",
    ]
    .iter()
    .find_map(|suffix| base_path.strip_suffix(suffix))
    .unwrap_or(base_path);
    let (request_path, request_query) = path_and_query
        .split_once('?')
        .map_or((path_and_query, None), |(path, query)| (path, Some(query)));
    let request_path = request_path.strip_prefix('/').unwrap_or(request_path);
    let target_path = if root_path.is_empty() {
        format!("/{request_path}")
    } else if request_path.is_empty() {
        format!("{root_path}/")
    } else {
        format!("{root_path}/{request_path}")
    };
    url.set_path(&target_path);

    let query = match (base_query, request_query) {
        (Some(base_query), Some(request_query)) => Some(format!("{base_query}&{request_query}")),
        (Some(base_query), None) => Some(base_query),
        (None, Some(request_query)) => Some(request_query.to_owned()),
        (None, None) => None,
    };
    url.set_query(query.as_deref());
    Ok(url)
}

fn strip_hop_by_hop_headers(headers: &mut HeaderMap) {
    let connection_headers = headers
        .get_all(axum::http::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .collect::<Vec<_>>();
    for name in connection_headers {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
}

/// Lazily built HTTP clients for capability engines, keyed by their declared timeout.
mod capability_http {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Default deadline for a capability call that declares none.
    const DEFAULT_TIMEOUT_SECONDS: u64 = 120;

    #[derive(Clone, Default)]
    pub(super) struct ClientSet {
        clients: std::sync::Arc<Mutex<HashMap<u64, reqwest::Client>>>,
    }

    impl ClientSet {
        /// Returns a client for the declared timeout, building it once per timeout value.
        pub(super) fn get(&self, timeout_seconds: Option<u64>) -> Result<reqwest::Client, String> {
            let seconds = timeout_seconds.unwrap_or(DEFAULT_TIMEOUT_SECONDS);
            let mut clients = self
                .clients
                .lock()
                .map_err(|_| "capability http client set is poisoned".to_string())?;
            if let Some(client) = clients.get(&seconds) {
                return Ok(client.clone());
            }
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(seconds))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| error.to_string())?;
            clients.insert(seconds, client.clone());
            Ok(client)
        }
    }
}

/// A bounded label for a failure class, so a cross-child reason stays a fixed vocabulary.
fn composition_failure_label(class: switchyard_llm_client::FailureClass) -> &'static str {
    use switchyard_llm_client::FailureClass;
    match class {
        FailureClass::Transport => "transport",
        FailureClass::Timeout => "timeout",
        FailureClass::RateLimited => "rate_limited",
        FailureClass::TemporarilyUnavailable => "temporarily_unavailable",
        FailureClass::Server => "server",
        FailureClass::ContextWindow => "context_window",
        FailureClass::ProviderPolicy => "provider_policy",
        FailureClass::Auth => "auth",
        FailureClass::Request => "request",
        FailureClass::AccountQuota => "account_quota",
        FailureClass::ModelRetired => "model_retired",
        FailureClass::Other => "other",
    }
}

/// The bounded reason a composite moved off a child, taken from the failure that ended it.
fn cross_reason(
    composition: &switchyard_runner::composition::CompositionMetadata,
    from_child: &str,
) -> &'static str {
    composition
        .children
        .iter()
        .find(|(child, outcome)| {
            child == from_child
                && matches!(
                    outcome,
                    switchyard_runner::composition::ChildOutcome::Failed { .. }
                )
        })
        .and_then(|(_, outcome)| match outcome {
            switchyard_runner::composition::ChildOutcome::Failed { class, .. } => {
                Some(composition_failure_label(*class))
            }
            _ => None,
        })
        .unwrap_or("serving_failure")
}

/// One provider request submitted for a routing decision without an answer-model call.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionEndpointRequest {
    input_format: WireFormat,
    request: Value,
}

/// Selects a target while still allowing the algorithm's classifier and judge calls.
async fn decision(
    State(state): State<ServerState>,
    headers: HeaderMap,
    body: std::result::Result<Json<DecisionEndpointRequest>, JsonRejection>,
) -> Response {
    let body = match body {
        Ok(Json(body)) if body.request.is_object() => body,
        Ok(_) => {
            return invalid_body_error(StatusCode::BAD_REQUEST, "request must be a JSON object");
        }
        Err(error) => {
            return invalid_body_error(
                error.status(),
                format!("Request body must be valid JSON: {error}"),
            );
        }
    };
    let input_format = body.input_format;
    let (route, request) = match resolve_route(
        &state,
        metadata_from_headers(headers),
        body.request,
        input_format,
    ) {
        Ok(resolved) => resolved,
        Err(response) => return response,
    };
    let route_model = request
        .llm_request
        .model
        .as_deref()
        .map(ModelId::from)
        .unwrap_or_default();

    let Some(route) = state.route_for_model(&route) else {
        return error_response(
            StatusCode::NOT_FOUND,
            format!("No route registered for model {route}"),
            "model_not_found",
            "model_not_found",
        );
    };
    let mut outcome = match route.decide(request).await {
        Ok(outcome) => outcome,
        Err(error) => return runner_error(error),
    };
    let response = match outcome.response.take() {
        Some(response) => {
            let aggregate = match response.llm_response.into_agg().await {
                Ok(aggregate) => aggregate,
                Err(error) => return client_error(&error),
            };
            // The request moved into the decision run, so its namespace mapping
            // is gone by here. A Codex tool call in this preview keeps its
            // qualified name.
            match encode_aggregated_response(
                &aggregate,
                input_format,
                outcome.selected_model_id().ok().map(ModelId::as_str),
            ) {
                Ok(response) => Some(response),
                Err(error) => return server_error(error.to_string()),
            }
        }
        None => None,
    };
    match state.decision_response(&route_model, &outcome, response) {
        Some(response) => Json(response).into_response(),
        None => {
            server_error("routing outcome contains a model with no callable target configuration")
        }
    }
}

/// Anthropic token counting against the route's explicitly configured target.
async fn anthropic_count_tokens(
    State(state): State<ServerState>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match llm_json_body(body) {
        Ok(body) => body,
        Err((status, message)) => {
            return anthropic_error_response(invalid_body_error(status, message));
        }
    };
    let (route, request) = match resolve_route(
        &state,
        metadata_from_headers(headers),
        body,
        WireFormat::AnthropicMessages,
    ) {
        Ok(resolved) => resolved,
        Err(response) => return anthropic_error_response(response),
    };
    // Token counting runs through one concrete target of a leaf route, so it resolves one here.
    let Some(route) = state.route_for_model(&route) else {
        return anthropic_error_response(error_response(
            StatusCode::NOT_FOUND,
            format!("No route registered for model {route}"),
            "model_not_found",
            "model_not_found",
        ));
    };
    anthropic_error_response(
        match route
            .call_auxiliary(request, AuxiliaryOperation::AnthropicCountTokens)
            .await
        {
            Ok(payload) => (StatusCode::OK, Json(payload)).into_response(),
            Err(RunnerError::AuxiliaryUnsupported) => error_response(
                StatusCode::BAD_REQUEST,
                "route has no Anthropic target for token counting",
                "invalid_request_error",
                "count_tokens_unsupported",
            ),
            Err(RunnerError::Client(error)) => client_error(&error),
            Err(error) => server_error(error.to_string()),
        },
    )
}

async fn openai_responses_input_tokens(
    State(state): State<ServerState>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    openai_responses_auxiliary(
        state,
        headers,
        body,
        AuxiliaryOperation::ResponsesInputTokens,
    )
    .await
}

async fn openai_responses_compact(
    State(state): State<ServerState>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    openai_responses_auxiliary(state, headers, body, AuxiliaryOperation::ResponsesCompact).await
}

// Resolves route aliases and configured credentials before calling a model-bearing Responses API.
async fn openai_responses_auxiliary(
    state: ServerState,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
    operation: AuxiliaryOperation,
) -> Response {
    let body = match llm_json_body(body) {
        Ok(body) => body,
        Err((status, message)) => {
            return render_error_response(
                invalid_body_error(status, message),
                WireFormat::OpenAiResponses,
            );
        }
    };
    let (route, request) = match resolve_route(
        &state,
        metadata_from_headers(headers),
        body,
        WireFormat::OpenAiResponses,
    ) {
        Ok(resolved) => resolved,
        Err(response) => return render_error_response(response, WireFormat::OpenAiResponses),
    };
    let Some(route) = state.route_for_model(&route) else {
        return error_response(
            StatusCode::NOT_FOUND,
            format!("No route registered for model {route}"),
            "model_not_found",
            "model_not_found",
        );
    };
    let result = route.call_auxiliary(request, operation).await;
    render_error_response(
        match result {
            Ok(payload) => (StatusCode::OK, Json(payload)).into_response(),
            Err(RunnerError::AuxiliaryUnsupported) => error_response(
                StatusCode::BAD_REQUEST,
                "route has no OpenAI Responses target",
                "invalid_request_error",
                "responses_auxiliary_unsupported",
            ),
            Err(RunnerError::Client(error)) => client_error(&error),
            Err(error) => server_error(error.to_string()),
        },
        WireFormat::OpenAiResponses,
    )
}

async fn handle_endpoint(
    state: ServerState,
    started: RequestStart,
    peer: CallerPeer,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
    wire_format: WireFormat,
) -> Response {
    let span = observability::request_span(&headers);
    handle_endpoint_inner(state, started, peer, headers, body, wire_format)
        .instrument(span)
        .await
}

async fn handle_endpoint_inner(
    state: ServerState,
    started: RequestStart,
    peer: CallerPeer,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, JsonRejection>,
    wire_format: WireFormat,
) -> Response {
    let mut metadata = metadata_from_headers(headers);
    // A stream-terminal warning cannot be attributed to a request by timestamp, and no
    // live caller supplies this header (measured 313/313 empty), so a request arriving
    // without an id is given one here. The same value then reaches the terminal request
    // log and the stream wrappers, which is what makes the two lines joinable.
    if metadata
        .correlation_id
        .as_deref()
        .unwrap_or_default()
        .is_empty()
    {
        metadata.correlation_id = Some(next_synthetic_request_id());
    }
    let routing_log_context = state
        .routing_log
        .as_ref()
        .map(|_| routing_log::RoutingLogContext::from_metadata(&metadata));
    // Shape is read before the body is consumed so a request that fails before
    // translation still carries message/tool/reasoning counts on its log line.
    let shape = body.as_ref().ok().map_or_else(
        || request_shape(&Value::Null, wire_format),
        |body| request_shape(&body.0, wire_format),
    );
    let requested_model = body
        .as_ref()
        .ok()
        .and_then(|body| body.0.get("model"))
        .and_then(Value::as_str)
        .map(str::to_string);
    // Route class (passthrough leaf vs composite cascade) is runner-owned state;
    // reading it here keeps the classification in one place instead of inferring
    // it from the name.
    let algorithm = requested_model.as_deref().and_then(|model| {
        state
            .runner
            .models()
            .find(|info| info.id.as_str() == model)
            .map(|info| info.algorithm.to_string())
    });
    // Shadow context admission, computed before the body is consumed and reported
    // only: nothing here refuses a request.
    let admission = match (requested_model.as_deref(), body.as_ref()) {
        (Some(model), Ok(Json(value))) => Some(shadow_admission(&state, model, value)),
        _ => None,
    };
    let request_log = RequestLogContext {
        started: started.0,
        wire_format,
        requested_model,
        streaming: body
            .as_ref()
            .ok()
            .and_then(|body| body.0.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        session_id: metadata.session_id.clone(),
        correlation_id: metadata.correlation_id.clone(),
        shape,
        caller_peer: (!peer.0.is_empty()).then_some(peer.0),
        algorithm,
        admission,
    };

    // Axum drops this future when the downstream client disconnects before the
    // response is written, which cancels the run and its upstream calls. The guard
    // keeps that terminal state observable: the `emit` path below never runs for an
    // abandoned buffered request.
    let mut request_log = RequestLogGuard(Some(request_log));

    let response = match llm_json_body(body) {
        Ok(body) => {
            handle_llm_request(
                state,
                started,
                metadata,
                body,
                wire_format,
                routing_log_context,
            )
            .await
        }
        Err((status, message)) => invalid_body_error(status, message),
    };
    let response = render_error_response(response, wire_format);
    metrics::record_client_response(response.status().as_u16());
    request_log.emit(&response);
    response
}

/// A bounded, opaque request id for a request that arrived without one.
///
/// Only used when the caller supplied no id. A per-process random salt plus a monotonic
/// counter keeps the value unique within the process without repeating a caller's value,
/// and it is fixed-length and identifier-shaped so it cannot carry request content. It is
/// deliberately not derived from the prompt, the peer address or the model.
fn next_synthetic_request_id() -> String {
    use std::hash::{BuildHasher, Hasher};

    static SALT: OnceLock<u64> = OnceLock::new();
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let salt = *SALT.get_or_init(|| {
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    });
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sy{salt:016x}{counter:08x}")
}

fn llm_json_body(
    body: std::result::Result<Json<Value>, JsonRejection>,
) -> std::result::Result<Value, (StatusCode, String)> {
    match body {
        Ok(Json(value)) if value.is_object() => Ok(value),
        Ok(_) => Err((
            StatusCode::BAD_REQUEST,
            "Request body must be a JSON object".to_string(),
        )),
        Err(error) => Err((
            error.status(),
            format!("Request body must be valid JSON: {error}"),
        )),
    }
}

/// Decode `body`, resolve the route named by its `model`, and build the
/// [`Request`]. Shared by the completion and `count_tokens` handlers. Returns
/// the resolved route and the built request — or an error [`Response`]
/// (invalid body, empty `model` → 400, unknown route → 404).
// Both callers immediately return the `Err(Response)` as the HTTP response, so
// the large error type is intentional, not propagated up a call stack.
#[allow(clippy::type_complexity, clippy::result_large_err)]
fn resolve_route(
    state: &ServerState,
    metadata: Metadata,
    mut body: Value,
    wire_format: WireFormat,
) -> std::result::Result<(String, Request), Response> {
    // Only trusted translation hops may supply exact request preservation state.
    // Strip it before decoding and retaining the raw body for upstream replay.
    if let Some(metadata) = body.get_mut("metadata").and_then(Value::as_object_mut) {
        metadata.remove(switchyard_translation::util::SWITCHYARD_METADATA_KEY);
    }
    // A caller and this deployment may spell the same video part differently: the provider
    // accepts exactly one form, and the Chat spelling is what several clients (including
    // Turnstone's own Responses client) send. Translate the spelling before decoding, so a
    // same-format forward carries the accepted shape; anything that cannot be mapped is
    // refused below with a reason instead of reaching the provider as an opaque error.
    if wire_format == WireFormat::OpenAiResponses {
        request_fit::normalize_responses_video_parts(&mut body);
    }
    let llm_request = decode_request(wire_format, &body)
        .map_err(|error| invalid_body_error(StatusCode::BAD_REQUEST, error.to_string()))?;
    let requested_model = llm_request
        .model
        .clone()
        .filter(|model| !model.trim().is_empty())
        .ok_or_else(|| {
            error_response(
                StatusCode::BAD_REQUEST,
                "request body must include a non-empty string `model`",
                "invalid_request_error",
                "invalid_request_error",
            )
        })?;
    // A composite is servable exactly like a leaf. Ingress reads the advertised capabilities
    // (a leaf's own, or a composite's declared guarantee) and then hands execution to the
    // runner seam, which resolves either kind without this crate choosing between them.
    let Some(route_capabilities) = state.runner.route_capabilities(&requested_model) else {
        return Err(error_response(
            StatusCode::NOT_FOUND,
            format!("No route registered for model {requested_model}"),
            "model_not_found",
            "model_not_found",
        ));
    };
    if let Some(Err(RunnerError::IncompatibleCallerFormat(caller_auth))) = state
        .route_for_model(&requested_model)
        .map(|route| route.check_caller_format(wire_format))
    {
        let (provider, expected_endpoint) = match caller_auth {
            CallerAuthKind::Anthropic => ("Anthropic", "/v1/messages"),
            CallerAuthKind::OpenAi => ("OpenAI", "/v1/chat/completions or /v1/responses"),
        };
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "route {requested_model} forwards an {provider} login; call it through {expected_endpoint}",
            ),
            "invalid_request_error",
            "invalid_request_error",
        ));
    }
    if let Some(capability) =
        request_fit::unsupported_capability(route_capabilities, &llm_request, &body)
    {
        // `vision` is a declaration about images. Video and audio have no declaration at
        // all, so saying they "declare ... = false" would name a field the config lacks.
        // A carrier refusal is neither: the medium is supported, the form the request
        // supplies it in is not, and the caller needs to hear that difference.
        let detail = match capability {
            "video" | "audio" => format!(
                "route {requested_model} cannot accept {capability} input: this deployment \
                 declares no {capability}-capable target"
            ),
            "image_carrier" => format!(
                "route {requested_model} cannot accept an image supplied on that carrier: \
                 the targets behind it serve the other form (inline bytes vs a remote URL)"
            ),
            "video_carrier" => format!(
                "route {requested_model} cannot accept video supplied on that carrier: \
                 the targets behind it serve the other form (inline bytes vs a remote URL)"
            ),
            _ => format!("route {requested_model} declares {capability} = false"),
        };
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("{detail}; remove the unsupported input or select another route"),
            "invalid_request_error",
            "unsupported_capability",
        ));
    }
    // A same-format request is forwarded verbatim, so a video part this surface cannot
    // express would reach the provider unchanged and come back as an opaque upstream error.
    // Only the Responses surface is checked: the Chat spelling is the one measured to work,
    // and refusing shapes there would risk breaking a path that is proven.
    if wire_format == WireFormat::OpenAiResponses
        && let Some(issue) = request_fit::unsupported_responses_video_part(&body)
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "route {requested_model} cannot send this video part on the OpenAI Responses \
                 surface: {} (`{}`). Supply video as {{\"type\":\"input_video\",\
                 \"video_url\":\"<https URL or data: URI>\"}}",
                issue.detail, issue.part_type
            ),
            "invalid_request_error",
            "invalid_video_part",
        ));
    }
    let request = Request {
        llm_request,
        raw_request: Some(body),
        route_reasoning_policy: None,
        route_reasoning_effort: None,
        metadata: Some(metadata),
    };
    // The caller keeps the requested name, not a resolved leaf: the runner seam resolves leaf
    // or composite at execution time.
    Ok((requested_model, request))
}

/// Resolves and executes an LLM request, attaching route identity when durable logging is enabled.
async fn handle_llm_request(
    state: ServerState,
    started: RequestStart,
    metadata: Metadata,
    body: Value,
    wire_format: WireFormat,
    routing_log_context: Option<routing_log::RoutingLogContext>,
) -> Response {
    let cache_probe = state.track_cache_eligibility.then(|| prefix_probe(&body));
    // Captured before `resolve_route` consumes `metadata`, so a stream-terminal warning
    // can name the same request the terminal log line names.
    let correlation_id = metadata.correlation_id.clone();
    let (route, request) = match resolve_route(&state, metadata, body, wire_format) {
        Ok(resolved) => resolved,
        Err(response) => return response,
    };
    let routing_log_context = routing_log_context.map(|context| {
        context.with_route(
            request.llm_request.model.as_deref().unwrap_or_default(),
            state
                .route_for_model(&route)
                .map(|route| route.algorithm_name())
                .unwrap_or("composite"),
        )
    });
    // Only the Codex namespace mapping is needed downstream, not the whole request.
    let request_extensions = request.llm_request.extensions.clone();
    let selection: Arc<Mutex<Option<SelectionTrace>>> = Arc::new(Mutex::new(None));
    let observer = stats_observer(
        state.stats.clone(),
        state.routing_log.clone().zip(routing_log_context.clone()),
        request.llm_request.model.clone().unwrap_or_default(),
        Some(Arc::clone(&selection)),
    );

    // The routing log borrows the request, so the route id is taken before it is moved.
    let route_id = request.llm_request.model.clone().unwrap_or_default();
    // Execution goes through the runner seam, so a composite route is served the same way
    // as a leaf without tier behaviour reaching this crate.
    let execution = state
        .runner
        .execute_route(&route_id, request, Some(observer))
        .await;
    // Written before the outcome is matched, so a refusal that never contacted a provider is
    // recorded as well as a served request. `take` empties the slot: one decision, one line.
    if let (Some(log), Some(context)) = (state.routing_log.as_ref(), routing_log_context.as_ref())
        && let Some(trace) = selection.lock().take()
    {
        log.append_decision(context.clone(), &trace);
    }
    let execution = match execution {
        Ok(execution) => execution,
        Err(RunnerError::UnsupportedCapability { model, capability }) => {
            // A valid request that no eligible route can serve is the caller's problem, not a
            // deployment fault, so it must not be reported as a server failure. A carrier
            // refusal names a form, not a missing media type, so it reads as one.
            let requirement = match capability {
                "image_carrier" => {
                    "an image supplied on that carrier (every candidate serves the other form)"
                }
                "video_carrier" => {
                    "video supplied on that carrier (every candidate serves the other form)"
                }
                // A caller-supplied effort the provider refuses is not silently stripped:
                // saying so is the difference between the caller changing the request and the
                // caller believing an effort was applied that never left the router.
                "unsupported_reasoning_effort" => {
                    "a reasoning_effort the model accepts (every candidate refuses the one \
                     requested, and dropping it would run a different reasoning mode)"
                }
                "output_budget_below_thinking_floor" => {
                    "a larger max_output_tokens (this model cannot answer before its thinking \
                     has used that budget)"
                }
                other => other,
            };
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("no eligible route for model {model:?}: requires {requirement}"),
                "invalid_request_error",
                "unsupported_capability",
            );
        }
        Err(RunnerError::Held { model, reason }) => {
            // The alias is declared, so this is not an unknown model, and no change to the
            // request would help, so it is not a capability refusal either. The provider
            // withdrew the model; say that, in its own words, and always answer locally —
            // a held target never reaches a provider and is never replaced by a live one.
            return error_response(
                StatusCode::GONE,
                format!("model {model:?} is held and cannot serve: {reason}"),
                "invalid_request_error",
                "model_held",
            );
        }
        Err(RunnerError::StateConflict(message)) => {
            return error_response(
                StatusCode::CONFLICT,
                message,
                "invalid_request_error",
                "state_conflict",
            );
        }

        Err(error) => {
            if let RunnerError::Algorithm(LibsyError::ClientCall {
                target,
                source:
                    LlmClientError::ResponseStateLimitExceeded { .. }
                    | LlmClientError::ResponseStateConflict,
            }) = &error
            {
                state.stats.record_response_error(target);
            }
            return runner_error(error);
        }
    };
    // Composition facts outlive the streaming wrapper, so they are shared with it rather
    // than borrowed from a local. An Arc keeps one copy for both readers and is dropped
    // when the stream ends, so a long-lived router does not grow.
    let composition_ref: Option<Arc<switchyard_runner::composition::CompositionMetadata>> =
        execution.composition.clone().map(Arc::new);

    // Composition context is carried alongside the answer for telemetry only. The child's own
    // routing and observations are untouched, and the serving crate reconstructs nothing:
    // every value here was already decided by the runner.
    if let Some(composition) = execution.composition.as_ref() {
        tracing::debug!(
            parent_route = %composition.parent_route,
            child_route = %composition.child_route,
            final_target = %composition.final_target,
            crossed_child = composition.crossed_child,
            cross_child_reason = composition.cross_child_reason().as_deref().unwrap_or(""),
            "whole-route composition",
        );
        // Every child attempt, in order, including one skipped for capability. A skipped
        // target never reached a provider, which is precisely why this needs its own
        // signal: it leaves no failure, retry or cooldown trace anywhere else.
        let mut previous_failed: Option<&str> = None;
        for (child, outcome) in &composition.children {
            let (outcome_label, capability) = match outcome {
                switchyard_runner::composition::ChildOutcome::Skipped { capability } => {
                    ("skipped_ineligible", *capability)
                }
                switchyard_runner::composition::ChildOutcome::Served { .. } => ("selected", "none"),
                switchyard_runner::composition::ChildOutcome::Failed { class, .. } => {
                    ("attempt_failed", composition_failure_label(*class))
                }
            };
            metrics::record_composition_attempt(
                &composition.parent_route,
                child,
                match outcome {
                    switchyard_runner::composition::ChildOutcome::Served { target } => target,
                    switchyard_runner::composition::ChildOutcome::Skipped { .. } => "",
                    switchyard_runner::composition::ChildOutcome::Failed { .. } => "",
                },
                outcome_label,
                capability,
            );
            if outcome_label == "attempt_failed" {
                previous_failed = Some(child);
            } else if let Some(from) = previous_failed
                && !matches!(
                    outcome,
                    switchyard_runner::composition::ChildOutcome::Skipped { .. }
                )
            {
                metrics::record_composition_cross(
                    &composition.parent_route,
                    from,
                    child,
                    cross_reason(composition, from),
                );
                previous_failed = None;
            }
        }
    }
    let RunOutput {
        selected_model,
        response,
    } = execution.output;
    // The response carries the candidate that actually served it. Fall back to the routing
    // selection for algorithms that return a response without an offloaded model call.
    let served_model = response.served_model().cloned().or(Some(selected_model));
    let mut response = if let Some(served_model) = served_model.as_ref() {
        let cache_eligible = cache_probe
            .as_ref()
            .map(|probe| state.stats.prefix_eligibility(served_model, probe))
            .unwrap_or(0.0);
        // The economics attribution: the provider that served the request and the
        // route the caller addressed. For a composed route the parent is the route
        // the caller asked for and the child is the one that served it, so both are
        // recorded rather than collapsing to the leaf.
        let attribution = economics::metrics::UsageAttribution::resolve(
            &state.classification,
            &route_id,
            composition_ref
                .as_ref()
                .map(|composition| composition.child_route.as_str()),
            served_model.as_str(),
        );
        usage_metrics::observe(
            response,
            state.stats,
            usage_metrics::ObservationContext {
                model: served_model.as_str().to_string(),
                started: started.0,
                cache_eligible,
                routing_log: state.routing_log.zip(routing_log_context),
                composition: composition_ref,
                attribution,
                calendar: Arc::clone(&state.calendar),
                correlation_id: correlation_id.clone(),
            },
        )
    } else {
        response
    };

    let upstream_headers = std::mem::take(&mut response.upstream_headers);
    let response_model = served_model.as_ref().map(ToString::to_string);
    let mut response = match into_http_response(
        response,
        wire_format,
        response_model,
        request_extensions,
        Arc::clone(&state.redactor),
        correlation_id,
    ) {
        Ok(response) => response,
        Err(error) => return server_error(error.to_string()),
    };
    // Forward upstream headers before Switchyard writes its own so any header
    // this server emits always overrides an upstream echo of the same name.
    let response_headers = response.headers_mut();
    for (name, value) in upstream_headers.iter() {
        if !should_forward_upstream_header(name) {
            continue;
        }
        response_headers.append(name.clone(), value.clone());
    }
    if let Some(served_model) = served_model.as_ref() {
        attach_routing_headers(&mut response, served_model.as_str());
    }
    // Route identity for the terminal log line. `route` is what the caller asked for;
    // a composite's facts say which child actually served and whether the request
    // crossed children. Attached to the HTTP response because that is what the log
    // guard reads when it emits, so the log line and the routing record agree.
    let mut route_log = RequestLogRoute::default();
    if let Some(composition) = execution.composition.as_ref() {
        route_log.parent_route = Some(composition.parent_route.clone());
        route_log.child_route = Some(composition.child_route.clone());
        route_log.final_target = Some(composition.final_target.clone());
        route_log.crossed_child = composition.crossed_child;
        route_log.cross_child_reason = composition.cross_child_reason();
    }
    response.extensions_mut().insert(route_log);
    response
}

/// Holds the request log context until the request reaches a terminal state.
/// Dropping the guard with the context still in place means the handler future was
/// cancelled — the client left before a response existed — so the run is reported
/// as abandoned rather than silently disappearing.
struct RequestLogGuard(Option<RequestLogContext>);

impl RequestLogGuard {
    // Emits the normal terminal event and disarms the cancellation path.
    fn emit(&mut self, response: &Response) {
        if let Some(context) = self.0.take() {
            context.emit(response);
        }
    }
}

impl Drop for RequestLogGuard {
    fn drop(&mut self) {
        if let Some(context) = self.0.take() {
            context.emit_cancelled();
        }
    }
}

// Bit set of every reasoning representation present in a request. A request can
// legitimately carry more than one at once (a `reasoning_details` array beside a
// `reasoning_content` string, or several kinds across different turns), and a
// single discriminator would hide that. The labels are type names only.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ReasoningKinds(u8);

impl ReasoningKinds {
    const CONTENT: u8 = 1 << 0;
    const DETAILS: u8 = 1 << 1;
    // A Responses `type: "reasoning"` input item.
    const ITEM: u8 = 1 << 2;
    // Anthropic `thinking` / `redacted_thinking` content block.
    const THINKING: u8 = 1 << 3;

    fn insert(&mut self, bit: u8) {
        self.0 |= bit;
    }

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    // Stable, order-fixed label list; `none` when no representation was seen.
    fn labels(self) -> String {
        if self.is_empty() {
            return "none".to_string();
        }
        let mut out = Vec::new();
        for (bit, label) in [
            (Self::CONTENT, "reasoning_content"),
            (Self::DETAILS, "reasoning_details"),
            (Self::ITEM, "reasoning_item"),
            (Self::THINKING, "thinking"),
        ] {
            if self.0 & bit != 0 {
                out.push(label);
            }
        }
        out.join("+")
    }
}

// Sanitized fields logged for every request, success and failure, so a
// downstream HTTP status can be correlated with the provider's own logs. Shape
// only: no message bodies, no reasoning text, no error message content.
struct RequestShape {
    message_count: usize,
    tool_count: usize,
    reasoning: ReasoningKinds,
}

// Reads only structure out of the raw body: message/tool counts and which
// reasoning representations are present. Values are counts and type
// discriminators, never content.
fn request_shape(body: &Value, wire_format: WireFormat) -> RequestShape {
    fn count_tools(request: &serde_json::Map<String, Value>) -> usize {
        request
            .get("tools")
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    }
    // Every representation is recorded, not just the first one found: a request
    // that mixes `reasoning_details` and `reasoning_content` must report both.
    fn reasoning_in_messages(messages: &[Value], kinds: &mut ReasoningKinds) {
        for message in messages {
            let Some(message) = message.as_object() else {
                continue;
            };
            if message
                .get("reasoning_details")
                .and_then(Value::as_array)
                .is_some_and(|details| !details.is_empty())
            {
                kinds.insert(ReasoningKinds::DETAILS);
            }
            for field in ["reasoning_content", "reasoning"] {
                if message
                    .get(field)
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
                {
                    kinds.insert(ReasoningKinds::CONTENT);
                }
            }
        }
    }
    // Anthropic carries reasoning as content blocks on the message, so the
    // block-level scan is separate from the top-level Chat fields.
    fn reasoning_in_blocks(content: Option<&Value>, kinds: &mut ReasoningKinds) {
        let Some(blocks) = content.and_then(Value::as_array) else {
            return;
        };
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("thinking") | Some("redacted_thinking") => {
                    kinds.insert(ReasoningKinds::THINKING)
                }
                Some("reasoning_text") | Some("summary_text") => {
                    kinds.insert(ReasoningKinds::CONTENT)
                }
                _ => {}
            }
        }
    }
    match wire_format {
        WireFormat::OpenAiChat | WireFormat::AnthropicMessages => {
            let mut shape = RequestShape {
                message_count: 0,
                tool_count: 0,
                reasoning: ReasoningKinds::default(),
            };
            if let Some(object) = body.as_object() {
                shape.tool_count = count_tools(object);
                if let Some(messages) = object.get("messages").and_then(Value::as_array) {
                    shape.message_count = messages.len();
                    reasoning_in_messages(messages, &mut shape.reasoning);
                    for message in messages {
                        reasoning_in_blocks(message.get("content"), &mut shape.reasoning);
                    }
                    shape.tool_count += messages
                        .iter()
                        .filter(|message| {
                            message
                                .get("tool_calls")
                                .and_then(Value::as_array)
                                .is_some_and(|calls| !calls.is_empty())
                        })
                        .count();
                }
            }
            shape
        }
        WireFormat::OpenAiResponses => {
            let mut shape = RequestShape {
                message_count: 0,
                tool_count: 0,
                reasoning: ReasoningKinds::default(),
            };
            if let Some(object) = body.as_object() {
                shape.tool_count = count_tools(object);
                if let Some(items) = object.get("input").and_then(Value::as_array) {
                    shape.message_count = items.len();
                    for item in items {
                        let Some(item) = item.as_object() else {
                            continue;
                        };
                        match item.get("type").and_then(Value::as_str) {
                            Some("reasoning") => shape.reasoning.insert(ReasoningKinds::ITEM),
                            Some("function_call") => shape.tool_count += 1,
                            _ => {}
                        }
                        reasoning_in_blocks(item.get("content"), &mut shape.reasoning);
                    }
                }
            }
            shape
        }
    }
}

// Composite facts resolved by the runner for one request. Present only when a
// composite served it; a leaf route carries none, which is itself the signal.
#[derive(Clone, Default)]
struct RequestLogRoute {
    parent_route: Option<String>,
    child_route: Option<String>,
    final_target: Option<String>,
    crossed_child: bool,
    cross_child_reason: Option<String>,
}

// Shadow context admission for one request, for reporting only.
//
// Borrows the body: cloning a multi-megabyte history to compute numbers that are
// only logged would cost real memory on every request.
#[derive(Clone, Debug)]
struct AdmissionShadow {
    decision: &'static str,
    limit_source: &'static str,
    estimated_input_tokens: u64,
    completion_reserve: u64,
    effective_limit: u32,
    over_by_tokens: u64,
    // Set for a composite: how many children would be skipped for size, and
    // whether any child could have taken the request.
    children_total: usize,
    children_skipped_for_size: usize,
}

fn shadow_admission(state: &ServerState, model: &str, body: &Value) -> AdmissionShadow {
    let reserve = context_shadow::completion_reserve(body);
    let opaque = has_opaque_reasoning(body);
    let overhead = context_shadow::provider_reasoning_overhead(opaque, 0);
    let estimate = request_fit::estimate_input_tokens;

    let mut shadow = AdmissionShadow {
        decision: "unknown",
        limit_source: "undeclared",
        estimated_input_tokens: estimate(body),
        completion_reserve: reserve,
        effective_limit: 0,
        over_by_tokens: 0,
        children_total: 0,
        children_skipped_for_size: 0,
    };

    match state.runner.select(model) {
        Ok(Selection::Composite(spec)) => {
            let child_limits: Vec<Option<u32>> = spec
                .children
                .iter()
                .map(|child| {
                    state
                        .runner
                        .route_capabilities(child)
                        .and_then(|caps| caps.context_window)
                })
                .collect();
            let advertised = state
                .runner
                .route_capabilities(model)
                .and_then(|caps| caps.context_window);
            let composite = context_shadow::evaluate_composite(
                &child_limits,
                body,
                reserve,
                overhead,
                advertised,
                estimate,
            );
            shadow.children_total = composite.children.len();
            shadow.children_skipped_for_size = composite.skipped_for_size.len();
            // The composite verdict is "can any child take it", never "can the
            // smallest child": a child whose window is too small is skipped before
            // any provider call, so it does not make the request unservable.
            shadow.decision = if composite.any_child_admits {
                "admit"
            } else if composite
                .children
                .iter()
                .any(|child| child.decision == context_shadow::ShadowDecision::AdmitUncertain)
            {
                "admit_uncertain"
            } else {
                "refuse"
            };
            shadow.limit_source = if composite.widest_child_limit.is_some() {
                "declared"
            } else {
                "composite_incomplete"
            };
            shadow.effective_limit = composite.widest_child_limit.unwrap_or(0);
        }
        _ => {
            let limit = state
                .runner
                .route_capabilities(model)
                .and_then(|caps| caps.context_window);
            let source = if limit.is_some() {
                context_shadow::LimitSource::Declared
            } else {
                context_shadow::LimitSource::Undeclared
            };
            let accounting =
                context_shadow::evaluate(body, reserve, overhead, limit, source, estimate);
            shadow.decision = accounting.decision.as_str();
            shadow.limit_source = accounting.limit_source.as_str();
            shadow.effective_limit = accounting.effective_limit.unwrap_or(0);
            shadow.over_by_tokens = accounting.over_by_tokens;
        }
    }
    shadow
}

// Whether the body carries reasoning whose length cannot be measured: ciphertext,
// or a Responses reasoning item with an opaque payload. Key presence only.
fn has_opaque_reasoning(body: &Value) -> bool {
    let chat = body
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                message
                    .get("reasoning_details")
                    .and_then(Value::as_array)
                    .is_some_and(|details| {
                        details
                            .iter()
                            .any(|detail| detail.get("encrypted_content").is_some())
                    })
            })
        });
    chat || body
        .get("input")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.get("type").and_then(Value::as_str) == Some("reasoning")
                    && item.get("encrypted_content").is_some()
            })
        })
}

// Request metadata held until the terminal response determines the event level.
struct RequestLogContext {
    started: Instant,
    wire_format: WireFormat,
    requested_model: Option<String>,
    streaming: bool,
    session_id: Option<String>,
    correlation_id: Option<String>,
    shape: RequestShape,
    // Transport peer, when the listener exposes it. Non-spoofable; unlike a
    // caller-supplied header it cannot be forged by the request itself.
    caller_peer: Option<String>,
    algorithm: Option<String>,
    // Shadow context admission. Reported only; nothing is refused.
    admission: Option<AdmissionShadow>,
}

// Error text carried separately so terminal logging never consumes an HTTP body.
#[derive(Clone)]
struct RequestLogError(String);

// Failure-only diagnostics that survive until the terminal log line is emitted.
// The provider's request id is the only identifier this side reads off an error
// body; the message text itself is never logged.
#[derive(Clone, Default)]
struct RequestLogFailure {
    error_class: &'static str,
    upstream_request_id: Option<String>,
}

impl RequestLogFailure {
    // Extracts the provider's own request identifier.
    //
    // The rule lives in `switchyard_protocol::correlation`, so the client that decides
    // whether an error body already names a request and this reader that reports it
    // cannot disagree about where an id may live. They did once: the writer checked only
    // structured fields while this reader also accepted provider prose, so a body whose
    // only id was prose had a header id injected over it and this reader then reported the
    // injected value instead of the provider's own.
    //
    // Only the matched identifier is returned; the surrounding message is never retained,
    // copied into a log field, or returned to the caller.
    fn from_error_body(body: &str) -> Option<String> {
        let document =
            serde_json::from_str::<Value>(body).unwrap_or_else(|_| Value::String(body.to_string()));
        switchyard_protocol::correlation::provider_request_id(&document)
    }
}

impl RequestLogContext {
    fn emit(self, response: &Response) {
        let selected_model = response
            .headers()
            .get(HEADER_SELECTED_MODEL)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        let duration_ms = self.started.elapsed().as_secs_f64() * 1_000.0;
        let error = response
            .extensions()
            .get::<RequestLogError>()
            .map(|error| error.0.as_str())
            .unwrap_or("");
        let failure = response
            .extensions()
            .get::<RequestLogFailure>()
            .cloned()
            .unwrap_or_default();
        // A failed request carries no upstream response headers: the client turns a
        // non-success status into an error and drops them, so the id a failure
        // reports can only come from its error body -- a structured field or the
        // provider's own prose. Reading a forwarded header here would be dead code
        // that claims a capability the failure path does not have.
        let upstream_request_id = failure.upstream_request_id.clone();

        // Composite facts are decided by the runner and carried on the response for
        // telemetry; absent on a leaf route, which is itself meaningful.
        let route = response
            .extensions()
            .get::<RequestLogRoute>()
            .cloned()
            .unwrap_or_default();

        macro_rules! emit {
            ($level:expr, $message:literal) => {
                tracing::event!(
                    target: "switchyard_server::request",
                    $level,
                    wire_format = %self.wire_format,
                    status = response.status().as_u16(),
                    requested_model = self.requested_model.as_deref().unwrap_or(""),
                    algorithm = self.algorithm.as_deref().unwrap_or(""),
                    selected_model,
                    parent_route = route.parent_route.as_deref().unwrap_or(""),
                    child_route = route.child_route.as_deref().unwrap_or(""),
                    final_target = route.final_target.as_deref().unwrap_or(""),
                    crossed_child = route.crossed_child,
                    cross_child_reason = route.cross_child_reason.as_deref().unwrap_or(""),
                    streaming = self.streaming,
                    session_id = self.session_id.as_deref().unwrap_or(""),
                    correlation_id = self.correlation_id.as_deref().unwrap_or(""),
                    caller_peer = self.caller_peer.as_deref().unwrap_or(""),
                    upstream_request_id = upstream_request_id.as_deref().unwrap_or(""),
                    error_class = failure.error_class,
                    message_count = self.shape.message_count,
                    tool_count = self.shape.tool_count,
                    reasoning_kinds = %self.shape.reasoning.labels(),
                    ctx_estimated_input_tokens = self
                        .admission
                        .as_ref()
                        .map_or(0, |a| a.estimated_input_tokens),
                    ctx_completion_reserve = self
                        .admission
                        .as_ref()
                        .map_or(0, |a| a.completion_reserve),
                    ctx_effective_limit = self.admission.as_ref().map_or(0, |a| a.effective_limit),
                    ctx_limit_source = self.admission.as_ref().map_or("", |a| a.limit_source),
                    ctx_shadow_decision = self.admission.as_ref().map_or("", |a| a.decision),
                    ctx_shadow_over_by = self.admission.as_ref().map_or(0, |a| a.over_by_tokens),
                    ctx_children_total = self.admission.as_ref().map_or(0, |a| a.children_total),
                    ctx_children_skipped_for_size = self
                        .admission
                        .as_ref()
                        .map_or(0, |a| a.children_skipped_for_size),
                    handling_duration_ms = duration_ms,
                    error,
                    $message
                )
            };
        }

        match request_log_level(response.status()) {
            Level::ERROR => emit!(Level::ERROR, "LLM request failed"),
            Level::WARN => emit!(Level::WARN, "LLM request failed"),
            _ => emit!(Level::INFO, "LLM request handled"),
        }
    }

    // Terminal event for a request whose client left before a response was written.
    // No model served it, so there is no selected model and no response status.
    fn emit_cancelled(self) {
        metrics::record_client_disconnect();
        tracing::event!(
            target: "switchyard_server::request",
            Level::WARN,
            wire_format = %self.wire_format,
            status = CLIENT_CLOSED_REQUEST,
            requested_model = self.requested_model.as_deref().unwrap_or(""),
            selected_model = "",
            streaming = self.streaming,
            session_id = self.session_id.as_deref().unwrap_or(""),
            correlation_id = self.correlation_id.as_deref().unwrap_or(""),
            handling_duration_ms = self.started.elapsed().as_secs_f64() * 1_000.0,
            error = "client disconnected before a response was written",
            "LLM request cancelled"
        );
    }
}

fn request_log_level(status: StatusCode) -> Level {
    if status.is_server_error() {
        Level::ERROR
    } else if status.is_success() {
        Level::INFO
    } else {
        Level::WARN
    }
}

fn metadata_from_headers(headers: HeaderMap) -> Metadata {
    let mut metadata = Metadata::from_headers(&headers);
    metadata.http_headers = Some(headers);
    metadata
}

fn attach_routing_headers(response: &mut Response, served_model: &str) {
    insert_routing_header(response, HEADER_SELECTED_MODEL, served_model);
}

fn insert_routing_header(response: &mut Response, name: &'static str, value: &str) {
    let Some(value) = sanitize_routing_header_value(value) else {
        return;
    };
    let Ok(value) = HeaderValue::from_str(&value) else {
        return;
    };
    response
        .headers_mut()
        .insert(HeaderName::from_static(name), value);
}

fn sanitize_routing_header_value(value: &str) -> Option<String> {
    let value = value.split_whitespace().collect::<Vec<_>>().join(" ");
    (!value.is_empty()).then(|| value.chars().take(MAX_ROUTING_HEADER_VALUE_LEN).collect())
}

fn algorithm_error(error: LibsyError) -> Response {
    let LibsyError::ClientCall { source, .. } = &error else {
        return server_error(error.to_string());
    };
    client_error(source)
}

fn runner_error(error: RunnerError) -> Response {
    match error {
        RunnerError::Algorithm(error) => algorithm_error(error),
        RunnerError::Client(error) => client_error(&error),
        error => server_error(error.to_string()),
    }
}

fn client_error(error: &LlmClientError) -> Response {
    match error {
        LlmClientError::ResponseStateLimitExceeded { .. } => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            error.to_string(),
            "server_error",
            "response_state_limit_exceeded",
        ),
        LlmClientError::ResponseStateConflict => error_response(
            StatusCode::CONFLICT,
            error.to_string(),
            "server_error",
            "response_state_conflict",
        ),
        LlmClientError::InvalidRequest { message }
        | LlmClientError::RequestTranslation(message) => error_response(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            "invalid_request_error",
        ),
        LlmClientError::Configuration { message } => error_response(
            StatusCode::BAD_GATEWAY,
            message,
            "upstream_error",
            "upstream_configuration_error",
        ),
        LlmClientError::ContextWindowExceeded { message, .. } => error_response(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            "context_length_exceeded",
        ),
        LlmClientError::TemporarilyUnavailable => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            error.to_string(),
            "upstream_error",
            "temporarily_unavailable",
        ),
        // The same answer as above, because the target is resting for the same reason, and
        // the body keeps its established shape. The difference is that this cooldown is armed
        // to a known instant, so the wait is stated instead of inferred: a caller that paces
        // itself stops spending its bounded reissues inside a window that cannot have refilled.
        LlmClientError::CoolingDown { retry_after_secs } => error_response_with_retry_after(
            StatusCode::SERVICE_UNAVAILABLE,
            error.to_string(),
            "upstream_error",
            "temporarily_unavailable",
            *retry_after_secs,
        ),
        LlmClientError::UpstreamHttp {
            status,
            body,
            retry_after_secs,
        } => upstream_error(*status, body, *retry_after_secs),
        LlmClientError::Transport { source } | LlmClientError::InvalidResponse { source } => {
            error_response(
                StatusCode::BAD_GATEWAY,
                source.to_string(),
                "upstream_error",
                "upstream_error",
            )
        }
        LlmClientError::ResponseTranslation(message) => error_response(
            StatusCode::BAD_GATEWAY,
            message,
            "upstream_error",
            "upstream_error",
        ),
        // Both bounds are upstream time, not a request the caller got wrong: an
        // elapsed overall deadline and a per-attempt expiry that produced no
        // output are equally unservable from the caller's side. They stay
        // distinguishable in metrics (`timeout` / `attempt_timeout`) but share
        // one wire contract.
        LlmClientError::Timeout { source } | LlmClientError::AttemptTimeout { source } => {
            error_response(
                StatusCode::GATEWAY_TIMEOUT,
                source.to_string(),
                "upstream_error",
                "upstream_timeout",
            )
        }
        LlmClientError::RequestEncoding(message) => server_error(message),
        // The payload is the caller's, not the deployment's: no amount of resending
        // these bytes to another candidate makes an uncleared body admissible, so this
        // is reported as a refusal the caller can act on rather than as an upstream
        // fault that invites a retry.
        // The requested feature is absent from the selected target's wire format, which the
        // caller chose the route for. Reporting it as a bad request is the honest answer: an
        // upstream fault would invite a retry that cannot change it, and an ordinary answer
        // would hide that part of the request was never carried out.
        LlmClientError::UnsupportedFeature { model, feature } => error_response(
            StatusCode::BAD_REQUEST,
            format!("request refused before egress by {model}: {feature}"),
            "invalid_request_error",
            "unsupported_feature",
        ),

        // A spent daily budget is not an outage: this leg cannot serve until the
        // provider day rolls over, and the reset is stated so a caller does not retry
        // into the same refusal. Every other candidate keeps its own budget.
        LlmClientError::DailyRequestAllowanceExhausted { model, limit, .. } => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "daily request allowance for {model} is spent ({limit} per provider day); \
                 it resets at the next provider day (midnight America/Los_Angeles)"
            ),
            "invalid_request_error",
            "daily_allowance_exhausted",
        ),
        // The reconciled provider figure refused the send: the account's allowance is
        // spent, not the request. 429 with the reset stated, because retrying now spends
        // nothing and learns nothing until the provider day rolls over. Without this arm the
        // refusal falls into the generic internal-error arm, which tells a caller the
        // deployment is broken and tells an operator to look for a fault -- measured live
        // 2026-11-27 on a single-target free route, which reported 500 for a spent pool.
        LlmClientError::ProviderAllowanceExhausted { model, limit, .. } => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "provider reports the account allowance for {model} is spent ({limit} per \
                 provider day); it resets at the provider's own day boundary"
            ),
            "rate_limit_error",
            "provider_allowance_exhausted",
        ),
        // Accounting that cannot be read is a deployment fault, and a silent one would
        // leave a cap unenforced. Refused fail-closed, reported as unavailable rather
        // than as something the caller did wrong.
        LlmClientError::DailyRequestAllowanceUnavailable { model, reason } => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("daily request allowance for {model} cannot be accounted: {reason}"),
            "server_error",
            "daily_allowance_unavailable",
        ),
        // A full minute window is a short wait, not an outage and not the caller's mistake.
        // Reported as the throttle it is, with the interval, so the caller can pace itself
        // instead of retrying into a window that has not refilled.
        LlmClientError::MinuteAllowanceThrottled {
            model,
            scope,
            retry_after_secs,
        } => error_response_with_retry_after(
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "per-minute {scope} budget for {model} is full; it clears in about \
                 {retry_after_secs}s, and another candidate may serve this request now"
            ),
            "rate_limit_error",
            "minute_allowance_throttled",
            *retry_after_secs,
        ),
        // Distinguishable from the throttle above on purpose: no wait clears this, and the
        // message says so rather than quoting an interval. 429 rather than 4xx-request
        // because the caller's payload is not at fault and the same body may succeed on a
        // route with a wider per-minute window.
        LlmClientError::InputExceedsMinuteWindow {
            model,
            needed,
            limit,
            margin_permille,
        } => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            format!(
                "this request reserves about {needed} tokens for {model} at a \
                 {margin_permille}/1000 admission margin, which is more than its {limit}-token \
                 per-minute input budget allows; waiting will not help, and another candidate \
                 with a wider window may serve it now"
            ),
            "rate_limit_error",
            "minute_allowance_input_exceeds_window",
        ),
        _ => server_error(error.to_string()),
    }
}

// Keep the provider's message and nonempty string code in our error JSON.
fn upstream_error(status: StatusCode, body: &str, retry_after_secs: Option<u64>) -> Response {
    let parsed = serde_json::from_str::<Value>(body).unwrap_or_default();
    let error = &parsed["error"];
    let message = error["message"].as_str().unwrap_or(body);
    let code = error["code"]
        .as_str()
        .filter(|code| !code.is_empty())
        .unwrap_or("upstream_error");
    // The interval is carried on the error, not painted onto the response. `error_response`
    // renders immediately, and the endpoint renders the same error again in the caller's wire
    // format (`render_error_response`, which rebuilds the response from the `ApiError` it finds
    // in the extensions). A header set on the first render is discarded by the second — which
    // is exactly how a measured upstream `Retry-After` reached the caller as nothing while the
    // direct-render unit test stayed green. Attaching the figure to the error makes the renderer
    // the single authority, so every render publishes it.
    let mut error = ApiError::new(status, message, "upstream_error", code);
    if let Some(seconds) = retry_after_secs {
        error = error.with_retry_after(seconds);
    }
    let mut response = error.into_response(WireFormat::OpenAiChat);
    // Provider messages and codes can quote request content; log only fixed metadata.
    response
        .extensions_mut()
        .insert(RequestLogError(format!("upstream_error (HTTP {status})")));
    // Carry the provider's request id (when it supplied one) to the terminal log
    // line: a forwarded response header may hold it, otherwise an error-body
    // field is the only place it exists. Either way the message text stays out.
    // The extension is written unconditionally so it overrides the local-invalid
    // classification stamped when the ApiError it was built from was first turned
    // into a response; the id is whatever the provider gave (possibly nothing).
    let upstream_request_id = RequestLogFailure::from_error_body(body);
    // The provider's own account of the refusal, reduced to a closed vocabulary at the last
    // point where the body exists. Every upstream refusal used to be recorded as one class,
    // which made a spent allowance, a minute throttle and a request the provider could not
    // parse indistinguishable in the log. An unrecognised refusal keeps the generic label
    // rather than being guessed into a quota or entitlement failure.
    let error_class = match switchyard_llm_client::provider_reason::classify(status.as_u16(), body) {
        switchyard_llm_client::ProviderReason::Unknown => "upstream_rejected",
        reason => reason.as_str(),
    };
    response.extensions_mut().insert(RequestLogFailure {
        error_class,
        upstream_request_id,
    });
    response
}

// Keep error details until the endpoint chooses its response format.
#[derive(Clone)]
struct ApiError {
    status: StatusCode,
    message: String,
    error_type: &'static str,
    code: String,
    /// Published as `Retry-After` when the wait is a measurement rather than a guess.
    ///
    /// `None` is the default and the honest answer for every refusal whose recovery
    /// interval is unknown: a spent provider day, an oversized request and a fault with no
    /// known end must not hand a caller a short interval to retry into.
    retry_after_secs: Option<u64>,
}

impl ApiError {
    fn new(
        status: StatusCode,
        message: impl Into<String>,
        error_type: &'static str,
        code: impl Into<String>,
    ) -> Self {
        Self {
            status,
            message: message.into(),
            error_type,
            code: code.into(),
            retry_after_secs: None,
        }
    }

    /// States how long the caller should wait. Used only where that interval is known.
    fn with_retry_after(mut self, secs: u64) -> Self {
        self.retry_after_secs = Some(secs.max(1));
        self
    }

    fn into_response(self, wire_format: WireFormat) -> Response {
        // Classified before the body takes `self.code`, because the class is what a
        // dashboard aggregates and the wire code is what the caller sees.
        let error_class = local_error_class(self.status, &self.code);
        let body = match wire_format {
            WireFormat::AnthropicMessages => json!({
                "type": "error",
                "error": {
                    "type": anthropic_error_type(self.status),
                    "message": self.message.clone(),
                }
            }),
            WireFormat::OpenAiChat | WireFormat::OpenAiResponses => json!({
                "error": {
                    "message": self.message.clone(),
                    "type": self.error_type,
                    "code": self.code,
                }
            }),
        };
        let mut response = (self.status, Json(body)).into_response();
        // The interval travels beside the body, not instead of it: the prose above already
        // names it for a human, and this is the same figure for a client that paces itself.
        // A header the caller never asked for cannot change routing or sibling selection.
        if let Some(secs) = self.retry_after_secs {
            if let Ok(value) = HeaderValue::from_str(&secs.to_string()) {
                response
                    .headers_mut()
                    .insert(axum::http::header::RETRY_AFTER, value);
            }
        }
        response
            .extensions_mut()
            .insert(RequestLogError(self.message.clone()));
        // Errors the router itself rendered carry no upstream RequestLogFailure, so
        // classify them here. `upstream_rejected` marks a request the upstream answered
        // 4xx; these never left the building, and the class says WHY they were refused.
        // One label for all of them was wrong in a way that mattered: a spent provider
        // allowance (429), an unavailable deployment (5xx) and a malformed body (400) all
        // read `local_invalid_request`, so a throttle looked like a caller mistake and a
        // real fault was indistinguishable from one. The vocabulary is closed; each value
        // names a refusal class, never a payload.
        response.extensions_mut().insert(RequestLogFailure {
            error_class,
            upstream_request_id: None,
        });
        response.extensions_mut().insert(self);
        response
    }
}

/// The class a locally rendered refusal is recorded under.
///
/// The status is the fallback, because it is what the caller was told. Four codes say
/// something the status cannot: 429 covers a spent provider day, a spent local day and a
/// full minute, and a 400 covers both a malformed body and a target whose wire cannot carry
/// a feature the request needs. Those are named from the wire code, so an operator reading
/// the log can tell "the account is out until midnight" from "the caller sent nonsense"
/// without opening the message. Everything else follows its status, and
/// `local_invalid_request` keeps its old meaning: the router refused the request's shape.
fn local_error_class(status: StatusCode, code: &str) -> &'static str {
    match code {
        "provider_allowance_exhausted" => "provider_allowance_exhausted",
        "daily_allowance_exhausted" => "daily_allowance_exhausted",
        "minute_allowance_throttled" => "minute_throttle",
        "unsupported_feature"
        | "unsupported_capability"
        | "count_tokens_unsupported"
        | "responses_auxiliary_unsupported" => "provider_incompatibility",
        _ => match status.as_u16() {
            429 => "local_throttled",
            500..=599 => "local_unavailable",
            401 | 403 => "local_auth",
            404 => "local_not_found",
            400 | 405..=499 => "local_invalid_request",
            _ => "local_rejected",
        },
    }
}

fn render_error_response(mut response: Response, wire_format: WireFormat) -> Response {
    let Some(error) = response.extensions_mut().remove::<ApiError>() else {
        return response;
    };
    let log_error = response.extensions_mut().remove::<RequestLogError>();
    // An upstream-originated error carries its own classification and (when the
    // provider supplied one) its request id; keep whichever one the chain
    // already stamped so the failure is not downgraded to a local rejection.
    let failure = response.extensions_mut().remove::<RequestLogFailure>();
    let mut rendered = error.into_response(wire_format);
    if let Some(log_error) = log_error {
        rendered.extensions_mut().insert(log_error);
    }
    if let Some(failure) = failure {
        rendered.extensions_mut().insert(failure);
    }
    rendered
}

fn anthropic_error_response(response: Response) -> Response {
    render_error_response(response, WireFormat::AnthropicMessages)
}

fn anthropic_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        status if status.as_u16() == 529 => "overloaded_error",
        _ => "api_error",
    }
}

fn server_error(message: impl Into<String>) -> Response {
    error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        message,
        "server_error",
        "server_error",
    )
}

fn invalid_body_error(status: StatusCode, message: impl Into<String>) -> Response {
    error_response(status, message, "invalid_request_error", "invalid_body")
}

fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    error_type: &'static str,
    code: impl Into<String>,
) -> Response {
    ApiError::new(status, message, error_type, code).into_response(WireFormat::OpenAiChat)
}

/// The same refusal as [`error_response`], with a measured wait attached.
///
/// Only a temporary minute allowance and an armed cooldown know their interval. Every other
/// refusal keeps the plain form, so no caller is handed an interval it could act on wrongly.
fn error_response_with_retry_after(
    status: StatusCode,
    message: impl Into<String>,
    error_type: &'static str,
    code: impl Into<String>,
    retry_after_secs: u64,
) -> Response {
    ApiError::new(status, message, error_type, code)
        .with_retry_after(retry_after_secs)
        .into_response(WireFormat::OpenAiChat)
}

async fn models(State(state): State<ServerState>) -> Json<Value> {
    Json(model_list_payload(
        state
            .runner
            .advertised_models()
            .map(|model| (model.id.as_str(), model)),
    ))
}

async fn get_stats(State(state): State<ServerState>) -> Json<StatsSnapshot> {
    Json(state.stats.snapshot())
}

async fn reset_stats(State(state): State<ServerState>) -> Json<Value> {
    state.stats.reset();
    Json(json!({"status": "reset"}))
}

#[derive(Deserialize)]
struct SessionStatsQuery {
    session_id: String,
}

// TODO: This loads the entire file. It should stream the JSONL instead.
// Huge files will crash the demo server.
async fn get_session_stats(
    State(state): State<ServerState>,
    query: std::result::Result<Query<SessionStatsQuery>, QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                "invalid_query",
            );
        }
    };
    let Some(routing_log) = state.routing_log else {
        // Should be unreachable
        return not_found().await;
    };
    let session_id = query.session_id.clone();
    // Loading and de-serializing a large file is a time consuming blocking operation
    let snapshot =
        match task::spawn_blocking(move || routing_log.snapshot_session(&session_id)).await {
            Ok(s) => s,
            Err(err) => {
                return server_error(format!("failed to snapshot: {err}"));
            }
        };

    match snapshot {
        Ok(Some(snapshot)) => (StatusCode::OK, Json(snapshot)).into_response(),
        Ok(None) => error_response(
            StatusCode::NOT_FOUND,
            "Routing session not found",
            "not_found",
            "routing_session_not_found",
        ),
        Err(error) => server_error(format!("failed to read routing log: {error}")),
    }
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn prometheus_metrics(State(state): State<ServerState>) -> Response {
    match metrics::encode(&state.metrics) {
        Ok(body) => ([(CONTENT_TYPE, metrics::CONTENT_TYPE)], body).into_response(),
        Err(error) => server_error(error),
    }
}

async fn not_found() -> Response {
    error_response(
        StatusCode::NOT_FOUND,
        "Not Found",
        "not_found",
        "endpoint_not_found",
    )
}

fn model_list_payload<'a>(entries: impl IntoIterator<Item = (&'a str, ModelInfo<'a>)>) -> Value {
    let mut entries = entries.into_iter().collect::<Vec<_>>();
    entries.sort_unstable_by_key(|(model_id, _)| *model_id);
    let model_ids = entries.iter().map(|(model, _)| *model).collect::<Vec<_>>();
    let first_id = model_ids.first().copied();
    let last_id = model_ids.last().copied();
    json!({
        "object": "list",
        "data": entries.iter().map(|(model, info)| model_entry_json(model, *info)).collect::<Vec<_>>(),
        // Codex requires this key; an empty list preserves its own catalog and instructions.
        "models": [],
        "first_id": first_id,
        "last_id": last_id,
        "has_more": false,
        "default_model": first_id,
        "model_pool": model_ids,
    })
}

/// Names a locality for the wire.
///
/// Spelled out rather than derived from the variant name so a reader of the JSON is not
/// relying on a Rust identifier surviving the trip.
fn locality_label(locality: Locality) -> &'static str {
    match locality {
        Locality::Local => "local",
        Locality::Upstream => "upstream",
        Locality::Mixed => "mixed",
        Locality::Unknown => "unknown",
    }
}

/// Names a route reasoning policy for the wire.
fn reasoning_policy_label(policy: RouteReasoningPolicy) -> &'static str {
    match policy {
        RouteReasoningPolicy::Inherit => "inherit",
        RouteReasoningPolicy::Medium => "medium",
        RouteReasoningPolicy::High => "high",
        RouteReasoningPolicy::None => "none",
    }
}

fn model_entry_json(model: &str, info: ModelInfo<'_>) -> Value {
    let capabilities = info.capabilities;
    json!({
        "id": model,
        "object": "model",
        "type": "model",
        "created": 0,
        "owned_by": "switchyard",
        "display_name": model,
        // OpenAI-compatible clients read the context window from this field.
        "context_length": capabilities.context_window,
        // Where the work happens, from each leg's declared billing. `unknown` is reported
        // as itself: a route over an undeclared client has no locality fact to state.
        "locality": locality_label(info.locality),
        // The policy this route imposes on top of the target's own capability, which is
        // what `capabilities.reasoning` reports separately. `inherit` means this route
        // states none and the target decides.
        "reasoning_policy": reasoning_policy_label(info.reasoning_policy),
        "capabilities": {
            "streaming": true,
            "tool_calling": capabilities.tool_calling,
            "vision": capabilities.vision,
            "video": capabilities.video,
            // The carrier is the half of the fact a boolean cannot express: an endpoint can
            // read inline media and still refuse a URL. Reported only when it is narrower
            // than "either", so a caller reading a plain video target sees no new field and
            // a caller reading a carrier-restricted one learns which form works.
            "video_carriers": match capabilities.video_carrier {
                Some(switchyard_runner::MediaCarrier::Both) | None => Value::Null,
                Some(carrier) => json!(match carrier {
                    switchyard_runner::MediaCarrier::Inline => ["inline"],
                    switchyard_runner::MediaCarrier::Remote => ["remote"],
                    switchyard_runner::MediaCarrier::Both => unreachable!(),
                }),
            },
            "image_carriers": match capabilities.image_carrier {
                Some(switchyard_runner::MediaCarrier::Both) | None => Value::Null,
                Some(carrier) => json!(match carrier {
                    switchyard_runner::MediaCarrier::Inline => ["inline"],
                    switchyard_runner::MediaCarrier::Remote => ["remote"],
                    switchyard_runner::MediaCarrier::Both => unreachable!(),
                }),
            },
            "supported_inbound_formats": [
                "openai-chat-completions",
                "openai-responses",
                "anthropic-messages",
            ],
        },
    })
}

fn startup_banner(options: &ServerRunOptions, state: &ServerState, color: bool) -> String {
    let scheme = if options.is_tls() { "https" } else { "http" };
    let listen_url = url_for_addr(scheme, options.addr);
    let request_url = request_url_for_addr(scheme, options.addr);
    let routes = state.models().collect::<Vec<_>>();
    let route_list = routes.join(", ");
    let example_model = routes.first().copied().unwrap_or("switchyard/route");
    let example_body = json!({
        "model": example_model,
        "messages": [{"role": "user", "content": "Hello from Switchyard"}],
    });
    let example_url = shell_quote(&format!("{request_url}/v1/chat/completions"));
    let example_body = shell_quote(&example_body.to_string());
    format!(
        "{}\nSwitchyard libsy server\n  listening: {}\n  routes: {}\n\nendpoints:\n{}\n\nexample:\n  curl -s {} \\\n    -H 'Content-Type: application/json' \\\n    -d {}",
        render_startup_banner_art(color),
        listen_url,
        route_list,
        endpoint_listing(state.routing_log.is_some()),
        example_url,
        example_body,
    )
}

// Keep redirected logs plain. Terminal output applies NVIDIA-green ANSI truecolor per line.
fn render_startup_banner_art(color: bool) -> String {
    let banner = STARTUP_BANNER_ART.trim_end();
    if !color {
        return banner.to_string();
    }

    let (red, green, blue) = (118, 185, 0);
    let mut rendered = String::new();
    for line in banner.lines() {
        rendered.push_str(&format!("\x1b[38;2;{red};{green};{blue}m{line}\x1b[0m\n"));
    }
    rendered.trim_end_matches('\n').to_string()
}

fn dry_run_summary(state: &ServerState) -> String {
    // The inventory keeps a held alias, and this banner reads the inventory, so the hold is
    // named here. Otherwise a validation read would list an alias that can only answer with
    // a refusal as one of the routes the process just accepted.
    let models = state.models().map(|model| {
        match state.runner.route(model).and_then(|route| route.held()) {
            Some(_) => format!("{model} (held)"),
            None => model.to_string(),
        }
    });
    format!("server OK: {}", models.collect::<Vec<_>>().join(", "))
}

fn url_for_addr(scheme: &'static str, addr: SocketAddr) -> String {
    format!("{scheme}://{}:{}", host_for_url(addr.ip()), addr.port())
}

// Use loopback in request examples when the listener binds all interfaces.
fn request_url_for_addr(scheme: &'static str, addr: SocketAddr) -> String {
    let host = if addr.ip().is_unspecified() {
        match addr.ip() {
            std::net::IpAddr::V4(_) => "127.0.0.1".to_string(),
            std::net::IpAddr::V6(_) => "[::1]".to_string(),
        }
    } else {
        host_for_url(addr.ip())
    };
    format!("{scheme}://{host}:{}", addr.port())
}

// Bracket IPv6 literals so they are valid inside a URL authority.
fn host_for_url(ip: std::net::IpAddr) -> String {
    match ip {
        std::net::IpAddr::V4(ip) => ip.to_string(),
        std::net::IpAddr::V6(ip) => format!("[{ip}]"),
    }
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn endpoint_listing(has_routing_log: bool) -> String {
    let mut endpoints = vec![
        "  POST /v1/chat/completions    OpenAI Chat Completions",
        "  POST /v1/messages            Anthropic Messages",
        "  POST /v1/responses           OpenAI Responses",
        "  POST /v1/messages/count_tokens",
        "  POST /v1/embeddings           capability: embedding spaces",
        "  POST /v1/rerank               capability: reranking",
        "  POST /v1/responses/input_tokens",
        "  POST /v1/responses/compact",
        "  ANY  unmatched paths          optional fallback client",
        "  GET  /v1/models              configured routes",
        "  GET  /v1/stats               routing stats",
        "  POST /v1/stats/reset",
        "  GET  /metrics                Prometheus metrics",
        "  GET  /health",
    ];
    if has_routing_log {
        endpoints.push("  GET  /v1/routing/session-stats");
    }
    endpoints.join("\n")
}

#[cfg(test)]
mod tests {
    use axum::http::header::RETRY_AFTER;
    use switchyard_llm_client::LlmCallObservation;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::{Notify, oneshot};

    use super::*;

    /// A successful judge call lands in the per-session routing snapshot under its
    /// model id with the classifier tier, while routed calls stay off the observer's
    /// log path — they are logged with terminal usage when the served response is
    /// observed, so an append here would double count them.
    #[test]
    fn stats_observer_logs_judge_calls_to_the_routing_log() {
        let dir = tempfile::tempdir().expect("temp dir");
        let log = SharedRoutingLog::new(dir.path().join("routing.jsonl")).expect("routing log");
        let mut headers = HeaderMap::new();
        headers.insert("proxy_x_session_id", "session-1".parse().expect("header"));
        let metadata = metadata_from_headers(headers);
        let context = routing_log::RoutingLogContext::from_metadata(&metadata);
        let observer = stats_observer(
            StatsAccumulator::default(),
            Some((log.clone(), context)),
            "route-under-test".to_string(),
            None,
        );

        let call = |model: &str, answer: bool| {
            let observation = LlmCallObservation {
                selected_model: ModelId::from(model),
                is_success: true,
                duration: Duration::from_millis(3),
                usage: Some(Usage {
                    input_tokens: Some(100),
                    output_tokens: Some(7),
                    ..Usage::default()
                }),
                outcome: None,
                reason: None,
                scope: None,
            };
            if answer {
                RunObservation::AnswerCall(observation)
            } else {
                RunObservation::LlmCall(observation)
            }
        };
        observer(call("judge-model", false));
        observer(call("routed-model", true));

        let snapshot = log
            .snapshot_session("session-1")
            .expect("read log")
            .expect("session recorded");
        let snapshot = serde_json::to_value(&snapshot).expect("serializable snapshot");
        assert_eq!(snapshot["models"]["judge-model"]["calls"], 1);
        assert_eq!(snapshot["models"]["judge-model"]["prompt_tokens"], 100);
        assert_eq!(snapshot["models"]["judge-model"]["completion_tokens"], 7);
        assert!(snapshot["models"].get("routed-model").is_none());
    }

    #[derive(Clone)]
    struct ShutdownTestState {
        started: Arc<Notify>,
        release: Arc<Notify>,
    }

    struct ShutdownTestServer {
        state: ShutdownTestState,
        shutdown: oneshot::Sender<()>,
        server: task::JoinHandle<ServerResult<()>>,
        request: task::JoinHandle<std::io::Result<Vec<u8>>>,
    }

    async fn blocked_request(State(state): State<ShutdownTestState>) -> &'static str {
        state.started.notify_one();
        state.release.notified().await;
        "done"
    }

    async fn raw_request(addr: SocketAddr) -> std::io::Result<Vec<u8>> {
        let mut stream = tokio::net::TcpStream::connect(addr).await?;
        stream
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await?;
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await?;
        Ok(response)
    }

    fn shutdown_test_server(shutdown_timeout: Duration) -> ShutdownTestServer {
        let state = ShutdownTestState {
            started: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        };
        let router = Router::new()
            .route("/", get(blocked_request))
            .with_state(state.clone());
        let listener = bind_tcp_listener("127.0.0.1:0".parse().expect("valid address"), 16)
            .expect("listener binds");
        let addr = listener.local_addr().expect("listener has an address");
        let (shutdown, shutdown_receiver) = oneshot::channel();
        let server = tokio::spawn(serve(listener, router, shutdown_timeout, async move {
            let _ = shutdown_receiver.await;
        }));
        let request = tokio::spawn(raw_request(addr));
        ShutdownTestServer {
            state,
            shutdown,
            server,
            request,
        }
    }

    // Active requests may finish within the grace period, while stuck requests are bounded.
    #[tokio::test]
    async fn shutdown_drains_until_configured_deadline() {
        let ShutdownTestServer {
            state,
            shutdown,
            mut server,
            request,
        } = shutdown_test_server(Duration::from_secs(1));
        state.started.notified().await;
        shutdown.send(()).expect("server receives shutdown");
        assert!(
            tokio::time::timeout(Duration::from_millis(25), &mut server)
                .await
                .is_err(),
            "server must wait for the active request"
        );
        state.release.notify_one();
        tokio::time::timeout(Duration::from_secs(1), server)
            .await
            .expect("server stops after request drains")
            .expect("server task completes")
            .expect("server exits cleanly");
        let response = request
            .await
            .expect("request task completes")
            .expect("request succeeds");
        assert!(response.windows(8).any(|part| part == b"200 OK\r\n"));
        assert!(response.ends_with(b"done"));

        let ShutdownTestServer {
            state,
            shutdown,
            server,
            request,
        } = shutdown_test_server(Duration::from_millis(25));
        state.started.notified().await;
        shutdown.send(()).expect("server receives shutdown");
        tokio::time::timeout(Duration::from_secs(1), server)
            .await
            .expect("shutdown deadline is enforced")
            .expect("server task completes")
            .expect("server exits cleanly");
        state.release.notify_one();
        request.abort();
    }

    #[derive(Clone)]
    struct CancelTestState {
        started: Arc<Notify>,
        cancelled: Arc<Notify>,
    }

    // Signals when the handler future is dropped, standing in for the in-flight
    // upstream call that a cancelled run releases.
    struct CancelSentinel(Arc<Notify>);

    impl Drop for CancelSentinel {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }

    async fn never_responds(State(state): State<CancelTestState>) -> &'static str {
        let _sentinel = CancelSentinel(state.cancelled.clone());
        state.started.notify_one();
        std::future::pending::<()>().await;
        "unreachable"
    }

    // A buffered request produces no response until the run finishes, so nothing is
    // written to the socket to reveal that the client left. The server must still drop
    // the handler future on disconnect, otherwise upstream work outlives its client.
    #[tokio::test]
    async fn client_disconnect_cancels_a_buffered_handler() {
        let state = CancelTestState {
            started: Arc::new(Notify::new()),
            cancelled: Arc::new(Notify::new()),
        };
        let router = Router::new()
            .route("/", post(never_responds))
            .with_state(state.clone());
        let listener = bind_tcp_listener("127.0.0.1:0".parse().expect("valid address"), 16)
            .expect("listener binds");
        let addr = listener.local_addr().expect("listener has an address");
        let (shutdown, shutdown_receiver) = oneshot::channel();
        let server = tokio::spawn(serve(
            listener,
            router,
            Duration::from_millis(25),
            async move {
                let _ = shutdown_receiver.await;
            },
        ));

        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("client connects");
        stream
            .write_all(b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .expect("client sends a complete request");
        state.started.notified().await;

        // The client goes away mid-run, before any response byte exists.
        drop(stream);

        tokio::time::timeout(Duration::from_secs(5), state.cancelled.notified())
            .await
            .expect("handler future is dropped when the client disconnects");

        let _ = shutdown.send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), server).await;
    }

    // Collects the terminal request events emitted while it is the active subscriber.
    #[derive(Clone, Default)]
    struct CapturedEvents(Arc<Mutex<Vec<(Level, String)>>>);

    impl tracing_subscriber::Layer<tracing_subscriber::Registry> for CapturedEvents {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, tracing_subscriber::Registry>,
        ) {
            if event.metadata().target() != "switchyard_server::request" {
                return;
            }
            let mut message = String::new();
            event.record(
                &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    message.push_str(&format!("{}={value:?} ", field.name()));
                },
            );
            self.0.lock().push((*event.metadata().level(), message));
        }
    }

    fn request_log_context() -> RequestLogContext {
        RequestLogContext {
            started: Instant::now(),
            wire_format: WireFormat::OpenAiChat,
            requested_model: Some("switchyard/route".to_string()),
            streaming: false,
            session_id: Some("session".to_string()),
            correlation_id: None,
            shape: RequestShape {
                message_count: 0,
                tool_count: 0,
                reasoning: ReasoningKinds::default(),
            },
            caller_peer: Some("100.64.0.9".to_string()),
            algorithm: Some("passthrough".to_string()),
            admission: None,
        }
    }

    fn captured_events(run: impl FnOnce()) -> Vec<(Level, String)> {
        use tracing_subscriber::layer::SubscriberExt;

        let captured = CapturedEvents::default();
        let subscriber = tracing_subscriber::registry().with(captured.clone());
        tracing::subscriber::with_default(subscriber, run);
        captured.0.lock().clone()
    }

    // A dropped handler future is the only trace an abandoned buffered request leaves,
    // so the guard has to turn it into a terminal event rather than logging nothing.
    #[test]
    fn dropping_the_request_log_guard_reports_a_cancelled_request() {
        let events = captured_events(|| {
            drop(RequestLogGuard(Some(request_log_context())));
        });

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, Level::WARN);
        assert!(events[0].1.contains("cancelled"), "{:?}", events[0].1);
    }

    // A request that reached a response is not a cancellation, even though the guard
    // is still dropped afterwards.
    #[test]
    fn an_answered_request_reports_only_its_response() {
        let events = captured_events(|| {
            let mut guard = RequestLogGuard(Some(request_log_context()));
            guard.emit(&StatusCode::OK.into_response());
        });

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, Level::INFO);
        assert!(events[0].1.contains("handled"), "{:?}", events[0].1);
    }

    // Terminal request severity follows HTTP status instead of error-path bookkeeping.
    #[test]
    fn request_log_level_follows_http_status() {
        assert_eq!(request_log_level(StatusCode::OK), Level::INFO);
        assert_eq!(request_log_level(StatusCode::BAD_REQUEST), Level::WARN);
        assert_eq!(
            request_log_level(StatusCode::INTERNAL_SERVER_ERROR),
            Level::ERROR
        );
    }

    // Canonical error text remains available without consuming the response body.
    #[test]
    fn error_response_carries_request_log_error() {
        let response = error_response(
            StatusCode::BAD_REQUEST,
            "invalid request",
            "invalid_request_error",
            "invalid_request_error",
        );

        assert_eq!(
            response
                .extensions()
                .get::<RequestLogError>()
                .map(|error| error.0.as_str()),
            Some("invalid request")
        );
    }

    // A temporary minute allowance is the one refusal whose interval is a measurement, so it
    // travels as a header as well as prose. The value is the error's own figure, not a
    // re-derivation: a caller pacing itself must wait exactly as long as the router said.
    #[test]
    fn a_minute_allowance_refusal_publishes_its_interval_as_retry_after() {
        let error = LlmClientError::MinuteAllowanceThrottled {
            model: ModelId::from("gemini-3.1-flash-lite"),
            scope: "input_tokens_per_minute".to_string(),
            retry_after_secs: 21,
        };
        let response = client_error(&error);

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .map(|value| value.to_str().unwrap()),
            Some("21")
        );
    }

    // An armed cooldown answers exactly as an unarmed unavailability did -- same status, same
    // body, same class -- and adds only the remainder. The body contract is unchanged on
    // purpose: callers that already handle "backend temporarily unavailable" keep working.
    #[test]
    fn an_armed_cooldown_publishes_its_remaining_interval_and_keeps_the_body() {
        let error = LlmClientError::CoolingDown {
            retry_after_secs: 4,
        };
        let response = client_error(&error);

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .map(|value| value.to_str().unwrap()),
            Some("4")
        );
        assert_eq!(
            response
                .extensions()
                .get::<RequestLogError>()
                .map(|error| error.0.as_str()),
            Some("backend temporarily unavailable")
        );
    }

    // The same target in the same state without a known remainder must not advertise one.
    #[test]
    fn an_unarmed_unavailability_states_no_interval() {
        let response = client_error(&LlmClientError::TemporarilyUnavailable);
        assert!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
    }

    // A spent provider day is hours away, not seconds, and an oversized request is never
    // servable at this target: an actionable short interval on either would manufacture the
    // burst the refusal exists to prevent.
    #[test]
    fn daily_and_oversized_refusals_state_no_interval() {
        let daily = LlmClientError::DailyRequestAllowanceExhausted {
            model: ModelId::from("gemini-3.1-flash-lite"),
            limit: 500,
            group: None,
        };
        assert!(
            client_error(&daily)
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );

        let oversized = LlmClientError::InputExceedsMinuteWindow {
            model: ModelId::from("gemini-3.1-flash-lite"),
            needed: 325_000,
            limit: 250_000,
            margin_permille: 1300,
        };
        assert!(
            client_error(&oversized)
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
    }

    // A pre-commit attempt expiry is a gateway timeout, not an internal error:
    // the upstream took too long and produced nothing. It shares the caller-facing
    // contract with the overall deadline; only the metric label separates them.
    #[test]
    fn an_attempt_timeout_renders_as_a_gateway_timeout() {
        let timeout = || LlmClientError::AttemptTimeout {
            source: Box::new(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "attempt produced no usable output within 1000 ms",
            )),
        };
        let overall = LlmClientError::Timeout {
            source: Box::new(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "request exceeded 2000 ms",
            )),
        };
        for error in [timeout(), overall] {
            let response = client_error(&error);
            assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
            let api_error = response
                .extensions()
                .get::<ApiError>()
                .expect("ApiError extension");
            assert_eq!(api_error.status, StatusCode::GATEWAY_TIMEOUT);
            assert_eq!(api_error.error_type, "upstream_error");
            assert_eq!(api_error.code, "upstream_timeout");
        }
    }

    // The three allowance and privacy failures are caller-visible conditions with
    // different meanings, so none of them may fall into the generic internal-error
    // arm: an uncleared payload is the caller's to fix, a spent budget resets on the
    // provider's day, and unreadable accounting is a deployment fault under which a
    // cap is unenforced. Each is asserted by status and wire code.
    #[test]
    fn a_provider_allowance_refusal_renders_as_a_throttle_not_a_server_fault() {
        // Measured live 2026-11-27: this refusal reached the generic arm and a single-target
        // free route answered 500 `server_error` for a pool that was merely spent.
        let error = LlmClientError::ProviderAllowanceExhausted {
            model: ModelId::from("baidu/ernie-5.5-flash-preview:free"),
            limit: 1_000,
            group: Some("openrouter-free-owner".to_string()),
        };
        let response = client_error(&error);
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        let api_error = response
            .extensions()
            .get::<ApiError>()
            .expect("ApiError extension");
        assert_eq!(api_error.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(api_error.error_type, "rate_limit_error");
        assert_eq!(api_error.code, "provider_allowance_exhausted");
        assert!(
            api_error
                .message
                .contains("baidu/ernie-5.5-flash-preview:free"),
            "the caller is told which pool is spent: {}",
            api_error.message
        );
    }

    // The provider's message can quote request content, so the request log
    // records only the error class while the client still sees the message.
    #[test]
    fn upstream_error_redacts_request_log_error() {
        const LEAKED: &str = "SECRET-quoted-request-content";
        let error = LlmClientError::UpstreamHttp {
            status: StatusCode::BAD_GATEWAY,
            body: format!(
                r#"{{"error":{{"message":"validation failed: {LEAKED}","code":"invalid_request_{LEAKED}"}}}}"#
            ),
            retry_after_secs: None,
        };
        for wire_format in [
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
        ] {
            let response = render_error_response(client_error(&error), wire_format);
            let events = captured_events(|| request_log_context().emit(&response));
            assert_eq!(events.len(), 1);
            assert!(!events[0].1.contains(LEAKED), "{}", events[0].1);
            assert!(events[0].1.contains("upstream_error"), "{}", events[0].1);
            let api_error = response
                .extensions()
                .get::<ApiError>()
                .expect("ApiError extension");
            assert!(api_error.message.contains(LEAKED), "{}", api_error.message);
            assert_eq!(api_error.code, format!("invalid_request_{LEAKED}"));
        }
    }

    /// Every upstream refusal used to be logged as one class. The provider's own reason is
    /// now read where the body still exists, and an unexplained refusal is not guessed into a
    /// quota or entitlement class.
    #[test]
    fn upstream_retry_after_is_forwarded_but_local_refusals_are_unchanged() {
        let body = r#"{"error":{"message":"slow down","code":"rate_limit"}}"#;
        let forwarded = upstream_error(StatusCode::TOO_MANY_REQUESTS, body, Some(7));
        assert_eq!(forwarded.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(forwarded.headers().get(RETRY_AFTER).unwrap(), "7");

        let absent = upstream_error(StatusCode::TOO_MANY_REQUESTS, body, None);
        assert!(absent.headers().get(RETRY_AFTER).is_none());

        let local = client_error(&LlmClientError::TemporarilyUnavailable);
        assert_eq!(local.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(local.headers().get(RETRY_AFTER).is_none());
    }

    // The header path the caller actually sees. Every LLM endpoint hands its response through
    // `render_error_response` to convert it to the caller's wire format, and that function
    // rebuilds the response from the `ApiError` extension. A header set on the first render is
    // therefore thrown away, which is exactly what the staging harness measured on 2026-11-29:
    // `max_retries = 1` waited the advertised interval (so the parse worked), while the caller
    // received no `Retry-After`. This asserts the second render, for every wire format.
    #[test]
    fn upstream_retry_after_survives_the_wire_format_render() {
        let body = r#"{"error":{"message":"slow down","code":"rate_limit"}}"#;
        for wire_format in [
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
        ] {
            let forwarded = render_error_response(
                upstream_error(StatusCode::TOO_MANY_REQUESTS, body, Some(7)),
                wire_format,
            );
            assert_eq!(forwarded.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                forwarded.headers().get(RETRY_AFTER).map(|v| v.as_bytes()),
                Some(&b"7"[..]),
                "an advertised interval must survive {wire_format:?}"
            );
            assert!(
                forwarded.extensions().get::<ApiError>().is_some(),
                "the error stays available to a further render in {wire_format:?}"
            );

            let absent = render_error_response(
                upstream_error(StatusCode::TOO_MANY_REQUESTS, body, None),
                wire_format,
            );
            assert!(
                absent.headers().get(RETRY_AFTER).is_none(),
                "no interval is invented for {wire_format:?}"
            );
        }
    }

    #[test]
    fn an_upstream_refusal_is_logged_with_the_providers_reason() {
        let cases = [
            (
                429,
                r#"{"error":{"code":"rate_limit_exceeded","metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#,
                "provider_account_allowance_exhausted",
            ),
            (
                429,
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}"#,
                "provider_model_quota_exhausted",
            ),
            (
                429,
                r#"{"error":{"code":"rate_limit_exceeded"}}"#,
                "provider_throttled",
            ),
            (
                400,
                r#"{"error":{"code":"unsupported_parameter","message":"unknown field"}}"#,
                "provider_incompatible",
            ),
            (
                401,
                r#"{"error":{"code":"invalid_api_key"}}"#,
                "provider_auth_failed",
            ),
            (
                503,
                r#"{"error":{"message":"overloaded"}}"#,
                "provider_unavailable",
            ),
            (
                400,
                r#"{"error":{"message":"Bad Request"}}"#,
                "upstream_rejected",
            ),
        ];
        for (status, body, expected) in cases {
            let response = upstream_error(
                StatusCode::from_u16(status).expect("a valid status"),
                body,
                None,
            );
            let failure = response
                .extensions()
                .get::<RequestLogFailure>()
                .expect("every upstream refusal carries a class");
            assert_eq!(failure.error_class, expected, "for {status} {body}");
        }
    }

    // One case per id shape a provider was measured returning on 2026-11-08, plus a
    // negative control for the shape that is NOT a request id.
    #[test]
    fn the_request_id_is_read_from_every_structured_location() {
        for body in [
            // Nested under `error`, the OpenAI-shaped location.
            r#"{"error":{"message":"x","code":"upstream_error","request_id":"req_nested"}}"#,
            r#"{"error":{"message":"x","code":"upstream_error","requestId":"req_nested_camel"}}"#,
            // Top level, which is Anthropic's shape.
            r#"{"type":"error","error":{"message":"x"},"request_id":"req_top"}"#,
        ] {
            let id = RequestLogFailure::from_error_body(body)
                .unwrap_or_else(|| panic!("no id recovered from {body}"));
            assert!(id.starts_with("req_"), "{body} -> {id}");
        }
    }

    // A bare top-level `id` is the response OBJECT id, not a request id. Taking it
    // would put a `resp_...` value next to a provider's logs where it does not exist.
    #[test]
    fn a_top_level_object_id_is_not_treated_as_a_request_id() {
        let body = r#"{"id":"resp_object_id","error":{"message":"x","code":"upstream_error"}}"#;
        assert_eq!(RequestLogFailure::from_error_body(body), None);
    }

    // DeepSeek writes the id only into the message text, on both of its APIs.
    #[test]
    fn the_request_id_is_read_from_provider_prose() {
        let body = r#"{"error":{"message":"The supported API model names are deepseek-flash. (request_id: 75ed4351-0ca1-4ca4-ba16-1f96097160d9)","code":"invalid_request_error"}}"#;
        assert_eq!(
            RequestLogFailure::from_error_body(body).as_deref(),
            Some("75ed4351-0ca1-4ca4-ba16-1f96097160d9")
        );
    }

    // A body that is not JSON at all. S0 read the raw text for an id, and this path
    // must keep doing so: a provider that answers with a plain-text rejection still
    // writes its id into the prose, and dropping the case would silently lose it.
    #[test]
    fn the_request_id_is_read_from_a_non_json_body() {
        let body = "upstream rejected (request_id: 5502af93-ffbb-46bc-95ec-6402a807b7e8)";
        assert_eq!(
            RequestLogFailure::from_error_body(body).as_deref(),
            Some("5502af93-ffbb-46bc-95ec-6402a807b7e8")
        );
    }

    // Control: a plain-text body that mentions a request id without carrying one must
    // report nothing rather than the word that follows the words.
    #[test]
    fn a_non_json_body_without_an_id_reports_nothing() {
        for body in [
            "upstream rejected without a correlation id",
            "the request id header is missing",
            "<html><body>502 Bad Gateway</body></html>",
        ] {
            assert_eq!(
                RequestLogFailure::from_error_body(body),
                None,
                "must not invent an id from {body:?}"
            );
        }
    }

    // An unusable first field must not hide a usable later one: the id is what the
    // provider can be looked up by, so a valid one anywhere wins over a broken one.
    #[test]
    fn a_malformed_first_field_does_not_hide_a_valid_later_one() {
        for body in [
            r#"{"error":{"request_id":"","requestId":"req_valid_123"}}"#,
            r#"{"error":{"request_id":"  ","requestId":"req_valid_123"}}"#,
            r#"{"error":{"request_id":7,"requestId":"req_valid_123"}}"#,
            r#"{"request_id":"","requestID":"req_valid_456"}"#,
        ] {
            let id = RequestLogFailure::from_error_body(body)
                .unwrap_or_else(|| panic!("no id recovered from {body}"));
            assert!(id.starts_with("req_valid_"), "{body} -> {id}");
        }
    }

    // The log line carries the id and never the message that surrounded it.
    #[test]
    fn failed_log_line_carries_the_id_without_the_message_text() {
        const MISSING: &str = "missing reasoning evidence";
        let body = format!(
            r#"{{"error":{{"message":"{MISSING}","type":"upstream_error","code":"upstream_error","request_id":"req_test_123"}}}}"#
        );
        let response = render_error_response(
            upstream_error(StatusCode::BAD_REQUEST, &body, None),
            WireFormat::OpenAiChat,
        );
        let events = captured_events(|| request_log_context().emit(&response));

        assert_eq!(events.len(), 1);
        assert!(events[0].1.contains("req_test_123"), "{}", events[0].1);
        assert!(events[0].1.contains("upstream_rejected"), "{}", events[0].1);
        assert!(!events[0].1.contains(MISSING), "{}", events[0].1);
    }

    #[test]
    fn local_rejection_is_not_classified_as_upstream() {
        // A request Switchyard itself rejected (a malformed role, before any
        // upstream call) must not be labelled as an upstream rejection.
        let response = error_response(
            StatusCode::BAD_REQUEST,
            "invalid value",
            "invalid_request_error",
            "invalid_body",
        );
        let events = captured_events(|| request_log_context().emit(&response));

        assert_eq!(events.len(), 1);
        assert!(
            events[0].1.contains("local_invalid_request"),
            "{}",
            events[0].1
        );
        assert!(
            !events[0].1.contains("upstream_rejected"),
            "{}",
            events[0].1
        );
    }

    #[test]
    fn a_locally_rendered_refusal_is_classified_by_what_it_says() {
        // One label for every local refusal made a throttle read like a caller mistake and
        // an outage read like one too. Measured 2026-11-27: a spent provider allowance and
        // a 503 both logged `local_invalid_request`.
        for (status, expected) in [
            (StatusCode::TOO_MANY_REQUESTS, "local_throttled"),
            (StatusCode::SERVICE_UNAVAILABLE, "local_unavailable"),
            (StatusCode::BAD_GATEWAY, "local_unavailable"),
            (StatusCode::BAD_REQUEST, "local_invalid_request"),
            (StatusCode::UNPROCESSABLE_ENTITY, "local_invalid_request"),
            (StatusCode::NOT_FOUND, "local_not_found"),
            (StatusCode::UNAUTHORIZED, "local_auth"),
            (StatusCode::FORBIDDEN, "local_auth"),
        ] {
            let response = error_response(status, "refused", "test_error", "test_code");
            let events = captured_events(|| request_log_context().emit(&response));
            assert_eq!(events.len(), 1);
            assert!(
                events[0].1.contains(expected),
                "{status} should log {expected}: {}",
                events[0].1
            );
            assert!(
                !events[0].1.contains("local_invalid_request")
                    || expected == "local_invalid_request",
                "{status} must not be folded into local_invalid_request: {}",
                events[0].1
            );
        }

        // A 429 is three different facts, and a 400 is two. The wire code names which, so
        // the log does not have to be read through the message to tell them apart.
        for (status, code, expected) in [
            (
                StatusCode::TOO_MANY_REQUESTS,
                "provider_allowance_exhausted",
                "provider_allowance_exhausted",
            ),
            (
                StatusCode::TOO_MANY_REQUESTS,
                "daily_allowance_exhausted",
                "daily_allowance_exhausted",
            ),
            (
                StatusCode::TOO_MANY_REQUESTS,
                "minute_allowance_throttled",
                "minute_throttle",
            ),
            (
                StatusCode::BAD_REQUEST,
                "unsupported_feature",
                "provider_incompatibility",
            ),
            (
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "local_invalid_request",
            ),
        ] {
            let response = error_response(status, "refused", "test_error", code);
            let events = captured_events(|| request_log_context().emit(&response));
            assert_eq!(events.len(), 1);
            assert!(
                events[0].1.contains(expected),
                "{status} {code} should log {expected}: {}",
                events[0].1
            );
            // The three throttle classes must stay distinct from each other, or the
            // refinement buys nothing.
            for other in [
                "local_throttled",
                "provider_allowance_exhausted",
                "daily_allowance_exhausted",
                "minute_throttle",
            ] {
                if other != expected {
                    assert!(
                        !events[0].1.contains(other),
                        "{status} {code} must not also read {other}: {}",
                        events[0].1
                    );
                }
            }
        }
    }

    #[test]
    fn request_shape_counts_structure_without_reading_content() {
        let chat_body = serde_json::json!({
            "model": "route",
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "messages": [
                {"role": "system", "content": "private system content"},
                {"role": "user", "content": "private user content"},
                {
                    "role": "assistant",
                    "content": "private assistant content",
                    "reasoning_content": "private reasoning trace",
                    "reasoning_details": [{"type": "reasoning", "id": "rs_1", "encrypted_content": "private-ciphertext"}],
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather"}}]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "private tool result"}
            ]
        });
        let shape = request_shape(&chat_body, WireFormat::OpenAiChat);
        assert_eq!(shape.message_count, 4);
        // One declared tool plus one tool call in the history.
        assert_eq!(shape.tool_count, 2);
        // Both representations are present in the same request, so both must be
        // reported. A single discriminator would hide the reasoning_content field.
        assert_eq!(
            shape.reasoning.labels(),
            "reasoning_content+reasoning_details"
        );

        let chat_no_reasoning = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        let shape = request_shape(&chat_no_reasoning, WireFormat::OpenAiChat);
        assert_eq!(shape.message_count, 1);
        assert_eq!(shape.tool_count, 0);
        assert_eq!(shape.reasoning.labels(), "none");

        let responses_body = serde_json::json!({
            "model": "route",
            "tools": [{"type": "function", "name": "get_weather"}],
            "input": [
                {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "private"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "private"},
                {"type": "message", "role": "user", "content": "hi"}
            ]
        });
        let shape = request_shape(&responses_body, WireFormat::OpenAiResponses);
        assert_eq!(shape.message_count, 4);
        assert_eq!(shape.tool_count, 2);
        // The Responses reasoning item (`reasoning_item`) and the reasoning_text
        // part inside it (`reasoning_content`) are distinct shapes and both count.
        assert_eq!(shape.reasoning.labels(), "reasoning_content+reasoning_item");

        // Anthropic thinking blocks are their own representation and must not be
        // confused with a Chat reasoning_content string.
        let anthropic_body = serde_json::json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "private"},
                    {"type": "text", "text": "private"}
                ]}
            ]
        });
        let shape = request_shape(&anthropic_body, WireFormat::AnthropicMessages);
        assert_eq!(shape.reasoning.labels(), "thinking");
    }

    // A request id embedded only in the provider's message text is still recovered,
    // and the surrounding text is never carried into the log line.
    #[test]
    fn request_id_is_recovered_from_provider_message_text() {
        const MESSAGE: &str = "The `reasoning_text` in the thinking mode must be passed back to the API. (request_id: 5502af93-ffbb-46bc-95ec-6402a807b7e8)";
        let body = serde_json::json!({
            "error": {"message": MESSAGE, "type": "upstream_error", "code": "invalid_request_error"}
        })
        .to_string();
        assert_eq!(
            RequestLogFailure::from_error_body(&body).as_deref(),
            Some("5502af93-ffbb-46bc-95ec-6402a807b7e8")
        );

        let response = render_error_response(
            upstream_error(StatusCode::BAD_REQUEST, &body, None),
            WireFormat::OpenAiChat,
        );
        let events = captured_events(|| request_log_context().emit(&response));
        assert_eq!(events.len(), 1);
        assert!(events[0].1.contains("5502af93"), "{}", events[0].1);
        // The message text itself must not appear anywhere in the log line.
        assert!(!events[0].1.contains("thinking mode"), "{}", events[0].1);
        assert!(!events[0].1.contains("passed back"), "{}", events[0].1);
    }

    // A multi-byte body must not panic the error path. Truncation happens on a
    // character boundary, and scanning still recovers an id that appears before it.
    #[test]
    fn request_id_scan_is_safe_on_multibyte_bodies() {
        // 70 KiB of a 3-byte character: the 64 KiB scan limit lands mid-character.
        let padding = "漢".repeat(24_000);
        let body = serde_json::json!({
            "error": {
                "message": format!("{padding} (request_id: 0123abcd-4567-89ef-0123-456789abcdef)"),
                "code": "upstream_error"
            }
        })
        .to_string();
        // Must not panic, and must not fabricate an id from the multibyte padding.
        let found = RequestLogFailure::from_error_body(&body);
        assert!(found.is_none(), "unexpected id {found:?}");

        // With the id before the padding, it is found and the scan stays bounded.
        let body = serde_json::json!({
            "error": {
                "message": format!("failed (request_id: 0123abcd-4567-89ef-0123-456789abcdef) {padding}"),
                "code": "upstream_error"
            }
        })
        .to_string();
        assert_eq!(
            RequestLogFailure::from_error_body(&body).as_deref(),
            Some("0123abcd-4567-89ef-0123-456789abcdef")
        );
    }

    // A body with no identifier at all yields no id rather than a fabricated one.
    #[test]
    fn request_id_absent_is_reported_as_empty() {
        let body = r#"{"error":{"message":"Provider returned error","type":"upstream_error","code":"upstream_error"}}"#;
        assert!(RequestLogFailure::from_error_body(body).is_none());
        let response = render_error_response(
            upstream_error(StatusCode::BAD_REQUEST, body, None),
            WireFormat::OpenAiChat,
        );
        let events = captured_events(|| request_log_context().emit(&response));
        assert!(
            events[0].1.contains("upstream_request_id=\"\""),
            "{}",
            events[0].1
        );
        assert!(events[0].1.contains("upstream_rejected"), "{}", events[0].1);
    }

    // A near-context-limit history must not make shape extraction expensive: the
    // scan is bounded by message count, not by content size, because it reads only
    // key presence. Measured on a body of the size the incident produced.
    #[test]
    fn shape_extraction_stays_cheap_on_a_large_history() {
        let filler = "x".repeat(8 * 1024);
        let mut messages = Vec::new();
        for _ in 0..96 {
            messages.push(serde_json::json!({"role": "user", "content": filler}));
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "r",
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "t", "arguments": "{}"}}]
            }));
            messages
                .push(serde_json::json!({"role": "tool", "tool_call_id": "c", "content": filler}));
        }
        let body = serde_json::json!({"model": "route", "tools": [{"type": "function", "function": {"name": "t"}}], "messages": messages});
        let started = Instant::now();
        let shape = request_shape(&body, WireFormat::OpenAiChat);
        let elapsed = started.elapsed();
        eprintln!(
            "shape scan: {} messages, {} bytes, {:?}",
            shape.message_count,
            serde_json::to_string(&body).map(|s| s.len()).unwrap_or(0),
            elapsed
        );

        assert_eq!(shape.message_count, 288);
        assert_eq!(shape.tool_count, 97);
        assert_eq!(shape.reasoning.labels(), "reasoning_content");
        // Generous bound: the scan reads key presence, not values, so a body of
        // several megabytes is a sub-millisecond traversal. This guards against a
        // future change that starts copying or parsing content.
        assert!(elapsed < Duration::from_millis(250), "took {elapsed:?}");
    }

    // LiteLLM's cost header passes through to the client; auth headers do not.
    #[test]
    fn upstream_header_forwarding_covers_litellm_cost() {
        for name in [
            "baggage",
            "x-litellm-response-cost",
            "x-ratelimit-remaining",
            "x-upstream-retry",
        ] {
            let header: HeaderName = name.parse().expect("header name");
            assert!(should_forward_upstream_header(&header), "{name}");
        }
        let secret: HeaderName = "authorization".parse().expect("header name");
        assert!(!should_forward_upstream_header(&secret));
    }
}
