// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a libsy algorithm to completion, making the model calls it offloads.
//!
//! [`switchyard_libsy::Algorithm::run_stream`] is the whole libsy API: it yields a stream of
//! steps and expects its consumer to serve every offloaded model call. [`run()`] is that
//! consumer — it drives the stream with [`switchyard_libsy::drive`], hands routing-time calls to
//! a [`RoutedLlmClient`], and serves the terminal routing outcome.
//!
//! libsy owns the stream mechanics; what this module adds is per-target request preparation,
//! ordered candidate fallback, and the `libsy.client_call` span around each candidate. Each
//! completion candidate exhausts its backend retry budget before fallback advances. Routing
//! calls stop on the first candidate's failure unless the algorithm enables error recovery.
//! A timeout stops completion calls.
//!
//! A Responses continuation can refer to state through `previous_response_id` or `conversation`.
//! [`ClientRouter`] sends native Responses state back to its provider; for Chat or Anthropic
//! targets it retains the canonical history needed to materialize the continuation.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

use futures::{StreamExt, TryStreamExt, stream};
use http::StatusCode;
use parking_lot::Mutex;
use serde_json::{Value, json};
use switchyard_libsy::{
    Algorithm, Call, CallDecision, LibsyError, OutcomeMetadata, Result, RoutingOutcome,
    RuntimeModels, drive,
};
use switchyard_protocol::{
    AggLlmResponse, ContentBlock, DecisionRequest, DecisionResponse, LlmClientError, LlmResponse,
    LlmResponseChunk, LlmResponseStream, Message, ModelId, Request, Response, ResponseAccumulator,
    RoutedLlmClient, RoutingFallbackReason, WireFormat,
};
use switchyard_translation::prepare_request_for_target;

use crate::observation::{LlmCallObservation, RunObservation, RunObserver};
use crate::{metrics, observability};

/// Run one request to completion, serving every offloaded model call with `client`.
///
/// Returns the model selected by the algorithm and the final [`Response`]. `observer`, when
/// present, receives metadata for the routing outcome, each completed routing or answer call,
/// and the routing overhead.
///
/// `clients` resolves each offloaded call to the client for the target the algorithm
/// selected — an algorithm may route among targets served by different providers, so this is
/// a per-call lookup, not one client for the whole run. Use
/// [`ClientRouter::single`](ClientRouter::single) when one client serves every target.
///
/// Routing calls are buffered; client failures stop the request unless the call enables recovery.
/// Once routing completes, non-timeout failures may try the outcome's ordered fallback candidates.
pub async fn run(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
    observer: Option<RunObserver>,
) -> Result<(ModelId, Response)> {
    let algorithm_name = algorithm.name().to_string();
    let run_started = Instant::now();
    let routing_clients = clients.clone();
    // This says if we have an observer, put Some(..) in routing_observations.
    // No observer means we don't want any routing_observations.
    let routing_observations = observer.as_ref().map(|_| Arc::new(Mutex::new(Vec::new())));
    let outcome = match clients.stored_state_owner(&request) {
        Some(owner) => {
            // Provider-owned state (`history: None`) means the provider holds
            // the call itself and will validate the result: this layer cannot
            // see those ids and must not call the lineage unresolved. Canonical
            // state is ours to check, so it is materialized first and then
            // validated.
            let provider_owned = owner.history.is_none();
            let outcome = continue_on(owner, &algorithm_name, request);
            if !provider_owned {
                ensure_tool_lineage(&outcome.request)?;
            }
            Ok(outcome)
        }
        None => {
            // No recorded state answers this request. If the route tracks
            // provider state, an id it has never seen is foreign or expired and
            // is refused here. If the route does not track it (one provider
            // serves every candidate), that provider owns the continuation
            // entirely and only it can judge the id; refusing would break a
            // working native continuation that this layer never recorded.
            let provider_owns =
                has_continuation_reference(&request) && !clients.tracks_provider_state();
            if !provider_owns {
                ensure_tool_lineage(&request)?;
            }
            drive(algorithm, request, models, {
                let routing_observations = routing_observations.clone();
                move |call| serve(routing_clients.clone(), call, routing_observations.clone())
            })
            .await
        }
    };
    let answered_model = outcome
        .as_ref()
        .ok()
        .and_then(|outcome| outcome.response.as_ref())
        .and_then(Response::served_model);
    emit_routing_observations(&observer, &routing_observations, answered_model);
    let outcome = outcome?;
    let overhead = run_started.elapsed();
    metrics::record_routing_overhead(&algorithm_name, overhead);

    let selected_model_id = outcome.selected_model_id()?.clone();
    if let Some(observer) = &observer
        && let Some(metadata) = outcome.metadata
    {
        observer(RunObservation::Outcome(metadata));
    }
    let result = if let Some(response) = outcome.response {
        let result = clients.remember_state_owner(&outcome.request, response);
        let served_model = result
            .as_ref()
            .ok()
            .and_then(Response::served_model)
            .unwrap_or(&selected_model_id);
        let served_model = served_model.clone();
        metrics::observe_routed_request(&algorithm_name, &served_model, None, result)
    } else {
        let observe = |observation| {
            if let Some(observer) = &observer {
                observer(RunObservation::AnswerCall(observation));
            }
        };
        call_first_available(
            &clients,
            &algorithm_name,
            &outcome.request,
            &outcome.selected_model_ids,
            &observe,
        )
        .await
        .and_then(|response| clients.remember_state_owner(&outcome.request, response))
    };
    if let Some(observer) = &observer {
        observer(RunObservation::RoutingOverhead(overhead));
    }
    result.map(|response| (selected_model_id, response))
}

/// Run an algorithm to a routing decision without serving its terminal completion.
///
/// Routing-time calls are served normally. The returned request is prepared only for the selected
/// target; use [`run`] to execute selected and fallback candidates.
pub async fn decide(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
) -> Result<RoutingOutcome> {
    let routing_clients = clients.clone();
    let mut outcome = match clients.stored_state_owner(&request) {
        Some(owner) => continue_on(owner, algorithm.name(), request),
        None => {
            drive(algorithm, request, models, move |call| {
                serve(routing_clients.clone(), call, None)
            })
            .await?
        }
    };
    let selected_model_id = outcome.selected_model_id()?.clone();
    outcome.request = clients.prepare_completion_request(outcome.request, &selected_model_id);
    outcome.response = outcome
        .response
        .map(|response| clients.remember_state_owner(&outcome.request, response))
        .transpose()?;
    Ok(outcome)
}

/// Answers a decision call, or reports that this client serves none.
async fn serve_decision(clients: &ClientRouter, call: CallDecision) -> Result<()> {
    let model = call.model.clone();
    let Some(handler) = clients.inner.decision_handler.clone() else {
        return call.respond(Err(LibsyError::client_call(
            model,
            LlmClientError::General("decision calls are not supported by this client".to_string()),
        )));
    };
    let request = call.request.clone();
    match handler(request, model.clone()).await {
        Ok(response) => call.respond(Ok(response)),
        Err(error) => call.respond(Err(LibsyError::client_call(
            model,
            LlmClientError::General(error.to_string()),
        ))),
    }
}

/// Emits completed routing calls after the outcome reveals whether one response became the answer.
fn emit_routing_observations(
    observer: &Option<RunObserver>,
    observations: &Option<Arc<Mutex<Vec<LlmCallObservation>>>>,
    answered_model: Option<&ModelId>,
) {
    let (Some(observer), Some(observations)) = (observer, observations) else {
        return;
    };
    let mut answer_observed = false;
    for observation in observations.lock().drain(..) {
        if !answer_observed && answered_model == Some(&observation.selected_model) {
            answer_observed = true;
            observer(RunObservation::AnswerCall(observation));
        } else {
            observer(RunObservation::LlmCall(observation));
        }
    }
}

/// Serve one offloaded call and fulfill its promise.
///
/// LLM failures stop the run unless the call enables recovery. Unsupported decisions
/// return an error to the algorithm.
async fn serve(
    clients: ClientRouter,
    call: Call,
    observations: Option<Arc<Mutex<Vec<LlmCallObservation>>>>,
) -> Result<()> {
    let call = match call {
        Call::Model(call) => *call,
        Call::Decision(call) => return serve_decision(&clients, *call).await,
    };
    let observe = |observation| {
        if let Some(observations) = &observations {
            observations.lock().push(observation);
        }
    };
    let target = call.models.first().ok_or(LibsyError::NoTargets)?;
    let request = clients.prepare_routing_request(call.request.clone(), target);
    match call_one(
        &clients,
        target,
        request,
        &call.algorithm,
        &observe,
        0,
        call.models.len(),
        true,
    )
    .await
    {
        Ok(response) => call.respond(Ok(response)),
        Err(error) if call.recover_errors => call.respond(Err(error)),
        Err(error) => call.fail(error),
    }
}

/// Try candidates in order until one succeeds or a failure stops fallback.
async fn call_first_available(
    clients: &ClientRouter,
    algorithm: &str,
    request: &Request,
    models: &[ModelId],
    observe: &(dyn Fn(LlmCallObservation) + Send + Sync),
) -> Result<Response> {
    // Provider state can only be continued by the model that owns it. Any other
    // candidate would lose or reconstruct the conversation, so a recorded owner
    // pins the route even when another candidate is configured.
    let pinned_owner = clients.continuation_owner(request);
    let mut index = 0;
    while index < models.len() {
        let target = &models[index];
        let request = clients.prepare_completion_request(request.clone(), target);
        match call_one(
            clients,
            target,
            request,
            algorithm,
            observe,
            index,
            models.len(),
            false,
        )
        .await
        {
            Ok(response) => return Ok(response),
            Err(error) if index + 1 == models.len() => return Err(error),
            Err(error) if pinned_owner.is_some() => {
                tracing::info!(
                    from = %target,
                    owner = %pinned_owner.as_ref().map(ToString::to_string).unwrap_or_default(),
                    "continuation owner failed; not falling back"
                );
                return Err(error);
            }
            Err(error) => {
                // An account-scoped daily counter refused the send. The refusal belongs
                // to the quota group, not to the slug that happened to be next: every
                // other candidate drawing on the same counter would read the same zero,
                // and advancing one leg at a time also risks ending the route on a
                // sibling's unrelated fault while another group is still servable. Skip
                // the whole group, and end here when the rest of the list is that group.
                if let Some(group) = account_allowance_refusal(&error) {
                    let survivor = models[index + 1..]
                        .iter()
                        .position(|next| clients.allowance_group_for(next) != Some(group))
                        .map(|offset| index + 1 + offset);
                    match survivor {
                        Some(next) => {
                            tracing::info!(
                                from = %target,
                                to = %models[next],
                                skipped = next - index - 1,
                                reason = "account_allowance",
                                "account allowance is spent; skipping candidates on the same pool"
                            );
                            index = next;
                            continue;
                        }
                        None => return Err(error),
                    }
                }
                // A statement about the credential that produced this failure says
                // nothing about a candidate on a DIFFERENT credential. A free pool spans
                // providers, so a rejected Google key or an exhausted OpenRouter
                // allowance must not end the pool while a healthy peer remains.
                //
                // The peer need not be the NEXT candidate: a pool lists a provider's
                // models together, so an account-wide stop would otherwise return before
                // reaching the other provider at all. Skip to the first later candidate on
                // a different credential and continue from there; the skipped legs share
                // the dead credential, so calling them could only repeat the same failure.
                match fallback_reason(&error) {
                    Some(reason) => {
                        tracing::info!(
                            from = %target,
                            to = %models[index + 1],
                            reason = reason.as_str(),
                            "model call failed; trying next candidate"
                        );
                        index += 1;
                    }
                    None if credential_scoped_stop(&error) => {
                        let from = clients.credential_for(target);
                        let survivor = from.and_then(|from| {
                            models[index + 1..]
                                .iter()
                                .position(|next| clients.credential_for(next) != Some(from))
                                .map(|offset| index + 1 + offset)
                        });
                        match survivor {
                            Some(next) => {
                                tracing::info!(
                                    from = %target,
                                    to = %models[next],
                                    skipped = next - index - 1,
                                    reason = "credential_scope",
                                    "credential-scoped failure; a peer on another credential may serve"
                                );
                                index = next;
                            }
                            None => return Err(error),
                        }
                    }
                    None => return Err(error),
                }
            }
        }
    }
    Err(LibsyError::NoTargets)
}

/// Call one candidate model and record its observation and span.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(
    target = "libsy",
    name = "libsy.client_call",
    skip_all,
    fields(
        algorithm = algorithm,
        switchyard.algorithm = algorithm,
        switchyard.candidate = index + 1,
        switchyard.candidate_count = count,
        selected_model = %model_id,
        otel.kind = "client",
        otel.name = %format_args!("chat {model_id}"),
        openinference.span.kind = "LLM",
        gen_ai.operation.name = "chat",
        gen_ai.request.model = %model_id,
        gen_ai.request.stream = tracing::field::Empty,
        gen_ai.request.temperature = tracing::field::Empty,
        gen_ai.request.top_p = tracing::field::Empty,
        gen_ai.request.top_k = tracing::field::Empty,
        gen_ai.request.max_tokens = tracing::field::Empty,
        gen_ai.request.reasoning.level = tracing::field::Empty,
        gen_ai.output.type = tracing::field::Empty,
        gen_ai.conversation.id = tracing::field::Empty,
        server.address = tracing::field::Empty,
        server.port = tracing::field::Empty,
        gen_ai.response.id = tracing::field::Empty,
        gen_ai.response.model = tracing::field::Empty,
        gen_ai.usage.input_tokens = tracing::field::Empty,
        gen_ai.usage.output_tokens = tracing::field::Empty,
        gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
        gen_ai.usage.cache_creation.input_tokens = tracing::field::Empty,
        gen_ai.usage.reasoning.output_tokens = tracing::field::Empty,
        outcome = tracing::field::Empty,
        otel.status_code = tracing::field::Empty,
        error.type = tracing::field::Empty,
        error = tracing::field::Empty,
    )
)]
async fn call_one(
    clients: &ClientRouter,
    model_id: &ModelId,
    request: Request,
    algorithm: &str,
    observe: &(dyn Fn(LlmCallObservation) + Send + Sync),
    // index is for span log
    index: usize,
    // count is for span log
    count: usize,
    buffer: bool,
) -> Result<Response> {
    let span = tracing::Span::current();
    observability::record_gen_ai_request(&span, &request.llm_request);
    if let Some(session_id) = request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.session_id.as_deref())
    {
        span.record("gen_ai.conversation.id", session_id);
    }
    // Resolved before the clock starts: picking the client is Switchyard's work, not
    // the provider's, so it belongs in the routing overhead.
    let client = clients.route(model_id);
    let started = Instant::now();
    let result = async {
        let response = async {
            let client = client?;
            client.call(request).await
        }
        .await
        .map_err(|source| LibsyError::client_call(model_id.clone(), source));
        // Observe dispatch and the live upstream I/O once, before routing buffering.
        // Attaching the observer to the replay instead would export the call span when
        // the caller drains the replay rather than when the provider finished, and a
        // buffering failure would discard usage the upstream had already reported.
        let mut response = observability::observe_client_call(response)?;
        if buffer && let LlmResponse::Stream(chunks) = response.llm_response {
            response.llm_response = LlmResponse::Stream(
                buffer_routing_stream(chunks)
                    .await
                    .map_err(|source| LibsyError::client_call(model_id.clone(), source))?,
            );
        }
        Ok::<Response, LibsyError>(response)
    }
    .await;
    let duration = started.elapsed();

    let result = result.map(|mut response| {
        response.set_served_model(model_id);
        response
    });
    let result = if !buffer {
        metrics::observe_routed_request(algorithm, model_id, Some(duration), result)
    } else {
        result
    };
    let (reason, scope) = match result.as_ref().err() {
        Some(error) => provider_reason_of(error),
        None => (None, None),
    };
    observe(LlmCallObservation {
        selected_model: model_id.clone(),
        is_success: result.is_ok(),
        duration,
        usage: result
            .as_ref()
            .ok()
            .and_then(|response| response.llm_response.as_agg())
            .map(|response| response.usage.clone()),
        // Naming how the call ended is what lets a caller distinguish an empty answer
        // from a timeout without reading a message. Value-free by construction.
        outcome: result
            .as_ref()
            .err()
            .map(crate::observation::library_outcome_code),
        reason,
        scope,
    });
    result
}

// Preserve signed provider events while checking the complete routing response.
async fn buffer_routing_stream(
    mut chunks: LlmResponseStream,
) -> std::result::Result<LlmResponseStream, LlmClientError> {
    let mut events = Vec::new();
    while let Some(event) = chunks.try_next().await? {
        for chunk in event.normalized() {
            match chunk {
                LlmResponseChunk::DecodeError { message } => {
                    return Err(LlmClientError::ResponseTranslation(message.clone()));
                }
                LlmResponseChunk::StreamError { message } => {
                    return Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::BAD_GATEWAY,
                        body: message.clone(),
                        retry_after_secs: None,
                    });
                }
                _ => {}
            }
        }
        events.push(event);
    }
    Ok(stream::iter(events.into_iter().map(Ok)).boxed())
}

/// Why a provider call failed, in terms a caller can act on.
///
/// `fallback_reason` answers one yes/no question for candidate targets inside one route.
/// A whole-route composite needs the same failure understood more finely: some of these
/// are worth crossing routes for and some are not, so the classification is exposed rather
/// than each caller reading HTTP statuses again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureClass {
    /// The connection could not be made or was lost.
    Transport,
    /// A deadline elapsed.
    Timeout,
    /// The provider asked us to slow down.
    RateLimited,
    /// The provider is temporarily unable to serve and may recover.
    TemporarilyUnavailable,
    /// The provider answered with a server-side error.
    Server,
    /// The request did not fit the provider's context window.
    ContextWindow,
    /// The provider refused on policy grounds. Provider-specific, so another provider
    /// may legitimately accept it.
    ProviderPolicy,
    /// The provider rejected our credential or the caller's.
    Auth,
    /// The provider rejected the request itself.
    Request,
    /// An account-wide quota shared by every model on one credential is exhausted.
    ///
    /// Distinct from [`Self::RateLimited`], which is a per-model or per-provider
    /// throttle where another candidate may legitimately succeed. This one says the
    /// whole account is out, so trying the next candidate cannot help: it would spend
    /// a request from an allowance already known to be empty.
    AccountQuota,
    /// The addressed model slug itself is gone.
    ///
    /// A model-lifecycle event: the provider no longer serves this slug at all, so no
    /// property of the request can change the answer and another candidate or child may
    /// legitimately serve. Distinct from a 404 that reports a filtered request — a
    /// missing asset or an unsupported modality — which stays [`Self::Other`].
    ///
    /// Distinction is structural, measured against the live OpenRouter API on
    /// 2026-10-27: a routing-filter 404 carries `error.metadata` (`failed_routing_step`,
    /// `routing_funnel`), while a retirement notice carries none. A non-JSON body or an
    /// absent `error` object is never a retirement.
    ModelRetired,
    /// Anything else, including local failures with no provider involvement.
    Other,
}

impl FailureClass {
    /// Whether a whole-route composite may try its next child after this failure.
    ///
    /// Deliberately narrower than candidate fallback inside one route. Crossing to a
    /// different complete route is a bigger step than trying another target on the same
    /// one, so only failures that say "this provider is unreachable right now" qualify.
    ///
    /// A context-window rejection is excluded on purpose: the next child may hold a
    /// smaller window still, and crossing would only trade one rejection for another.
    /// Capability evidence decides child order, not recovery from an oversized request.
    ///
    /// Account-quota exhaustion also crosses. That looks like the opposite of the rule
    /// above, but the two are not in tension: a quota is a property of the credential, not
    /// of the provider, so the next child is only worth trying when it draws on a
    /// *different* credential. The composite cannot tell which is which from the class
    /// alone, so the caller decides by arranging children that share a credential before
    /// children that do not. A composite that puts two same-credential children in a row
    /// wastes the second one; the class is permissive because the configuration is the
    /// real gate.
    ///
    /// A retired model crosses for the same reason a transient failure does: the slug
    /// itself is gone, so no retry against it can ever answer.
    ///
    /// A credential REJECTION (401) also crosses, with the same credential-scoped
    /// reasoning as an exhausted allowance: the failure condemns the credential that
    /// served it, not the request, so a child on another credential may still serve.
    /// The composite judges the credential, which is why [`CredentialBlock`] exists; a
    /// 403 guardrail or a caller-format refusal stays terminal, because those are
    /// request facts another credential must not paper over.
    pub fn allows_cross_route(self) -> bool {
        matches!(
            self,
            Self::Transport
                | Self::Timeout
                | Self::RateLimited
                | Self::TemporarilyUnavailable
                | Self::Server
                | Self::AccountQuota
                | Self::ModelRetired
        )
    }

    /// Whether the failure says the whole account is out of quota.
    ///
    /// A composite must not cross on this: every child shares one credential, so the
    /// next child would spend a request from an allowance already known to be empty.
    pub fn is_account_quota(self) -> bool {
        matches!(self, Self::AccountQuota)
    }
}

/// Only the documented OpenRouter retirement notice for this exact free model
/// changes a 404 into an unavailable candidate. Other 404s (including invalid
/// requests and modality mismatches) remain terminal.
fn is_retired_minimax_free(error: &LibsyError) -> bool {
    let LibsyError::ClientCall {
        target,
        source: LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. },
    } = error
    else {
        return false;
    };
    if target.as_str() != "minimax/minimax-m3.1-flash:free" || *status != StatusCode::NOT_FOUND {
        return false;
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    value["error"]["message"].as_str().is_some_and(|message| {
        message.starts_with("The free launch period for MiniMax M3.1 Flash ended on Oct 22, 2026.")
            && message.contains("The `:free` variant has been retired;")
            && message.contains("use `minimax/minimax-m3.1-flash`")
    })
}

/// Whether a 404 says the addressed model slug itself is gone.
///
/// Measured against the live OpenRouter API on 2026-10-27: a model-level 404 — the
/// retirement-notice shape — is a bare `{"error": {"message", "code": 404}}` with no
/// `error.metadata`, while a request filtered by routing carries structured metadata
/// naming the failed step (`failed_routing_step`, `routing_funnel`). The provider's own
/// structure is the discriminator: a 404 WITHOUT `error.metadata` says the model is
/// gone regardless of the request, so another candidate may serve; a 404 WITH metadata
/// says the request was filtered, which is a request fact that stays terminal. A
/// non-JSON body, a missing `error` object, or any 404 OpenRouter annotates is not a
/// retirement.
///
/// The predicate lives next to [`is_account_wide_quota`] for the same reason that
/// predicate lives in `client.rs`: two decision layers (candidate fallback and
/// whole-route composition) must reach the same verdict.
pub(crate) fn is_retired_model(error: &LlmClientError) -> bool {
    let LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } = error else {
        return false;
    };
    if *status != StatusCode::NOT_FOUND {
        return false;
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    let error = value.get("error").and_then(Value::as_object);
    let Some(error) = error else {
        return false;
    };
    // No metadata on the error object: the provider did not say the request was
    // filtered, so the 404 is about the model itself.
    error.get("metadata").is_none_or(Value::is_null)
}

/// Whether a 429 says an ACCOUNT-WIDE allowance is exhausted, rather than one model
/// or one provider being busy.
///
/// OpenRouter reports this as `limit_source: openrouter_free_tier_daily`, which is
/// shared by every free model on the credential. The distinction matters: a
/// provider-pool 429 (`upstream_provider_shared_pool`) is model-scoped and another
/// candidate may well succeed, whereas an exhausted account-wide allowance makes
/// every remaining candidate fail the same way while still consuming an attempt.
///
/// Only a 429 with that explicit marker qualifies. A 429 without it stays a plain
/// rate limit, so provider throttling keeps its existing fallthrough.
///
/// The status/body predicate lives in [`crate::client::is_account_wide_quota`] because
/// the retry loop must reach the same verdict; this wrapper only unwraps the routing
/// error.
fn is_account_wide_quota_exhausted(error: &LibsyError) -> bool {
    let LibsyError::ClientCall { source, .. } = error else {
        return false;
    };
    crate::client::is_account_wide_quota(source)
}

/// Whether this failure is a statement about the credential that produced it.
///
/// Such a failure ends the candidates sharing that credential and says nothing about any
/// other. It is what makes a free pool spanning two providers usable: one account running
/// out of allowance, or one key being rejected, must not condemn a peer billed to a
/// different account.
///
/// Deliberately excludes outcomes that are about the REQUEST — a policy refusal, a
/// malformed tool call, an unsupported feature — because handing those to another provider
/// would be evading the answer rather than serving the caller. Those keep their existing
/// terminal behaviour.
fn credential_scoped_stop(error: &LibsyError) -> bool {
    let LibsyError::ClientCall { source, .. } = error else {
        return false;
    };
    // A rejected or revoked key.
    if matches!(
        source,
        LlmClientError::UpstreamHttp {
            status: StatusCode::UNAUTHORIZED,
            retry_after_secs: _, ..
        }
    ) {
        return true;
    }
    // The allowance the retry loop already treats as account-wide: a free-tier daily cap,
    // an exhausted balance, a project-wide Google daily quota.
    if crate::client::is_account_wide_quota(source) {
        return true;
    }
    // Google names the scope of its own stops, so its verdict decides: a stop that keeps
    // the outcome is about the request and stays terminal.
    if let LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } = source
        && let Some(google) = crate::google::parse(Some(status.as_u16()), body)
    {
        let recovery = google.recovery();
        return recovery.stop_candidate_list && !recovery.keep_outcome;
    }
    false
}

/// The account-scoped allowance group a failure says is spent, when it names one.
///
/// Only a counter that speaks for its whole group qualifies. A model-scoped budget
/// (`group: None`) is a statement about one slug and must leave its siblings alone, so
/// it returns `None` here and takes the ordinary one-leg-at-a-time path.
fn account_allowance_refusal(error: &LibsyError) -> Option<&str> {
    let LibsyError::ClientCall { source, .. } = error else {
        return None;
    };
    match source {
        LlmClientError::DailyRequestAllowanceExhausted {
            group: Some(group), ..
        }
        | LlmClientError::ProviderAllowanceExhausted {
            group: Some(group), ..
        } => Some(group.as_str()),
        _ => None,
    }
}

/// A credential-level block a whole-route composite acts on.
///
/// The wire error cannot name the credential — it names the failing target slug — so
/// the composite resolves the credential from its own configuration, then constructs
/// this block. `blocks` is judged against the resolved credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CredentialBlock {
    /// The credential that owns the exhausted allowance or was rejected. Configuration
    /// supplies this identity, keyed by `llm_client`; the wire error does not carry it.
    pub credential: String,
    /// What the failure blocks on that credential.
    pub kind: CredentialBlockKind,
    /// The provider slug that reported the block.
    pub target: String,
}

/// What one credential-level block covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CredentialBlockKind {
    /// The credential's free-model daily allowance is exhausted. Blocks only `:free`
    /// slugs: paid slugs on the same credential draw on the account balance, not this
    /// allowance, and remain servable.
    FreeQuota,
    /// One exact model's own daily allowance is spent. Blocks that target only.
    ///
    /// Google allocates `generate_content_free_tier_requests` per model inside the
    /// project, so a spent model is not a spent project. Collapsing this into
    /// [`Self::FreeQuota`] would be wrong twice over: that kind keys on a `:free` slug
    /// spelling Google does not use, and it would take a sibling model's budget with it.
    /// It must not become [`Self::WholeQuota`] either, which is reserved for a scope the
    /// provider positively identified as project-wide.
    ModelQuota,
    /// The credential's whole allowance is gone (an exhausted balance, or a cap the
    /// error body does not scope to free slugs). Blocks every slug on the credential.
    WholeQuota,
    /// The credential itself was rejected (invalid, revoked or unauthenticated key).
    /// Blocks every slug on the credential.
    ///
    /// Deliberately NOT derived from 403: a 403 may be a per-request guardrail or policy
    /// refusal, and treating those as credential-wide would bypass policy by sending the
    /// refused request to another credential. Only the unambiguous 401 authentication
    /// failure qualifies here.
    Unauthorized,
}

impl CredentialBlock {
    /// Whether this block stops a later child on `credential` from being worth a call
    /// to `target`.
    ///
    /// A block recorded against one credential says nothing about another.
    pub fn blocks(&self, credential: &str, target: &str) -> bool {
        if credential != self.credential {
            return false;
        }
        match self.kind {
            CredentialBlockKind::FreeQuota => is_free_scope(target),
            // The slug that reported the exhaustion, and nothing else on the credential.
            CredentialBlockKind::ModelQuota => target == self.target,
            CredentialBlockKind::WholeQuota | CredentialBlockKind::Unauthorized => true,
        }
    }

    /// The stable exclusion code a route or composite reports for this block.
    ///
    /// A closed vocabulary, so a caller-facing decision record can say why a candidate
    /// was never contacted without exposing provider text.
    pub fn exclusion_code(&self) -> &'static str {
        match self.kind {
            CredentialBlockKind::FreeQuota | CredentialBlockKind::WholeQuota => "credential_quota",
            // Kept distinct so a decision record can tell a per-model budget from the
            // credential's whole allowance: the two retirements are different sizes, and
            // only the second one authorizes a paid crossing.
            CredentialBlockKind::ModelQuota => "credential_model_quota",
            CredentialBlockKind::Unauthorized => "credential_unauthorized",
        }
    }

    /// Whether this block justifies spending a paid leg on the same request.
    ///
    /// A composite's crossing policy is the owner's money decision, so it is narrower
    /// than "a block exists". Only a scope the provider positively stated as the whole
    /// credential — the free allowance for every model, the account balance, or a
    /// rejected key — makes another leg the only way to answer. A per-model budget is
    /// not that: the model is out until its own day rolls over, but the project is not
    /// spent, and paying to work around one model's daily allocation is a cost the owner
    /// did not authorize. Such a request fails closed instead.
    pub fn crosses_to_paid(&self) -> bool {
        match self.kind {
            CredentialBlockKind::FreeQuota
            | CredentialBlockKind::WholeQuota
            | CredentialBlockKind::Unauthorized => true,
            CredentialBlockKind::ModelQuota => false,
        }
    }
}

/// Whether a slug draws on the credential's free-model allowance.
///
/// OpenRouter scopes this allowance to free model variants, spelled with a `:free`
/// suffix, and its Free Models Router (`openrouter/free`) selects among those same
/// variants, so it spends the same allowance without carrying the suffix. Treating the
/// router as paid would send it one guaranteed-rejected call on every request after the
/// allowance is gone, which can never succeed because the allowance is account-wide
/// rather than per model.
///
/// Exported because the question is asked at two levels: this module asks it of one
/// failing target, and a composite asks it of a whole child route before spending that
/// child's first call. Two spellings of "free" that disagree is how a free-only child
/// came to look paid and take a guaranteed-rejected call.
pub fn is_free_scope(target: &str) -> bool {
    target.ends_with(":free") || target == "openrouter/free"
}

/// What a request to one target costs the deployment, as a fact rather than a spelling.
///
/// [`is_free_scope`] reads an OpenRouter model slug, which is the right question for
/// OpenRouter's own wire semantics — its free-tier allowance really is scoped to `:free`
/// variants. It is the wrong question for a deployment decision, because a provider's
/// naming convention is not economic evidence: a Google model carries no `:free` suffix and
/// is free by project entitlement, while a slug ending in `:free` can be delisted by the
/// provider tomorrow.
///
/// This therefore carries three answers and not two. The third is what keeps an unknown
/// model from being counted as free capacity: a target the deployment has not stated a
/// tariff for is [`Tariff::Unknown`], and `Unknown` is never `Free`.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum Tariff {
    /// The deployment states this request draws on a free allowance.
    Free,
    /// The deployment states every request here is billed.
    Metered,
    /// The deployment states nothing about cost.
    ///
    /// The default, and deliberately the conservative one: absence of a tariff is not a
    /// claim that a request is free, so a selection rule that requires free entitlement
    /// must not include it.
    #[default]
    Unknown,
}

impl Tariff {
    /// Reads a target's tariff from what the deployment declared about it.
    ///
    /// `free_tier` is a tri-state on purpose. `Some(true)` is a positive declaration and
    /// `Some(false)` a positive denial of free entitlement; `None` means nobody said, which
    /// stays [`Tariff::Unknown`] rather than becoming an inferred "cheap enough".
    pub fn from_declaration(free_tier: Option<bool>) -> Self {
        match free_tier {
            Some(true) => Self::Free,
            Some(false) => Self::Metered,
            None => Self::Unknown,
        }
    }

    /// Whether the deployment states this target serves inside a free allowance.
    ///
    /// The only predicate an *economic* rule may use - selection tier, free-pool
    /// eligibility, cost reporting. `Unknown` is not free.
    pub fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }

    /// Whether a request to this target draws on the credential's free-model allowance.
    ///
    /// A different question from [`Self::is_free`], and it needs its own predicate. That one
    /// asks what a request costs; this asks which provider-side allowance the request is
    /// charged against, because that is what a provider's quota error is scoped to and what
    /// decides whether a free-allowance block condemns the next target on the same
    /// credential.
    ///
    /// A declared tariff answers it directly. An undeclared one falls back to the provider's
    /// own convention ([`is_free_scope`]) rather than to "not free", because the fallback is
    /// not a guess about cost - it is the provider's published scoping for its own allowance,
    /// and reading it as "not free" is what once made a free-only route look like it held a
    /// billable leg and spend a guaranteed-rejected call on every request after the
    /// allowance was exhausted. The fallback is deliberately confined to this question: it
    /// never promotes a target into a free pool and never labels a request free to a caller.
    pub fn draws_on_free_allowance(self, target: &str) -> bool {
        match self {
            Self::Free => true,
            Self::Metered => false,
            Self::Unknown => is_free_scope(target),
        }
    }

    /// The name a decision record prints for this tariff.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Metered => "paid",
            Self::Unknown => "unknown",
        }
    }
}

/// The provider's typed reason and scope for a failed call, when it gave one.
///
/// A local failure - a spent local budget, a translation error - has its own code and no
/// provider statement behind it, so it carries no reason here.
fn provider_reason_of(
    error: &LibsyError,
) -> (
    Option<crate::provider_reason::ProviderReason>,
    Option<crate::provider_reason::ProviderScope>,
) {
    let LibsyError::ClientCall { source, .. } = error else {
        return (None, None);
    };
    match source {
        LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } => {
            let (reason, scope) =
                crate::provider_reason::classify_with_scope(status.as_u16(), body);
            (Some(reason), Some(scope))
        }
        _ => (None, None),
    }
}

/// Reads the credential-level block a failure carries, if any.
///
/// Returns the block KIND and the failing target slug. The composite pairs the kind
/// with the credential its own configuration resolves for that slug; the wire error
/// cannot carry the credential itself. `None` when the failure says nothing about any
/// credential: ordinary request, transport, policy or per-model failures do not
/// condemn one.
pub fn credential_block(error: &LibsyError) -> Option<(CredentialBlockKind, String)> {
    let LibsyError::ClientCall { target, source } = error else {
        return None;
    };
    let target = target.as_str().to_string();
    // The reconciled provider reading refused the send: the account's own pool is empty.
    // Only an account-scoped counter is ever reconciled from a provider, so the pool is
    // the credential's free-model allowance, and a slug spelled as a free variant is the
    // scope it covers. A slug outside that spelling names a pool this layer cannot state,
    // so only the reporting target is blocked and no paid crossing is authorized.
    if matches!(source, LlmClientError::ProviderAllowanceExhausted { .. }) {
        let kind = if is_free_scope(&target) {
            CredentialBlockKind::FreeQuota
        } else {
            CredentialBlockKind::ModelQuota
        };
        return Some((kind, target));
    }
    // Google states the scope of a daily quota, so its two scopes are different facts and
    // must not be collapsed. `is_account_wide_quota` only reports the project-wide case,
    // which would leave a per-model exhaustion both unrecorded and fatal to a mixed pool:
    // unrecorded because no block is produced, fatal because a composite with
    // `cross_on = "credential_block"` treats "no block" as terminal and returns.
    let LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } = source else {
        return None;
    };
    // The block kind is the provider's typed reason and scope rather than a second reading of
    // the same body: one classifier serves the log line, the decision record and this block, so
    // a marker cannot teach one of them a scope the others do not know about.
    let (reason, scope) = crate::provider_reason::classify_with_scope(status.as_u16(), body);
    if reason == crate::provider_reason::ProviderReason::ModelQuotaExhausted {
        let kind = match scope {
            // Positively project-wide: every model behind the project shares the budget.
            crate::provider_reason::ProviderScope::Account => CredentialBlockKind::WholeQuota,
            // Per-model, per-feature, or a scope the body never named. Only the exact
            // reporting target is retired; an unproven scope is never promoted to
            // project-wide, which is what the owner's per-model RPD allocation needs.
            _ => CredentialBlockKind::ModelQuota,
        };
        return Some((kind, target));
    }
    // Account-wide quota: a 429 with the free-tier marker is a quota, not a throttle, and its
    // scope decides how much of the credential is blocked.
    if crate::client::is_account_wide_quota(source) {
        let kind = match scope {
            crate::provider_reason::ProviderScope::FreeAllowance => CredentialBlockKind::FreeQuota,
            _ => CredentialBlockKind::WholeQuota,
        };
        return Some((kind, target));
    }
    // A bare 401 says the credential itself was rejected. The 401 that belongs to a
    // FORWARDED caller credential must not be treated as a fault of the route's
    // configured credential; the composite filters that case out when it cannot
    // resolve the credential for the failing slug.
    match source {
        LlmClientError::UpstreamHttp {
            status: StatusCode::UNAUTHORIZED,
            retry_after_secs: _, ..
        } => Some((CredentialBlockKind::Unauthorized, target)),
        _ => None,
    }
}

/// The provider's own stable failure identity, when it supplies one.
///
/// OpenRouter states that the Responses API's `error.code` is a reduced mapping (for
/// example, both `context_length_exceeded` and `invalid_request` surface as
/// `invalid_prompt`) and that the top-level `error_type` is the stable, cross-format
/// value. It is a sibling of the `error` object, not a member of it, and a failure
/// envelope is not obliged to contain it — hence an `Option`.
pub(crate) fn canonical_error_type(body: &str) -> Option<&'static str> {
    let value = serde_json::from_str::<serde_json::Value>(body).ok()?;
    let candidate = value["error_type"]
        .as_str()
        .or_else(|| value["error"]["error_type"].as_str())?;
    // Return a borrowed static so the caller can match on it without allocating; only
    // values this classification acts on are recognized, everything else is unknown.
    KNOWN_ERROR_TYPES
        .iter()
        .copied()
        .find(|known| *known == candidate)
}

/// The `error_type` values this classification acts on.
///
/// Kept closed on purpose: an unrecognized type must fall back to the status-derived
/// class rather than being guessed into a permanent failure.
const KNOWN_ERROR_TYPES: &[&str] = &[
    "authentication",
    "permission_denied",
    "payment_required",
    "context_length_exceeded",
    "content_policy_violation",
];

/// Classifies a provider failure without interpreting it again at each call site.
///
/// Provider-specific identity wins over the numeric status where the provider states it.
/// The inverse is deliberately not done: `fallback_reason` keeps its status-derived
/// answer, because whether one request should be tried on another candidate is a
/// routing decision already measured against live providers, and narrowing it here would
/// change candidate order without evidence.
pub fn failure_class(error: &LibsyError) -> FailureClass {
    if is_retired_minimax_free(error) {
        return FailureClass::TemporarilyUnavailable;
    }
    if is_account_wide_quota_exhausted(error) {
        return FailureClass::AccountQuota;
    }
    let LibsyError::ClientCall { source, .. } = error else {
        return FailureClass::Other;
    };
    match source {
        LlmClientError::ContextWindowExceeded { .. } => FailureClass::ContextWindow,
        LlmClientError::Transport { .. } => FailureClass::Transport,
        // A spent per-target daily allowance says this leg cannot serve until the
        // provider day rolls over, while every other target keeps its own budget. That
        // is "unavailable", not `AccountQuota`: the latter condemns the whole credential
        // and would wrongly stop a composite from crossing to a child on another one.
        LlmClientError::DailyRequestAllowanceExhausted { .. }
        | LlmClientError::DailyRequestAllowanceUnavailable { .. } => {
            FailureClass::TemporarilyUnavailable
        }
        // The provider's own reconciled figure says the account pool is empty, so the
        // counter refused before anything left. Same family as the per-target allowance
        // above: this leg cannot serve until the provider day rolls over, while every
        // candidate on another allowance keeps its own budget. Measured live 2026-11-27:
        // this arm did not exist, so the refusal fell through to `Other`, ended a
        // smart-route request with HTTP 500 and never reached a sibling that could answer.
        LlmClientError::ProviderAllowanceExhausted { .. } => FailureClass::TemporarilyUnavailable,
        // A full minute window is a throttle, not an outage: the leg is servable again
        // within the minute, so a composite may cross to a sibling with headroom and the
        // caller is told to retry shortly rather than to wait for tomorrow.
        LlmClientError::MinuteAllowanceThrottled { .. } => FailureClass::RateLimited,
        // Same family as a throttle for routing purposes — the leg cannot take this request
        // right now — but not the same fact: it can never take it, so the route advances and
        // a sibling with a wider window is the real answer. Neither the call nor the route
        // ends.
        LlmClientError::InputExceedsMinuteWindow { .. } => FailureClass::RateLimited,
        // The feature is missing from the wire format the route selected, so it is a fact
        // about the request as routed rather than an upstream fault. Classified as a request
        // fault, which stops the route: a sibling on the same Chat wire format cannot honour
        // it either, and the candidate that could is reached by a different route.
        LlmClientError::UnsupportedFeature { .. } => FailureClass::Request,
        // A per-attempt expiry is a deadline that elapsed, so a whole-route
        // composite treats it exactly like an upstream 408.
        LlmClientError::AttemptTimeout { .. } => FailureClass::Timeout,
        LlmClientError::TemporarilyUnavailable => FailureClass::TemporarilyUnavailable,
        // An armed cooldown is the same failure as an unarmed one, seen at a known distance:
        // the target is resting, so a composite may still advance to a sibling. The interval
        // is published to the caller; it is not a reason to sleep inside the router.
        LlmClientError::CoolingDown { .. } => FailureClass::TemporarilyUnavailable,
        LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } => match *status {
            // Google names its condition in the body, and the name decides more than the
            // status: a 429 is a throttle or a spent daily quota, a 400 is an adapter defect
            // or a content block. Diagnosis stays a pure mapping; what may be retried or
            // routed around is decided by the recovery this module derives.
            _ if crate::google::parse(Some(status.as_u16()), body).is_some() => {
                google_failure_class(crate::google::parse(Some(status.as_u16()), body).as_ref())
            }
            StatusCode::NOT_FOUND if is_retired_model(source) => FailureClass::ModelRetired,
            StatusCode::TOO_MANY_REQUESTS => FailureClass::RateLimited,
            StatusCode::REQUEST_TIMEOUT => FailureClass::Timeout,
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => FailureClass::Auth,
            // A 5xx is usually the provider's infrastructure, but OpenRouter masks a
            // permanent authentication or authorization failure behind `server_error`
            // and identifies the real cause only in the top-level `error_type`. Reading
            // the status alone would send that request on to another candidate, turning
            // one permanent fault into a cascade of futile attempts.
            status if status.is_server_error() => match canonical_error_type(body) {
                Some("authentication" | "permission_denied") => FailureClass::Auth,
                Some("payment_required") => FailureClass::AccountQuota,
                _ => FailureClass::Server,
            },
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => {
                if serde_json::from_str::<serde_json::Value>(body).is_ok_and(|value| {
                    value["error"]["code"].as_str() == Some("content_policy_violation")
                }) {
                    FailureClass::ProviderPolicy
                } else {
                    FailureClass::Request
                }
            }
            _ => FailureClass::Other,
        },
        _ => FailureClass::Other,
    }
}

/// The failure class a decoded Google condition belongs to.
///
/// These map onto the classes the route already understands rather than adding a parallel
/// vocabulary: a daily quota is the same fact as any other account-wide cap, and a content
/// block is the same fact as any other provider-policy refusal.
fn google_failure_class(error: Option<&crate::google::GoogleError>) -> FailureClass {
    use crate::google::GoogleCondition as C;
    let Some(error) = error else {
        return FailureClass::Other;
    };
    match error.condition {
        // `AccountQuota` means "every candidate behind this credential is out", so it is
        // reserved for a scope Google positively identified as project-wide. A model-scoped
        // daily quota retires one target and leaves its siblings servable, which is what
        // `TemporarilyUnavailable` already means for a spent per-target allowance.
        C::DailyQuota => {
            if error.recovery().stop_candidate_list {
                FailureClass::AccountQuota
            } else {
                FailureClass::TemporarilyUnavailable
            }
        }
        C::ShortWindowThrottle => FailureClass::RateLimited,
        // Not a rate: a spend meter is an account condition that no backoff changes, and
        // calling it one would invite the retry the recovery already forbids.
        C::SpendLimit => FailureClass::TemporarilyUnavailable,
        C::Capacity => FailureClass::TemporarilyUnavailable,
        C::ProviderFault => FailureClass::Server,
        C::ProviderDeadline => FailureClass::Timeout,
        C::ModelNotFound => FailureClass::ModelRetired,
        C::Unauthenticated | C::PermissionDenied | C::LeakedCredential => FailureClass::Auth,
        C::ContentBlocked(_) => FailureClass::ProviderPolicy,
        C::ResourceNotFound
        | C::InvalidRequest
        | C::UnsupportedOperation
        | C::Conflict
        | C::Aborted
        | C::MalformedTool
        | C::IncompleteOutput => FailureClass::Request,
        C::ClientCancelled | C::Unknown => FailureClass::Other,
    }
}

/// Whether a failed candidate is worth routing around.
fn fallback_reason(error: &LibsyError) -> Option<RoutingFallbackReason> {
    if is_retired_minimax_free(error) {
        return Some(RoutingFallbackReason::Unavailable);
    }
    // A model-level 404 — the slug itself is gone — may be routed around. Measured
    // 2026-10-27: a retirement 404 carries no `error.metadata`, while a routing-filter
    // 404 (missing asset, unsupported modality) does and stays terminal below.
    let LibsyError::ClientCall { source, .. } = error else {
        return None;
    };
    if is_retired_model(source) {
        return Some(RoutingFallbackReason::Unavailable);
    }
    // An exhausted account-wide allowance is not a reason to try another candidate:
    // they all draw on the same allowance, so the next attempt cannot succeed and
    // only spends another request against a cap already known to be at zero.
    if is_account_wide_quota_exhausted(error) {
        return None;
    }
    // A target's OWN daily request allowance is a different fact from the account-wide
    // cap above: the budget is per model within one project, so the other candidates on
    // this deployment still have their own. The next candidate is therefore worth
    // trying, and this leg costs nothing until the provider day rolls over.
    if matches!(
        source,
        LlmClientError::DailyRequestAllowanceExhausted { .. }
            | LlmClientError::DailyRequestAllowanceUnavailable { .. }
            // The reconciled provider figure refused the send: the account's own pool is
            // empty although this deployment's ledger may still have room. The pool is
            // spent, not the request, and every candidate on another allowance is
            // untouched -- so the next candidate is exactly what a free pool provides.
            | LlmClientError::ProviderAllowanceExhausted { .. }
            // A minute window regains room on its own, so this leg is worth returning to
            // later in the same call; the route may also reach a sibling with headroom now.
            | LlmClientError::MinuteAllowanceThrottled { .. }
            // An armed cooldown is a fact about this target's recent failure, not about the
            // request or its siblings. Its interval is published to the caller and is never
            // slept on inside the router: an eligible alternative is tried immediately.
            | LlmClientError::CoolingDown { .. }
            // A request this leg's minute budget cannot hold at the deployment's margin is
            // not a failure of the request or of the model: a sibling with a wider window
            // is exactly what the Free pool provides, so the route crosses to it.
            | LlmClientError::InputExceedsMinuteWindow { .. }
    ) {
        return Some(RoutingFallbackReason::Unavailable);
    }
    // A condition Google names decides how much of the route it takes with it. A scope that
    // stops the whole candidate list ends the route, and an outcome about the request - a
    // policy block, a malformed tool call - is an answer, so handing it to another provider
    // would be evading it rather than serving the caller. A quota scoped to one model is
    // neither: its siblings on the same credential still have their own budget.
    if let LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. } = source
        && let Some(google) = crate::google::parse(Some(status.as_u16()), body)
    {
        let recovery = google.recovery();
        if recovery.stop_candidate_list || recovery.keep_outcome {
            return None;
        }
        if google.condition == crate::google::GoogleCondition::DailyQuota {
            return Some(RoutingFallbackReason::Unavailable);
        }
    }
    match source {
        LlmClientError::ContextWindowExceeded { .. } => Some(RoutingFallbackReason::ContextWindow),
        // The model answered with nothing usable. That is a fact about this leg, not about
        // the request, and a sibling is exactly what a free pool provides. Measured
        // 2026-11-21: hosted Gemma 4 26B spent its whole output budget on inline reasoning
        // and the route returned 500 although another candidate could have answered.
        LlmClientError::EmptyAnswer { .. } => Some(RoutingFallbackReason::Unavailable),
        // Pre-commit expiry: this attempt returned no response at all, so another
        // candidate loses nothing. `Timeout` is deliberately absent: it means the
        // overall lifetime elapsed or a delivered stream stopped, and routing
        // around either would splice two models' output or overrun the budget.
        LlmClientError::AttemptTimeout { .. } => Some(RoutingFallbackReason::Unavailable),
        LlmClientError::Transport { .. } | LlmClientError::TemporarilyUnavailable => {
            Some(RoutingFallbackReason::Unavailable)
        }
        // A policy denial can be specific to one provider. Preserve its HTTP
        // error, but allow another candidate to serve the request.
        LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. }
            if *status == StatusCode::BAD_REQUEST
                && serde_json::from_str::<serde_json::Value>(body).is_ok_and(|value| {
                    value["error"]["code"].as_str() == Some("content_policy_violation")
                }) =>
        {
            Some(RoutingFallbackReason::Unavailable)
        }
        // A provider stating that a REPLAYED tool call is missing the continuation text it
        // issued is a fact about that target's continuation contract, not about the
        // request: another candidate that does not require it serves the same request.
        // Measured 2026-11-27 on DeepSeek Flash in thinking mode, chat and Responses wires
        // alike: HTTP 400 `invalid_request_error`, "The `reasoning_text` in the thinking
        // mode must be passed back to the API". This deployment strips provider reasoning
        // by policy, so that leg can never accept the replay; declaring
        // `tool_call_replay = false` keeps it out of the dispatch, and this arm keeps an
        // undeclared target from ending the route with a 400.
        LlmClientError::UpstreamHttp { status, body, retry_after_secs: _, .. }
            if *status == StatusCode::BAD_REQUEST && missing_reasoning_replay(body) =>
        {
            Some(RoutingFallbackReason::Unavailable)
        }
        LlmClientError::UpstreamHttp { status, retry_after_secs: _, .. }
            if matches!(
                *status,
                StatusCode::FORBIDDEN | StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
            ) || status.is_server_error() =>
        {
            Some(RoutingFallbackReason::Unavailable)
        }
        _ => None,
    }
}

/// Whether a provider refused the request because a replayed tool call omitted the
/// continuation text the provider itself issued.
///
/// Deliberately narrow: the provider must name `reasoning_text` and the requirement to
/// pass it back. A generic 400 stays terminal, so a genuinely malformed request is still
/// the caller's to fix rather than something the route hands to another provider.
fn missing_reasoning_replay(body: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return false;
    };
    let Some(message) = value["error"]["message"].as_str() else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    message.contains("reasoning_text") && message.contains("passed back")
}

/// Refuses a request whose tool results cannot be matched to a tool call.
///
/// A result whose call is absent from the request can only be answered from
/// continuation state. When the request reached here with no line for that call
/// -- either the history window began mid transaction, or the state id is
/// foreign or expired -- dispatching it would fail upstream. It is also never
/// repaired by rewriting the output into a user turn, because that would give
/// untrusted tool text the authority of a caller instruction. The decision is
/// made here because this is the only layer that can see whether a verified,
/// scoped continuation store answers the call.
fn ensure_tool_lineage(request: &Request) -> Result<()> {
    use std::collections::HashSet;

    let calls: HashSet<&str> = request
        .llm_request
        .messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolCall(call) => Some(call.id.as_str()),
            _ => None,
        })
        .collect();
    let mut unresolved: Vec<&str> = request
        .llm_request
        .messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolResult(result) => Some(result.tool_call_id.as_str()),
            _ => None,
        })
        .filter(|id| !id.is_empty() && !calls.contains(id))
        .collect();
    unresolved.sort_unstable();
    unresolved.dedup();
    if unresolved.is_empty() {
        return Ok(());
    }
    Err(LibsyError::client_call(
        request.llm_request.model.clone().unwrap_or_default(),
        LlmClientError::RequestTranslation(format!(
            "tool result(s) {} have no matching tool call in this request, and no verified \
             continuation state supplies them; resend the complete tool transaction (the call, \
             any required reasoning metadata, and every result of the parallel group)",
            unresolved
                .iter()
                .map(|id| format!("`{id}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    ))
}

/// True when the request names continuation state a provider could hold.
fn has_continuation_reference(request: &Request) -> bool {
    let fields = &request.llm_request.extensions.fields;
    fields
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.is_empty())
        || fields.contains_key("conversation")
}

/// Route to `owner` without fallbacks and record why the algorithm did not run.
fn continue_on(owner: StateOwner, algorithm: &str, mut request: Request) -> RoutingOutcome {
    tracing::debug!(
        target = %owner.model,
        trigger = owner.trigger,
        "routing Responses continuation to the model that holds its state"
    );
    if let Some(history) = owner.history {
        let mut messages = Vec::with_capacity(history.len + request.llm_request.messages.len());
        history.extend(&mut messages);
        messages.append(&mut request.llm_request.messages);
        request.llm_request.messages = messages;
    }
    let mut outcome = RoutingOutcome::route_to(owner.model, Vec::new(), request);
    outcome.metadata = Some(OutcomeMetadata::new(
        algorithm.to_string(),
        Some(json!({"source": "stored_state", "trigger": owner.trigger})),
    ));
    outcome
}

/// The model that served the stored state and the request field that refers to it.
struct StateOwner {
    model: ModelId,
    trigger: &'static str,
    history: Option<Arc<MessageHistory>>,
}

struct MessageHistory {
    parent: Option<Arc<Self>>,
    segment: Arc<[Message]>,
    len: usize,
}

impl MessageHistory {
    fn new(parent: Option<Arc<Self>>, segment: Arc<[Message]>) -> Self {
        let len = parent.as_ref().map_or(0, |history| history.len) + segment.len();
        Self {
            parent,
            segment,
            len,
        }
    }

    fn extend(&self, messages: &mut Vec<Message>) {
        let mut segments = Vec::new();
        let mut history = Some(self);
        while let Some(node) = history {
            segments.push(node.segment.as_ref());
            history = node.parent.as_deref();
        }
        for segment in segments.into_iter().rev() {
            messages.extend_from_slice(segment);
        }
    }
}

#[derive(Clone)]
struct StoredState {
    model: ModelId,
    /// `None` means the provider owns the state and only routing must be pinned.
    history: Option<Arc<MessageHistory>>,
}

#[derive(Clone)]
struct CanonicalInput {
    parent: Option<Arc<MessageHistory>>,
    messages: Arc<[Message]>,
}

/// Stored Responses IDs and conversation IDs, with their provider or canonical state.
///
/// Keep earlier response IDs because a client can continue from any stored response.
/// Reject new IDs at capacity rather than forgetting where an earlier response is stored.
#[derive(Default)]
struct StateOwners {
    by_id: HashMap<String, StoredState>,
}

const MAX_STATE_OWNERS: usize = 65_536;

impl StateOwners {
    fn owner(&self, id: &str) -> Option<&StoredState> {
        self.by_id.get(id)
    }

    fn remember(
        &mut self,
        response_id: Option<&str>,
        conversation_id: Option<&str>,
        model: &ModelId,
        history: Option<Arc<MessageHistory>>,
    ) -> std::result::Result<(), LlmClientError> {
        let materialized = history.is_some();
        let ids = [
            response_id,
            conversation_id.filter(|id| Some(*id) != response_id),
        ];
        let mut new_ids = 0;
        for id in ids.into_iter().flatten() {
            match self.by_id.get(id) {
                Some(owner) if owner.model != *model && !materialized => {
                    return Err(LlmClientError::ResponseStateConflict);
                }
                None => new_ids += 1,
                _ => {}
            }
        }
        if self.by_id.len() + new_ids > MAX_STATE_OWNERS {
            return Err(LlmClientError::ResponseStateLimitExceeded {
                limit: MAX_STATE_OWNERS,
            });
        }
        let state = StoredState {
            model: model.clone(),
            history,
        };
        if let Some(id) = response_id {
            if materialized {
                self.by_id.insert(id.to_owned(), state.clone());
            } else {
                self.by_id
                    .entry(id.to_owned())
                    .or_insert_with(|| state.clone());
            }
        }
        if let Some(id) = conversation_id {
            self.by_id.entry(id.to_owned()).or_insert(state);
        }
        Ok(())
    }
}

/// Read the Responses `conversation` ID from a string or an object.
fn conversation_id(fields: &serde_json::Map<String, Value>) -> Option<&str> {
    let conversation = fields.get("conversation")?;
    conversation
        .as_str()
        .or_else(|| conversation.get("id").and_then(Value::as_str))
}

/// Resolves a routed call's selected model to the client that serves it.
///
/// An algorithm routes among named targets; which provider each target lives on is the
/// host's concern, and two targets in one run may sit on different providers. A router owns
/// that mapping. It is *not* itself a client: it hands back a [`RoutedLlmClient`] and the
/// caller makes the call.
///
/// Cloning is cheap — the mapping is shared, so one router can serve every request.
#[derive(Clone)]
pub struct ClientRouter {
    inner: Arc<ClientRouting>,
}

struct ClientRouting {
    routing: Routing,
    target_prompts: HashMap<ModelId, String>,
    routing_answer_target: Option<ModelId>,
    /// Provider-owned routing pins and materialized cross-format history.
    state_owners: Mutex<StateOwners>,
    /// Native Responses state only needs a routing pin when answer targets span clients.
    track_provider_state: bool,
    /// Fulfils a routing-time decision call. Absent, a decision call is reported as
    /// unsupported, which is what this client did before any host supplied one.
    decision_handler: Option<DecisionHandler>,
    /// Factual capability of each target, keyed by model id.
    ///
    /// Used to drop candidates a request cannot use before any provider is contacted, so a
    /// target that cannot see an image is never called for one. A target absent from this
    /// map is treated as uncharacterised rather than incapable.
    target_capabilities: HashMap<ModelId, CapabilityFacts>,
    /// The credential (`llm_client`) each target draws on, keyed by model id.
    ///
    /// A mixed-provider route has targets on more than one credential, so "the credential
    /// this call failed on" cannot be read off the route. It is looked up per target, and
    /// only here: a target absent from this map makes a failure unattributable, and an
    /// unattributable block condemns nothing rather than guessing.
    target_credentials: HashMap<ModelId, String>,
    /// The account-scoped allowance group each target draws on, keyed by model id.
    ///
    /// Present only for targets whose daily counter is shared by the whole quota group.
    /// A model-scoped budget is deliberately absent: it states nothing about its
    /// siblings, so it must never cause one to be skipped. Absence here therefore means
    /// "not known to share", never "shares nothing".
    target_allowance_groups: HashMap<ModelId, String>,
}

/// The request requirements a candidate target is checked against.
///
/// Cloned rather than copied because the refusal list is owned configuration: a set of
/// provider-specific strings that cannot live in a `Copy` type. Nothing here is mutated
/// after the deployment is built, so the clone is cheap enough to be the only cost.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CapabilityFacts {
    /// The backing deployment cannot accept image input.
    pub no_vision: bool,
    /// The backing deployment cannot accept video input.
    ///
    /// Unlike `no_vision`, this is set for a target that says nothing: video is never
    /// inferred from image support, so "undeclared" and "cannot" are the same fact here.
    pub no_video: bool,
    /// The backing deployment cannot accept a video the provider must FETCH.
    ///
    /// Separate from `no_video`: an endpoint can read inline bytes and still refuse a URL,
    /// which is what the free Nemotron endpoint does (200 inline, 404 for `video_url`). A
    /// candidate is dropped when the request's carrier is the one it cannot serve.
    pub no_remote_video: bool,
    /// The backing deployment cannot accept video supplied inline.
    ///
    /// The converse of `no_remote_video`. Both default to `false`, so a deployment built
    /// before carriers existed admits either, which is the behaviour it already had.
    pub no_inline_video: bool,
    /// The backing deployment cannot accept an image the provider must FETCH.
    ///
    /// The image counterpart of `no_remote_video`, and the same measured distinction: an
    /// endpoint can read inline bytes and 404 a remote URL for images as well as video.
    pub no_remote_image: bool,
    /// The backing deployment cannot accept an image supplied inline.
    pub no_inline_image: bool,
    /// The backing deployment cannot accept tool definitions or calls.
    pub no_tool_calling: bool,
    /// The backing deployment cannot accept a request that REPLAYS an earlier tool call.
    ///
    /// Narrower than `no_tool_calling`, and deliberately separate: the Google
    /// OpenAI-compatibility surface issues a `thought_signature` with every function call
    /// and refuses a replayed `functionCall` part without it (HTTP 400 `INVALID_ARGUMENT`,
    /// measured 2026-11-26 both for its own call with the signature stripped and for a call
    /// issued elsewhere). A caller that merely offers tools is still served there; only the
    /// continuation of a transaction is not. Defaults to `false`, so a target that states
    /// nothing keeps the behaviour it had.
    pub no_tool_call_replay: bool,
    /// The backing deployment cannot carry a caller's explicit reasoning control.
    ///
    /// Measured per family rather than inferred: a hosted free model can think natively and
    /// still reject the control that asks it not to (Google's hosted Gemma answers HTTP 400
    /// to `reasoning_effort: none`). A request that carries such a control is not sent to a
    /// target that states this, because forwarding it would either fail the call or silently
    /// enforce something the deployment never agreed to. Defaults to `false`, so a target
    /// that states nothing keeps the behaviour it had.
    pub no_reasoning_control: bool,
    /// What a request here costs the deployment, as a declared fact.
    ///
    /// A selection fact: it decides that a paid request may never be chosen ahead of an
    /// eligible free one. It is also the authority for free eligibility, so it is a
    /// [`Tariff`] and not a boolean - an undeclared target is `Unknown`, which is not free
    /// and is never promoted above a target that states it is free. Defaults to `Unknown`,
    /// the conservative answer.
    pub tariff: Tariff,
    /// The physical model's own request window: input tokens plus the output it can emit.
    ///
    /// Distinct from the route's advertised `context_window`, which is a promise made to
    /// callers before any target is chosen. A route aggregating several physical models may
    /// advertise the widest of them; a request is only dispatched to a target that can
    /// actually hold it. `None` means the deployment has not stated a physical window, and
    /// the target stays eligible on this axis — which is what every pre-existing target
    /// does.
    pub context_window: Option<u64>,
    /// The most input one request may carry at this target, when a provider caps it below
    /// the model's own window.
    ///
    /// A per-request fit ceiling, not a rate. It exists for a model whose per-minute input
    /// budget is smaller than its context window — the free hosted Gemma models accept a
    /// 262,144-token window but allocate 16,000 input tokens per minute — because a request
    /// larger than a whole minute's budget cannot be served at all, however long the caller
    /// waits. `None` means only the context window applies.
    pub max_input_tokens: Option<u64>,
    /// The most input one request may carry *after the admission margin*, when the target
    /// declares a per-minute input window.
    ///
    /// The pre-dispatch counterpart of the send-path reservation. `max_input_tokens` is the
    /// provider's own per-request ceiling; this is the smaller number the deployment will
    /// actually admit, because a pre-dispatch estimate that lands just under a window can
    /// still be charged above it. A request over this bound is not dispatched to this
    /// target at all: the route advances to a candidate with a wider window rather than
    /// spending eligibility on a request the governor will refuse or the provider will
    /// overrun. `None` means the target declares no minute token window.
    pub safe_input_tokens: Option<u64>,
    /// The smallest output reservation this target can answer within.
    ///
    /// Set for a target whose reasoning is charged against the caller's output budget, and
    /// for one that simply cannot answer before a larger reservation — Google's
    /// `gemini-3-flash-preview` answers HTTP 500 with an empty completion at an 8-token
    /// reservation and normally at 600, with no `hosted_reasoning` declaration to explain
    /// it. Such a target must fit both its thinking and its answer inside
    /// `max_output_tokens`; below this reservation it cannot produce an answer at all, and
    /// dispatching it spends a provider request to discover a fact the deployment already
    /// knows. A request under the floor is therefore ineligible rather than attempted, which
    /// is also what keeps a caller's tiny reservation from being recorded as a failure of the
    /// model. `None` means no floor is declared, which is every target that counts its
    /// reasoning as output or does not reason at all.
    pub min_output_tokens: Option<u64>,
    /// Reasoning-effort values the provider refuses on this wire.
    ///
    /// A caller who names one of these has stated a requirement the target cannot honour.
    /// Such a candidate is ineligible rather than merely stripped: dropping the value would
    /// leave the provider's native default running, and reporting the call as though the
    /// requested effort had been applied would describe a request nobody made. Values the
    /// deployment itself injected are not read from here — those are the deployment's to
    /// correct, and are still dropped at the send boundary.
    pub unsupported_reasoning_effort: BTreeSet<String>,
}

/// Serves one decision call and returns the answer, or a classified failure.
///
/// Supplied by the host that owns decision backends, so this crate stays unaware of
/// how a decision is transported.
pub type DecisionHandler = Arc<
    dyn Fn(
            DecisionRequest,
            ModelId,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<DecisionResponse>> + Send>>
        + Send
        + Sync,
>;

enum Routing {
    /// One client serves every model.
    Single(Arc<dyn RoutedLlmClient>),
    /// Each model is served by the client configured for it.
    ByModel(HashMap<ModelId, Arc<dyn RoutedLlmClient>>),
}

impl ClientRouter {
    /// Declares the factual capability of each target, by model id.
    pub fn with_target_capabilities(
        mut self,
        capabilities: HashMap<ModelId, CapabilityFacts>,
    ) -> Self {
        let routing =
            Arc::get_mut(&mut self.inner).expect("client router is not yet shared when configured");
        routing.target_capabilities = capabilities;
        self
    }

    /// Declares which `llm_client` credential serves each target model.
    ///
    /// A mixed-provider route has targets on more than one credential, so the credential a
    /// failure belongs to cannot be read off the route: it is a property of the target that
    /// actually failed. Resolved once here, from configuration, so neither a composite nor a
    /// route has to infer credential identity from a wire error.
    pub fn with_target_credentials(mut self, credentials: HashMap<ModelId, String>) -> Self {
        let routing =
            Arc::get_mut(&mut self.inner).expect("client router is not yet shared when configured");
        routing.target_credentials = credentials;
        self
    }

    /// The credential this router was told serves `model`, when it was told anything.
    ///
    /// `None` makes a block unattributable rather than guessed at: a failure whose target
    /// resolves to no configured credential must not condemn one.
    pub fn credential_for(&self, model: &ModelId) -> Option<&str> {
        self.inner.target_credentials.get(model).map(String::as_str)
    }

    /// Declares which account-scoped allowance group serves each target model.
    ///
    /// A quota group is one provider-side project's counter. When the counter is
    /// account-scoped, a refusal from it is a statement about every model in the group,
    /// so the route can skip the rest instead of asking each one and reading the same
    /// zero. Model-scoped counters are deliberately not declared: their refusal belongs
    /// to one slug and must not condemn a sibling.
    pub fn with_target_allowance_groups(mut self, groups: HashMap<ModelId, String>) -> Self {
        let routing =
            Arc::get_mut(&mut self.inner).expect("client router is not yet shared when configured");
        routing.target_allowance_groups = groups;
        self
    }

    /// The account-scoped allowance group `model` draws on, when this router was told.
    pub fn allowance_group_for(&self, model: &ModelId) -> Option<&str> {
        self.inner
            .target_allowance_groups
            .get(model)
            .map(String::as_str)
    }

    /// Supplies the host that fulfils routing-time decision calls.
    ///
    /// Without one, a decision call is answered as unsupported.
    pub fn with_decision_handler(mut self, handler: DecisionHandler) -> Self {
        let routing =
            Arc::get_mut(&mut self.inner).expect("client router is not yet shared when configured");
        routing.decision_handler = Some(handler);
        self
    }

    /// Build a router over `model name -> client`, for targets spread across providers.
    pub fn new(by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>) -> Self {
        Self::new_with_target_prompts(by_model, HashMap::new(), None)
    }

    /// Build a router with target prompts used by [`run`] and [`decide`].
    ///
    /// `routing_answer_target` identifies a routing-time call whose response may become the
    /// answer. Pass `None` when routing only selects a later completion target. Prompt keys and
    /// `routing_answer_target` use the resolved model IDs stored in `by_model`.
    /// This constructor treats every model in `by_model` as a possible completion target.
    /// Use [`Self::new_with_completion_targets`] to exclude classifier-only models from the
    /// comparison of completion clients.
    pub fn new_with_target_prompts(
        by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>,
        target_prompts: HashMap<ModelId, String>,
        routing_answer_target: Option<ModelId>,
    ) -> Self {
        let completion_targets = by_model.keys().cloned().collect::<Vec<_>>();
        Self::new_with_completion_targets(
            by_model,
            target_prompts,
            routing_answer_target,
            &completion_targets,
        )
    }

    /// Build a router with an explicit list of models that can answer requests.
    ///
    /// `by_model` contains every callable model, including classifiers. Only the model IDs in
    /// `completion_targets` determine whether native Responses state needs a routing pin.
    /// Cross-format state is recorded lazily when a Responses request uses a Chat or Anthropic
    /// target. `target_prompts` and `routing_answer_target` have the same meaning as in
    /// [`Self::new_with_target_prompts`].
    pub fn new_with_completion_targets(
        by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>,
        target_prompts: HashMap<ModelId, String>,
        routing_answer_target: Option<ModelId>,
        completion_targets: &[ModelId],
    ) -> Self {
        let mut clients = completion_targets
            .iter()
            .filter_map(|model| by_model.get(model));
        let spans_providers = clients
            .next()
            .is_some_and(|first| clients.any(|client| !Arc::ptr_eq(first, client)));
        Self {
            inner: Arc::new(ClientRouting {
                routing: Routing::ByModel(by_model),
                target_prompts,
                routing_answer_target,
                state_owners: Mutex::default(),
                track_provider_state: spans_providers,
                decision_handler: None,
                target_capabilities: HashMap::new(),
                target_credentials: HashMap::new(),
                target_allowance_groups: HashMap::new(),
            }),
        }
    }

    /// A router that serves every model with one client — the single-provider case.
    ///
    /// [`TranslatingLlmClient`](crate::TranslatingLlmClient) already maps model names to
    /// backends internally and rejects ones it does not know, so enumerating them here would
    /// only duplicate that.
    pub fn single(client: Arc<dyn RoutedLlmClient>) -> Self {
        Self {
            inner: Arc::new(ClientRouting {
                routing: Routing::Single(client),
                target_prompts: HashMap::new(),
                routing_answer_target: None,
                state_owners: Mutex::default(),
                track_provider_state: false,
                decision_handler: None,
                target_capabilities: HashMap::new(),
                target_credentials: HashMap::new(),
                target_allowance_groups: HashMap::new(),
            }),
        }
    }

    /// The client that serves `model`.
    ///
    /// Errors with [`LlmClientError::Configuration`] when the router maps models and has no
    /// entry for this one, rather than silently sending the call to another provider.
    pub fn route(
        &self,
        model: &ModelId,
    ) -> std::result::Result<&Arc<dyn RoutedLlmClient>, LlmClientError> {
        match &self.inner.routing {
            Routing::Single(client) => Ok(client),
            Routing::ByModel(by_model) => {
                by_model
                    .get(model)
                    .ok_or_else(|| LlmClientError::Configuration {
                        message: format!("no llm client is configured for model {model:?}"),
                    })
            }
        }
    }

    /// The model that owns this request's provider state, when one is recorded.
    ///
    /// Exposed read-only so a whole-route composite can ask which child owns a
    /// continuation without copying provider state or reimplementing the lookup. The
    /// child that owns it keeps its own state; nothing is duplicated here.
    pub fn continuation_owner(&self, request: &Request) -> Option<ModelId> {
        self.stored_state_owner(request).map(|owner| owner.model)
    }

    /// Return the recorded model for the requested response or conversation ID.
    /// Whether this route records provider-owned Responses state at all.
    fn tracks_provider_state(&self) -> bool {
        self.inner.track_provider_state
    }

    fn stored_state_owner(&self, request: &Request) -> Option<StateOwner> {
        let fields = &request.llm_request.extensions.fields;
        let (trigger, id) = match fields.get("previous_response_id").and_then(Value::as_str) {
            Some(id) => ("previous_response_id", id),
            None => ("conversation", conversation_id(fields)?),
        };
        let state = self.inner.state_owners.lock().owner(id)?.clone();
        Some(StateOwner {
            model: state.model,
            trigger,
            history: state.history,
        })
    }

    fn canonical_input(&self, request: &Request) -> CanonicalInput {
        let parent = request
            .llm_request
            .extensions
            .fields
            .get("previous_response_id")
            .and_then(Value::as_str)
            .and_then(|id| self.inner.state_owners.lock().owner(id)?.history.clone());
        let parent_len = parent.as_ref().map_or(0, |history| history.len);
        let (parent, messages) = match request.llm_request.messages.get(parent_len..) {
            Some(messages) => (parent, messages.to_vec()),
            None => (None, request.llm_request.messages.clone()),
        };
        CanonicalInput {
            parent,
            messages: Arc::from(messages),
        }
    }

    /// Record provider-owned Responses state or canonical history for a cross-format response.
    fn remember_state_owner(&self, request: &Request, mut response: Response) -> Result<Response> {
        let Some(model) = response.served_model().cloned() else {
            return Ok(response);
        };
        let fields = &request.llm_request.extensions.fields;
        let store = fields.get("store").and_then(Value::as_bool) != Some(false);
        let conversation = conversation_id(fields).map(str::to_owned);
        let responses_format = WireFormat::OpenAiResponses.into();
        let responses_request = request
            .llm_request
            .preservation
            .requests
            .contains_key(&responses_format)
            || fields.contains_key("previous_response_id")
            || fields.contains_key("conversation");
        if !responses_request && !self.inner.track_provider_state {
            return Ok(response);
        }
        let canonical_input = responses_request.then(|| self.canonical_input(request));
        response.llm_response = match response.llm_response {
            LlmResponse::Agg(agg) => {
                if let Some(body) = agg.preservation.responses.get(&responses_format) {
                    if self.inner.track_provider_state {
                        self.remember_response(body, &model, store, conversation.as_deref())
                            .map_err(|error| LibsyError::client_call(model.clone(), error))?;
                    }
                } else if let Some(input) = &canonical_input {
                    self.remember_canonical_response(&agg, &model, store, input)
                        .map_err(|error| LibsyError::client_call(model.clone(), error))?;
                }
                LlmResponse::Agg(agg)
            }
            LlmResponse::Stream(stream) => {
                let router = self.clone();
                LlmResponse::Stream(Box::pin(futures_util::stream::try_unfold(
                    (
                        stream,
                        router,
                        model,
                        conversation,
                        canonical_input,
                        ResponseAccumulator::new(),
                        false,
                        true,
                    ),
                    move |(
                        mut stream,
                        router,
                        model,
                        conversation,
                        canonical_input,
                        mut accumulator,
                        mut native_responses,
                        mut valid,
                    )| async move {
                        let Some(event) = stream.next().await else {
                            if let Some(input) = &canonical_input
                                && !native_responses
                                && valid
                            {
                                router.remember_canonical_response(
                                    &accumulator.finish(),
                                    &model,
                                    store,
                                    input,
                                )?;
                            }
                            return Ok(None);
                        };
                        let event = event?;
                        if let Some(preserved) = event.preservation()
                            && preserved.source().as_str() == WireFormat::OpenAiResponses.as_str()
                        {
                            native_responses = true;
                            if router.inner.track_provider_state
                                && let Some(body) = preserved.raw().get("response")
                            {
                                router.remember_response(
                                    body,
                                    &model,
                                    store,
                                    conversation.as_deref(),
                                )?;
                            }
                        }
                        if responses_request {
                            for chunk in event.normalized() {
                                if matches!(
                                    chunk,
                                    LlmResponseChunk::DecodeError { .. }
                                        | LlmResponseChunk::StreamError { .. }
                                ) {
                                    valid = false;
                                } else {
                                    accumulator.push(chunk.clone());
                                }
                            }
                        }
                        Ok(Some((
                            event,
                            (
                                stream,
                                router,
                                model,
                                conversation,
                                canonical_input,
                                accumulator,
                                native_responses,
                                valid,
                            ),
                        )))
                    },
                )))
            }
        };
        Ok(response)
    }

    /// Check both IDs from a response or stream event before recording either. The response's
    /// `store` value overrides the request value; `false` skips only the response ID.
    fn remember_response(
        &self,
        body: &Value,
        model: &ModelId,
        store: bool,
        conversation: Option<&str>,
    ) -> std::result::Result<(), LlmClientError> {
        let mut owners = self.inner.state_owners.lock();
        let response_id = body
            .get("id")
            .and_then(Value::as_str)
            .filter(|_| body.get("store").and_then(Value::as_bool).unwrap_or(store));
        let conversation = body.as_object().and_then(conversation_id).or(conversation);
        if let Err(error) = owners.remember(response_id, conversation, model, None) {
            if matches!(error, LlmClientError::ResponseStateLimitExceeded { .. }) {
                tracing::warn!(%error, "Responses state owner capacity reached; state was not retained");
            } else {
                tracing::error!(%error, "could not record Responses state owner");
                return Err(error);
            }
        }
        Ok(())
    }

    fn remember_canonical_response(
        &self,
        response: &AggLlmResponse,
        model: &ModelId,
        store: bool,
        input: &CanonicalInput,
    ) -> std::result::Result<(), LlmClientError> {
        let response_id = response.id.as_deref().filter(|_| store);
        if response_id.is_none() {
            return Ok(());
        }
        let mut segment = input.messages.to_vec();
        segment.extend(response.outputs.iter().map(|output| Message {
            role: output.role,
            content: output.content.clone(),
        }));
        let history = Arc::new(MessageHistory::new(
            input.parent.clone(),
            Arc::from(segment),
        ));
        let result =
            self.inner
                .state_owners
                .lock()
                .remember(response_id, None, model, Some(history));
        if let Err(error) = result {
            if matches!(error, LlmClientError::ResponseStateLimitExceeded { .. }) {
                tracing::warn!(%error, "cross-format Responses state capacity reached; history was not retained");
                return Ok(());
            }
            tracing::error!(%error, "could not record cross-format Responses state");
            return Err(error);
        }
        Ok(())
    }

    /// Prepare a completion candidate with its configured target prompt.
    /// The declared capability facts of each target, keyed by model id.
    pub fn target_capabilities(&self) -> &HashMap<ModelId, CapabilityFacts> {
        &self.inner.target_capabilities
    }

    fn prepare_completion_request(&self, mut request: Request, target: &ModelId) -> Request {
        let prompt = self.inner.target_prompts.get(target).map(String::as_str);
        prepare_request_for_target(&mut request.llm_request, target, prompt);
        request
    }

    /// Prepare a routing call, adding a target prompt only when it generates a candidate answer.
    fn prepare_routing_request(&self, mut request: Request, target: &ModelId) -> Request {
        let prompt = if self.inner.routing_answer_target.as_ref() == Some(target) {
            self.inner.target_prompts.get(target).map(String::as_str)
        } else {
            None
        };
        prepare_request_for_target(&mut request.llm_request, target, prompt);
        request
    }
}

impl FromIterator<(ModelId, Arc<dyn RoutedLlmClient>)> for ClientRouter {
    fn from_iter<I: IntoIterator<Item = (ModelId, Arc<dyn RoutedLlmClient>)>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use async_trait::async_trait;
    use futures::StreamExt;
    use http::StatusCode;
    use switchyard_libsy::{Driver, RoutingOutcome};
    use switchyard_protocol::ReasoningDialect;
    use switchyard_protocol::{
        ContentBlock, LlmResponse, LlmResponseChunk, LlmResponseStreamEvent, Message, Role,
        ToolResult, completion_text, text_request, text_response,
    };
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::{Backend, HttpBackendConfig, ModelConfig, TranslatingLlmClient};
    use switchyard_protocol::Category;

    /// Google names its condition in the body, and the name decides the route's response.
    ///
    /// The two 429s are the point: a window throttle may be retried or stepped past, while a
    /// spent daily quota stops the candidate list because every candidate behind the same
    /// project draws on it. A policy block is an outcome about the request, so it is neither
    /// an outage nor a reason to hand the same prompt to a more permissive provider.
    #[test]
    fn a_google_condition_decides_the_failure_class() {
        let call = |status: u16, body: &str| {
            LibsyError::client_call(
                "gemini",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::from_u16(status).expect("status"),
                    body: body.to_string(),
                    retry_after_secs: None,
                },
            )
        };

        let throttle = call(
            429,
            r#"{"error":{"code":"rate_limit_exceeded","message":"slow"}}"#,
        );
        assert_eq!(failure_class(&throttle), FailureClass::RateLimited);
        assert!(fallback_reason(&throttle).is_some());

        // A model-scoped daily quota retires one leg; its siblings still have budget, so the
        // route must be able to move on rather than ending on evidence that never said the
        // project was out.
        let model_quota = call(
            429,
            r#"{"error":{"code":"quota_exceeded","message":"daily"}}"#,
        );
        assert_eq!(
            failure_class(&model_quota),
            FailureClass::TemporarilyUnavailable
        );
        assert!(fallback_reason(&model_quota).is_some());

        // A positively project-wide quota is the opposite fact.
        let project_quota = call(
            429,
            r#"{"error":{"code":"quota_exceeded","message":"daily","details":[
                {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
                  {"quotaId":"GenerateRequestsPerDayPerProject-FreeTier"}]}]}}"#,
        );
        assert_eq!(failure_class(&project_quota), FailureClass::AccountQuota);
        assert!(
            fallback_reason(&project_quota).is_none(),
            "a project-wide quota is shared by every candidate"
        );

        // Capacity, in the measured list-wrapped 31B shape.
        let capacity = call(
            503,
            r#"[{"error":{"code":503,"status":"UNAVAILABLE","message":"high demand"}}]"#,
        );
        assert_eq!(
            failure_class(&capacity),
            FailureClass::TemporarilyUnavailable
        );
        assert!(fallback_reason(&capacity).is_some());

        let blocked = call(400, r#"{"error":{"code":"safety","message":"blocked"}}"#);
        assert_eq!(failure_class(&blocked), FailureClass::ProviderPolicy);
        assert!(fallback_reason(&blocked).is_none());

        // A denied permission is scoped to the credential and must not become a hop.
        let denied = call(
            403,
            r#"{"error":{"code":"permission_denied","message":"no access"}}"#,
        );
        assert_eq!(failure_class(&denied), FailureClass::Auth);
        assert!(fallback_reason(&denied).is_none());

        // A slug that is not served may be routed around; a missing asset may not.
        let missing_model = call(
            404,
            r#"{"error":{"code":"model_not_found","message":"gone"}}"#,
        );
        assert_eq!(failure_class(&missing_model), FailureClass::ModelRetired);
        assert!(fallback_reason(&missing_model).is_some());
    }

    /// The free-model allowance covers the provider's free-model ROUTER too.
    ///
    /// The router spends the same account-wide allowance but its slug carries no `:free`
    /// suffix, so a suffix test alone would send it one guaranteed-rejected call after the
    /// allowance is gone. A paid slug on the same credential stays unblocked.
    #[test]
    fn a_free_quota_block_covers_the_free_models_router_but_not_a_paid_slug() {
        let block = CredentialBlock {
            credential: "openrouter_stephen".to_string(),
            kind: CredentialBlockKind::FreeQuota,
            target: "baidu/ernie-5.5-flash-preview:free".to_string(),
        };
        assert!(block.blocks("openrouter_stephen", "inclusionai/ling-3.2-flash:free"));
        assert!(block.blocks("openrouter_stephen", "openrouter/free"));
        assert!(!block.blocks("openrouter_stephen", "deepseek/deepseek-v4.1:flash"));
        assert!(
            !block.blocks("openrouter", "openrouter/free"),
            "another credential shares neither the allowance nor the block"
        );
    }

    /// A whole-credential or rejected-key block stops every slug, including the router.
    #[test]
    fn a_whole_credential_block_covers_every_slug() {
        for kind in [
            CredentialBlockKind::WholeQuota,
            CredentialBlockKind::Unauthorized,
        ] {
            let block = CredentialBlock {
                credential: "openrouter_stephen".to_string(),
                kind,
                target: "openrouter/free".to_string(),
            };
            assert!(block.blocks("openrouter_stephen", "openrouter/free"));
            assert!(block.blocks("openrouter_stephen", "deepseek/deepseek-v4.1:flash"));
        }
    }

    struct CandidateAlgorithm {}

    struct AnsweredAlgorithm {
        model: ModelId,
    }

    #[async_trait]
    impl Algorithm for CandidateAlgorithm {
        fn name(&self) -> &str {
            "candidate_test"
        }

        async fn route(
            self: Arc<Self>,
            driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            let models = driver.models_for(&Category::Any);
            let selected_model = models.first().cloned().ok_or(LibsyError::NoTargets)?;
            Ok(RoutingOutcome::route_to(
                selected_model,
                models.iter().skip(1).cloned().collect(),
                request,
            ))
        }
    }

    #[async_trait]
    impl Algorithm for AnsweredAlgorithm {
        fn name(&self) -> &str {
            "answered_test"
        }

        async fn route(
            self: Arc<Self>,
            driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            let response = driver
                .call_model(request.clone(), vec![self.model.clone()])
                .await?;
            Ok(RoutingOutcome::answered(
                self.model.clone(),
                request,
                response,
            ))
        }
    }

    #[derive(Clone, Copy)]
    enum FirstOutcome {
        ContextWindow,
        ContentPolicy,
        Unauthorized,
        AttemptTimeout,
        TerminalTimeout,
        ServerError,
        StreamSuccess,
        MidStreamError,
        EmptyAnswer,
    }

    struct CandidateClient {
        calls: Mutex<Vec<ModelId>>,
        requests: Mutex<Vec<Request>>,
        first: FirstOutcome,
    }

    #[async_trait]
    impl RoutedLlmClient for CandidateClient {
        async fn call(&self, request: Request) -> std::result::Result<Response, LlmClientError> {
            let model = request.model_id().unwrap_or_default();
            self.calls.lock().push(model.clone());
            self.requests.lock().push(request);
            if model == "weak" {
                return match self.first {
                    FirstOutcome::ContextWindow => Err(LlmClientError::ContextWindowExceeded {
                        model,
                        message: "too long".to_string(),
                    }),
                    FirstOutcome::ContentPolicy => Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::BAD_REQUEST,
                        body: r#"{"error":{"code":"content_policy_violation","message":"request blocked by content policy","type":"invalid_request_error"},"metadata":{"documentation_section":"context window"}}"#.to_string(),
                        retry_after_secs: None,
                    }),
                    FirstOutcome::Unauthorized => Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::UNAUTHORIZED,
                        body: "unauthorized".to_string(),
                        retry_after_secs: None,
                    }),
                    FirstOutcome::AttemptTimeout => Err(LlmClientError::AttemptTimeout {
                        source: std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "attempt produced no usable output",
                        )
                        .into(),
                    }),
                    FirstOutcome::ServerError => Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::SERVICE_UNAVAILABLE,
                        body: "upstream unavailable".to_string(),
                        retry_after_secs: None,
                    }),
                    FirstOutcome::TerminalTimeout => Err(LlmClientError::Timeout {
                        source: std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "response did not finish within the overall budget",
                        )
                        .into(),
                    }),
                    FirstOutcome::EmptyAnswer => Err(LlmClientError::EmptyAnswer {
                        model,
                        reason: "empty_answer_zero_completion",
                    }),
                    FirstOutcome::StreamSuccess => Ok(stream_response(vec![
                        LlmResponseChunk::TextDelta {
                            index: 0,
                            text: "streamed".to_string(),
                        },
                        LlmResponseChunk::MessageStop {
                            reason: Some("stop".to_string()),
                        },
                    ])),
                    FirstOutcome::MidStreamError => Ok(stream_response(vec![
                        LlmResponseChunk::TextDelta {
                            index: 0,
                            text: "partial".to_string(),
                        },
                        LlmResponseChunk::StreamError {
                            message: "stream failed".to_string(),
                        },
                    ])),
                };
            }
            Ok(Response {
                llm_response: LlmResponse::Agg(text_response(Some(model.to_string()), model)),
                metadata: None,
                upstream_headers: http::HeaderMap::new(),
            })
        }
    }

    fn stream_response(chunks: Vec<LlmResponseChunk>) -> Response {
        Response {
            llm_response: LlmResponse::Stream(
                futures::stream::iter(
                    chunks
                        .into_iter()
                        .map(|chunk| Ok(LlmResponseStreamEvent::from(chunk))),
                )
                .boxed(),
            ),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    fn request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "hello".to_string()),
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        }
    }

    fn instruction_text(request: &Request) -> Vec<&str> {
        request
            .llm_request
            .instructions
            .iter()
            .flat_map(|instruction| &instruction.content)
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    async fn run_candidates(
        first: FirstOutcome,
    ) -> (Arc<CandidateClient>, Result<(ModelId, Response)>) {
        run_candidates_for(first, request()).await
    }

    async fn run_candidates_for(
        first: FirstOutcome,
        request: Request,
    ) -> (Arc<CandidateClient>, Result<(ModelId, Response)>) {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first,
        });
        let clients = ClientRouter::single(client.clone());
        let result = run_candidates_with(clients, request).await;
        (client, result)
    }

    async fn run_candidates_with(
        clients: ClientRouter,
        request: Request,
    ) -> Result<(ModelId, Response)> {
        run(
            Arc::new(CandidateAlgorithm {}),
            clients,
            request,
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await
    }

    fn to_category_map(names: &[&str]) -> Arc<RuntimeModels> {
        Arc::new(RuntimeModels::new(
            [(
                Category::Any,
                names.iter().map(|name| ModelId::from(*name)).collect(),
            )]
            .into(),
        ))
    }

    #[tokio::test]
    async fn answered_outcome_does_not_make_a_second_model_call() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let observations = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&observations);
        let observer: RunObserver = Arc::new(move |event| observed.lock().push(event));

        let (selected, response) = run(
            Arc::new(AnsweredAlgorithm {
                model: "weak".into(),
            }),
            ClientRouter::single(client.clone()),
            request(),
            Arc::new(RuntimeModels::default()),
            Some(observer),
        )
        .await?;

        assert_eq!(selected, "weak");
        assert_eq!(response.served_model().map(ModelId::as_str), Some("weak"));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        let observations = observations.lock();
        assert!(matches!(observations[0], RunObservation::AnswerCall(_)));
        assert!(matches!(
            observations[1],
            RunObservation::Outcome(ref metadata) if metadata.algorithm == "answered_test"
        ));
        assert!(matches!(
            observations[2],
            RunObservation::RoutingOverhead(_)
        ));
        assert_eq!(observations.len(), 3);
        Ok(())
    }

    #[test]
    fn answer_observation_keeps_call_order() {
        let pending = Some(Arc::new(Mutex::new(
            ["answer", "judge"]
                .map(|model| LlmCallObservation {
                    selected_model: model.into(),
                    is_success: true,
                    duration: std::time::Duration::ZERO,
                    usage: None,
                    outcome: None,
                    reason: None,
                    scope: None,
                })
                .into(),
        )));
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&emitted);
        let observer: RunObserver = Arc::new(move |event| captured.lock().push(event));
        let answer = ModelId::from("answer");

        emit_routing_observations(&Some(observer), &pending, Some(&answer));

        assert!(matches!(
            &emitted.lock()[..],
            [RunObservation::AnswerCall(answer), RunObservation::LlmCall(judge)]
                if answer.selected_model == "answer" && judge.selected_model == "judge"
        ));
    }

    #[tokio::test]
    async fn responses_state_tracking_uses_upstream_storage_and_format() -> Result<()> {
        for (responses, store, conversation) in [
            (true, true, None),
            (true, false, None),
            (true, false, Some(json!("conv_plain"))),
            (true, false, Some(json!({"id": "conv_object"}))),
            (false, true, None),
        ] {
            for stream in [false, true] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(move |request: &wiremock::Request| {
                        let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                        let response = if responses {
                            json!({
                                "id": "resp_seed", "object": "response", "model": "weak",
                                "status": "completed", "output": [], "store": body["store"],
                                "conversation": body["conversation"],
                            })
                        } else if stream {
                            json!({"id": "resp_seed", "model": "weak", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]})
                        } else {
                            json!({"id": "resp_seed", "model": "weak", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
                        };
                        if stream {
                            let event = if responses { json!({"type": "response.completed", "response": response}) } else { response };
                            ResponseTemplate::new(200)
                                .insert_header("content-type", "text/event-stream")
                                .set_body_string(if responses {
                                    format!("event: response.completed\ndata: {event}\n\n")
                                } else {
                                    format!("data: {event}\n\ndata: [DONE]\n\n")
                                })
                        } else {
                            ResponseTemplate::new(200).set_body_json(response)
                        }
                    })
                    .mount(&server).await;
                let mut clients = HashMap::new();
                for model in ["weak", "strong"] {
                    let config = HttpBackendConfig {
                        tool_signature_placeholder: None,
                        base_url: server.uri(),
                        api_key: None,
                        forward_auth: false,
                        extra_headers: BTreeMap::new(),
                        extra_body: BTreeMap::from([("store".to_string(), json!(store))]),
                        omit_body_fields: BTreeSet::new(),
                        unsupported_reasoning_effort: BTreeSet::new(),
                        reasoning_effort: None,
                        reasoning_policy: None,
                        reasoning_dialect: ReasoningDialect::default(),
                        max_retries: 0,
                        failure_cooldown: std::time::Duration::ZERO,
                        cooldown_group: None,
                        timeout: None,
                        attempt_timeout: None,
                        stream_idle_timeout: None,
                        requires_list_input: false,
                        allowance: None,
                        pacing: None,
                        hosted_reasoning: None,
                    };
                    let backend = if responses {
                        Backend::OpenAiResponses(config)
                    } else {
                        Backend::OpenAiChat(config)
                    };
                    let client: Arc<dyn RoutedLlmClient> = Arc::new(
                        TranslatingLlmClient::new(&[ModelConfig::new(model, backend, None)])
                            .map_err(|error| LibsyError::external("building test client", error))?,
                    );
                    clients.insert(ModelId::from(model), client);
                }
                let clients = ClientRouter::new(clients);
                let mut seed = request();
                seed.llm_request.stream = stream;
                if let Some(conversation) = &conversation {
                    seed.llm_request
                        .extensions
                        .fields
                        .insert("conversation".to_string(), conversation.clone());
                }
                let (_, response) = run(
                    Arc::new(switchyard_libsy::Passthrough),
                    clients.clone(),
                    seed,
                    to_category_map(&["weak"]),
                    None,
                )
                .await?;
                response
                    .llm_response
                    .into_agg()
                    .await
                    .map_err(|error| LibsyError::client_call("weak", error))?;
                let mut continuations = vec![(
                    "previous_response_id",
                    json!("resp_seed"),
                    responses && store,
                )];
                if let Some(conversation) = conversation.clone() {
                    continuations.push(("conversation", conversation, true));
                }
                for (field, id, pinned) in continuations {
                    let mut follow = request();
                    follow
                        .llm_request
                        .extensions
                        .fields
                        .insert(field.to_string(), id);
                    let outcome = decide(
                        Arc::new(switchyard_libsy::Passthrough),
                        clients.clone(),
                        follow,
                        to_category_map(&["strong"]),
                    )
                    .await?;
                    assert_eq!(
                        outcome.selected_model_id()?.as_str(),
                        if pinned { "weak" } else { "strong" },
                        "responses={responses}, store={store}, stream={stream}, field={field}"
                    );
                }
                let requests = server.received_requests().await.expect("request recording");
                assert_eq!(requests.len(), 1);
                assert_eq!(
                    serde_json::from_slice::<Value>(&requests[0].body).expect("request JSON")["store"],
                    store
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn responses_stored_tool_continuation_materializes_for_anthropic() -> Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                let blocks = body["messages"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|message| message["content"].as_array())
                    .flatten()
                    .collect::<Vec<_>>();
                let has_result = blocks.iter().any(|block| block["type"] == "tool_result");
                let has_call = blocks.iter().any(|block| block["type"] == "tool_use");
                let has_thanks = blocks
                    .iter()
                    .any(|block| block["type"] == "text" && block["text"] == "thanks")
                    || body["messages"].as_array().is_some_and(|messages| {
                        messages
                            .iter()
                            .any(|message| message["content"] == "thanks")
                    });
                if has_result && !has_call {
                    return ResponseTemplate::new(400).set_body_json(json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "tool_result has no corresponding tool_use"
                        }
                    }));
                }
                let response = if has_thanks {
                    json!({
                        "id": "msg_third", "type": "message", "role": "assistant",
                        "model": "weak", "content": [{"type": "text", "text": "done"}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 6, "output_tokens": 1}
                    })
                } else if has_result {
                    json!({
                        "id": "msg_follow", "type": "message", "role": "assistant",
                        "model": "weak", "content": [{"type": "text", "text": "sunny"}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 4, "output_tokens": 1}
                    })
                } else {
                    json!({
                        "id": "msg_seed", "type": "message", "role": "assistant",
                        "model": "weak",
                        "content": [{
                            "type": "tool_use", "id": "toolu_weather", "name": "get_weather",
                            "input": {"city": "Paris"}
                        }],
                        "stop_reason": "tool_use", "usage": {"input_tokens": 3, "output_tokens": 1}
                    })
                };
                ResponseTemplate::new(200).set_body_json(response)
            })
            .mount(&server)
            .await;

        let client: Arc<dyn RoutedLlmClient> = Arc::new(
            TranslatingLlmClient::new(&[ModelConfig::new(
                "weak",
                Backend::Anthropic(HttpBackendConfig {
                    tool_signature_placeholder: None,
                    base_url: server.uri(),
                    api_key: None,
                    forward_auth: false,
                    extra_headers: BTreeMap::new(),
                    extra_body: BTreeMap::new(),
                    omit_body_fields: BTreeSet::new(),
                    unsupported_reasoning_effort: BTreeSet::new(),
                    reasoning_effort: None,
                    reasoning_policy: None,
                    reasoning_dialect: ReasoningDialect::default(),
                    max_retries: 0,
                    failure_cooldown: std::time::Duration::ZERO,
                    cooldown_group: None,
                    timeout: None,
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    requires_list_input: false,
                    allowance: None,
                    pacing: None,
                    hosted_reasoning: None,
                }),
                None,
            )])
            .map_err(|error| LibsyError::external("building test client", error))?,
        );
        let clients = ClientRouter::new(HashMap::from([(ModelId::from("weak"), client)]));
        let models = to_category_map(&["weak"]);

        let seed = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "input": "Call get_weather for Paris",
                    "tools": [{
                        "type": "function", "name": "get_weather",
                        "parameters": {"type": "object"}
                    }],
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding seed request", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients.clone(),
            seed,
            models.clone(),
            None,
        )
        .await?;
        assert_eq!(
            response
                .llm_response
                .as_agg()
                .and_then(|agg| agg.id.as_deref()),
            Some("msg_seed")
        );

        let follow = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "previous_response_id": "msg_seed",
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "toolu_weather",
                        "output": "Paris is sunny"
                    }],
                    "tools": [{
                        "type": "function", "name": "get_weather",
                        "parameters": {"type": "object"}
                    }],
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding continuation request", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients.clone(),
            follow,
            models.clone(),
            None,
        )
        .await?;
        assert_eq!(
            completion_text(
                response
                    .llm_response
                    .as_agg()
                    .expect("buffered Anthropic response"),
            ),
            "sunny"
        );

        let third = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "previous_response_id": "msg_follow",
                    "input": "thanks",
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding chained request", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        let history = clients
            .stored_state_owner(&third)
            .and_then(|owner| owner.history)
            .expect("chained canonical history");
        assert_eq!(history.len, 4);
        assert_eq!(history.segment.len(), 2);
        assert!(history.parent.is_some());
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients,
            third,
            models,
            None,
        )
        .await?;
        assert_eq!(
            completion_text(
                response
                    .llm_response
                    .as_agg()
                    .expect("buffered Anthropic response"),
            ),
            "done"
        );

        let requests = server.received_requests().await.expect("request recording");
        assert_eq!(requests.len(), 3);
        let follow: Value = serde_json::from_slice(&requests[1].body)
            .map_err(|error| LibsyError::external("decoding captured request", error))?;
        assert_eq!(follow["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(follow["messages"][2]["content"][0]["type"], "tool_result");
        let third: Value = serde_json::from_slice(&requests[2].body)
            .map_err(|error| LibsyError::external("decoding captured request", error))?;
        assert_eq!(third["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(third["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(third["messages"][3]["content"], "sunny");
        assert_eq!(third["messages"][4]["content"][0]["text"], "thanks");
        Ok(())
    }

    #[tokio::test]
    async fn provider_owned_continuation_is_not_called_unresolved() -> Result<()> {
        // A native Responses provider keeps the call on its side and replays it
        // from `previous_response_id`. This router therefore stores no history
        // for that id (`history: None`). The result names a call this request
        // does not carry, and that is legitimate: only the provider can judge
        // it, so dispatch must forward instead of refusing.
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client.clone() as Arc<dyn RoutedLlmClient>,
        )]));
        clients
            .inner
            .state_owners
            .lock()
            .remember(Some("resp_1"), None, &ModelId::from("weak"), None)
            .map_err(|error| LibsyError::client_call(ModelId::from("weak"), error))?;
        let models = to_category_map(&["weak"]);
        let follow = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "weak",
                    "previous_response_id": "resp_1",
                    "input": [{"type": "function_call_output", "call_id": "held", "output": "ok"}]
                }),
            )
            .map_err(|error| LibsyError::external("decoding follow", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        run(
            Arc::new(switchyard_libsy::Passthrough),
            clients,
            follow,
            models,
            None,
        )
        .await?;
        assert_eq!(
            client.calls.lock().len(),
            1,
            "a provider-owned continuation must reach its provider"
        );
        Ok(())
    }

    #[tokio::test]
    async fn an_untracked_single_provider_continuation_is_forwarded() -> Result<()> {
        // A route whose candidates all share one provider records no state of
        // its own, so it holds nothing an id could be checked against. The
        // provider is the sole authority there and the result must reach it.
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client.clone() as Arc<dyn RoutedLlmClient>,
        )]));
        assert!(
            !clients.tracks_provider_state(),
            "one client cannot span providers"
        );
        let follow = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "weak",
                    "previous_response_id": "resp_elsewhere",
                    "input": [{"type": "function_call_output", "call_id": "held", "output": "ok"}]
                }),
            )
            .map_err(|error| LibsyError::external("decoding follow", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        run(
            Arc::new(switchyard_libsy::Passthrough),
            clients,
            follow,
            to_category_map(&["weak"]),
            None,
        )
        .await?;
        assert_eq!(
            client.calls.lock().len(),
            1,
            "an untracked continuation must reach the provider that holds it"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_reference_without_resolved_state_is_refused_before_any_upstream_call() -> Result<()>
    {
        // A `previous_response_id` is caller-supplied. When this router holds no
        // state for it, the tool result it was supposed to answer stays
        // unresolved: the request is refused before dispatch, so no leg of the
        // route - primary or fallback - sees an upstream attempt.
        let primary = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let fallback = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([
            (
                ModelId::from("weak"),
                primary.clone() as Arc<dyn RoutedLlmClient>,
            ),
            (
                ModelId::from("strong"),
                fallback.clone() as Arc<dyn RoutedLlmClient>,
            ),
        ]));
        let models = to_category_map(&["weak", "strong"]);
        let follow = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "previous_response_id": "resp_not_held",
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "call_absent",
                        "output": "result"
                    }],
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding unmatched continuation", error))?,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        let error = match run(
            Arc::new(switchyard_libsy::Passthrough),
            clients,
            follow,
            models,
            None,
        )
        .await
        {
            Ok(_) => panic!("an unresolvable tool result must be refused"),
            Err(error) => error,
        };
        match &error {
            LibsyError::ClientCall {
                source: LlmClientError::RequestTranslation(message),
                ..
            } => assert!(
                message.contains("call_absent") && message.contains("no matching tool call"),
                "the refusal must name the unresolved call: {message}"
            ),
            other => panic!("expected a request-translation refusal, got {other:?}"),
        }
        assert!(
            primary.calls.lock().is_empty() && fallback.calls.lock().is_empty(),
            "a malformed lineage must not reach any upstream leg"
        );
        Ok(())
    }

    #[tokio::test]
    async fn streamed_cross_format_state_is_recorded_only_after_completion() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let mut seed = request();
        seed.llm_request.messages = vec![Message::text(Role::User, "inspect")];
        seed.llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut response = stream_response(vec![
            LlmResponseChunk::MessageStart {
                id: Some("msg_stream".to_string()),
                model: Some("weak".to_string()),
            },
            LlmResponseChunk::ToolCallDelta {
                index: 0,
                id: Some("toolu_stream".to_string()),
                name: Some("lookup".to_string()),
                arguments_delta: Some("{}".to_string()),
            },
            LlmResponseChunk::MessageStop {
                reason: Some("tool_use".to_string()),
            },
        ]);
        response.set_served_model(&ModelId::from("weak"));
        let response = clients.remember_state_owner(&seed, response)?;

        let mut follow = request();
        follow
            .llm_request
            .extensions
            .fields
            .insert("previous_response_id".to_string(), json!("msg_stream"));
        follow.llm_request.messages = vec![Message {
            role: Role::Tool,
            content: vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "toolu_stream".to_string(),
                content: vec![ContentBlock::Text {
                    text: "ready".to_string(),
                }],
                is_error: None,
            })],
        }];
        assert!(clients.stored_state_owner(&follow).is_none());
        response
            .llm_response
            .into_agg()
            .await
            .map_err(|error| LibsyError::client_call("weak", error))?;

        let outcome = continue_on(
            clients
                .stored_state_owner(&follow)
                .expect("completed stream state"),
            "passthrough",
            follow,
        );
        assert_eq!(outcome.request.llm_request.messages.len(), 3);
        assert!(matches!(
            outcome.request.llm_request.messages[1].content.as_slice(),
            [ContentBlock::ToolCall(call)] if call.id == "toolu_stream"
        ));
        assert!(matches!(
            outcome.request.llm_request.messages[2].content.as_slice(),
            [ContentBlock::ToolResult(result)] if result.tool_call_id == "toolu_stream"
        ));
        Ok(())
    }

    #[test]
    fn cross_format_response_with_store_false_is_not_retained() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let mut seed = request();
        seed.llm_request
            .extensions
            .fields
            .insert("store".to_string(), json!(false));
        seed.llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut agg = text_response(Some("weak".to_string()), "done".to_string());
        agg.id = Some("msg_not_stored".to_string());
        let mut response = Response {
            llm_response: LlmResponse::Agg(agg),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        };
        response.set_served_model(&ModelId::from("weak"));
        clients.remember_state_owner(&seed, response)?;

        let mut follow = request();
        follow
            .llm_request
            .extensions
            .fields
            .insert("previous_response_id".to_string(), json!("msg_not_stored"));
        assert!(clients.stored_state_owner(&follow).is_none());
        Ok(())
    }

    #[tokio::test]
    async fn state_capacity_does_not_fail_completed_responses() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let model = ModelId::from("weak");
        clients.inner.state_owners.lock().by_id = (0..MAX_STATE_OWNERS)
            .map(|id| {
                (
                    format!("existing_{id}"),
                    StoredState {
                        model: model.clone(),
                        history: None,
                    },
                )
            })
            .collect();

        let mut request = request();
        request
            .llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut agg = text_response(Some("weak".to_string()), "done".to_string());
        agg.id = Some("overflow_buffered".to_string());
        let mut buffered = Response {
            llm_response: LlmResponse::Agg(agg),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        };
        buffered.set_served_model(&model);
        clients.remember_state_owner(&request, buffered)?;

        let mut streamed = stream_response(vec![
            LlmResponseChunk::MessageStart {
                id: Some("overflow_streamed".to_string()),
                model: Some("weak".to_string()),
            },
            LlmResponseChunk::TextDelta {
                index: 0,
                text: "done".to_string(),
            },
            LlmResponseChunk::MessageStop {
                reason: Some("stop".to_string()),
            },
        ]);
        streamed.set_served_model(&model);
        clients
            .remember_state_owner(&request, streamed)?
            .llm_response
            .into_agg()
            .await
            .map_err(|error| LibsyError::client_call("weak", error))?;

        assert_eq!(
            clients.inner.state_owners.lock().by_id.len(),
            MAX_STATE_OWNERS
        );
        Ok(())
    }

    #[test]
    fn state_owners_preserve_existing_records_at_capacity()
    -> std::result::Result<(), LlmClientError> {
        let mut owners = StateOwners::default();
        let model = ModelId::from("model/a");
        for id in 0..MAX_STATE_OWNERS - 1 {
            owners.remember(Some(&format!("resp_{id}")), None, &model, None)?;
        }
        assert!(matches!(
            owners.remember(Some("new_response"), Some("new_conversation"), &model, None,),
            Err(LlmClientError::ResponseStateLimitExceeded {
                limit: MAX_STATE_OWNERS
            })
        ));
        assert!(owners.owner("new_response").is_none());
        assert!(owners.owner("new_conversation").is_none());
        owners.remember(Some("last_id"), Some("last_id"), &model, None)?;
        owners.remember(Some("last_id"), Some("resp_0"), &model, None)?;
        assert!(matches!(
            owners.remember(Some("over_limit"), None, &model, None),
            Err(LlmClientError::ResponseStateLimitExceeded { .. })
        ));
        assert!(matches!(
            owners.remember(Some("resp_0"), None, &ModelId::from("model/b"), None,),
            Err(LlmClientError::ResponseStateConflict)
        ));
        assert_eq!(
            owners.owner("resp_0").map(|state| &state.model),
            Some(&model)
        );
        assert_eq!(owners.by_id.len(), MAX_STATE_OWNERS);
        Ok(())
    }

    #[test]
    fn concurrent_state_owners_do_not_exceed_capacity() {
        let model = ModelId::from("model/a");
        let owners = Arc::new(Mutex::new(StateOwners {
            by_id: (0..MAX_STATE_OWNERS - 16)
                .map(|id| {
                    (
                        format!("existing_{id}"),
                        StoredState {
                            model: model.clone(),
                            history: None,
                        },
                    )
                })
                .collect(),
        }));
        let barrier = Arc::new(std::sync::Barrier::new(32));
        let accepted = std::thread::scope(|scope| {
            let handles = (0..32)
                .map(|id| {
                    let owners = owners.clone();
                    let barrier = barrier.clone();
                    let model = model.clone();
                    scope.spawn(move || {
                        barrier.wait();
                        let result = owners.lock().remember(
                            Some(&format!("resp_{id}")),
                            Some(&format!("conv_{id}")),
                            &model,
                            None,
                        );
                        match result {
                            Ok(()) => Some(id),
                            Err(LlmClientError::ResponseStateLimitExceeded { .. }) => None,
                            other => panic!("unexpected state tracking result: {other:?}"),
                        }
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().expect("request thread panicked"))
                .collect::<Vec<_>>()
        });
        let owners = owners.lock();
        assert_eq!(accepted.len(), 8);
        assert_eq!(owners.by_id.len(), MAX_STATE_OWNERS);
        assert_eq!(
            owners.owner("existing_0").map(|state| &state.model),
            Some(&model)
        );
        for id in accepted {
            assert_eq!(
                owners
                    .owner(&format!("resp_{id}"))
                    .map(|state| &state.model),
                Some(&model)
            );
            assert_eq!(
                owners
                    .owner(&format!("conv_{id}"))
                    .map(|state| &state.model),
                Some(&model)
            );
        }
    }

    #[tokio::test]
    async fn each_fallback_candidate_receives_only_its_own_prompt() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::ContextWindow,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([
                (ModelId::from("weak"), Arc::clone(&routed_client)),
                (ModelId::from("strong"), routed_client),
            ]),
            HashMap::from([
                ("weak".into(), "weak prompt".to_string()),
                ("strong".into(), "strong prompt".to_string()),
            ]),
            None,
        );

        run(
            Arc::new(CandidateAlgorithm {}),
            clients,
            request(),
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await?;

        let calls = client.requests.lock();
        assert_eq!(calls.len(), 2);
        assert_eq!(instruction_text(&calls[0]), ["weak prompt"]);
        assert_eq!(instruction_text(&calls[1]), ["strong prompt"]);
        Ok(())
    }

    #[tokio::test]
    async fn decision_prompts_a_routing_response_target() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([(ModelId::from("answer"), routed_client)]),
            HashMap::from([("answer".into(), "answer prompt".to_string())]),
            Some("answer".into()),
        );

        decide(
            Arc::new(AnsweredAlgorithm {
                model: "answer".into(),
            }),
            clients,
            request(),
            Arc::new(RuntimeModels::default()),
        )
        .await?;

        let calls = client.requests.lock();
        assert_eq!(calls.len(), 1);
        assert_eq!(instruction_text(&calls[0]), ["answer prompt"]);
        Ok(())
    }

    #[tokio::test]
    async fn decision_prepares_only_the_selected_request() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client;
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([
                (ModelId::from("weak"), Arc::clone(&routed_client)),
                (ModelId::from("strong"), routed_client),
            ]),
            HashMap::from([
                (ModelId::from("weak"), "weak prompt".to_string()),
                (ModelId::from("strong"), "strong prompt".to_string()),
            ]),
            None,
        );

        let outcome = decide(
            Arc::new(CandidateAlgorithm {}),
            clients,
            request(),
            to_category_map(&["weak", "strong"]),
        )
        .await?;

        assert_eq!(
            outcome.selected_model_ids,
            [ModelId::from("weak"), ModelId::from("strong")]
        );
        assert_eq!(instruction_text(&outcome.request), ["weak prompt"]);
        Ok(())
    }

    #[test]
    fn a_pre_commit_attempt_timeout_crosses_routes_but_a_terminal_timeout_does_not() {
        let error = |source| LibsyError::client_call("target", source);
        let attempt = error(LlmClientError::AttemptTimeout {
            source: std::io::Error::new(std::io::ErrorKind::TimedOut, "no output").into(),
        });
        assert_eq!(failure_class(&attempt), FailureClass::Timeout);
        assert!(FailureClass::Timeout.allows_cross_route());

        let terminal = error(LlmClientError::Timeout {
            source: std::io::Error::new(std::io::ErrorKind::TimedOut, "overall").into(),
        });
        assert_eq!(failure_class(&terminal), FailureClass::Other);
        assert!(!FailureClass::Other.allows_cross_route());
    }

    /// A model-level 404 — no `error.metadata` — is the retirement shape, measured
    /// against the live OpenRouter API on 2026-10-27. The slug is gone regardless of
    /// the request, so the candidate rolls over and a whole-route composite may cross.
    #[test]
    fn a_model_level_404_without_error_metadata_is_a_retired_slug() {
        let retired = LibsyError::client_call(
            "vendor/any-model:free",
            LlmClientError::UpstreamHttp {
                status: StatusCode::NOT_FOUND,
                body: json!({
                    "error": {"message": "whatever the notice says", "code": 404},
                    "user_id": "user_x"
                })
                .to_string(),
                retry_after_secs: None,
            },
        );
        assert_eq!(
            fallback_reason(&retired),
            Some(RoutingFallbackReason::Unavailable),
            "a bare model-level 404 may be routed around"
        );
        assert_eq!(failure_class(&retired), FailureClass::ModelRetired);
        assert!(failure_class(&retired).allows_cross_route());
    }

    /// A 404 carrying `error.metadata` says the REQUEST was filtered — a missing asset
    /// or an unsupported modality, measured live 2026-10-27 as
    /// `failed_routing_step`/`routing_funnel`. It is a request fact, not a model
    /// lifecycle event, so it stays terminal. This is the structural replacement for
    /// the retired MiniMax string special-case.
    #[test]
    fn a_404_with_error_metadata_is_a_filtered_request_and_stays_terminal() {
        let filtered = LibsyError::client_call(
            "recursive/flint-v1.0:free",
            LlmClientError::UpstreamHttp {
                status: StatusCode::NOT_FOUND,
                body: json!({
                    "error": {
                        "message": "No endpoints found that support image input",
                        "code": 404,
                        "metadata": {
                            "routing_funnel": [{"step": "Initial Endpoints", "endpoint_count": 1}],
                            "failed_routing_step": "Filter by Image Support"
                        }
                    }
                })
                .to_string(),
                retry_after_secs: None,
            },
        );
        assert_eq!(fallback_reason(&filtered), None, "{filtered:?}");
        assert_eq!(failure_class(&filtered), FailureClass::Other);
        assert!(!failure_class(&filtered).allows_cross_route());
    }

    /// A non-JSON 404 body has no structured evidence at all. It is NOT promoted to a
    /// retirement: absence of proof is not proof of absence.
    #[test]
    fn a_non_json_404_body_is_not_a_retirement() {
        for body in ["", "not json", r#"{"error":"bare string"}"#, r#"{}"#] {
            let error = LibsyError::client_call(
                "some/model",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::NOT_FOUND,
                    body: body.to_string(),
                    retry_after_secs: None,
                },
            );
            assert_eq!(fallback_reason(&error), None, "{body:?}");
            assert_eq!(failure_class(&error), FailureClass::Other, "{body:?}");
        }
    }

    /// The historical MiniMax test remains and keeps its original assertions.
    #[test]
    fn only_the_verified_minimax_retirement_notice_is_a_fallback() {
        let retired = LibsyError::client_call(
            "minimax/minimax-m3.1-flash:free",
            LlmClientError::UpstreamHttp {
                status: StatusCode::NOT_FOUND,
                body: r#"{"error":{"message":"The free launch period for MiniMax M3.1 Flash ended on Oct 22, 2026. The `:free` variant has been retired; use `minimax/minimax-m3.1-flash` (list price) instead.","type":"upstream_error"}}"#.to_string(),
                retry_after_secs: None,
            },
        );
        assert_eq!(
            fallback_reason(&retired),
            Some(RoutingFallbackReason::Unavailable)
        );
        assert!(failure_class(&retired).allows_cross_route());
        for (target, message, metadata) in [
            // A DIFFERENT model with the same retirement wording is NOT the retirement:
            // the notice alone never qualified. Now it is a bare model-level 404, which
            // IS crossable — the wording never was the discriminator.
            (
                "some/other-model:free",
                "The free launch period for MiniMax M3.1 Flash ended on Oct 22, 2026. The `:free` variant has been retired",
                false,
            ),
            // A modality filter carries structured metadata: request fact, terminal.
            (
                "minimax/minimax-m3.1-flash:free",
                "No endpoints found that support video URLs",
                true,
            ),
            // The invalid-slug wording arrives as a 400 in practice (measured
            // 2026-10-27); with a 404 wrapper it still has no metadata, so it reads as
            // a model-level 404 and rolls over. The 400 itself is terminal below.
            (
                "minimax/minimax-m3.1-flash:free",
                "minimax/minimax-m3.1-flash:free is not a valid model ID",
                false,
            ),
            (
                "minimax/minimax-m3.1-flash:free",
                "The free launch period for MiniMax M3.1 Flash ended on Oct 22, 2026. The `:free` variant has been retired",
                false,
            ),
        ] {
            let mut error_body = json!({"error": {"message": message}});
            if metadata {
                error_body["error"]["metadata"] = json!({"failed_routing_step": "Filter"});
            }
            let error = LibsyError::client_call(
                target,
                LlmClientError::UpstreamHttp {
                    status: StatusCode::NOT_FOUND,
                    body: error_body.to_string(),
                    retry_after_secs: None,
                },
            );
            assert_eq!(
                fallback_reason(&error),
                if metadata {
                    None
                } else {
                    Some(RoutingFallbackReason::Unavailable)
                },
                "{target}: {message}"
            );
            assert_eq!(
                !failure_class(&error).allows_cross_route(),
                metadata,
                "{target}: {message}"
            );
        }
    }

    #[test]
    fn fallback_only_accepts_context_policy_and_unavailable_failures() {
        let error = |source| LibsyError::client_call("target", source);
        assert_eq!(
            fallback_reason(&error(LlmClientError::ContextWindowExceeded {
                model: "target".into(),
                message: "too long".to_string(),
            })),
            Some(RoutingFallbackReason::ContextWindow)
        );
        for status in [
            StatusCode::FORBIDDEN,
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::from_u16(599).expect("599 is a valid status"),
        ] {
            assert_eq!(
                fallback_reason(&error(LlmClientError::UpstreamHttp {
                    status,
                    body: "failed".to_string(),
                    retry_after_secs: None,
                })),
                Some(RoutingFallbackReason::Unavailable)
            );
        }
        for (body, expected) in [
            (
                r#"{"error":{"code":"content_policy_violation"}}"#,
                Some(RoutingFallbackReason::Unavailable),
            ),
            (
                r#"{"error":{"code":"invalid_request_error"},"metadata":"content_policy_violation"}"#,
                None,
            ),
            (r#"{"error":{"message":"content_policy_violation"}}"#, None),
            ("content_policy_violation", None),
        ] {
            assert_eq!(
                fallback_reason(&error(LlmClientError::UpstreamHttp {
                    status: StatusCode::BAD_REQUEST,
                    body: body.to_string(),
                    retry_after_secs: None,
                })),
                expected,
                "{body}"
            );
        }
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::NOT_FOUND,
            StatusCode::CONFLICT,
            StatusCode::from_u16(499).expect("499 is a valid status"),
            StatusCode::from_u16(600).expect("600 is a valid status"),
        ] {
            assert_eq!(
                fallback_reason(&error(LlmClientError::UpstreamHttp {
                    status,
                    body: "failed".to_string(),
                    retry_after_secs: None,
                })),
                None
            );
        }
    }

    /// A 400 that names a missing continuation artifact is a target fact, not a bad request.
    ///
    /// Measured live 2026-11-27: with every free leg spent and Google unable to replay a
    /// foreign tool call, `smart-route` ended on DeepSeek's refusal instead of reaching the
    /// paid leg that answers it. The recognizer must stay narrow: a generic 400 is still the
    /// caller's to fix.
    #[test]
    fn a_provider_naming_missing_reasoning_replay_is_routable_not_terminal() {
        let error = |body: &str| {
            LibsyError::client_call(
                "deepseek-flash",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::BAD_REQUEST,
                    body: body.to_string(),
                    retry_after_secs: None,
                },
            )
        };
        assert_eq!(
            fallback_reason(&error(
                r#"{"error":{"message":"The `reasoning_text` in the thinking mode must be passed back to the API. (request_id: 10a817ba)","type":"upstream_error","code":"invalid_request_error"}}"#
            )),
            Some(RoutingFallbackReason::Unavailable),
            "another candidate with a different continuation contract may serve"
        );
        for body in [
            r#"{"error":{"message":"Invalid request body"}}"#,
            r#"{"error":{"message":"reasoning_text is too long"}}"#,
            r#"{"error":{"message":"state must be passed back"}}"#,
            "not json",
        ] {
            assert_eq!(fallback_reason(&error(body)), None, "{body}");
        }
    }

    #[tokio::test]
    async fn candidate_failures_follow_the_fallback_policy() -> Result<()> {
        // Context overflow is retryable across candidates.
        let (client, result) = run_candidates(FirstOutcome::ContextWindow).await;
        let (_, response) = result?;
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()]
        );
        assert_eq!(
            response
                .llm_response
                .as_agg()
                .map(|response| response.model.as_deref()),
            Some(Some("strong"))
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));

        // A provider-specific policy denial also permits another candidate.
        let (client, result) = run_candidates(FirstOutcome::ContentPolicy).await;
        let (_, response) = result?;
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()]
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));

        // Authentication failure is not retryable, so the second candidate is untouched.
        let (client, result) = run_candidates(FirstOutcome::Unauthorized).await;
        assert!(matches!(
            result,
            Err(LibsyError::ClientCall {
                source: LlmClientError::UpstreamHttp {
                    status: StatusCode::UNAUTHORIZED,
                    retry_after_secs: _, ..
                },
                ..
            })
        ));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        Ok(())
    }

    fn continuation_request(response_id: &str) -> Request {
        let mut request = request();
        request.llm_request.extensions.fields.insert(
            "previous_response_id".to_string(),
            serde_json::json!(response_id),
        );
        request
    }

    /// A pool client whose first member is spent, or whose members all answer.
    struct PoolClient {
        model: &'static str,
        spend: Option<&'static str>,
        calls: Arc<Mutex<Vec<ModelId>>>,
    }

    #[async_trait]
    impl RoutedLlmClient for PoolClient {
        async fn call(&self, request: Request) -> std::result::Result<Response, LlmClientError> {
            let model = request.model_id().unwrap_or_default();
            self.calls.lock().push(model);
            if self.spend == Some(self.model) {
                return Err(LlmClientError::DailyRequestAllowanceExhausted {
                    model: ModelId::from(self.model),
                    limit: 1_000,
                    group: Some("shared-free-pool".to_string()),
                });
            }
            Ok(Response {
                llm_response: LlmResponse::Agg(text_response(Some(self.model.to_string()), "ok")),
                metadata: None,
                upstream_headers: http::HeaderMap::new(),
            })
        }
    }

    /// One account-scoped counter is one fact, however many slugs sit on it.
    ///
    /// Measured live 2026-11-27: a spent free pool was read once per member -- three
    /// `daily_allowance_exhausted` attempts at 0 ms in one request -- and the record
    /// then looked like three provider refusals rather than one account fact. The
    /// walk skips the rest of the group, and a member outside it still serves.
    #[tokio::test]
    async fn an_account_allowance_refusal_skips_the_rest_of_its_pool() -> Result<()> {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let build = |spend: Option<&'static str>| {
            let client = |model: &'static str| {
                Arc::new(PoolClient {
                    model,
                    spend,
                    calls: Arc::clone(&calls),
                }) as Arc<dyn RoutedLlmClient>
            };
            ClientRouter::new(std::collections::HashMap::from([
                (ModelId::from("ernie:free"), client("ernie:free")),
                (ModelId::from("ling:free"), client("ling:free")),
                (ModelId::from("deepseek"), client("deepseek")),
            ]))
            .with_target_allowance_groups(std::collections::HashMap::from([
                (ModelId::from("ernie:free"), "shared-free-pool".to_string()),
                (ModelId::from("ling:free"), "shared-free-pool".to_string()),
                (ModelId::from("deepseek"), "paid-pool".to_string()),
            ]))
        };
        let models = vec![
            ModelId::from("ernie:free"),
            ModelId::from("ling:free"),
            ModelId::from("deepseek"),
        ];
        let observe = |_observation| {};

        // Control: nothing is spent, so every member is offered in order and the first
        // answers. Without this the skip below could be the walk never reaching them.
        let clients = build(None);
        let response =
            call_first_available(&clients, "candidate_test", &request(), &models, &observe).await?;
        assert_eq!(
            response.served_model().map(ModelId::as_str),
            Some("ernie:free")
        );
        assert_eq!(
            calls.lock().clone(),
            vec![ModelId::from("ernie:free")],
            "the first healthy member answers and the rest are not called"
        );

        // The spent pool: its second member is never called, and the leg on another
        // pool still serves.
        calls.lock().clear();
        let clients = build(Some("ernie:free"));
        let response =
            call_first_available(&clients, "candidate_test", &request(), &models, &observe).await?;
        assert_eq!(
            response.served_model().map(ModelId::as_str),
            Some("deepseek")
        );
        assert_eq!(
            calls.lock().clone(),
            vec![ModelId::from("ernie:free"), ModelId::from("deepseek")],
            "the sibling on the same account is skipped instead of reading the same zero"
        );
        Ok(())
    }

    /// A model-scoped budget is one model's fact and must not condemn a sibling.
    #[tokio::test]
    async fn a_model_scoped_refusal_still_advances_one_leg_at_a_time() -> Result<()> {
        struct ModelScoped {
            model: &'static str,
            calls: Arc<Mutex<Vec<ModelId>>>,
        }

        #[async_trait]
        impl RoutedLlmClient for ModelScoped {
            async fn call(
                &self,
                request: Request,
            ) -> std::result::Result<Response, LlmClientError> {
                let model = request.model_id().unwrap_or_default();
                self.calls.lock().push(model);
                if self.model == "spent" {
                    return Err(LlmClientError::DailyRequestAllowanceExhausted {
                        model: ModelId::from("spent"),
                        limit: 20,
                        group: None,
                    });
                }
                Ok(Response {
                    llm_response: LlmResponse::Agg(text_response(
                        Some(self.model.to_string()),
                        "ok",
                    )),
                    metadata: None,
                    upstream_headers: http::HeaderMap::new(),
                })
            }
        }

        let calls = Arc::new(Mutex::new(Vec::new()));
        let client = |model: &'static str| {
            Arc::new(ModelScoped {
                model,
                calls: Arc::clone(&calls),
            }) as Arc<dyn RoutedLlmClient>
        };
        let clients = ClientRouter::new(std::collections::HashMap::from([
            (ModelId::from("spent"), client("spent")),
            (ModelId::from("healthy"), client("healthy")),
        ]));
        let models = vec![ModelId::from("spent"), ModelId::from("healthy")];
        let observe = |_observation| {};
        let response =
            call_first_available(&clients, "candidate_test", &request(), &models, &observe).await?;
        assert_eq!(
            response.served_model().map(ModelId::as_str),
            Some("healthy")
        );
        assert_eq!(
            calls.lock().clone(),
            vec![ModelId::from("spent"), ModelId::from("healthy")],
            "a per-model budget leaves its sibling servable and reachable"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_continuation_is_pinned_to_its_owner_and_never_falls_back() -> Result<()> {
        // `run()` already pins a continuation before the algorithm executes
        // (`continue_on`), so the algorithm never offers a fallback list. This
        // test covers the layer that owns the guarantee for every OTHER caller:
        // anything that hands `call_first_available` an ordered candidate list
        // must still not move a request whose state another model holds.
        let build = || {
            let client = Arc::new(CandidateClient {
                calls: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                first: FirstOutcome::ServerError,
            });
            (Arc::clone(&client), ClientRouter::single(client))
        };
        let models = vec![ModelId::from("weak"), ModelId::from("strong")];
        let observe = |_observation| {};

        // Control: no recorded owner, so the ordered list is honoured.
        let (client, clients) = build();
        let _ = call_first_available(
            &clients,
            "candidate_test",
            &continuation_request("resp_owned"),
            &models,
            &observe,
        )
        .await;
        assert_eq!(
            client.calls.lock().clone(),
            vec![ModelId::from("weak"), ModelId::from("strong")],
            "without stored state the fallback list applies"
        );

        // The same call, once "weak" is recorded as the owner.
        let (client, clients) = build();
        clients.inner.state_owners.lock().by_id.insert(
            "resp_owned".to_string(),
            StoredState {
                model: ModelId::from("weak"),
                history: None,
            },
        );
        let result = call_first_available(
            &clients,
            "candidate_test",
            &continuation_request("resp_owned"),
            &models,
            &observe,
        )
        .await;
        assert_eq!(
            client.calls.lock().clone(),
            vec![ModelId::from("weak")],
            "an owned continuation must not reach another candidate"
        );
        match result {
            Err(LibsyError::ClientCall { source, .. }) => assert!(matches!(
                source,
                LlmClientError::UpstreamHttp {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    retry_after_secs: _, ..
                }
            )),
            Ok(_) => panic!("expected the owner's own error, got a success"),
            Err(other) => panic!("expected a client-call error, got {other}"),
        }
        Ok(())
    }

    /// Measured 2026-11-21 on the live deployment: `smart-nt` selected hosted Gemma 4 26B,
    /// which spent its entire output budget on inline reasoning and returned
    /// `completion_tokens: 0` with no content. Before this, the route ended with a 500 even
    /// though `gpt-6-luna` was configured and idle. An empty answer is a fact about the leg,
    /// so the route must reach the sibling.
    #[tokio::test]
    async fn an_empty_answer_falls_back_to_the_next_candidate() -> Result<()> {
        let (client, result) = run_candidates(FirstOutcome::EmptyAnswer).await;
        let (_, response) = result.expect("an empty answer must not end the route");
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()],
            "the sibling must be asked after an empty answer"
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));
        Ok(())
    }

    #[tokio::test]
    async fn a_pre_commit_attempt_timeout_falls_back_but_a_committed_timeout_does_not() -> Result<()>
    {
        // Nothing reached the caller, so another candidate may serve the request.
        let (client, result) = run_candidates(FirstOutcome::AttemptTimeout).await;
        let (_, response) = result.expect("a pre-commit timeout must be routable");
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()]
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));

        // A terminal timeout may follow output the caller already holds, or an
        // exhausted overall budget. Routing around it would splice two models or
        // overrun the deadline, so the second candidate must stay untouched.
        let (client, result) = run_candidates(FirstOutcome::TerminalTimeout).await;
        assert!(matches!(
            result,
            Err(LibsyError::ClientCall {
                source: LlmClientError::Timeout { .. },
                ..
            })
        ));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        Ok(())
    }

    #[tokio::test]
    async fn retry_exhaustion_falls_back_and_optional_cooldown_skips_failed_backend() -> Result<()>
    {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                let model = body["model"].as_str().unwrap_or_default().to_string();
                observed_calls.lock().push(model.clone());
                if model == "weak" {
                    ResponseTemplate::new(503)
                        .insert_header("retry-after", "0")
                        .set_body_string("unavailable")
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "answer",
                        "model": "strong",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }],
                        "usage": {}
                    }))
                }
            })
            .mount(&server)
            .await;

        let client_with_cooldown = |cooldown| {
            let backend = || {
                Backend::OpenAiChat(HttpBackendConfig {
                    tool_signature_placeholder: None,
                    base_url: format!("{}/v1", server.uri()),
                    api_key: None,
                    forward_auth: false,
                    extra_headers: BTreeMap::new(),
                    extra_body: BTreeMap::new(),
                    omit_body_fields: BTreeSet::new(),
                    unsupported_reasoning_effort: BTreeSet::new(),
                    reasoning_effort: None,
                    reasoning_policy: None,
                    reasoning_dialect: ReasoningDialect::default(),
                    max_retries: 2,
                    failure_cooldown: cooldown,
                    cooldown_group: None,
                    timeout: None,
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    requires_list_input: false,
                    allowance: None,
                    pacing: None,
                    hosted_reasoning: None,
                })
            };
            TranslatingLlmClient::new(&[
                ModelConfig::new("weak", backend(), None),
                ModelConfig::new("strong", backend(), None),
            ])
            .map(Arc::new)
            .map_err(|error| LibsyError::external("building test client", error))
        };
        let call = async |client: Arc<TranslatingLlmClient>| {
            run(
                Arc::new(CandidateAlgorithm {}),
                ClientRouter::single(client),
                request(),
                to_category_map(&["weak", "strong"]),
                None,
            )
            .await?;
            Ok::<_, LibsyError>(std::mem::take(&mut *calls.lock()))
        };

        let client = client_with_cooldown(std::time::Duration::ZERO)?;
        assert_eq!(
            call(client.clone()).await?,
            ["weak", "weak", "weak", "strong"]
        );
        assert_eq!(call(client).await?, ["weak", "weak", "weak", "strong"]);

        let cooldown = std::time::Duration::from_secs(60);
        let client = client_with_cooldown(cooldown)?;
        assert_eq!(
            call(client.clone()).await?,
            ["weak", "weak", "weak", "strong"]
        );
        assert_eq!(call(client.clone()).await?, ["strong"]);

        tokio::time::pause();
        tokio::time::advance(cooldown).await;
        tokio::time::resume();

        assert_eq!(call(client).await?, ["weak", "weak", "weak", "strong"]);
        Ok(())
    }

    /// Two models behind one upstream provider pool share a cooldown.
    ///
    /// The pool's 429 is a fact about the pool, not about one model, so calling the
    /// sibling immediately spends another request the pool has already refused. The
    /// control matters as much as the rule: without a declared group, and across two
    /// different groups, every candidate is still tried.
    #[tokio::test]
    async fn a_shared_pool_cooldown_spares_the_sibling_and_keeps_the_real_status() -> Result<()> {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                observed
                    .lock()
                    .push(body["model"].as_str().unwrap_or_default().to_string());
                ResponseTemplate::new(429).set_body_json(json!({
                    "error": {
                        "message": "Provider returned error",
                        "code": 429,
                        "metadata": {"limit_source": "upstream_provider_shared_pool"}
                    }
                }))
            })
            .mount(&server)
            .await;

        let build = |group: Option<&'static str>| {
            Backend::OpenAiChat(HttpBackendConfig {
                tool_signature_placeholder: None,
                base_url: format!("{}/v1", server.uri()),
                api_key: None,
                forward_auth: false,
                extra_headers: BTreeMap::new(),
                extra_body: BTreeMap::new(),
                omit_body_fields: BTreeSet::new(),
                unsupported_reasoning_effort: BTreeSet::new(),
                reasoning_effort: None,
                reasoning_policy: None,
                reasoning_dialect: ReasoningDialect::default(),
                max_retries: 0,
                failure_cooldown: std::time::Duration::from_secs(60),
                cooldown_group: group.map(str::to_string),
                timeout: None,
                attempt_timeout: None,
                stream_idle_timeout: None,
                requires_list_input: false,
                allowance: None,
                pacing: None,
                hosted_reasoning: None,
            })
        };
        let attempt = async |client: Arc<TranslatingLlmClient>, names: &[&str]| {
            // `Response` carries no Debug, so the error is taken by match.
            let error = match run(
                Arc::new(CandidateAlgorithm {}),
                ClientRouter::single(client),
                request(),
                to_category_map(names),
                None,
            )
            .await
            {
                Ok(_) => panic!("the pool refuses every request"),
                Err(error) => error,
            };
            let calls: Vec<String> = std::mem::take(&mut *calls.lock());
            (error, calls)
        };
        let is_rate_limited = |error: &LibsyError| {
            matches!(
                error,
                LibsyError::ClientCall {
                    source: LlmClientError::UpstreamHttp { status, retry_after_secs: _, .. },
                    ..
                } if *status == StatusCode::TOO_MANY_REQUESTS
            )
        };

        let grouped = Arc::new(
            TranslatingLlmClient::new(&[
                ModelConfig::new("pool-a", build(Some("google-ai-studio")), None),
                ModelConfig::new("pool-b", build(Some("google-ai-studio")), None),
            ])
            .map_err(|error| LibsyError::external("building test client", error))?,
        );

        // One failure stands for the pool: the sibling is not contacted.
        let (error, seen) = attempt(Arc::clone(&grouped), &["pool-a", "pool-b"]).await;
        assert_eq!(
            seen,
            ["pool-a"],
            "the shared-pool sibling must not be called"
        );
        assert!(
            is_rate_limited(&error),
            "the caller still sees the pool's 429: {error}"
        );

        // While the group cools down, neither model is called, and the status the
        // caller sees is still the upstream's rather than a generic unavailability.
        let (error, seen) = attempt(Arc::clone(&grouped), &["pool-a", "pool-b"]).await;
        assert!(
            seen.is_empty(),
            "a cooling group must make no upstream call: {seen:?}"
        );
        assert!(
            is_rate_limited(&error),
            "a cooled-down skip still reports 429: {error}"
        );

        // Control: the same two models with no declared group are both tried.
        let ungrouped = Arc::new(
            TranslatingLlmClient::new(&[
                ModelConfig::new("pool-a", build(None), None),
                ModelConfig::new("pool-b", build(None), None),
            ])
            .map_err(|error| LibsyError::external("building test client", error))?,
        );
        let (error, seen) = attempt(ungrouped, &["pool-a", "pool-b"]).await;
        assert_eq!(
            seen,
            ["pool-a", "pool-b"],
            "per-model cooldown is unchanged"
        );
        assert!(is_rate_limited(&error));

        Ok(())
    }

    /// One exhausted Free-tier model must not condemn its siblings on the same credential.
    ///
    /// This is the whole point of reading the quota's scope instead of its status: Google
    /// allocates Free-tier RPD per model, so `gemini-3.6-flash` spending its 20 requests
    /// says nothing about the Gemma leaf behind the same project key. Before the scope was
    /// read, the first 429 became `AccountQuota` and the pool stopped - one model's spent
    /// allowance silently retired every other Free capability on the credential.
    #[tokio::test]
    async fn one_spent_gemini_quota_retires_its_model_and_not_the_free_pool() -> Result<()> {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&calls);
        // The two 429 bodies the AI Studio surface really sends: the same `quota_exceeded`
        // code, differing only in whether the quota id names a model.
        const MODEL_SCOPED: &str = r#"{"error":{"code":429,"message":"quota",
            "status":"RESOURCE_EXHAUSTED","details":[
              {"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"RATE_LIMIT_EXCEEDED",
               "domain":"googleapis.com","metadata":{
                 "quota_limit":"GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                 "quota_limit_value":"20",
                 "quota_metric":"generativelanguage.googleapis.com/generate_content_free_tier_requests"}},
              {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
                 {"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                  "quotaDimensions":{"location":"global","model":"gemini-3.6-flash"}}]}]}}"#;
        const PROJECT_SCOPED: &str = r#"{"error":{"code":429,"message":"quota",
            "status":"RESOURCE_EXHAUSTED","details":[
              {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
                 {"quotaId":"GenerateRequestsPerDayPerProject-FreeTier",
                  "quotaDimensions":{"location":"global"}}]}]}}"#;
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                let model = body["model"].as_str().unwrap_or_default().to_string();
                observed.lock().push(model.clone());
                match model.as_str() {
                    "spent-flash" => ResponseTemplate::new(429).set_body_string(MODEL_SCOPED),
                    "spent-project" => ResponseTemplate::new(429).set_body_string(PROJECT_SCOPED),
                    _ => ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "answer",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }],
                        "usage": {}
                    })),
                }
            })
            .mount(&server)
            .await;

        let build = || {
            Backend::OpenAiChat(HttpBackendConfig {
                tool_signature_placeholder: None,
                base_url: format!("{}/v1", server.uri()),
                api_key: None,
                forward_auth: false,
                extra_headers: BTreeMap::new(),
                extra_body: BTreeMap::new(),
                omit_body_fields: BTreeSet::new(),
                unsupported_reasoning_effort: BTreeSet::new(),
                reasoning_effort: None,
                reasoning_policy: None,
                reasoning_dialect: ReasoningDialect::default(),
                max_retries: 0,
                failure_cooldown: std::time::Duration::from_secs(60),
                // No group: the sibling shares the credential but not a pool-wide verdict.
                cooldown_group: None,
                timeout: None,
                attempt_timeout: None,
                stream_idle_timeout: None,
                requires_list_input: false,
                allowance: None,
                pacing: None,
                hosted_reasoning: None,
            })
        };
        let client = |names: &[&str]| {
            let models: Vec<ModelConfig> = names
                .iter()
                .map(|name| ModelConfig::new(*name, build(), None))
                .collect();
            TranslatingLlmClient::new(&models)
                .map(Arc::new)
                .map_err(|error| LibsyError::external("building test client", error))
        };
        let attempt = async |client: Arc<TranslatingLlmClient>, names: &[&str]| {
            let outcome = run(
                Arc::new(CandidateAlgorithm {}),
                ClientRouter::single(client),
                request(),
                to_category_map(names),
                None,
            )
            .await;
            let calls: Vec<String> = std::mem::take(&mut *calls.lock());
            (outcome, calls)
        };

        // A per-model quota retires that model and the sibling serves the request.
        let per_model = client(&["spent-flash", "gemma-4-31b-it"])?;
        let (outcome, seen) = attempt(per_model, &["spent-flash", "gemma-4-31b-it"]).await;
        let (_, response) = outcome.expect("the healthy sibling answers");
        assert_eq!(
            response.served_model().map(ModelId::as_str),
            Some("gemma-4-31b-it"),
            "the fallback model is the one that answered"
        );
        assert_eq!(
            seen,
            ["spent-flash", "gemma-4-31b-it"],
            "a model-scoped quota must not stop the candidate list"
        );

        // Contrast: a positively project-wide quota still stops the pool after one call.
        let project = client(&["spent-project", "gemma-4-31b-it"])?;
        let (outcome, seen) = attempt(project, &["spent-project", "gemma-4-31b-it"]).await;
        assert!(
            outcome.is_err(),
            "a project-wide quota leaves no candidate to serve"
        );
        assert_eq!(
            seen,
            ["spent-project"],
            "a project-wide quota stops the list without a second call"
        );

        Ok(())
    }

    #[tokio::test]
    async fn streams_are_outside_the_candidate_fallback_boundary() -> Result<()> {
        // Receiving a stream handle is a successful call and ends candidate selection.
        let (client, result) = run_candidates(FirstOutcome::StreamSuccess).await;
        let (_, response) = result?;
        assert_eq!(response.served_model().map(ModelId::as_str), Some("weak"));
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("weak", source))?;
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        assert_eq!(completion_text(&aggregate), "streamed");

        // A later in-stream failure surfaces during aggregation without trying another model.
        let (client, result) = run_candidates(FirstOutcome::MidStreamError).await;
        let (_, response) = result?;
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the stream should fail during aggregation");
        assert!(error.to_string().contains("stream failed"));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        Ok(())
    }

    // Verbatim shape of an SGLang admission rejection on a streaming session:
    // HTTP 200, and the overflow arrives as the first SSE event.
    const OVERFLOW_SSE: &str = "data: {\"error\":{\"code\":400,\"message\":\"Input length (600013 tokens) exceeds the maximum allowed length (536826 tokens). Use a shorter input or enable --allow-auto-truncate.\",\"object\":\"error\",\"param\":null,\"type\":\"BAD_REQUEST\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n";

    // A normal one-turn streamed answer, as the second candidate serves it.
    const STRONG_SSE: &str = "data: {\"id\":\"answer\",\"model\":\"strong\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"answer\",\"model\":\"strong\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

    /// Runs a streaming request through the weak→strong candidate loop, serving
    /// `weak_sse` from the first candidate and [`STRONG_SSE`] from the second.
    /// The server is returned so response streams stay readable after the call.
    async fn run_streaming_candidates(
        weak_sse: &'static str,
    ) -> (
        MockServer,
        Arc<Mutex<Vec<String>>>,
        Result<(ModelId, Response)>,
    ) {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                let model = body["model"].as_str().unwrap_or_default().to_string();
                observed_calls.lock().push(model.clone());
                let sse = if model == "weak" {
                    weak_sse
                } else {
                    STRONG_SSE
                };
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse)
            })
            .mount(&server)
            .await;

        let backend = || {
            Backend::OpenAiChat(HttpBackendConfig {
                tool_signature_placeholder: None,
                base_url: format!("{}/v1", server.uri()),
                api_key: None,
                forward_auth: false,
                extra_headers: BTreeMap::new(),
                extra_body: BTreeMap::new(),
                omit_body_fields: BTreeSet::new(),
                unsupported_reasoning_effort: BTreeSet::new(),
                reasoning_effort: None,
                reasoning_policy: None,
                reasoning_dialect: ReasoningDialect::default(),
                max_retries: 0,
                failure_cooldown: std::time::Duration::ZERO,
                cooldown_group: None,
                timeout: None,
                attempt_timeout: None,
                stream_idle_timeout: None,
                requires_list_input: false,
                allowance: None,
                pacing: None,
                hosted_reasoning: None,
            })
        };
        let client = Arc::new(
            TranslatingLlmClient::new(&[
                ModelConfig::new("weak", backend(), None),
                ModelConfig::new("strong", backend(), None),
            ])
            .expect("building test client"),
        );
        let algorithm = Arc::new(CandidateAlgorithm {});
        let mut llm_request = text_request(Some("auto".to_string()), "hello".to_string());
        llm_request.stream = true;
        let request = Request {
            llm_request,
            raw_request: None,
            metadata: None,
            route_reasoning_policy: None,
            route_reasoning_effort: None,
        };
        let result = run(
            algorithm,
            ClientRouter::single(client),
            request,
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await;
        (server, calls, result)
    }

    #[tokio::test]
    async fn first_stream_event_overflow_falls_back_to_the_next_candidate() -> Result<()> {
        // Nothing has reached the caller when the first event arrives, so an overflow
        // there falls through to the next candidate exactly as its buffered twin does.
        let (_server, calls, result) = run_streaming_candidates(OVERFLOW_SSE).await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak", "strong"]);
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("strong", source))?;
        assert_eq!(completion_text(&aggregate), "ok");

        // Only a classified overflow re-routes; any other in-band error event still
        // streams through to the consumer without trying another candidate.
        let (_server, calls, result) = run_streaming_candidates(
            "data: {\"error\":{\"code\":500,\"message\":\"engine exploded\",\"object\":\"error\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n",
        )
        .await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the in-band error should surface to the consumer");
        assert!(error.to_string().contains("engine exploded"));

        // Once content has streamed, a retry would repeat delivered output, so a later
        // overflow event keeps today's semantics and surfaces during aggregation.
        let (_server, calls, result) = run_streaming_candidates(
            "data: {\"id\":\"turn\",\"model\":\"weak\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"},\"finish_reason\":null}]}\n\ndata: {\"error\":{\"code\":400,\"message\":\"Input length (600013 tokens) exceeds the maximum allowed length (536826 tokens).\",\"object\":\"error\",\"type\":\"BAD_REQUEST\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n",
        )
        .await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the mid-stream overflow should surface to the consumer");
        assert!(
            error
                .to_string()
                .contains("exceeds the maximum allowed length")
        );

        // A stream that ends before any event is not a classified failure; it still
        // aggregates to an empty response.
        let (_server, calls, result) = run_streaming_candidates("data: [DONE]\n\n").await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("weak", source))?;
        assert_eq!(completion_text(&aggregate), "");
        Ok(())
    }
}

#[cfg(test)]
mod account_quota_tests {
    use super::{
        CredentialBlockKind, FailureClass, Tariff, credential_block, failure_class,
        fallback_reason, is_free_scope,
    };
    use http::StatusCode;
    use serde_json::json;
    use switchyard_libsy::LibsyError;
    use switchyard_protocol::{LlmClientError, ModelId, RoutingFallbackReason};

    fn rate_limited(target: &str, limit_source: Option<&str>) -> LibsyError {
        let mut metadata = serde_json::Map::new();
        if let Some(source) = limit_source {
            metadata.insert("limit_source".into(), serde_json::json!(source));
        }
        let body = serde_json::json!({
            "error": {
                "message": "Rate limit exceeded",
                "code": 429,
                "metadata": serde_json::Value::Object(metadata),
            }
        });
        LibsyError::client_call(
            target,
            LlmClientError::UpstreamHttp {
                status: StatusCode::TOO_MANY_REQUESTS,
                body: body.to_string(),
                retry_after_secs: None,
            },
        )
    }

    /// The acceptance criterion: an unambiguous account-wide daily-cap response must
    /// not buy a second attempt. `None` here is what stops the candidate loop.
    #[test]
    fn an_account_wide_daily_cap_permits_no_further_candidate() {
        let error = rate_limited(
            "dots-studio/dots-3-note-preview:free",
            Some("openrouter_free_tier_daily"),
        );
        assert_eq!(
            fallback_reason(&error),
            None,
            "must not try another candidate"
        );
        assert_eq!(failure_class(&error), FailureClass::AccountQuota);
    }

    /// An account-wide cap is crossable as a class, but the composite must not waste a
    /// provider call on a second child that draws on the same credential. The class is
    /// permissive; the configuration is the gate, so the test asserts the class and the
    /// ordering rule separately.
    #[test]
    fn an_account_wide_daily_cap_is_crossable_but_same_credential_ordering_wastes_it() {
        let error = rate_limited(
            "dots-studio/dots-3-note-preview:free",
            Some("openrouter_free_tier_daily"),
        );
        assert!(failure_class(&error).allows_cross_route());
        assert!(failure_class(&error).is_account_quota());
    }

    /// The reconciled provider counter refuses before the request leaves, because the
    /// account's own pool is empty while this deployment's ledger may still show room.
    ///
    /// Measured live 2026-11-27: this refusal ended a smart-route request with HTTP 500 on
    /// `baidu/ernie-5.5-flash-preview:free` although a paid leg and a leg on another
    /// provider had not been tried. The refusal is a statement about ONE allowance pool, so
    /// it is routable -- the next candidate on another allowance is untouched -- and the
    /// block it records covers the credential's free slugs, which is the scope the
    /// reconciled pool actually has.
    #[test]
    fn a_provider_allowance_refusal_is_routable_and_covers_only_free_slugs() {
        let error = LibsyError::client_call(
            "baidu/ernie-5.5-flash-preview:free",
            LlmClientError::ProviderAllowanceExhausted {
                model: ModelId::from("baidu/ernie-5.5-flash-preview:free"),
                limit: 1_000,
                group: Some("openrouter-free-owner".to_string()),
            },
        );

        assert_eq!(
            failure_class(&error),
            FailureClass::TemporarilyUnavailable,
            "the pool is out until it resets; nothing about the request is invalid"
        );
        assert!(
            failure_class(&error).allows_cross_route(),
            "a composite may cross to a child on another allowance"
        );
        assert!(
            !failure_class(&error).is_account_quota(),
            "AccountQuota stops the candidate list, which is the bug this refusal caused"
        );
        assert_eq!(
            fallback_reason(&error),
            Some(RoutingFallbackReason::Unavailable),
            "the walk must continue to a sibling on another allowance"
        );

        let (kind, slug) =
            credential_block(&error).expect("the refusal names the allowance it exhausted");
        assert_eq!(kind, CredentialBlockKind::FreeQuota);
        let block = super::CredentialBlock {
            credential: "openrouter_free".to_string(),
            kind,
            target: slug,
        };
        assert!(
            block.blocks("openrouter_free", "openrouter/ling-3.2-flash:free"),
            "the same free pool on the same credential is spent"
        );
        assert!(
            !block.blocks("openrouter_free", "z-ai/glm-5.3-flash"),
            "a paid slug on that credential draws on the balance, not on this pool"
        );
        assert!(!block.blocks("deepseek", "deepseek-v4.1-flash"));
        assert!(
            block.crosses_to_paid(),
            "a spent free allowance is what authorizes spending a paid leg"
        );
    }

    /// The same refusal reported by a slug that is not a free variant blocks that target
    /// only.
    ///
    /// Provider readings are written only into account-scoped counters, so the pool is
    /// shared by configuration; but the error itself names one model, and this layer must
    /// not take siblings' budgets or authorize a paid crossing on a scope it cannot state.
    #[test]
    fn a_provider_allowance_refusal_outside_the_free_spelling_blocks_only_that_target() {
        let error = LibsyError::client_call(
            "z-ai/glm-5.3-flash",
            LlmClientError::ProviderAllowanceExhausted {
                model: ModelId::from("z-ai/glm-5.3-flash"),
                limit: 1_000,
                group: None,
            },
        );
        let (kind, slug) = credential_block(&error).expect("the refusal carries a block");
        assert_eq!(kind, CredentialBlockKind::ModelQuota);
        let block = super::CredentialBlock {
            credential: "openrouter_paid".to_string(),
            kind,
            target: slug,
        };
        assert!(block.blocks("openrouter_paid", "z-ai/glm-5.3-flash"));
        assert!(!block.blocks("openrouter_paid", "minimax/minimax-m3"));
        assert!(
            !block.crosses_to_paid(),
            "an unnamed scope never spends the owner's money"
        );
    }

    /// The block kind is the typed scope, and the log reason is the same classification.
    ///
    /// Google states the scope of its daily quota structurally. A project-wide one may block
    /// the credential; a per-model one may not, and must not authorize a paid leg. The block
    /// and the provider reason are read from one classifier so they cannot disagree.
    #[test]
    fn a_google_daily_quota_blocks_exactly_the_scope_it_states() {
        let model_scoped = r#"{"error":{"code":"quota_exceeded","message":"daily","details":[
            {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
              {"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier",
               "quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests",
               "quotaDimensions":{"location":"global","model":"gemini-3.6-flash"}}]}]}}"#;
        let error = LibsyError::client_call(
            "gemini-3.6-flash",
            LlmClientError::UpstreamHttp {
                status: StatusCode::TOO_MANY_REQUESTS,
                body: model_scoped.to_string(),
                retry_after_secs: None,
            },
        );
        let (kind, slug) = credential_block(&error).expect("a daily quota carries a block");
        assert_eq!(kind, CredentialBlockKind::ModelQuota);
        assert_eq!(slug, "gemini-3.6-flash");
        assert!(
            !super::CredentialBlock {
                credential: "google_free".to_string(),
                kind,
                target: slug,
            }
            .crosses_to_paid(),
            "one model's daily allocation does not authorize the owner's paid leg"
        );
        assert_eq!(
            crate::provider_reason::classify_with_scope(429, model_scoped)
                .0
                .as_str(),
            "provider_model_quota_exhausted",
            "the log reason and the block come from one classification"
        );

        let project_scoped = r#"{"error":{"code":"quota_exceeded","message":"daily","details":[
            {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
              {"quotaId":"GenerateRequestsPerDayPerProject-FreeTier",
               "quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests",
               "quotaDimensions":{"location":"global"}}]}]}}"#;
        let error = LibsyError::client_call(
            "gemini-3.5-flash-lite",
            LlmClientError::UpstreamHttp {
                status: StatusCode::TOO_MANY_REQUESTS,
                body: project_scoped.to_string(),
                retry_after_secs: None,
            },
        );
        let (kind, _) = credential_block(&error).expect("a project quota carries a block");
        assert_eq!(
            kind,
            CredentialBlockKind::WholeQuota,
            "Google stated the project, so the credential is what is spent"
        );
    }

    /// Provider- and model-scoped throttling must keep its existing fallthrough: the
    /// next candidate may genuinely be served by a different pool.
    #[test]
    fn provider_pool_throttling_still_falls_through() {
        let error = rate_limited(
            "google/gemma-4-26b-a4b-it:free",
            Some("upstream_provider_shared_pool"),
        );
        assert!(
            fallback_reason(&error).is_some(),
            "a provider-pool 429 must still permit the next candidate"
        );
        assert_eq!(failure_class(&error), FailureClass::RateLimited);
        assert!(failure_class(&error).allows_cross_route());
    }

    /// A bare 429 carries no account-wide evidence, so it must not be promoted to
    /// one merely because the status matches.
    #[test]
    fn a_429_without_the_account_marker_stays_a_rate_limit() {
        for source in [None, Some("something_else")] {
            let error = rate_limited("some/model:free", source);
            assert_eq!(
                failure_class(&error),
                FailureClass::RateLimited,
                "{source:?}"
            );
            assert!(fallback_reason(&error).is_some(), "{source:?}");
        }
    }

    /// The marker only counts on a 429. A 500 that happens to mention it is not a
    /// quota signal.
    #[test]
    fn the_account_marker_only_counts_on_429() {
        let body = serde_json::json!({
            "error": {"code": 500, "metadata": {"limit_source": "openrouter_free_tier_daily"}}
        });
        let error = LibsyError::client_call(
            "some/model:free",
            LlmClientError::UpstreamHttp {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: body.to_string(),
                retry_after_secs: None,
            },
        );
        assert_eq!(failure_class(&error), FailureClass::Server);
        assert!(fallback_reason(&error).is_some());
    }

    /// OpenRouter masks a permanent authentication failure behind `server_error`.
    ///
    /// Its documented contract is that the Responses API's `error.code` is a reduced
    /// mapping and only the sibling top-level `error_type` carries the real cause. A
    /// status-only classifier calls this transient and sends the request to another
    /// candidate, spending a second credential to re-learn that the first one is
    /// rejected. The control is the third case: a genuine 5xx carries no `error_type`
    /// and must keep its transient classification.
    #[test]
    fn a_masked_authentication_5xx_is_permanent_but_a_bare_5xx_is_not() {
        let masked = |body: &str| {
            LibsyError::client_call(
                "some/model",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    body: body.to_string(),
                    retry_after_secs: None,
                },
            )
        };

        let auth = masked(
            r#"{"status":"failed","error":{"code":"server_error","message":"Invalid credentials"},"error_type":"authentication"}"#,
        );
        assert_eq!(failure_class(&auth), FailureClass::Auth);
        assert!(
            !failure_class(&auth).allows_cross_route(),
            "a rejected credential must not be retried on another route"
        );

        let permission =
            masked(r#"{"error":{"code":"server_error"},"error_type":"permission_denied"}"#);
        assert_eq!(failure_class(&permission), FailureClass::Auth);

        let payment =
            masked(r#"{"error":{"code":"server_error"},"error_type":"payment_required"}"#);
        assert_eq!(failure_class(&payment), FailureClass::AccountQuota);
        assert!(failure_class(&payment).is_account_quota());

        // A genuine infrastructure failure states nothing and stays transient.
        let bare = masked(r#"{"error":{"code":"server_error","message":"Provider overloaded"}}"#);
        assert_eq!(failure_class(&bare), FailureClass::Server);
        assert!(failure_class(&bare).allows_cross_route());

        // An unrecognized type must not be guessed into a permanent class.
        let unknown = masked(r#"{"error":{"code":"server_error"},"error_type":"unmapped"}"#);
        assert_eq!(failure_class(&unknown), FailureClass::Server);
    }

    /// The free-tier daily cap names its scope. The block it produces covers only
    /// `:free` slugs on the credential that reported it: a paid slug on that same
    /// credential draws on the account balance, not this allowance.
    #[test]
    fn the_free_tier_cap_blocks_only_free_slugs_on_its_own_credential() {
        let error = rate_limited(
            "dots-studio/dots-3-note-preview:free",
            Some("openrouter_free_tier_daily"),
        );
        let (kind, slug) = credential_block(&error).expect("the cap carries a credential block");
        assert_eq!(kind, CredentialBlockKind::FreeQuota);
        let block = super::CredentialBlock {
            credential: "openrouter_stephen".to_string(),
            kind,
            target: slug,
        };
        assert!(
            block.blocks("openrouter_stephen", "recursive/flint-v1.0:free"),
            "a free slug on the same credential is blocked"
        );
        assert!(
            !block.blocks("openrouter_stephen", "z-ai/glm-5.3-flash"),
            "a paid slug on the same credential is NOT blocked by the free cap"
        );
        assert!(
            !block.blocks("htpc", "Qwen3.5-9B-MTP"),
            "a different credential is untouched by this block"
        );
    }

    /// A quota the error body does not scope to free slugs is treated as covering the
    /// whole credential: the conservative reading, because the error left the scope
    /// unnamed. A 402 (exhausted balance) is such a quota; a 403 WITH a budget marker
    /// is another.
    #[test]
    fn an_unscoped_quota_covers_the_whole_credential() {
        let payment = LibsyError::client_call(
            "vendor/any-model",
            LlmClientError::UpstreamHttp {
                status: StatusCode::PAYMENT_REQUIRED,
                body: json!({"error": {"message": "Insufficient credits", "code": 402}})
                    .to_string(),
                retry_after_secs: None,
            },
        );
        let (kind, slug) = credential_block(&payment).expect("402 carries a credential block");
        assert_eq!(kind, CredentialBlockKind::WholeQuota);
        let block = super::CredentialBlock {
            credential: "openrouter_stephen".to_string(),
            kind,
            target: slug,
        };
        assert!(
            block.blocks("openrouter_stephen", "z-ai/glm-5.3-flash"),
            "an exhausted balance blocks paid slugs on the same credential"
        );
        assert!(!block.blocks("htpc", "Qwen3.5-9B-MTP"));

        let budgeted = LibsyError::client_call(
            "vendor/any-model",
            LlmClientError::UpstreamHttp {
                status: StatusCode::FORBIDDEN,
                body: json!({
                    "error": {"message": "budget limit", "code": 403,
                              "metadata": {"limit_source": "credits"}}
                })
                .to_string(),
                retry_after_secs: None,
            },
        );
        let (kind, _) = credential_block(&budgeted).expect("budget 403 carries a block");
        assert_eq!(kind, CredentialBlockKind::WholeQuota);
    }

    /// A bare 401 rejects the credential itself. It blocks every slug on that
    /// credential, and nothing on another credential.
    #[test]
    fn a_bare_401_blocks_the_whole_credential() {
        let error = LibsyError::client_call(
            "dots-studio/dots-3-note-preview:free",
            LlmClientError::UpstreamHttp {
                status: StatusCode::UNAUTHORIZED,
                body: json!({"error": {"message": "No auth credentials found"}}).to_string(),
                retry_after_secs: None,
            },
        );
        let (kind, slug) = credential_block(&error).expect("the 401 carries a credential block");
        assert_eq!(kind, CredentialBlockKind::Unauthorized);
        let block = super::CredentialBlock {
            credential: "openrouter_stephen".to_string(),
            kind,
            target: slug,
        };
        assert!(
            block.blocks("openrouter_stephen", "z-ai/glm-5.3-flash"),
            "the whole credential is rejected, paid slugs included"
        );
        assert!(!block.blocks("htpc", "Qwen3.5-9B-MTP"));
        // A 401 remains an auth failure to the classifier: terminal, NOT crossable.
        assert_eq!(failure_class(&error), FailureClass::Auth);
        assert!(!failure_class(&error).allows_cross_route());
    }

    /// Failures that say nothing about any credential produce no block: a per-model
    /// 429, a policy refusal, a 403 guardrail, a transport drop or a plain request
    /// error must not condemn the credential that served them.
    #[test]
    fn ordinary_failures_do_not_condemn_the_credential() {
        let cases: Vec<LibsyError> = vec![
            rate_limited("vendor/one:free", Some("upstream_provider_shared_pool")),
            rate_limited("vendor/one:free", None),
            LibsyError::client_call(
                "vendor/one:free",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::FORBIDDEN,
                    body: json!({"error": {"message": "moderation"}}).to_string(),
                    retry_after_secs: None,
                },
            ),
            LibsyError::client_call(
                "vendor/one:free",
                LlmClientError::UpstreamHttp {
                    status: StatusCode::BAD_REQUEST,
                    body: json!({"error": {"message": "bad"}}).to_string(),
                    retry_after_secs: None,
                },
            ),
            LibsyError::client_call(
                "vendor/one:free",
                LlmClientError::Transport {
                    source: std::io::Error::new(std::io::ErrorKind::TimedOut, "drop").into(),
                },
            ),
        ];
        for error in cases {
            assert!(
                credential_block(&error).is_none(),
                "{error:?} must not produce a credential block"
            );
        }
    }

    /// The tariff is a declaration read, not a slug guess: three inputs, three answers, and
    /// only one of them is free.
    ///
    /// Pinned because the two mistakes are both plausible and both costly. Treating an
    /// undeclared target as free spends a request nobody budgeted; treating a declared-free
    /// target as paid silently removes the cheapest candidate from every pool.
    #[test]
    fn a_tariff_is_read_from_the_declaration_and_unknown_is_not_free() {
        assert_eq!(Tariff::from_declaration(Some(true)), Tariff::Free);
        assert_eq!(Tariff::from_declaration(Some(false)), Tariff::Metered);
        assert_eq!(Tariff::from_declaration(None), Tariff::Unknown);

        assert!(Tariff::Free.is_free());
        assert!(!Tariff::Metered.is_free());
        assert!(
            !Tariff::Unknown.is_free(),
            "an undeclared tariff is not evidence of free entitlement"
        );

        // The default is the conservative answer, so a target built before the field
        // existed cannot become free by omission.
        assert_eq!(Tariff::default(), Tariff::Unknown);
        assert!(!Tariff::default().is_free());

        assert_eq!(Tariff::Free.as_str(), "free");
        assert_eq!(Tariff::Metered.as_str(), "paid");
        assert_eq!(Tariff::Unknown.as_str(), "unknown");

        // Ordering is the selection contract: a paid candidate never precedes an eligible
        // free one, and an unknown one ranks with the paid, never with the free.
        assert!(Tariff::Free < Tariff::Unknown);
        assert!(Tariff::Free < Tariff::Metered);
    }

    /// The two questions the tariff answers are different, and each has its own direction of
    /// error. Pinned together because collapsing them is the mistake a single boolean made:
    /// the economic question must never call an undeclared target free, and the allowance
    /// question must never call a provider-free-scoped target metered - the second is what
    /// once spent a guaranteed-rejected call per request on a free-only child.
    #[test]
    fn the_allowance_question_falls_back_to_provider_scope_but_the_cost_question_does_not() {
        // Declared answers are direct, and a declaration overrides the slug both ways.
        assert!(Tariff::Free.draws_on_free_allowance("vendor/paid-slug"));
        assert!(!Tariff::Metered.draws_on_free_allowance("vendor/model:free"));

        // Undeclared falls back to the provider's own allowance scoping.
        assert!(Tariff::Unknown.draws_on_free_allowance("vendor/model:free"));
        assert!(Tariff::Unknown.draws_on_free_allowance("openrouter/free"));
        assert!(!Tariff::Unknown.draws_on_free_allowance("vendor/paid-slug"));

        // The cost question stays strict for the same inputs: nothing undeclared is free.
        assert!(!Tariff::Unknown.is_free());
        assert!(!Tariff::Unknown.is_free());
    }

    /// A Google model has no `:free` suffix and can still be free by entitlement, while an
    /// OpenRouter slug carries the suffix. The two questions stay separate on purpose.
    #[test]
    fn free_entitlement_is_not_the_openrouter_slug_convention() {
        assert!(is_free_scope("vendor/model:free"));
        assert!(is_free_scope("openrouter/free"));
        assert!(!is_free_scope("gemini-3.5-flash-lite"));
        assert!(!is_free_scope("gemma-4-26b-a4b-it"));

        // The declaration is what decides, and it decides the same way regardless of slug.
        assert!(Tariff::from_declaration(Some(true)).is_free());
        assert!(
            !Tariff::from_declaration(None).is_free(),
            "a slug without a declaration is still not a free claim"
        );
    }
}
