// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical-call admission for capability surfaces, and the vocabulary they refuse in.
//!
//! Every capability wire spends provider calls, and every one of them must reserve before it
//! sends. That admission lives here, once, so nine surfaces cannot drift into nine slightly
//! different ideas of when a call is paid for.
//!
//! The error renderers live here for the same reason. Admission refuses, so admission is the
//! primary producer of these responses; a serving module that renders its own copy of the same
//! four helpers is how one refusal ends up with two body shapes and a caller can no longer
//! tell which module answered. Every surface imports these rather than defining a fifth.
//!
//! Ported from the fork's `capability_surfaces.rs`, where the reservation path had already
//! been proven against the live Google lanes. The change for the native tree is that the
//! budget is **already attached** to the target at resolution, so this module needs no
//! governor and no quota directory: it reads `CapabilityTarget::budget` and nothing else.
//!
//! ## Why the order is minute-then-day
//!
//! The minute ticket is taken first because it is the only one that can be released. A daily
//! reservation is the provider's own countable unit, written before the call; releasing it
//! would be inventing a refund the provider does not give. So a path that takes a minute
//! ticket and is then refused by the daily counter releases the minute ticket and returns -
//! and a path that has been charged a day never pretends otherwise.

use std::time::Duration;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use switchyard_llm_client::{PacingError, PacingTicket, ReserveError};
use switchyard_runner::capability::{CapabilityTarget, ResolvedCapability};

/// Shaped OpenAI-style, like every other error these surfaces return.
///
/// This is the ONE error renderer for capability surfaces. Admission refuses, the serving
/// modules render, and both go through this function: three copies of six lines is how the
/// same refusal ends up with two different shapes, and a caller cannot tell which module
/// answered it.
pub(crate) fn error_body(status: StatusCode, message: String, kind: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind}})),
    )
        .into_response()
}

/// A caller mistake: the request does not satisfy the capability's declared contract.
///
/// `invalid_request_error` rather than a per-check type, because these are all the same
/// answer to the caller: this request is not legal here, and the message says which limit it
/// broke. A caller distinguishes them by the message and the status, not by a type string
/// that no client library reads.
pub(crate) fn contract_error(status: StatusCode, message: String) -> Response {
    error_body(status, message, "invalid_request_error")
}

/// The engine answered, but not with the contract the capability advertises.
///
/// A 502 rather than a 400: nothing about the caller's request was wrong. The capability
/// promised a shape and the engine did not deliver it, which is a deployment fault.
pub(crate) fn upstream_contract_error(capability: &ResolvedCapability, reason: &str) -> Response {
    error_body(
        StatusCode::BAD_GATEWAY,
        format!(
            "capability {} upstream contract mismatch: {reason}",
            capability.id
        ),
        "upstream_contract_error",
    )
}

/// One engine's own failure, on a batch whose inputs are sent one at a time.
///
/// The engine's status travels back unchanged - a 429 stays a 429 - because the caller's next
/// action depends on it. The input index is OURS: the engine cannot report it, because a
/// fan-out sends it one content per request.
pub(crate) fn upstream_error(
    capability: &ResolvedCapability,
    index: usize,
    status: StatusCode,
    body: &[u8],
) -> Response {
    error_body(
        status,
        format!(
            "capability {} input[{index}] failed: {}",
            capability.id,
            String::from_utf8_lossy(body)
        ),
        "upstream_error",
    )
}

/// Whole seconds to advertise in `Retry-After`, never zero.
///
/// Two corrections live here, and both are needed for the header to do its job:
///
/// * **Rounded up, not truncated.** `Duration::as_secs` floors, so a 400 ms throttle would
///   advertise `0` and every client would retry immediately - the retry storm the header
///   exists to prevent. A caller told "1" waits 1 s, which is at worst 600 ms late.
/// * **Floored at 1.** A throttle can report an interval below one millisecond when the
///   window has almost expired. `0` is not a legal instruction to wait and some clients read
///   it as "no delay".
fn retry_after_seconds(wait: Duration) -> u64 {
    let millis = wait.as_millis();
    let seconds = millis.div_ceil(1000).max(1);
    u64::try_from(seconds).unwrap_or(u64::MAX)
}

/// The same body with a `retry-after` the caller can act on.
///
/// A throttle that does not say when it clears makes every client poll, which spends the
/// window it is waiting for. The fork's own measurement: a retry-after turned an immediate
/// retry storm into one waiting client.
fn error_body_with_retry_after(
    status: StatusCode,
    message: String,
    kind: &str,
    retry_after_seconds: u64,
) -> Response {
    (
        status,
        [(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_str(&retry_after_seconds.to_string())
                .unwrap_or_else(|_| axum::http::HeaderValue::from_static("1")),
        )],
        Json(json!({"error": {"message": message, "type": kind}})),
    )
        .into_response()
}

/// Reservations one physical call holds.
///
/// `None` means this capability declared no budget at all - an unbounded lane, which is a
/// legal declaration, not a silent failure.
pub(crate) type Ticket = Option<PacingTicket>;

/// Reserves one physical call against a capability target's attached budgets.
///
/// `input_index` and `input_bytes` are only used to name the offending input in a refusal: a
/// caller with a batch of sixteen needs to know which one will not fit, and the engine cannot
/// tell it, because the refusal happens before the engine is contacted.
///
/// `input_bytes` is the reservation's size on the token axis. For text this is sound because
/// a token's surface form is at least one byte, so bytes bound tokens from above. It is NOT
/// sound for audio, image or streaming payloads, whose token cost is not proportional to
/// bytes; those surfaces derive their own estimate and call
/// [`reserve_physical_call_for`] instead. Do not route a media surface through this function
/// on the assumption that it is close enough.
pub(crate) fn reserve_physical_call(
    capability: &ResolvedCapability,
    target: &CapabilityTarget,
    input_index: usize,
    input_bytes: u64,
) -> Result<Ticket, Box<Response>> {
    reserve_physical_call_for(capability, target, input_index, input_bytes)
}

/// Reserves one physical call with a caller-derived token estimate.
///
/// The wrapper exists so there is one reservation path (minute window, then daily counter)
/// rather than two that could drift: a surface that weighs an image by its own declared
/// bounds, or a session that knows its audio duration, calls this instead of pretending its
/// byte count is a token count.
pub(crate) fn reserve_physical_call_for(
    capability: &ResolvedCapability,
    target: &CapabilityTarget,
    input_index: usize,
    estimated_tokens: u64,
) -> Result<Ticket, Box<Response>> {
    let Some(budget) = &target.budget else {
        return Ok(None);
    };

    // Minute window first: it is the only reservation that can be given back.
    let ticket = match &budget.pacing {
        None => None,
        Some(pacing) => match pacing.reserve(estimated_tokens) {
            Ok(ticket) => ticket,
            Err(PacingError::Throttled(throttled)) => {
                // One computed value for both the message and the header: a body that says
                // "about 0s" beside a `Retry-After: 1` is a caller-visible contradiction.
                let wait = retry_after_seconds(throttled.retry_after);
                return Err(Box::new(error_body_with_retry_after(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!(
                        "per-minute {} budget for capability {} ({}) is full; it clears in \
                         about {wait}s",
                        throttled.scope.as_str(),
                        capability.id,
                        target.model,
                    ),
                    "minute_allowance_throttled",
                    wait,
                )));
            }
            Err(PacingError::ExceedsWindow {
                needed,
                limit,
                margin_permille,
            }) => {
                return Err(Box::new(error_body(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!(
                        "input[{input_index}] reserves {needed} tokens for capability {} at a \
                         {margin_permille}/1000 admission margin, which is more than its \
                         {limit}-token per-minute input budget; waiting will not help",
                        capability.id
                    ),
                    "input_exceeds_minute_window",
                )));
            }
        },
    };

    if let Some(allowance) = &budget.allowance {
        // Every daily refusal below gives the minute ticket back first. Leaving it held would
        // charge the window for a call that never happened, and on a small window (three
        // requests per minute for the speech lanes) one refusal would be a third of a minute.
        let release = |ticket: &Option<PacingTicket>| {
            if let Some(pacing) = &budget.pacing
                && let Some(ticket) = ticket
            {
                pacing.release(ticket);
            }
        };
        match allowance.try_reserve() {
            Ok(()) => {}
            Err(ReserveError::Exhausted) => {
                release(&ticket);
                return Err(Box::new(error_body(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!(
                        "daily request allowance for capability {} ({}) is spent ({} per \
                         provider day); it resets at the next provider day",
                        capability.id,
                        target.model,
                        allowance.limit()
                    ),
                    "daily_allowance_exhausted",
                )));
            }
            Err(ReserveError::ProviderExhausted { limit }) => {
                release(&ticket);
                return Err(Box::new(error_body(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!(
                        "the provider reports the account allowance for capability {} ({}) is \
                         spent ({limit} per provider day); a local budget with room cannot \
                         reopen it, and it clears at the provider's own day boundary",
                        capability.id, target.model
                    ),
                    "provider_allowance_exhausted",
                )));
            }
            // A ledger that cannot be read or written is not an exhausted one, but it is not
            // a permission to send either: an uncounted call is the cap nobody enforces.
            //
            // Two arms rather than one or-pattern: `Unusable` carries an owned `String` and
            // `ObservationRejected` a `&'static str`, and an or-pattern requires both
            // bindings to have one type. They are kept separate so the reason string keeps
            // the type its producer gave it instead of being boxed to fit a pattern.
            Err(ReserveError::Unusable(reason)) => {
                release(&ticket);
                return Err(Box::new(error_body(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "daily request allowance for capability {} cannot be accounted: {reason}",
                        capability.id
                    ),
                    "daily_allowance_unavailable",
                )));
            }
            Err(ReserveError::ObservationRejected { reason }) => {
                release(&ticket);
                return Err(Box::new(error_body(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "daily request allowance for capability {} cannot be accounted: {reason}",
                        capability.id
                    ),
                    "daily_allowance_unavailable",
                )));
            }
        }
    }
    Ok(ticket)
}

/// Releases a minute slot for a call that never reached the provider.
///
/// Only for calls that provably did not dispatch: a transport error before the request was
/// sent, or a failure detected before the send. A call that failed *after* dispatch is not
/// refunded - the provider may have counted it, and guessing otherwise would make the local
/// ledger disagree with the bill.
pub(crate) fn release_physical_call(
    target: &CapabilityTarget,
    ticket: &Option<PacingTicket>,
) {
    if let (Some(budget), Some(ticket)) = (&target.budget, ticket)
        && let Some(pacing) = &budget.pacing
    {
        pacing.release(ticket);
    }
}

/// Whether a transport failure positively establishes that the request never dispatched.
///
/// This is the only condition under which a reservation may be refunded. A transport error
/// is **not** by itself proof of non-dispatch: a connect timeout, a TLS handshake timeout, a
/// write that stalls after the request head was accepted, or a connection dropped while
/// waiting for the response can all leave the provider having received and counted the call.
/// Refunding those would make the local ledger understate the bill, which is the one
/// direction that hides spend.
///
/// **`is_connect()` is the discriminator, and it deliberately includes a connect timeout.**
/// A connect timeout means the TCP handshake never completed, so no HTTP request bytes were
/// transmitted and the provider cannot have received the call. `reqwest` reports that case
/// as `is_connect() && is_timeout()`, which is why the test is `is_connect()` alone and not
/// "connect and not timeout" — the latter would silently start charging for calls that
/// provably never left. `libsy_llm_client::client` already draws the same line, checking
/// connect before timeout for exactly this reason.
///
/// Everything else is treated as possibly-dispatched and **not** refunded:
/// - a timeout while awaiting the response (the request was sent; the provider may have
///   processed and billed it before we gave up waiting);
/// - `is_body()`, which can fire while a request body is streaming, i.e. after the head was
///   already sent;
/// - `is_decode()`, `is_redirect()`, and `is_request()`, which all imply bytes moved.
///
/// A builder error cannot reach here, because the builder is constructed before the
/// reservation; it is accepted anyway so the function is total rather than relying on
/// call-site ordering it does not enforce.
pub(crate) fn did_not_dispatch(error: &reqwest::Error) -> bool {
    error.is_connect() || error.is_builder()
}

/// Releases a reservation only when non-dispatch is positively established.
///
/// Returns whether the reservation was refunded, so a caller can state the outcome in its
/// error response rather than implying a refund that did not happen.
pub(crate) fn release_if_not_dispatched(
    target: &CapabilityTarget,
    ticket: &Option<PacingTicket>,
    error: &reqwest::Error,
) -> bool {
    if did_not_dispatch(error) {
        release_physical_call(target, ticket);
        true
    } else {
        false
    }
}

/// Charges a dispatched call with the provider's own input-token count.
///
/// Only called when the provider actually reports the number. A surface that cannot read it
/// leaves the reservation at its estimate rather than inventing an observation: a fabricated
/// reading is worse than a conservative estimate, because it looks like evidence.
pub(crate) fn reconcile_physical_call(
    target: &CapabilityTarget,
    ticket: &Option<PacingTicket>,
    actual_tokens: u64,
) {
    if let (Some(budget), Some(ticket)) = (&target.budget, ticket)
        && let Some(pacing) = &budget.pacing
    {
        pacing.reconcile(ticket, actual_tokens);
    }
}
