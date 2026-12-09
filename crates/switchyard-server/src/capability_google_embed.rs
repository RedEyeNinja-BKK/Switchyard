// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two Google embedding wires.
//!
//! Ported from the fork's `capability_surfaces.rs`, where both had been qualified against the
//! live API on 2026-11-22 (four authenticated calls per lane). What changed for the native
//! tree: the budget is attached to the target at resolution, so admission reads
//! `target.budget` and needs no governor or quota directory here.
//!
//! ## Why these are separate functions and not one with a flag
//!
//! `:embedContent` against `gemini-embedding-001` and against `gemini-embedding-2` share a
//! path but not a contract. 001 has a fixed 3,072 width and takes a `task_type` field; 002
//! takes the width as a request field (`output_dimensionality`) and has no `task_type` at all,
//! so a task travels as text in front of the input - which means it counts toward the input
//! limit, which means the byte bound must include it. Folding those into one function with a
//! flag produces code where every limit check has to ask which dialect it is in, and the
//! answer is exactly where it would be forgotten.
//!
//! ## Byte bounds, and what they are not
//!
//! The bound here is `text.len() >= max_input_tokens` refused, because a token's surface form
//! is at least one byte and there is no local tokenizer for these models. That is sound for
//! text. It is NOT sound for audio, image or streaming payloads, whose token cost is not
//! proportional to bytes - those surfaces derive their own estimates from their own declared
//! modality bounds and must not be routed through this reasoning.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use switchyard_llm_client::reported_input_tokens;
use switchyard_runner::capability::{
    CapabilityTarget, GEMINI_EMBEDDING_V2_MAX_DIMENSIONS, GEMINI_EMBEDDING_V2_MIN_DIMENSIONS,
    ResolvedCapability,
};

use crate::ServerState;
use crate::capability_admission::{
    contract_error, reconcile_physical_call, release_if_not_dispatched, reserve_physical_call,
    upstream_contract_error, upstream_error,
};
use crate::capability_surfaces::verified_headers;

/// Verifies the norm the contract declares, when it declares one.
///
/// A width is not a value space: `f32` vectors of the right length that are not normalised
/// will not compare with anything in an index built from normalised ones, and the caller has
/// no way to tell. Only L2 is verifiable here; a declaration of anything else is refused at
/// load, so reaching that branch means the schema let something through.
fn check_declared_normalization(
    capability: &ResolvedCapability,
    values: &[f64],
) -> Result<(), &'static str> {
    let Some(declared) = capability.normalization.as_deref() else {
        return Ok(());
    };
    if !declared.eq_ignore_ascii_case("l2") {
        return Err("declared normalization is not one this surface can verify");
    }
    let sum_of_squares: f64 = values.iter().map(|value| value * value).sum();
    let norm = sum_of_squares.sqrt();
    // Only length matters, so a generous tolerance still separates a unit vector from an
    // unnormalised one of real width.
    if (norm - 1.0).abs() > 1e-2 {
        return Err("embedding is not L2-normalised as its contract declares");
    }
    Ok(())
}

/// Reads `embedding.values` out of a `:embedContent` response and checks it against the
/// contract this capability advertises.
///
/// Returning the values only after width, finiteness and normalisation checks is what makes
/// the contract header honest.
fn checked_values(
    capability: &ResolvedCapability,
    width: u32,
    value: &Value,
) -> Result<Vec<Value>, &'static str> {
    let Some(values) = value["embedding"]["values"].as_array() else {
        return Err("embedding.values missing");
    };
    if values.len() != width as usize {
        return Err("embedding dimension mismatch");
    }
    let mut numbers = Vec::with_capacity(values.len());
    for entry in values {
        let Some(number) = entry.as_f64() else {
            return Err("embedding value is not a number");
        };
        if !number.is_finite() {
            return Err("embedding value is not finite");
        }
        numbers.push(number);
    }
    check_declared_normalization(capability, &numbers)?;
    Ok(values.clone())
}

/// Embeds a batch through Google's single-content `:embedContent` endpoint.
///
/// Google has no bulk form on this wire, so the caller's batch is a bounded fan-out of one
/// call per input. The caller still sends and receives one OpenAI-shaped batch: `index` is
/// where the difference must not leak.
///
/// A failed input fails the whole batch. Returning the vectors that succeeded would hand back
/// a shorter result set whose indices no longer line up with the caller's inputs - worse than
/// an error, because it looks like an answer.
pub(crate) async fn google_embed_content(
    state: &ServerState,
    capability: &ResolvedCapability,
    target: &CapabilityTarget,
    input: &[String],
) -> Response {
    // ---- everything that can be known before spending anything ----
    for (index, text) in input.iter().enumerate() {
        if text.is_empty() {
            return contract_error(StatusCode::BAD_REQUEST, format!("input[{index}] is empty"));
        }
        if let Some(limit) = capability.max_input_tokens
            && text.len() > limit as usize
        {
            return contract_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "input[{index}] is {} bytes but capability {} accepts at most {limit} (its \
                     input-token limit)",
                    text.len(),
                    capability.id
                ),
            );
        }
    }
    let Some(width) = capability.dimensions else {
        return upstream_contract_error(capability, "dimensions undeclared");
    };
    let client = match state.capability_http_for(target.timeout_seconds) {
        Ok(client) => client,
        Err(message) => return contract_error(StatusCode::BAD_GATEWAY, message),
    };
    let credential = match &target.api_key_env {
        None => None,
        Some(variable) => match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            _ => {
                return upstream_contract_error(
                    capability,
                    &format!("credential unavailable for engine {}", target.client),
                );
            }
        },
    };

    let mut vectors = Vec::with_capacity(input.len());
    for (index, text) in input.iter().enumerate() {
        let payload = json!({
            "model": format!("models/{}", target.model),
            "content": {"parts": [{"text": text}]},
        });

        // One charge per PHYSICAL call, before it is made. A fan-out of N inputs is N provider
        // requests and spends N of the day's allowance, because that is what the provider
        // counts. Reserving once per caller batch would undercount by the batch width.
        let ticket = match reserve_physical_call(capability, target, index, text.len() as u64) {
            Ok(ticket) => ticket,
            Err(refusal) => return *refusal,
        };

        let mut builder = client.post(&target.url).json(&payload);
        if let Some(credential) = &credential {
            // Google reads its key from this header. A bearer token here is an authentication
            // failure that presents as a bad credential, which is why it is not `bearer_auth`.
            builder = builder.header("x-goog-api-key", credential);
        }
        let response = match builder.send().await {
            Ok(response) => response,
            Err(error) => {
                // Transport failure is not proof of non-dispatch: refund only when the
                // failure establishes the request never left, and say which happened.
                let refunded = release_if_not_dispatched(target, &ticket, &error);
                return contract_error(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "capability {} is unreachable: {error} (reservation {})",
                        capability.id,
                        if refunded { "released: never dispatched" } else { "retained: dispatch possible" }
                    ),
                );
            }
        };
        let status =
            StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(error) => {
                // The delivery did not complete. No refund: the call was dispatched, and the
                // provider may have charged it.
                return contract_error(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "capability {} upstream body could not be read: {error}",
                        capability.id
                    ),
                );
            }
        };
        if !status.is_success() {
            return upstream_error(capability, index, status, &body);
        }
        let Ok(value) = serde_json::from_slice::<Value>(&body) else {
            return upstream_contract_error(capability, "upstream returned non-JSON success");
        };
        let values = match checked_values(capability, width, &value) {
            Ok(values) => values,
            Err(reason) => return upstream_contract_error(capability, reason),
        };
        // The provider reports how many tokens it actually counted, when it reports at all.
        // Charging the window with that number instead of our byte estimate narrows the pad
        // for the rest of the minute. If it is absent the reservation stands as made - an
        // invented reading would be worse than a conservative estimate, because it looks like
        // evidence.
        if let Some(reported) = reported_input_tokens(&value) {
            reconcile_physical_call(target, &ticket, reported);
        }
        vectors.push(Value::Array(values));
    }

    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    let body = json!({"object": "list", "model": capability.model, "data": data});
    (
        StatusCode::OK,
        verified_headers(capability),
        Json(body),
    )
        .into_response()
}

/// Embeds a batch through `gemini-embedding-2`'s `:embedContent` codec.
///
/// Same caller contract as every other embedding surface - one OpenAI-shaped batch in, one out
/// in input order - over a different wire: the width is a request field, and a task travels as
/// text in front of the input rather than as a `task_type` field.
///
/// Text only. This codec sends `content.parts[].text` and nothing else, so a deployment that
/// exposes it must not be read as accepting images, audio, video or PDF through it.
pub(crate) async fn google_embed_content_v2(
    state: &ServerState,
    capability: &ResolvedCapability,
    target: &CapabilityTarget,
    input: &[String],
) -> Response {
    let Some(dimensions) = capability.dimensions else {
        // Unreachable for a validated deployment; a surface that guessed a width would be
        // promising vectors it cannot check.
        return upstream_contract_error(capability, "dimensions undeclared");
    };
    if !(GEMINI_EMBEDDING_V2_MIN_DIMENSIONS..=GEMINI_EMBEDDING_V2_MAX_DIMENSIONS)
        .contains(&dimensions)
    {
        return upstream_contract_error(capability, "declared dimensions outside the model range");
    }
    let prefix = capability.task_prefix.as_deref().unwrap_or("");
    for (index, text) in input.iter().enumerate() {
        if text.is_empty() {
            return contract_error(StatusCode::BAD_REQUEST, format!("input[{index}] is empty"));
        }
        // The prefix is sent with the text, so it counts toward the input limit. Bounding
        // bytes bounds tokens from above, so text that fits cannot exceed the limit.
        let sent_bytes = prefix.len() + text.len();
        if let Some(limit) = capability.max_input_tokens
            && sent_bytes > limit as usize
        {
            return contract_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "input[{index}] is {sent_bytes} bytes including its task prefix but \
                     capability {} accepts at most {limit} (its input-token limit)",
                    capability.id
                ),
            );
        }
    }
    let client = match state.capability_http_for(target.timeout_seconds) {
        Ok(client) => client,
        Err(message) => return contract_error(StatusCode::BAD_GATEWAY, message),
    };
    let credential = match &target.api_key_env {
        None => None,
        Some(variable) => match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            _ => {
                return upstream_contract_error(
                    capability,
                    &format!("credential unavailable for engine {}", target.client),
                );
            }
        },
    };

    let mut vectors = Vec::with_capacity(input.len());
    for (index, text) in input.iter().enumerate() {
        let sent = format!("{prefix}{text}");
        let payload = json!({
            "model": format!("models/{}", target.model),
            "content": {"parts": [{"text": sent}]},
            "output_dimensionality": dimensions,
        });
        let ticket = match reserve_physical_call(capability, target, index, sent.len() as u64) {
            Ok(ticket) => ticket,
            Err(refusal) => return *refusal,
        };
        let mut builder = client.post(&target.url).json(&payload);
        if let Some(credential) = &credential {
            builder = builder.header("x-goog-api-key", credential);
        }
        let response = match builder.send().await {
            Ok(response) => response,
            Err(error) => {
                // Transport failure is not proof of non-dispatch: refund only when the
                // failure establishes the request never left, and say which happened.
                let refunded = release_if_not_dispatched(target, &ticket, &error);
                return contract_error(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "capability {} is unreachable: {error} (reservation {})",
                        capability.id,
                        if refunded { "released: never dispatched" } else { "retained: dispatch possible" }
                    ),
                );
            }
        };
        let status =
            StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(error) => {
                return contract_error(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "capability {} upstream body could not be read: {error}",
                        capability.id
                    ),
                );
            }
        };
        if !status.is_success() {
            return upstream_error(capability, index, status, &body);
        }
        let Ok(value) = serde_json::from_slice::<Value>(&body) else {
            return upstream_contract_error(capability, "upstream returned non-JSON success");
        };
        let values = match checked_values(capability, dimensions, &value) {
            Ok(values) => values,
            Err(reason) => return upstream_contract_error(capability, reason),
        };
        if let Some(reported) = reported_input_tokens(&value) {
            reconcile_physical_call(target, &ticket, reported);
        }
        vectors.push(Value::Array(values));
    }

    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    let body = json!({"object": "list", "model": capability.model, "data": data});
    (
        StatusCode::OK,
        verified_headers(capability),
        Json(body),
    )
        .into_response()
}
