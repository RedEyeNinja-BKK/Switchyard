// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered translation with diagnostic metrics and logs.

use std::sync::LazyLock;

use serde_json::Value;
use switchyard_protocol::{AggLlmResponse, LlmRequest, ProviderExtensions};
use switchyard_translation::{
    Result, TargetCapabilities, TranslationEngine, TranslationPolicy, WireFormat,
};

use crate::metrics;

static ENGINE: LazyLock<TranslationEngine> = LazyLock::new(TranslationEngine::default);
static POLICY: LazyLock<TranslationPolicy> = LazyLock::new(TranslationPolicy::default);

/// The translation policy one backend declares.
///
/// Assembled here rather than at each encode site because these are per-wire properties of a
/// backend: a decode or encode path that assumed the default would silently drop the
/// continuation state the wire requires, and the resulting refusal would read as a provider
/// fault rather than as a missing declaration.
pub fn policy_for(tool_signature_placeholder: Option<&str>) -> TranslationPolicy {
    TranslationPolicy {
        target_capabilities: TargetCapabilities {
            tool_signature_placeholder: tool_signature_placeholder.map(str::to_owned),
            ..TargetCapabilities::default()
        },
        ..TranslationPolicy::default()
    }
}

pub fn encode_request(request: &LlmRequest, format: WireFormat) -> Result<Value> {
    encode_request_with_policy(request, format, &POLICY)
}

/// Encodes a request under a backend's own declaration.
pub fn encode_request_with_policy(
    request: &LlmRequest,
    format: WireFormat,
    policy: &TranslationPolicy,
) -> Result<Value> {
    let encoded = ENGINE.encode_request(format, request, policy)?;
    metrics::record_translation_diagnostics(&encoded.diagnostics, "request_encode", format);
    Ok(encoded.body)
}

pub fn decode_response(body: &Value, format: WireFormat) -> Result<AggLlmResponse> {
    let decoded = ENGINE.decode_response(format, body, &POLICY)?;
    metrics::record_translation_diagnostics(&decoded.diagnostics, "response_decode", format);
    Ok(decoded.response)
}

pub fn decode_request(body: &Value, format: WireFormat) -> Result<LlmRequest> {
    let decoded = ENGINE.decode_request(format, body, &POLICY)?;
    metrics::record_translation_diagnostics(&decoded.diagnostics, "request_decode", format);
    Ok(decoded.request)
}

/// Encodes a response and sets `model` to `served_model` when one is given.
pub fn encode_response(
    response: &AggLlmResponse,
    format: WireFormat,
    served_model: Option<&str>,
    request_extensions: &ProviderExtensions,
) -> Result<Value> {
    let mut encoded =
        ENGINE.encode_response_with_extensions(format, response, request_extensions, &POLICY)?;
    metrics::record_translation_diagnostics(&encoded.diagnostics, "response_encode", format);
    if let (Some(model), Value::Object(body)) = (served_model, &mut encoded.body) {
        body.insert("model".to_string(), Value::String(model.to_string()));
    }
    Ok(encoded.body)
}
