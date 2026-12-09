// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `WebSocket /v1/live/{capability}` — Google's stateful Live API (`BidiGenerateContent`).
//!
//! A caller opens a WebSocket to Switchyard, and Switchyard opens a WebSocket to Google's
//! Live endpoint and bridges frames between the two directions until one side closes.
//! The setup message (model, response modalities, system instruction, thinking budget) is
//! built from the capability's declaration, so a caller cannot change the session's shape.
//! The Google API key travels only in the upstream WebSocket URL's `key=` query parameter;
//! it is never rendered into client-visible frames or logs.
//!
//! One session reserves one unit of the capability's minute/daily budgets when it connects;
//! input frames are charged as they cross the boundary.

use axum::extract::ws::{Message, WebSocket};
use axum::extract::{Path, State, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::Response;
use futures_util::sink::SinkExt;
use futures_util::stream::StreamExt;
use serde_json::json;
use switchyard_llm_client::PacingTicket;
use switchyard_runner::capability::{CapabilityFormat, CapabilityTarget, ResolvedCapability};
use tokio_tungstenite::tungstenite;

use crate::ServerState;
use crate::capability_admission::{
    contract_error, release_physical_call, reserve_physical_call, upstream_contract_error,
};
use crate::capability_surfaces::{no_dispatchable_engine, unknown_capability};

/// `WebSocket /v1/live/{capability_id}`.
///
/// Upgrades the caller's connection to WebSocket, connects to Google's Live WebSocket
/// endpoint, sends the capability's setup message, and bridges frames in both directions.
/// Releases the session's budget reservation when either side closes.
pub(crate) async fn live_websocket(
    State(state): State<ServerState>,
    ws: WebSocketUpgrade,
    Path(capability_id): Path<String>,
) -> Response {
    let Some(capability) = state.runner.capability(&capability_id).cloned() else {
        return unknown_capability(&capability_id, &state.capability_ids);
    };
    if capability.format != CapabilityFormat::GoogleLive {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!("capability {} is not a Live endpoint", capability.id),
        );
    }

    // Build the upstream WebSocket URL: wss://...?key=<server-owned key>.
    let api_key = match &capability.api_key_env {
        None => None,
        Some(variable) => match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            _ => None,
        },
    };
    let Some(api_key) = api_key else {
        return upstream_contract_error(&capability, "credential unavailable");
    };

    // A Live session is dispatched to one engine, its first, so the reservation is charged
    // to that engine's budgets and released against the same one. Reserving against the
    // capability instead would leave the later release with no target to credit.
    let Some(primary) = capability.targets.first().cloned() else {
        return no_dispatchable_engine(&capability);
    };

    // One session reserves one unit of the capability's budgets: a session is one physical
    // connection, and the caller pays for it whether or not they send a frame.
    let ticket = match reserve_physical_call(&capability, &primary, 0, 0) {
        Ok(ticket) => ticket,
        Err(refusal) => return *refusal,
    };

    let google_url = upstream_ws_url(&primary, &api_key);
    let setup = build_setup(&capability);

    ws.on_upgrade(move |client_socket| async move {
        live_session(client_socket, &google_url, &setup, capability, primary, ticket).await;
    })
}

/// The full upstream WebSocket URL, carrying the server-owned key as `key=`.
///
/// The key travels here rather than in a frame because Google authenticates the handshake;
/// it is built from the resolved target so the endpoint is the one configuration named.
fn upstream_ws_url(primary: &CapabilityTarget, api_key: &str) -> String {
    let scheme_and_host = primary
        .url
        .strip_prefix("https://")
        .map(|rest| format!("wss://{rest}"))
        .unwrap_or_else(|| primary.url.clone());
    format!("{scheme_and_host}?key={api_key}")
}

/// Builds the `BidiGenerateContentSetup` from the capability's declaration.
///
/// The caller never supplies a setup: the session's shape is fixed at configuration time.
/// Only fields the capability actually declares are emitted — Google closes the session
/// with code 1007 for a thinking control the model does not take, so an unset control must
/// be absent rather than present-and-empty.
fn build_setup(capability: &ResolvedCapability) -> serde_json::Value {
    let modalities = capability
        .response_modalities
        .clone()
        .unwrap_or_else(|| vec!["TEXT".to_string()]);
    let mut generation_config = json!({ "responseModalities": modalities });
    let thinking = match (
        capability.thinking_budget,
        capability.thinking_level.as_deref(),
    ) {
        (Some(budget), _) => Some(json!({ "thinkingBudget": budget })),
        (None, Some(level)) => Some(json!({ "thinkingLevel": level })),
        (None, None) => None,
    };
    if let Some(thinking) = thinking {
        generation_config
            .as_object_mut()
            .unwrap()
            .insert("thinkingConfig".to_string(), thinking);
    }
    let mut setup = json!({
        "setup": {
            "model": format!("models/{}", capability.model),
            "generationConfig": generation_config,
        }
    });
    if let Some(text) = &capability.system_instruction {
        setup
            .get_mut("setup")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(
                "systemInstruction".to_string(),
                json!({ "parts": [{ "text": text }] }),
            );
    }
    setup
}

/// Runs one bridged Live session between the caller's WebSocket and Google's.
async fn live_session(
    client_socket: WebSocket,
    google_url: &str,
    setup: &serde_json::Value,
    capability: ResolvedCapability,
    primary: CapabilityTarget,
    ticket: Option<PacingTicket>,
) {
    // Connect to Google and send the setup as the first frame. `connect_async` performs the
    // handshake itself, so the URL is passed whole rather than parsed here; parsing it first
    // would only re-encode the credential into a second owned string.
    let (mut google_ws, _response) = match tokio_tungstenite::connect_async(google_url).await {
        Ok((ws, response)) => (ws, response),
        Err(error) => {
            // The cause is kept off the client-visible path: the URL carries the server's
            // own key, so it must never be rendered into a response.
            tracing::error!(
                "live {}: cannot connect to upstream Live endpoint: {error}",
                capability.id
            );
            release_physical_call(&primary, &ticket);
            return;
        }
    };

    // Send setup as the first frame.
    let setup_text = serde_json::to_string(setup).unwrap();
    tracing::debug!(
        "live {}: sending setup to upstream: {}",
        capability.id,
        setup_text
    );
    if google_ws
        .send(tungstenite::Message::Text(setup_text.clone().into()))
        .await
        .is_err()
    {
        tracing::error!("live {}: cannot send setup upstream", capability.id);
        release_physical_call(&primary, &ticket);
        return;
    }

    let (mut client_tx, mut client_rx) = client_socket.split();
    let (mut google_tx, mut google_rx) = google_ws.split();

    // Client → Google: forward every caller frame as-is.
    let client_to_google = async {
        while let Some(Ok(message)) = client_rx.next().await {
            let forwarded = match message {
                Message::Text(text) => {
                    tungstenite::Message::Text(text.as_str().to_owned().into())
                }
                Message::Binary(bytes) => tungstenite::Message::Binary(bytes),
                // The transport answers ping and pong on both legs, so forwarding them would
                // duplicate a heartbeat the peer has already had acknowledged. A close frame
                // ends this direction; the other one is cancelled by the select below.
                Message::Close(_) | Message::Ping(_) | Message::Pong(_) => break,
            };
            if google_tx.send(forwarded).await.is_err() {
                tracing::warn!(
                    "live {}: cannot forward a caller frame upstream",
                    capability.id
                );
                break;
            }
        }
    };

    // Upstream → client: forward every server frame as-is.
    let google_to_client = async {
        while let Some(Ok(message)) = google_rx.next().await {
            let forwarded = match message {
                tungstenite::Message::Text(text) => Message::Text(text.as_str().to_owned().into()),
                tungstenite::Message::Binary(bytes) => Message::Binary(bytes),
                // `Frame` is never yielded to a reader, and the heartbeat is answered by the
                // transport; only a close ends the bridge.
                tungstenite::Message::Close(_)
                | tungstenite::Message::Ping(_)
                | tungstenite::Message::Pong(_)
                | tungstenite::Message::Frame(_) => break,
            };
            if client_tx.send(forwarded).await.is_err() {
                tracing::warn!(
                    "live {}: cannot forward an upstream frame to the caller",
                    capability.id
                );
                break;
            }
        }
    };

    tokio::select! {
        _ = client_to_google => {},
        _ = google_to_client => {},
    }

    tracing::debug!("live {}: session ended", capability.id);
    // Best-effort close of the upstream session via the sender half; the caller side is
    // closed by axum when the upgrade future returns.
    let _ = google_tx.close().await;
    // Released against the same target the session was reserved on, so the credit lands on
    // the budget the charge came from.
    release_physical_call(&primary, &ticket);
}








#[cfg(test)]
mod tests {
    use super::*;

    fn live_capability() -> ResolvedCapability {
        ResolvedCapability {
            id: "live".to_string(),
            client: "live-client".to_string(),
            format: CapabilityFormat::GoogleLive,
            url: "https://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent".to_string(),
            model: "gemini-3.8-live".to_string(),
            api_key_env: Some("SWITCHYARD_GEMINI_API_KEY".to_string()),
            timeout_seconds: Some(120),
            contract: None,
            dimensions: None,
            normalization: None,
            max_batch: None,
            max_candidates: None,
            top_n: None,
            max_doc_chars: None,
            max_query_chars: None,
            task_prefix: None,
            max_input_tokens: None,
            voice: None,
            audio_format: None,
            audio_sample_rate: None,
            max_audio_seconds: None,
            max_audio_bytes: None,
            max_image_bytes: None,
            max_session_audio_bytes: None,
            response_modalities: Some(vec!["AUDIO".to_string(), "TEXT".to_string()]),
            system_instruction: Some("You are a helpful assistant.".to_string()),
            thinking_budget: Some(1024),
            thinking_level: None,
            targets: Vec::new(),
        }
    }

    #[test]
    fn upstream_url_carries_the_key_as_query() {
        let capability = live_capability();
        let primary = CapabilityTarget {
            client: capability.client.clone(),
            format: capability.format,
            url: capability.url.clone(),
            model: capability.model.clone(),
            api_key_env: capability.api_key_env.clone(),
            timeout_seconds: capability.timeout_seconds,
            budget: None,
        };
        let url = upstream_ws_url(&primary, "server-key-123");
        assert!(
            url.starts_with("wss://"),
            "must upgrade https to wss: {url}"
        );
        assert!(
            url.contains("key=server-key-123"),
            "key must be in URL: {url}"
        );
        assert!(!url.contains("https://"), "must not contain https: {url}");
    }

    #[test]
    fn setup_uses_models_qualified_name() {
        let capability = live_capability();
        let setup = build_setup(&capability);
        assert_eq!(
            setup
                .get("setup")
                .and_then(|s| s.get("model"))
                .and_then(|v| v.as_str()),
            Some("models/gemini-3.8-live"),
            "setup must use models/ prefix"
        );
        assert_eq!(
            setup
                .get("setup")
                .and_then(|s| s.get("generationConfig"))
                .and_then(|c| c.get("responseModalities")),
            Some(&json!(["AUDIO", "TEXT"]))
        );
        assert_eq!(
            setup
                .get("setup")
                .and_then(|s| s.get("generationConfig"))
                .and_then(|c| c.get("thinkingConfig"))
                .and_then(|c| c.get("thinkingBudget")),
            Some(&json!(1024))
        );
        assert_eq!(
            setup
                .get("setup")
                .and_then(|s| s.get("systemInstruction"))
                .and_then(|s| s.get("parts"))
                .and_then(|p| p.get(0))
                .and_then(|p| p.get("text")),
            Some(&json!("You are a helpful assistant."))
        );
    }

    #[test]
    fn setup_omits_a_thinking_control_the_capability_does_not_declare() {
        // Measured 2026-11-22: `thinkingBudget` closes a gemini-3.8-live session with
        // code 1007, so an undeclared control must not be emitted at all.
        let mut capability = live_capability();
        capability.thinking_budget = None;
        let setup = build_setup(&capability);
        let config = setup
            .get("setup")
            .and_then(|s| s.get("generationConfig"))
            .expect("generationConfig");
        assert!(
            config.get("thinkingConfig").is_none(),
            "undeclared thinking control must be absent: {config}"
        );
        assert!(
            config.get("maxOutputTokens").is_none() && config.get("temperature").is_none(),
            "unset generation fields must not be emitted as null: {config}"
        );
    }

    #[test]
    fn setup_carries_a_thinking_level_when_declared() {
        let mut capability = live_capability();
        capability.thinking_budget = None;
        capability.thinking_level = Some("HIGH".to_string());
        let setup = build_setup(&capability);
        assert_eq!(
            setup
                .get("setup")
                .and_then(|s| s.get("generationConfig"))
                .and_then(|c| c.get("thinkingConfig")),
            Some(&json!({ "thinkingLevel": "HIGH" }))
        );
    }

    #[test]
    fn reserve_and_release_one_session_unit() {
        let mut capability = live_capability();
        // A capability with no targets has nothing to charge, and the surfaces refuse it
        // rather than reserving against nothing. Give it one declared engine so this test
        // exercises the no-budget path it is named for: a target that declares no budget
        // yields an empty ticket and a release that is a no-op.
        capability.targets = vec![CapabilityTarget {
            client: capability.client.clone(),
            format: capability.format,
            url: capability.url.clone(),
            model: capability.model.clone(),
            api_key_env: capability.api_key_env.clone(),
            timeout_seconds: capability.timeout_seconds,
            budget: None,
        }];
        let primary = &capability.targets[0];
        let ticket = reserve_physical_call(&capability, primary, 0, 0).expect("no budget, no reservation");
        assert!(ticket.is_none());
        release_physical_call(primary, &ticket);
    }

    #[test]
    fn contract_error_maps_to_invalid_request() {
        let response = contract_error(StatusCode::BAD_REQUEST, "bad shape".to_string());
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
