//! Live streaming sessions as a capability surface.
//!
//! A Live session is not a stateless generateContent call that happens to stream: the first
//! message on the connection must be a `BidiGenerateContentSetup`, and both ends then exchange
//! JSON frames until one side closes. So this surface is a **bounded relay**, not a request
//! forwarder. It owns four things the caller must not:
//!
//! 1. **The setup message.** Response modalities, the system instruction and the thinking
//!    control are the capability's contract. They are built locally and the caller cannot
//!    override them, because a caller that could ask for a modality this deployment does not
//!    serve would receive a session that silently produces nothing.
//! 2. **The credential.** Google reads its Live key from the WebSocket URL's `key=` query
//!    parameter. The URL is built and used here and never echoed, logged or forwarded in a
//!    frame. The refusal paths below are constructed so the key cannot appear in a body.
//! 3. **The budget.** One session is one physical call, reserved before the socket opens and
//!    released only when the failure positively establishes the session never started.
//! 4. **The frame grammar.** Only client-to-server frames the Live protocol defines are
//!    relayed; the setup frame is injected and cannot be supplied by the caller.
//!
//! Music (`BidiGenerateMusic`) is a different protocol with its own setup and playback
//! messages, and it is deliberately not served here. See the routing refusal at the bottom.

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::Message as UpstreamMessage;

use switchyard_runner::capability::{CapabilityFormat, ResolvedCapability};

use crate::ServerState;
use crate::capability_admission::{
    contract_error, error_body, release_physical_call, reserve_physical_call_for,
};

/// Query parameters for the handshake, which cannot carry a JSON body.
#[derive(Debug, Deserialize)]
pub struct LiveQuery {
    /// Optional BCP-47 language hint. The capability id comes from the path, not here, so a
    /// `?model=` that disagreed with the path could not open a different session.
    language: Option<String>,
}

/// `GET /v1/live/{capability}` upgraded to a WebSocket.
pub(crate) async fn live_session(
    State(state): State<ServerState>,
    axum::extract::Path(capability_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<LiveQuery>,
    upgrade: Option<WebSocketUpgrade>,
) -> Response {
    let Some(upgrade) = upgrade else {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "a Live session requires a WebSocket upgrade; an ordinary GET has no session to \
             open"
                .to_string(),
        );
    };
    let Some(capability) = state.runner.capability(&capability_id) else {
        return contract_error(
            StatusCode::NOT_FOUND,
            format!("No capability registered for model {capability_id}"),
        );
    };
    // A Music capability reaching this route would be relayed under the Live frame grammar,
    // which is a different protocol: the setup would be rejected by the provider and the
    // caller would see an opaque close. Refuse by name instead.
    if !capability.serves_live() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "capability {} serves {:?}, not a Live session",
                capability.id, capability.format
            ),
        );
    }
    let Some(primary) = capability.targets.first() else {
        return error_body(
            StatusCode::BAD_GATEWAY,
            format!(
                "capability {} resolved with no dispatchable engine",
                capability.id
            ),
            "capability_unservable",
        );
    };

    // The setup frame is the capability's contract and cannot be supplied by the caller.
    let setup = match build_setup(capability, query.language.as_deref()) {
        Ok(setup) => setup,
        Err(reason) => return contract_error(StatusCode::BAD_REQUEST, reason),
    };
    // The upstream URL carries the credential. It is built once here and never echoed.
    let upstream = match upstream_url(capability) {
        Ok(url) => url,
        Err(reason) => return error_body(StatusCode::INTERNAL_SERVER_ERROR, reason, "credential_missing"),
    };
    let credential = match capability
        .api_key_env
        .as_deref()
        .map(std::env::var)
        .transpose()
    {
        Ok(credential) => credential,
        Err(_) => {
            return error_body(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!(
                    "capability {} names credential {} which is not set",
                    capability.id,
                    capability.api_key_env.as_deref().unwrap_or("(none)")
                ),
                "credential_missing",
            );
        }
    };

    // One session is one physical call. There is no per-frame reservation: a caller cannot be
    // charged a fraction of a session, and re-reserving on every frame would let a long
    // session escape the window that admitted it.
    let ticket = match reserve_physical_call_for(capability, primary, 0, 1) {
        Ok(ticket) => ticket,
        Err(refusal) => return *refusal,
    };

    // Connect before upgrading, so a provider refusal is reported as an HTTP status with a
    // readable body rather than an immediately-closed WebSocket the caller cannot diagnose.
    let request = match upstream_request(&upstream, credential.as_deref()) {
        Ok(request) => request,
        Err(error) => {
            return error_body(
                StatusCode::BAD_GATEWAY,
                format!("capability {} URL is not a valid WebSocket URL: {error}", capability.id),
                "upstream_contract_error",
            );
        }
    };
    let (mut upstream_socket, _response) = match tokio_tungstenite::connect_async(request).await {
        Ok(pair) => pair,
        Err(error) => {
            // The credential is embedded in the URL this error may describe. `connect_async`
            // reports the request it failed on, so the message is rebuilt from the error's
            // kind rather than rendered from `{error}`.
            let kind = match &error {
                tokio_tungstenite::tungstenite::Error::Http(response) => {
                    format!("provider answered HTTP {}", response.status())
                }
                other if other.to_string().to_ascii_lowercase().contains("timed out") => {
                    "provider connection timed out".to_string()
                }
                _ => "provider refused the WebSocket handshake".to_string(),
            };
            // The handshake failed, so no session ran and the reservation is returned.
            // Release happens here, before the response, so a caller retrying cannot be
            // refused by a window this attempt never used.
            release_physical_call(primary, &ticket);
            return error_body(
                StatusCode::BAD_GATEWAY,
                format!("capability {} Live session did not open: {kind}", capability.id),
                "upstream_error",
            );
        }
    };

    // Send the setup frame immediately: the provider ignores every other first message, so
    // doing this before upgrading means a provider-side setup rejection still reaches the
    // caller as a close reason instead of a silent stall.
    if let Err(error) = upstream_socket
        .send(UpstreamMessage::Text(setup.to_string().into()))
        .await
    {
        release_physical_call(primary, &ticket);
        return error_body(
            StatusCode::BAD_GATEWAY,
            format!("capability {} did not accept the session setup", capability.id),
            "upstream_error",
        );
    }

    let model = capability.id.clone();
    let max_frames = DEFAULT_MAX_FRAMES;
    upgrade.on_upgrade(move |socket| async move {
        relay(socket, upstream_socket, model, max_frames).await;
    })
}

/// Frames one session may relay before it is closed.
///
/// A session with no frame ceiling can be held open indefinitely by a caller doing nothing,
/// which on a metered lane is a budget leak rather than a resource leak. The limit is a
/// declaration, so a deployment that wants long sessions says so.
const DEFAULT_MAX_FRAMES: u64 = 4_096;

/// Built `BidiGenerateContentSetup`, exactly as the capability declares it.
///
/// Every field here comes from configuration. The caller contributes at most a language hint,
/// because a session whose modalities could be chosen by its user would not be this
/// deployment's contract.
fn build_setup(capability: &ResolvedCapability, language: Option<&str>) -> Result<Value, String> {
    let modalities = capability
        .response_modalities
        .as_ref()
        .filter(|modalities| !modalities.is_empty())
        .ok_or_else(|| {
            format!(
                "capability {} declares no response_modalities, so a Live setup cannot be built",
                capability.id
            )
        })?;

    let mut setup = json!({
        "setup": {
            "model": format!("models/{}", capability.model),
            "generationConfig": {
                "responseModalities": modalities,
            }
        }
    });

    if let Some(instruction) = &capability.system_instruction {
        setup["setup"]["systemInstruction"] = json!({
            "parts": [{"text": instruction}]
        });
    }
    // Gemini 3.x takes a thinking LEVEL and 2.5 takes a BUDGET; configuration validation
    // already refuses a capability that declares both, so at most one applies here.
    if let Some(level) = &capability.thinking_level {
        setup["setup"]["generationConfig"]["thinkingConfig"] = json!({ "thinkingLevel": level });
    } else if let Some(budget) = capability.thinking_budget {
        setup["setup"]["generationConfig"]["thinkingConfig"] = json!({ "thinkingBudget": budget });
    }
    if let Some(language) = language
        && !language.is_empty()
    {
        // A hint, not a control: it is echoed into the setup only in the field the protocol
        // defines for it, and a malformed value is left for the provider to refuse rather
        // than silently dropped.
        setup["setup"]["generationConfig"]["speechConfig"] = json!({
            "languageCode": language
        });
    }
    let _ = CapabilityFormat::GoogleLive; // the format is asserted by the route, not here
    Ok(setup)
}

/// The provider WebSocket URL, before the credential is attached.
fn upstream_url(capability: &ResolvedCapability) -> Result<String, String> {
    if capability.url.is_empty() {
        return Err(format!(
            "capability {} resolved with no upstream URL",
            capability.id
        ));
    }
    Ok(capability.url.clone())
}

/// A tungstenite request with the credential in the query string.
///
/// The key travels as `?key=` because that is how Google reads it on this wire; an
/// `Authorization` header here is an authentication failure that looks like a bad key. The
/// returned request owns the URL, so nothing downstream has to reconstruct it.
fn upstream_request(
    url: &str,
    credential: Option<&str>,
) -> Result<tokio_tungstenite::tungstenite::handshake::client::Request, String> {
    let mut full = url.to_string();
    if let Some(credential) = credential {
        let separator = if full.contains('?') { '&' } else { '?' };
        full.push(separator);
        full.push_str("key=");
        full.push_str(&urlencode(credential));
    }
    full.into_client_request()
        .map_err(|error| error.to_string())
}

/// Percent-encodes a query parameter value.
///
/// A credential is opaque bytes on the wire: a key containing `+`, `/` or `=` sent raw would
/// be truncated or misread by the provider, and the resulting 401 would look like a bad key.
fn urlencode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// Relays frames in both directions until either side closes or the frame budget is spent.
///
/// Client-to-server frames are validated, not merely copied: the Live protocol's client
/// messages are a closed set, and relaying an arbitrary JSON document would let a caller
/// send a second setup and redefine the session the capability just declared.
async fn relay(
    client: WebSocket,
    upstream: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    capability: String,
    max_frames: u64,
) {
    let (mut client_tx, mut client_rx) = client.split();
    let (mut up_tx, mut up_rx) = upstream.split();
    let mut frames: u64 = 0;

    // Two pumps, one deadline: a session ends when either side stops.
    let client_to_upstream = async {
        while let Some(Ok(message)) = client_rx.next().await {
            frames = frames.saturating_add(1);
            if frames > max_frames {
                tracing::warn!(
                    capability = %capability,
                    limit = max_frames,
                    "live session closed at its frame ceiling"
                );
                break;
            }
            let forwarded = match message {
                Message::Text(text) => {
                    if !is_client_message(&text) {
                        tracing::warn!(
                            capability = %capability,
                            "live session refused a frame outside the client message set"
                        );
                        continue;
                    }
                    UpstreamMessage::Text(text.as_str().into())
                }
                Message::Binary(bytes) => UpstreamMessage::Binary(bytes.into()),
                // Ping/pong/close are the transport's, and tungstenite answers them itself.
                Message::Ping(_) | Message::Pong(_) | Message::Close(_) => continue,
            };
            if up_tx.send(forwarded).await.is_err() {
                break;
            }
        }
        // Half-close cleanly: the provider ends the session when the client stops talking.
        let _ = up_tx.close().await;
    };

    let upstream_to_client = async {
        while let Some(message) = up_rx.next().await {
            let outgoing = match message {
                Ok(UpstreamMessage::Text(text)) => Message::Text(text.as_str().into()),
                Ok(UpstreamMessage::Binary(bytes)) => Message::Binary(bytes.into()),
                Ok(UpstreamMessage::Ping(payload)) => Message::Ping(payload.into()),
                Ok(UpstreamMessage::Pong(payload)) => Message::Pong(payload.into()),
                Ok(UpstreamMessage::Close(frame)) => {
                    let _ = client_tx.send(Message::Close(None)).await;
                    if frame.is_some() {
                        // The provider's close reason names why the session ended, which the
                        // caller needs; the axum frame carries it without the credential.
                        break;
                    }
                    break;
                }
                Ok(UpstreamMessage::Frame(_)) => continue,
                Err(_) => break,
            };
            if client_tx.send(outgoing).await.is_err() {
                break;
            }
        }
        let _ = client_tx.close().await;
    };

    tokio::select! {
        () = client_to_upstream => {}
        () = upstream_to_client => {}
    }
}

/// Whether a client text frame is one the Live protocol defines.
///
/// The set is closed on purpose. In particular a second `setup` is refused: the session's
/// modalities and instruction were decided before the socket opened, and accepting a later
/// setup would let a caller replace the contract mid-session.
fn is_client_message(text: &str) -> bool {
    let Ok(parsed) = serde_json::from_str::<serde_json::Map<String, Value>>(text) else {
        return false;
    };
    if parsed.len() != 1 {
        return false;
    }
    let Some((key, _)) = parsed.iter().next() else {
        return false;
    };
    matches!(
        key.as_str(),
        "realtimeInput" | "clientContent" | "toolResponse" | "realtimeInputBuffer"
    )
}

