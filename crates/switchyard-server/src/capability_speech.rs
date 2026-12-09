//! Speech synthesis as a capability surface.
//!
//! Ported from the fork's `capability_surfaces::speech` onto this tree's admission API.
//! One caller request is one physical call: speech has no fan-out, so the reservation is
//! taken once and released only when the failure positively establishes the request never
//! left the process. A transport error alone does not establish that - a read timeout
//! happens after the request was sent - so the refund decision is the admission layer's,
//! not this surface's.
//!
//! The engine answers with base64 PCM inside a JSON envelope. Every rejection below happens
//! before the reservation, so a malformed or unsupported request is never charged against a
//! daily allowance or a minute window.

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use switchyard_runner::capability::ResolvedCapability;

use crate::ServerState;
use crate::audio_contract::{
    SampleOrder, parse_pcm_mime, verified_audio_output,
};
use crate::capability_admission::{
    contract_error, error_body, release_if_not_dispatched, reserve_physical_call_for,
    upstream_contract_error,
};
use crate::capability_surfaces::{no_dispatchable_engine, unknown_capability};

/// A speech request. The model is the public capability id, in place of the provider's name.
#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    /// Public capability id.
    model: String,
    /// Text to speak.
    input: String,
    /// Voice name. Unset uses the capability's declared default.
    voice: Option<String>,
    /// `wav` or `pcm`. Unset uses the capability's declared format.
    response_format: Option<String>,
    /// Rejected when it is anything but 1.0: resampling would change the declared rate.
    speed: Option<f32>,
}

pub(crate) async fn speech(
    State(state): State<ServerState>,
    body: std::result::Result<Json<SpeechRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(parsed) => parsed,
        Err(error) => return contract_error(StatusCode::BAD_REQUEST, error.body_text()),
    };
    let Some(capability) = state.runner.capability(&request.model) else {
        return unknown_capability(&request.model, &state.capability_ids);
    };
    if !capability.serves_speech() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!("capability {} does not synthesise speech", capability.id),
        );
    }
    if request.input.trim().is_empty() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "input must contain text to speak".to_string(),
        );
    }
    // Same bound as the embedding surfaces, and for the same reason: a token's surface form
    // is at least one byte, so a byte budget cannot admit an over-limit input.
    if let Some(limit) = capability.max_input_tokens
        && request.input.len() > limit as usize
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "input is {} bytes but capability {} accepts at most {limit} (its input-token \
                 limit)",
                request.input.len(),
                capability.id
            ),
        );
    }
    // Resampling is refused rather than approximated: the response declares a rate, and a
    // silently repitched answer would carry a rate the caller did not ask for.
    if let Some(speed) = request.speed
        && (speed - 1.0).abs() > f32::EPSILON
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "speed {speed} is not supported: capability {} speaks at its engine's rate and \
                 this surface does not resample",
                capability.id
            ),
        );
    }
    let declared_format = capability.audio_format.as_deref().unwrap_or("wav");
    let format = request.response_format.as_deref().unwrap_or(declared_format);
    // Only the two containers that need no encoder. Anything else would require shipping
    // one, and claiming a container this surface cannot actually produce is a false promise.
    if !matches!(format, "wav" | "pcm") {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "response_format {format} is not served: capability {} produces wav and pcm only",
                capability.id
            ),
        );
    }
    let voice = request
        .voice
        .clone()
        .or_else(|| capability.voice.clone())
        .unwrap_or_default();
    if !switchyard_runner::capability::is_voice_name(&voice) {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!("voice {voice:?} is not a voice name (letters, digits, hyphen or underscore)"),
        );
    }

    let Some(primary) = capability.targets.first() else {
        return no_dispatchable_engine(capability);
    };
    let client = match state.capability_http_for(primary.timeout_seconds) {
        Ok(client) => client,
        Err(message) => return contract_error(StatusCode::BAD_GATEWAY, message),
    };
    let credential = match &primary.api_key_env {
        None => None,
        Some(variable) => match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            _ => return upstream_contract_error(capability, "credential unavailable"),
        },
    };
    let payload = json!({
        "contents": [{"parts": [{"text": request.input}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            }
        }
    });

    // One caller request is one physical call: speech has no fan-out.
    let ticket = match reserve_physical_call_for(
        capability,
        primary,
        0,
        request.input.len() as u64,
    ) {
        Ok(ticket) => ticket,
        Err(refusal) => return *refusal,
    };
    let mut builder = client.post(&primary.url).json(&payload);
    if let Some(credential) = &credential {
        builder = builder.header("x-goog-api-key", credential);
    }
    let response = match builder.send().await {
        Ok(response) => response,
        Err(error) => {
            // A transport error is not proof of non-dispatch. Refund only when the failure
            // is one that positively establishes the request never left; otherwise the
            // reservation stands, because the engine may have received and billed the call.
            let refunded = release_if_not_dispatched(primary, &ticket, &error);
            return contract_error(
                StatusCode::BAD_GATEWAY,
                format!(
                    "capability {} is unreachable: {} (reservation {})",
                    capability.id,
                    error,
                    if refunded { "released: never dispatched" } else { "retained: dispatch possible" }
                ),
            );
        }
    };
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    // A body that fails mid-read is a failed delivery, not an empty success: the caller must
    // not receive a 200 with no audio.
    let body = match response.bytes().await {
        Ok(body) => body,
        Err(error) => {
            return contract_error(
                StatusCode::BAD_GATEWAY,
                format!(
                    "capability {} audio body could not be read: {error}",
                    capability.id
                ),
            );
        }
    };
    if !status.is_success() {
        return error_body(
            status,
            format!(
                "capability {} failed: {}",
                capability.id,
                String::from_utf8_lossy(&body)
            ),
            "upstream_error",
        );
    }
    let Ok(value) = serde_json::from_slice::<Value>(&body) else {
        return upstream_contract_error(capability, "upstream returned non-JSON success");
    };
    let Some(part) = value["candidates"][0]["content"]["parts"]
        .as_array()
        .and_then(|parts| parts.iter().find(|part| part["inlineData"]["data"].is_string()))
    else {
        return upstream_contract_error(
            capability,
            "no audio part in the response (candidates[0].content.parts[].inlineData.data)",
        );
    };
    let encoded = part["inlineData"]["data"].as_str().unwrap_or_default();
    let Ok(pcm) = decode_base64(encoded) else {
        return upstream_contract_error(capability, "audio part is not valid base64");
    };
    if pcm.is_empty() {
        return upstream_contract_error(capability, "audio part is empty");
    }
    // The bytes are only audio if the MIME type says what encoding they are in and the rate
    // agrees with what this capability declares. An even byte count alone is satisfied by a
    // JPEG, a stereo stream, or a 48 kHz stream mislabelled at 24 kHz, and each of those
    // would previously have been wrapped in a header and returned as audio.
    let mime = part["inlineData"]["mimeType"].as_str().unwrap_or_default();
    let parsed = match parse_pcm_mime(mime, capability.audio_sample_rate) {
        Ok(parsed) => parsed,
        Err(reason) => return upstream_contract_error(capability, &reason),
    };
    // Every output shape goes through the shared verifier, so no arm can serve bytes it did
    // not parse. A container is parsed even when a container was requested: passing RIFF
    // through unopened validates nothing, so a truncated or contradictory file would be
    // delivered as a 200. The rate reported below is the verified actual rate, not the
    // declared one, so the header cannot disagree with the payload.
    let (bytes, actual) = match verified_audio_output(
        &pcm,
        parsed,
        format == "wav",
        capability.audio_sample_rate,
    ) {
        Ok((bytes, actual, _mime)) => (bytes, actual),
        Err(reason) => return upstream_contract_error(capability, &reason),
    };
    let content_type = match (format == "wav", actual.order) {
        // A requested container is always a container by this point, and it is one this
        // module wrote or one it parsed. Raw output states the order the samples are in.
        (true, _) => "audio/wav",
        (false, SampleOrder::BigEndian) => "audio/L16",
        (false, SampleOrder::LittleEndian) => "audio/pcm;codec=pcm_s16le",
    };

    let mut headers = HeaderMap::new();
    if let Ok(value) = content_type.parse() {
        headers.insert(axum::http::header::CONTENT_TYPE, value);
    }
    // The caller cannot otherwise know what it received: the three headers state the format,
    // the rate and the voice actually used, including when the default supplied them. The rate
    // is the verified one, so a caller can trust it to compute duration.
    if let Ok(value) = format.parse() {
        headers.insert("x-switchyard-audio-format", value);
    }
    if let Ok(value) = actual.sample_rate.to_string().parse() {
        headers.insert("x-switchyard-audio-rate", value);
    }
    if let Ok(value) = voice.parse() {
        headers.insert("x-switchyard-audio-voice", value);
    }
    (StatusCode::OK, headers, bytes).into_response()
}

fn decode_base64(encoded: &str) -> Result<Vec<u8>, ()> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_contract::{pcm_from_wav, wav_from_pcm};

    #[test]
    fn base64_decoding_refuses_malformed_input_rather_than_truncating() {
        assert_eq!(decode_base64("AAAA"), Ok(vec![0, 0, 0]));
        assert!(decode_base64("not base64!").is_err());
        assert!(decode_base64("").is_ok());
    }

    /// The surface must decide the payload's layout from the MIME type, not from an even
    /// byte count. This asserts the surface and the shared contract agree on which types it
    /// will accept, because a surface that reimplemented the check could drift from it.
    #[test]
    fn the_surface_accepts_exactly_the_types_the_contract_accepts() {
        for mime in [
            "audio/L16;codec=pcm;rate=24000",
            "audio/l16; rate=24000; channels=1",
        ] {
            let parsed = parse_pcm_mime(mime, Some(24_000))
                .unwrap_or_else(|e| panic!("{mime} is a measured wire form, refused: {e}"));
            assert_eq!(parsed.contract.sample_rate, 24_000);
            assert_eq!(
                parsed.contract.frame_bytes(),
                2,
                "mono 16-bit is a 2-byte frame"
            );
            assert!(!parsed.is_container, "{mime} is raw samples");
        }
        // A container is recognized as one; a lossy encoding or a picture is not audio.
        assert!(parse_pcm_mime("audio/wav", Some(24_000)).unwrap().is_container);
        for mime in ["audio/mpeg", "audio/opus", "image/jpeg", ""] {
            assert!(
                parse_pcm_mime(mime, Some(24_000)).is_err(),
                "{mime:?} must be refused before a WAV header is wrapped around its bytes"
            );
        }
    }

    #[test]
    fn the_surface_writes_a_container_without_rewriting_googles_samples() {
        // Google documents `audio/l16` on these lanes as little-endian, and the container this
        // surface writes is little-endian too. So the correct behaviour is identity: the
        // samples are carried through unmodified. Swapping them would produce noise of exactly
        // the same duration, which is why this asserts bytes rather than duration.
        let parsed = parse_pcm_mime("audio/L16;rate=24000", Some(24_000))
            .expect("measured wire form must be accepted");
        assert_eq!(parsed.contract.order, SampleOrder::LittleEndian);
        assert!(!parsed.is_container);

        let samples: [u8; 4] = [0x12, 0x34, 0xAB, 0xCD];
        let wav = wav_from_pcm(&samples, parsed.contract);
        let (back, out) = pcm_from_wav(&wav).expect("the surface's own header must parse");
        assert_eq!(
            back,
            samples.to_vec(),
            "the payload must reach the container byte-for-byte, not byte-swapped"
        );
        assert_eq!(out.order, SampleOrder::LittleEndian);
        assert_eq!(out.sample_rate, 24_000);
        assert_eq!(out.channels, 1);
        // Duration is order-independent, which is exactly why it is not sufficient evidence.
        // Four bytes of mono 16-bit PCM is two frames, not one: deriving the expected value
        // from the frame size keeps this assertion from silently encoding a wrong constant.
        let expected = 2.0 / 24_000.0;
        assert!((out.seconds(back.len()) - expected).abs() < 1e-9);
    }

    #[test]
    fn a_genuinely_big_endian_source_is_still_converted() {
        // The conversion has to keep working for a source that really is big-endian; removing
        // it because Google does not need it would break the other case.
        let contract = crate::audio_contract::PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::BigEndian,
        };
        let wav = wav_from_pcm(&[0x12, 0x34, 0xAB, 0xCD], contract);
        let (back, _) = pcm_from_wav(&wav).expect("own header must parse");
        assert_eq!(back, vec![0x34, 0x12, 0xCD, 0xAB]);
    }
}
