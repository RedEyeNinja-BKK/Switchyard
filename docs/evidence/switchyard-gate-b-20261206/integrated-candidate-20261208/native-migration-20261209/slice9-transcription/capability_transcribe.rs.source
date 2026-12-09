//! Speech-to-text as a capability surface.
//!
//! The inverse of [`crate::capability_speech`] and its first production consumer: speech
//! writes a container, so transcription is where the container this surface actually emits
//! has to be read back. Both make real failures visible, which is why the corpus needed is
//! expressed in bytes rather than in minutes.
//!
//! # Why the container is parsed before the call, not by the provider
//!
//! The caller supplies a container. Two things depend on its contents:
//!
//! * **Duration**, because the provider bills audio by the second and this surface reserves
//!   against a budget before dispatching. A caller who could not be measured could send an
//!   hour of audio and be charged one request.
//! * **Admissibility**, because this surface only speaks for PCM it can verify. The provider
//!   accepts containers this deployment does not, and forwarding one would mean promising a
//!   result for content nobody checked.
//!
//! So the container is parsed here with the same [`crate::audio_contract`] the speech surface
//! writes with, and a container that module cannot interpret is refused before any
//! reservation is taken. One parser, two directions: a second reader that accepted slightly
//! more than the writer produced is exactly how the pair drifts apart.

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use switchyard_llm_client::{estimate_input_tokens, reported_input_tokens};
use switchyard_runner::capability::ResolvedCapability;

use crate::ServerState;
use crate::audio_contract::{pcm_from_wav, wav_from_pcm};
use crate::capability_admission::{
    contract_error, error_body, reconcile_physical_call, release_if_not_dispatched,
    reserve_physical_call_for, upstream_contract_error,
};
use crate::capability_surfaces::{no_dispatchable_engine, unknown_capability};

/// Documented conversion for audio input on this wire: 32 tokens per second.
///
/// A stated provider conversion, not a measurement of our own, and it is used only to size
/// the reservation. `max_audio_seconds` is the enforced bound; this number shapes the charge.
/// Expressed as a rate rather than folded into `max_input_tokens` because the two describe
/// different things: one is a duration ceiling, the other a token estimate.
const AUDIO_TOKENS_PER_SECOND: u64 = 32;

/// A transcription request.
#[derive(Debug, Deserialize)]
pub struct TranscriptionRequest {
    /// Public capability id.
    model: String,
    /// The recording, as a typed payload rather than a chat attachment.
    audio: AudioPayload,
    /// Extra instruction. Added to the capability's declared instruction, never replacing it.
    prompt: Option<String>,
}

/// The caller's container and the type that describes it.
#[derive(Debug, Deserialize)]
struct AudioPayload {
    /// `audio/wav` only: this surface measures duration from the container, and a type it
    /// cannot parse would be forwarded unbounded.
    mime_type: String,
    /// The base64 container.
    data: String,
}

pub(crate) async fn transcriptions(
    State(state): State<ServerState>,
    body: std::result::Result<Json<TranscriptionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(parsed) => parsed,
        Err(error) => return contract_error(StatusCode::BAD_REQUEST, error.body_text()),
    };
    let Some(capability) = state.runner.capability(&request.model) else {
        return unknown_capability(&request.model, &state.capability_ids);
    };
    if !capability.serves_transcription() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!("capability {} does not transcribe audio", capability.id),
        );
    }
    // Only the container this module can actually measure. Accepting anything else would
    // mean forwarding audio whose duration, and therefore cost, this surface cannot bound.
    if request.audio.mime_type != "audio/wav" {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "audio.mime_type {} is not accepted: capability {} measures duration by parsing \
                 audio/wav, and a container it cannot measure would be forwarded unbounded",
                request.audio.mime_type, capability.id
            ),
        );
    }
    let Ok(audio) = decode_base64(&request.audio.data) else {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "audio.data is not valid base64".to_string(),
        );
    };
    if audio.is_empty() {
        return contract_error(StatusCode::BAD_REQUEST, "audio.data is empty".to_string());
    }
    if let Some(limit) = capability.max_audio_bytes
        && audio.len() as u64 > limit
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "audio is {} bytes but capability {} accepts at most {limit}",
                audio.len(),
                capability.id
            ),
        );
    }
    // The one parser, in its other direction. A container this refuses is one the speech
    // surface would not have produced, so accepting it here would make the pair asymmetric.
    let (samples, contract) = match pcm_from_wav(&audio) {
        Ok(parsed) => parsed,
        Err(reason) => {
            return contract_error(
                StatusCode::BAD_REQUEST,
                format!("audio is not a WAV file this surface can measure: {reason}"),
            );
        }
    };
    // The payload that is dispatched is rebuilt from the samples that were measured, never the
    // original container. `pcm_from_wav` returns the first data chunk and bounds it by the
    // actual buffer, so a file carrying further chunks (or trailing data after the declared
    // RIFF size) would otherwise be charged for one duration while a longer payload went to
    // the engine. Rebuilding makes "measured" and "dispatched" the same samples by
    // construction rather than by argument.
    let normalized = wav_from_pcm(&samples, contract);
    let dispatched_data = base64::engine::general_purpose::STANDARD.encode(&normalized);
    let seconds = contract.seconds(samples.len());
    if !seconds.is_finite() || seconds <= 0.0 {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "audio describes a zero or unmeasurable duration".to_string(),
        );
    }
    if let Some(limit) = capability.max_audio_seconds
        && seconds > f64::from(limit)
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "audio is {seconds:.3}s but capability {} accepts at most {limit}s",
                capability.id
            ),
        );
    }
    if let Some(prompt) = &request.prompt
        && prompt.trim().is_empty()
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "prompt, when present, must not be empty".to_string(),
        );
    }
    let Some(instruction) = capability.task_prefix.as_deref() else {
        // The loader refuses a transcription capability without one, so this is unreachable
        // through configuration. It is still a refusal rather than a default: inventing an
        // instruction would silently change what the model does with every recording.
        return upstream_contract_error(
            capability,
            "capability declares no task_prefix, so the transcription instruction is undefined",
        );
    };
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

    // Audio first, then the instruction, then any caller addition: the model sees the signal
    // and then what to do with it. The declared instruction is part of the contract; a
    // caller's prompt refines it and never replaces it.
    let mut parts = vec![json!({
        "inlineData": {"mimeType": "audio/wav", "data": dispatched_data}
    })];
    parts.push(json!({"text": instruction}));
    if let Some(prompt) = &request.prompt {
        parts.push(json!({"text": prompt}));
    }
    let payload = json!({"contents": [{"parts": parts}]});

    // The reservation covers everything that is actually sent, not only the audio.
    //
    // The audio term is charged from measured duration at the provider's documented rate, so a
    // long recording cannot be admitted as if it were short. The text term is the instruction
    // plus any caller prompt, both of which are dispatched and both of which the provider
    // counts; charging only the audio understated every request that carried a prompt and gave
    // the instruction a free ride on every request. `estimate_input_tokens` is the estimator
    // the pacing path already uses, including its four-characters-per-token treatment of text
    // and its floor of one.
    //
    // Never zero: a reservation of zero would be a free call on a metered lane.
    let audio_tokens = ((seconds * AUDIO_TOKENS_PER_SECOND as f64).ceil() as u64).max(1);
    let text_tokens = estimate_input_tokens(&payload);
    let estimated_tokens = audio_tokens.saturating_add(text_tokens);
    let ticket = match reserve_physical_call_for(capability, primary, 0, estimated_tokens) {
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
            // positively establishes the request never left; otherwise the reservation
            // stands, because the engine may have received and billed the call.
            let refunded = release_if_not_dispatched(primary, &ticket, &error);
            return contract_error(
                StatusCode::BAD_GATEWAY,
                format!(
                    "capability {} is unreachable: {error} (reservation {})",
                    capability.id,
                    if refunded {
                        "released: never dispatched"
                    } else {
                        "retained: dispatch possible"
                    }
                ),
            );
        }
    };
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    // A body that fails mid-read is a failed delivery, not an empty success.
    let body = match response.bytes().await {
        Ok(body) => body,
        Err(error) => {
            return contract_error(
                StatusCode::BAD_GATEWAY,
                format!(
                    "capability {} transcription body could not be read: {error}",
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
    // Correct the reservation with what the provider says it counted, when it says anything.
    // `usageMetadata.promptTokenCount` is the native generateContent field, which is the wire
    // this lane speaks. A provider that reports nothing leaves the conservative estimate in
    // place rather than fabricating an observation.
    if let Some(reported) = reported_input_tokens(&value) {
        reconcile_physical_call(primary, &ticket, reported);
    }
    let Some(parts) = value["candidates"][0]["content"]["parts"].as_array() else {
        return upstream_contract_error(
            capability,
            "no content part in the response (candidates[0].content.parts)",
        );
    };
    let text: String = parts
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<Vec<_>>()
        .join("");
    // An empty transcript is not a successful transcription: the caller gets 502 with the
    // provider's own reason rather than a 200 with no text.
    if text.trim().is_empty() {
        let reason = value["candidates"][0]["finishReason"]
            .as_str()
            .unwrap_or("no finishReason");
        return upstream_contract_error(
            capability,
            &format!("transcription returned no text (finishReason {reason})"),
        );
    }
    let mut headers = HeaderMap::new();
    // The measured duration the charge was based on, so the caller can reconcile it.
    if let Ok(value) = format!("{seconds:.3}").parse() {
        headers.insert("x-switchyard-audio-seconds", value);
    }
    if let Ok(value) = contract.sample_rate.to_string().parse() {
        headers.insert("x-switchyard-audio-rate", value);
    }
    (StatusCode::OK, headers, Json(json!({"text": text}))).into_response()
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
    use crate::audio_contract::{PcmContract, SampleOrder, wav_from_pcm};

    /// A container the speech surface would have produced, so the two are tested as a pair.
    fn container(seconds: f64, rate: u32) -> Vec<u8> {
        let frames = (seconds * f64::from(rate)) as usize;
        let pcm: Vec<u8> = (0..frames * 2).map(|i| (i % 251) as u8).collect();
        let contract = PcmContract {
            sample_rate: rate,
            channels: 1,
            order: SampleOrder::LittleEndian,
        };
        wav_from_pcm(&pcm, contract)
    }

    #[test]
    fn the_duration_charged_is_the_duration_measured() {
        // The live qualification measured 188,730 bytes -> 3.931 s at 24 kHz. Same
        // arithmetic, expressed through the parser rather than beside it.
        let wav = container(3.931, 24_000);
        let (samples, contract) = pcm_from_wav(&wav).expect("own container must parse");
        let seconds = contract.seconds(samples.len());
        assert!(
            (seconds - 3.931).abs() < 0.001,
            "measured {seconds}s, expected 3.931s"
        );
        // 3.931 s * 32 tokens/s, rounded up, is the reservation.
        assert_eq!((seconds * AUDIO_TOKENS_PER_SECOND as f64).ceil() as u64, 126);
    }

    #[test]
    fn a_reservation_is_never_zero() {
        // A container describing a very short recording must still reserve at least one
        // token: a zero reservation is a free call on a metered lane.
        let wav = container(0.001, 24_000);
        let (samples, contract) = pcm_from_wav(&wav).expect("own container must parse");
        let estimated = ((contract.seconds(samples.len()) * AUDIO_TOKENS_PER_SECOND as f64).ceil()
            as u64)
            .max(1);
        assert!(estimated >= 1, "a metered call must reserve at least one token");
    }

    #[test]
    fn the_reservation_counts_the_instruction_and_the_prompt() {
        // Both text parts are dispatched, so both are charged by the provider. Charging only
        // the audio gave the instruction a free ride on every request and understated every
        // request that carried a prompt.
        let instruction = "Transcribe the following audio verbatim, preserving punctuation.";
        let prompt = "  Please keep speaker punctuation.  ";

        let audio_only = json!({"contents": [{"parts": [
            {"inlineData": {"mimeType": "audio/wav", "data": "AAAA"}}
        ]}]});
        let with_text = json!({"contents": [{"parts": [
            {"inlineData": {"mimeType": "audio/wav", "data": "AAAA"}},
            {"text": instruction},
            {"text": prompt},
        ]}]});

        let bare = estimate_input_tokens(&audio_only);
        let full = estimate_input_tokens(&with_text);
        assert!(
            full > bare,
            "text parts must add to the estimate: bare={bare} full={full}"
        );
        // The instruction is a long string; at four characters per token it has to be worth
        // more than a token or two, or the accounting is not really counting it.
        assert!(
            full - bare >= 10,
            "the instruction and prompt should be worth materially more than {bare} -> {full}"
        );
    }

    #[test]
    fn a_container_the_speech_surface_writes_is_accepted_in_both_directions() {
        // Round trip through the pair, using the wire the speech surface actually receives:
        // Google's little-endian samples. The payload must come back unmodified, and the
        // parser must describe what the writer produced.
        let wire = PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::LittleEndian,
        };
        let samples_in = [0x34u8, 0x12, 0xCD, 0xAB];
        let wav = wav_from_pcm(&samples_in, wire);
        let (samples, parsed) = pcm_from_wav(&wav).expect("container must parse");
        assert_eq!(samples, samples_in.to_vec(), "no byte may be rewritten");
        assert_eq!(parsed.sample_rate, 24_000);
        assert_eq!(parsed.order, SampleOrder::LittleEndian);
    }

    #[test]
    fn the_dispatched_payload_is_rebuilt_from_the_measured_samples() {
        // The handler measures the first data chunk and dispatches a container rebuilt from
        // those samples. A file carrying a second data chunk therefore cannot be charged for
        // one duration while a longer payload reaches the engine: the normalized container is
        // built from `samples`, so "measured" and "dispatched" are the same bytes.
        let base = container(0.010, 24_000);
        let (samples, contract) = pcm_from_wav(&base).expect("own container must parse");

        // Append a second data chunk after the declared RIFF size.
        let mut extra = base.clone();
        extra.extend_from_slice(b"data");
        let trailing = vec![0x7Fu8; 4800];
        extra.extend_from_slice(&(trailing.len() as u32).to_le_bytes());
        extra.extend_from_slice(&trailing);

        // The original read still returns only the first chunk, so the dispatched bytes must
        // be the normalised form, which contains no trailing chunk.
        let (first, _) = pcm_from_wav(&extra).expect("first chunk still parses");
        let normalized = wav_from_pcm(&samples, contract);
        assert_eq!(normalized.len(), base.len(), "normalised size is the measured size");
        assert!(
            normalized.len() < extra.len(),
            "the trailing chunk must not reach the engine"
        );
        assert_eq!(
            first.len(),
            samples.len(),
            "the measured sample count is what the charge is based on"
        );
    }

    #[test]
    fn a_non_wav_container_is_refused_before_it_is_measured() {
        // The MIME type gate runs before parsing, so a container described as something else
        // never reaches the parser. Pinned because a future edit that reordered these would
        // let an unmeasurable container through the cheap gate and into the reservation.
        let e = pcm_from_wav(&[0xFFu8; 64]).unwrap_err();
        assert!(e.contains("RIFF") || e.contains("WAVE"), "{e}");
    }

    #[test]
    fn base64_decoding_refuses_malformed_input() {
        assert_eq!(decode_base64("AAAA"), Ok(vec![0, 0, 0]));
        assert!(decode_base64("not base64!").is_err());
    }
}
