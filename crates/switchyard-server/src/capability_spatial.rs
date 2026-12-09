//! Embodied spatial reasoning as a capability surface (Google Robotics ER).
//!
//! This is **not** a chat lane with an image attached. The caller submits a scene and a
//! spatial task; the capability's declared instruction is what turns that task into the
//! provider's exact JSON output contract; and the response is parsed and validated against
//! that contract before it is returned.
//!
//! Two properties follow from that and neither is optional:
//!
//! * **Free text is refused.** A caller that asked for coordinates and received prose has
//!   been handed something it cannot use, and a 200 containing prose is worse than a refusal
//!   because it looks like success. Every response is checked for the shape the task requires.
//! * **Nothing here actuates anything.** The surface returns coordinates and nothing else. It
//!   has no actuator surface, no command channel and no downstream device credential, so the
//!   most a hostile scene can achieve is a wrong answer.
//!
//! The image is bounded by `max_image_bytes` before any reservation, because an unbounded
//! scene is an unbounded token charge on a metered lane.

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use switchyard_llm_client::{estimate_input_tokens, reported_input_tokens};
use switchyard_runner::capability::ResolvedCapability;

use crate::ServerState;
use crate::capability_admission::{
    contract_error, error_body, reconcile_physical_call, release_if_not_dispatched,
    reserve_physical_call_for, upstream_contract_error,
};
use crate::capability_surfaces::{no_dispatchable_engine, unknown_capability};

/// The spatial tasks this surface will answer.
///
/// A closed set, because each task carries a different output contract and validating a
/// response requires knowing which one was asked for. An open-ended `task` string would make
/// response validation impossible, and validation is the reason this surface exists rather
/// than a chat route.
const TASKS: &[(&str, &str)] = &[
    (
        "point",
        "Return JSON of the form {\"points\":[{\"x\":<0..1>,\"y\":<0..1>,\"label\":<string>}]} \
         naming each point the instruction refers to. Coordinates are normalised to the image.",
    ),
    (
        "box",
        "Return JSON of the form {\"boxes\":[{\"x_min\":<0..1>,\"y_min\":<0..1>,\
         \"x_max\":<0..1>,\"y_max\":<0..1>,\"label\":<string>}]} for each region.",
    ),
    (
        "trajectory",
        "Return JSON of the form {\"trajectory\":[{\"x\":<0..1>,\"y\":<0..1>}]} listing the \
         waypoints in order from start to goal.",
    ),
];

/// A spatial request.
#[derive(Debug, Deserialize)]
pub struct SpatialRequest {
    /// Public capability id.
    model: String,
    /// Which spatial task to answer. Selects the output contract.
    task: String,
    /// The instruction in natural language, e.g. "the cup left of the sink".
    instruction: String,
    /// The scene, as base64 with its media type.
    image: ScenePayload,
}

/// An inline scene image.
#[derive(Debug, Deserialize)]
pub struct ScenePayload {
    /// Base64 image bytes.
    data: String,
    /// IANA media type, e.g. `image/jpeg`.
    mime_type: String,
}

/// `POST /v1/spatial` — a structured spatial answer about a scene.
pub(crate) async fn spatial(
    State(state): State<ServerState>,
    body: std::result::Result<Json<SpatialRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(parsed) => parsed,
        Err(error) => return contract_error(StatusCode::BAD_REQUEST, error.body_text()),
    };
    let Some(capability) = state.runner.capability(&request.model) else {
        return unknown_capability(&request.model, &state.capability_ids);
    };
    if !capability.serves_spatial() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "capability {} serves {:?}, not spatial reasoning",
                capability.id, capability.format
            ),
        );
    }
    // The task decides the output contract, so an unknown task cannot be validated and must
    // not be forwarded: the provider would answer something and we would not know if it was
    // the right shape.
    let Some((_, task_contract)) = TASKS.iter().find(|(name, _)| *name == request.task) else {
        let known: Vec<&str> = TASKS.iter().map(|(name, _)| *name).collect();
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "task {:?} is not a spatial task this surface answers; it answers {}",
                request.task,
                known.join(", ")
            ),
        );
    };
    if request.instruction.trim().is_empty() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "instruction is empty, so there is no spatial question to answer".to_string(),
        );
    }
    let Ok(image) = decode_base64(&request.image.data) else {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "image.data is not valid base64".to_string(),
        );
    };
    if image.is_empty() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "image carries no bytes".to_string(),
        );
    }
    // The media type decides whether this is an image at all. Forwarding an arbitrary blob
    // and letting the provider refuse it would spend a call to learn what is checkable here.
    let mime = request.image.mime_type.to_ascii_lowercase();
    if !mime.starts_with("image/") {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!("image.mime_type {mime:?} is not an image type"),
        );
    }
    if let Some(limit) = capability.max_image_bytes
        && image.len() as u64 > limit
    {
        return contract_error(
            StatusCode::BAD_REQUEST,
            format!(
                "image is {} bytes but capability {} accepts at most {limit}",
                image.len(),
                capability.id
            ),
        );
    }
    let Some(primary) = capability.targets.first() else {
        return no_dispatchable_engine(capability);
    };

    // The instruction the model sees is the capability's own contract plus the caller's
    // question. The output contract is appended here rather than trusted from the caller, so
    // the response shape and the validator below cannot disagree.
    let declared = capability.task_prefix.as_deref().unwrap_or_default();
    let instruction = if declared.is_empty() {
        format!("{task_contract}\n\n{}", request.instruction.trim())
    } else {
        format!("{declared}\n\n{task_contract}\n\n{}", request.instruction.trim())
    };

    let payload = json!({
        "contents": [{
            "role": "user",
            "parts": [
                {"text": instruction},
                {"inlineData": {"mimeType": mime, "data": &request.image.data}},
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
        }
    });

    // Reserve the text and the image. The image estimate is its base64 length over four,
    // which is the same bound the rest of this server uses for opaque payloads: it is a
    // deliberate over-estimate, and over-reserving a metered lane is the safe direction.
    let text_tokens = estimate_input_tokens(&payload);
    let image_tokens = (request.image.data.len() as u64).div_ceil(4);
    let estimated = text_tokens.saturating_add(image_tokens);
    let ticket = match reserve_physical_call_for(capability, primary, 0, estimated) {
        Ok(ticket) => ticket,
        Err(refusal) => return *refusal,
    };

    let client = match state.capability_http_for(primary.timeout_seconds) {
        Ok(client) => client,
        Err(message) => return contract_error(StatusCode::BAD_GATEWAY, message),
    };
    let mut builder = client.post(&primary.url).json(&payload);
    if let Some(environment) = &primary.api_key_env
        && let Ok(credential) = std::env::var(environment)
    {
        builder = builder.header("x-goog-api-key", credential);
    }
    let response = match builder.send().await {
        Ok(response) => response,
        Err(error) => {
            let refunded = release_if_not_dispatched(primary, &ticket, &error);
            return error_body(
                StatusCode::BAD_GATEWAY,
                format!(
                    "capability {} is unreachable: {} (reservation {})",
                    capability.id,
                    error,
                    if refunded {
                        "released: never dispatched"
                    } else {
                        "retained: dispatch possible"
                    }
                ),
                "upstream_error",
            );
        }
    };
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let body = match response.bytes().await {
        Ok(body) => body,
        Err(error) => {
            return error_body(
                StatusCode::BAD_GATEWAY,
                format!("capability {} body could not be read: {error}", capability.id),
                "upstream_error",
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
    if let Some(reported) = reported_input_tokens(&value) {
        reconcile_physical_call(primary, &ticket, reported);
    }

    // The provider was asked for JSON, but asking is not receiving: the transport can drop
    // `responseMimeType` or the model can emit prose. Parse, then validate the shape the task
    // requires, and refuse anything else rather than passing it through.
    let text = match response_text(&value) {
        Some(text) => text,
        None => {
            return upstream_contract_error(
                capability,
                "no candidate text in the spatial response",
            );
        }
    };
    let answer: Value = match serde_json::from_str(text.trim()) {
        Ok(answer) => answer,
        Err(_) => {
            return upstream_contract_error(
                capability,
                "spatial response is not JSON; a caller that asked for coordinates cannot use prose",
            );
        }
    };
    if let Err(reason) = validate_spatial_answer(&answer, &request.task) {
        return upstream_contract_error(capability, &reason);
    }
    (StatusCode::OK, Json(answer)).into_response()
}

/// Where the candidate text is, for both the v1beta and v1 envelope shapes.
fn response_text(value: &Value) -> Option<&str> {
    let parts = value["candidates"][0]["content"]["parts"].as_array()?;
    parts
        .iter()
        .find_map(|part| part["text"].as_str())
        .or_else(|| parts.first().and_then(|part| part["text"].as_str()))
}

/// Validates an answer against the contract of the task that was asked.
///
/// Each arm asserts the field exists, is an array, and that every element carries the
/// numeric range the task defines. A response that names the right field but whose
/// coordinates are out of range is not usable by a caller mapping them onto an image, so range
/// is part of validity rather than a formatting nicety.
fn validate_spatial_answer(answer: &Value, task: &str) -> Result<(), String> {
    let unit = |value: &Value, field: &str| -> Result<(), String> {
        let number = value[field].as_f64().ok_or_else(|| {
            format!("spatial answer element is missing numeric {field:?}: {value}")
        })?;
        if !(0.0..=1.0).contains(&number) {
            return Err(format!(
                "spatial answer {field} is {number}, outside the normalised range 0..=1"
            ));
        }
        Ok(())
    };
    match task {
        "point" => {
            let points = answer["points"]
                .as_array()
                .ok_or_else(|| "spatial answer carries no 'points' array".to_string())?;
            if points.is_empty() {
                return Err("spatial answer carries an empty 'points' array".to_string());
            }
            for point in points {
                unit(point, "x")?;
                unit(point, "y")?;
            }
            Ok(())
        }
        "box" => {
            let boxes = answer["boxes"]
                .as_array()
                .ok_or_else(|| "spatial answer carries no 'boxes' array".to_string())?;
            if boxes.is_empty() {
                return Err("spatial answer carries an empty 'boxes' array".to_string());
            }
            for region in boxes {
                unit(region, "x_min")?;
                unit(region, "y_min")?;
                unit(region, "x_max")?;
                unit(region, "y_max")?;
                let (x_min, x_max) = (
                    region["x_min"].as_f64().unwrap_or_default(),
                    region["x_max"].as_f64().unwrap_or_default(),
                );
                let (y_min, y_max) = (
                    region["y_min"].as_f64().unwrap_or_default(),
                    region["y_max"].as_f64().unwrap_or_default(),
                );
                if x_max < x_min || y_max < y_min {
                    return Err(format!(
                        "spatial answer box has inverted bounds: {region}"
                    ));
                }
            }
            Ok(())
        }
        "trajectory" => {
            let points = answer["trajectory"]
                .as_array()
                .ok_or_else(|| "spatial answer carries no 'trajectory' array".to_string())?;
            if points.len() < 2 {
                return Err(
                    "spatial answer trajectory needs at least a start and a goal".to_string(),
                );
            }
            for point in points {
                unit(point, "x")?;
                unit(point, "y")?;
            }
            Ok(())
        }
        other => Err(format!("unknown spatial task {other:?}")),
    }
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

    #[test]
    fn a_point_answer_must_carry_normalised_points() {
        assert!(
            validate_spatial_answer(&json!({"points":[{"x":0.5,"y":0.25}]}), "point").is_ok()
        );
        // Out of range: not usable against an image.
        assert!(
            validate_spatial_answer(&json!({"points":[{"x":1.5,"y":0.25}]}), "point").is_err()
        );
        // Right field, wrong type.
        assert!(
            validate_spatial_answer(&json!({"points":[{"x":"left","y":0.25}]}), "point").is_err()
        );
        // Missing field entirely.
        assert!(validate_spatial_answer(&json!({"boxes":[]}), "point").is_err());
        // Empty is not an answer.
        assert!(validate_spatial_answer(&json!({"points":[]}), "point").is_err());
    }

    #[test]
    fn a_box_answer_must_not_have_inverted_bounds() {
        assert!(
            validate_spatial_answer(
                &json!({"boxes":[{"x_min":0.1,"y_min":0.2,"x_max":0.4,"y_max":0.6}]}),
                "box"
            )
            .is_ok()
        );
        assert!(
            validate_spatial_answer(
                &json!({"boxes":[{"x_min":0.4,"y_min":0.2,"x_max":0.1,"y_max":0.6}]}),
                "box"
            )
            .is_err(),
            "x_max below x_min is an inverted box, not a region"
        );
    }

    #[test]
    fn a_trajectory_needs_at_least_two_waypoints() {
        assert!(
            validate_spatial_answer(&json!({"trajectory":[{"x":0.1,"y":0.1}]}), "trajectory")
                .is_err(),
            "a single waypoint is not a path"
        );
        assert!(
            validate_spatial_answer(
                &json!({"trajectory":[{"x":0.1,"y":0.1},{"x":0.9,"y":0.9}]}),
                "trajectory"
            )
            .is_ok()
        );
    }

    #[test]
    fn prose_is_refused_because_it_cannot_be_used_as_coordinates() {
        // The validator operates on a parsed Value; the caller path refuses non-JSON before
        // this point. What is asserted here is that a JSON value with the wrong shape is not
        // silently accepted as an answer.
        assert!(validate_spatial_answer(&json!({"answer":"the cup is on the left"}), "point").is_err());
    }

    #[test]
    fn an_unknown_task_has_no_output_contract() {
        assert!(validate_spatial_answer(&json!({"points":[]}), "teleport").is_err());
    }
}
