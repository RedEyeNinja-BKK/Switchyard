//! Named typed decision lanes.
//!
//! `/v1/decision` selects a target through a route: it takes a wire format and a raw provider
//! request and answers with the routing outcome. That is the right surface when the caller
//! does not know which engine should answer.
//!
//! This surface is the other case. The caller knows **which** judge it wants and asks for it by
//! name, sending a typed request and receiving a typed response:
//!
//! ```text
//! POST /v1/decisions/{name}
//! {"input": <any>, "questions": {"<id>": {"instructions": <any>, "kind": {"type": "boolean"}}}}
//! ```
//!
//! Three properties follow from that and are why this is a separate module rather than a
//! branch in the route surface:
//!
//! * **No selection.** There is nothing to choose between, so there is no algorithm, no
//!   candidate order and no fallback. A lane that failed is reported as failed; silently
//!   advancing to a different model would answer a question the caller did not ask of it.
//! * **Typed, not textual.** The answer is a [`DecisionResponse`] with a value per question.
//!   Prose is not a decision, and this surface never renders one.
//! * **Named.** The name is the configured decision target name, which is also what a route
//!   uses to reference it as a judge, so a deployment has one vocabulary rather than two.

use std::collections::BTreeMap;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use switchyard_protocol::{DecisionQuestion, DecisionRequest};

use crate::ServerState;
use crate::capability_admission::{contract_error, error_body};

/// A typed decision request addressed to one lane.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDecisionRequest {
    /// Material to evaluate. Passed through as the provider's `state`/`input`.
    input: Value,
    /// Independent questions, keyed by caller id.
    questions: BTreeMap<String, QuestionSpec>,
}

/// One question: shared instructions and the expected answer shape.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuestionSpec {
    /// Structured or textual instructions for this question.
    instructions: Value,
    /// The expected answer shape, in the protocol's own tagged form.
    kind: Value,
}

/// `POST /v1/decisions/{name}`
pub(crate) async fn named_decision(
    State(state): State<ServerState>,
    axum::extract::Path(name): axum::extract::Path<String>,
    body: std::result::Result<axum::Json<NamedDecisionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let axum::Json(request) = match body {
        Ok(parsed) => parsed,
        Err(error) => return contract_error(StatusCode::BAD_REQUEST, error.body_text()),
    };
    let Some(lane) = state.runner.decision_lane(&name) else {
        let mut available: Vec<&str> = state.runner.decision_lane_names().collect();
        available.sort_unstable();
        return error_body(
            StatusCode::NOT_FOUND,
            format!(
                "No decision lane named {name}. Available lanes: {}",
                if available.is_empty() {
                    "(none configured)".to_string()
                } else {
                    available.join(", ")
                }
            ),
            "model_not_found",
        );
    };
    if request.questions.is_empty() {
        return contract_error(
            StatusCode::BAD_REQUEST,
            "questions is empty, so there is nothing to decide".to_string(),
        );
    }

    // The kind is the protocol's tagged enum; deserialising it here rather than forwarding the
    // raw JSON means a caller cannot send a shape the provider would answer in a way this
    // surface's own response types could not describe.
    let mut questions = BTreeMap::new();
    for (id, spec) in request.questions {
        let kind = match serde_json::from_value::<switchyard_protocol::DecisionKind>(spec.kind) {
            Ok(kind) => kind,
            Err(error) => {
                return contract_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "question {id:?} has an unusable kind: {error}; expected one of \
                         boolean, choice, score, noul"
                    ),
                );
            }
        };
        questions.insert(
            id,
            DecisionQuestion {
                instructions: spec.instructions,
                kind,
            },
        );
    }

    let asked: Vec<String> = questions.keys().cloned().collect();
    let decision = DecisionRequest {
        model: Some(lane.model.clone()),
        input: request.input,
        questions,
    };

    match lane.client.call(decision).await {
        Ok(response) => {
            // Every question that was asked must be answered. A partial map would let a
            // caller treat a missing answer as an abstention, which the provider never said.
            let missing = unanswered(&asked, &response.answers);
            if !missing.is_empty() {
                return error_body(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "decision lane {name} returned no answer for {}; a partial response is \
                         not an abstention",
                        missing.join(", ")
                    ),
                    "upstream_contract_error",
                );
            }
            (StatusCode::OK, axum::Json(response)).into_response()
        }
        Err(error) => error_body(
            StatusCode::BAD_GATEWAY,
            format!("decision lane {name} failed: {error}"),
            "upstream_error",
        ),
    }
}

/// Question ids that were asked for but not answered.
///
/// A pure function because it is the one part of this module worth asserting directly: a
/// provider that silently drops a question would otherwise look like an abstention, and an
/// abstention is a decision the caller can act on. Duplicated ids cannot occur (the map keys
/// them), so this compares sets.
fn unanswered<'a>(asked: &'a [String], answered: &BTreeMap<String, switchyard_protocol::DecisionAnswer>) -> Vec<&'a str> {
    asked
        .iter()
        .filter(|id| !answered.contains_key(id.as_str()))
        .map(String::as_str)
        .collect()
}

/// The listing form for the decision lanes, so a caller can discover names.
///
/// Rendered from the same map the endpoint resolves, so a name that appears here is one the
/// endpoint will actually serve.
pub(crate) fn lane_listing(state: &ServerState) -> Value {
    let mut names: Vec<&str> = state.runner.decision_lane_names().collect();
    names.sort_unstable();
    let data: Vec<Value> = names
        .iter()
        .map(|name| {
            let model = state
                .runner
                .decision_lane(name)
                .map(|lane| lane.model.to_string())
                .unwrap_or_default();
            json!({"id": name, "model": model})
        })
        .collect();
    json!({"object": "list", "data": data})
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_protocol::{BooleanEstimate, DecisionAnswer, DecisionValue};

    fn answer() -> DecisionAnswer {
        DecisionAnswer {
            value: DecisionValue::Boolean(BooleanEstimate::Value(true)),
            provider_confidence: None,
        }
    }

    #[test]
    fn a_question_with_no_answer_is_reported_not_treated_as_abstention() {
        let asked = vec!["a".to_string(), "b".to_string()];
        let mut answered = BTreeMap::new();
        answered.insert("a".to_string(), answer());
        assert_eq!(unanswered(&asked, &answered), vec!["b"]);
    }

    #[test]
    fn a_fully_answered_request_reports_nothing_missing() {
        let asked = vec!["a".to_string()];
        let mut answered = BTreeMap::new();
        answered.insert("a".to_string(), answer());
        assert!(unanswered(&asked, &answered).is_empty());
    }

    #[test]
    fn an_answer_nobody_asked_for_is_not_a_completion() {
        let asked = vec!["a".to_string()];
        let mut answered = BTreeMap::new();
        answered.insert("other".to_string(), answer());
        assert_eq!(
            unanswered(&asked, &answered),
            vec!["a"],
            "an answer under a different id must not satisfy the question that was asked"
        );
    }
}
