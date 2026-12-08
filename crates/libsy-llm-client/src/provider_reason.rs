// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The provider's own account of why it refused a request, reduced to a closed vocabulary.
//!
//! A provider answers a refusal with prose, a status and — sometimes — a structured code. The
//! prose is not usable downstream: it is unbounded, it is occasionally wrong, and it can quote
//! the request that produced it, which is exactly what the diagnostic redactor exists to keep
//! out of logs. So the classification happens here, at the boundary where the raw body still
//! exists, and only the bounded answer travels further.
//!
//! Two rules govern every arm below:
//!
//! * A reason is only claimed from a marker the provider actually publishes. An unrecognised
//!   status or code stays [`ProviderReason::Unknown`] rather than being guessed into a quota or
//!   entitlement failure — a guess in that direction authorizes a paid leg on a false premise.
//! * Nothing here changes routing. The outcome vocabulary that gates credential blocks and
//!   terminal legs is untouched; this is classification that an operator, a metric and the
//!   decision record can group by.
//!
//! Scope is deliberately not inferred here. Whether an exhausted allowance belongs to a model
//! or to the whole account is a fact about configuration (which quota domain the target bills
//! to), not about a slug or a status code, so [`ProviderReason::ModelQuotaExhausted`] is only
//! reported where the provider itself scoped the limit to a model.

use switchyard_protocol::client::LlmClientError;

/// Why a provider refused a request, in the provider's own terms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderReason {
    /// The provider stated that the account's allowance for the window is spent.
    AccountAllowanceExhausted,
    /// The provider stated that one model's quota for the window is spent.
    ///
    /// Reported only when the refusal positively names a model-scoped limit. Google's Free
    /// tier, for instance, allocates daily requests per model and says so.
    ModelQuotaExhausted,
    /// The provider is rate limiting: a window that refills, not a spent budget.
    Throttled,
    /// The provider does not support something this request requires.
    Incompatible,
    /// The provider requires a continuation this request did not carry.
    ///
    /// The measured family is a reasoning or tool-call continuation whose identifier was not
    /// replayed. It is not a malformed request: the same bytes are correct in a conversation
    /// that keeps its state.
    ContinuationRequired,
    /// The credential was rejected, or its entitlement does not cover this use.
    AuthenticationFailed,
    /// The provider's infrastructure is unavailable, in a way a later attempt may survive.
    TransientUnavailable,
    /// The request itself is invalid in the provider's canonical terms.
    InvalidRequest,
    /// The provider refused for a reason this code cannot substantiate.
    Unknown,
}

impl ProviderReason {
    /// The stable, value-free code carried into logs and decision records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AccountAllowanceExhausted => "provider_account_allowance_exhausted",
            Self::ModelQuotaExhausted => "provider_model_quota_exhausted",
            Self::Throttled => "provider_throttled",
            Self::Incompatible => "provider_incompatible",
            Self::ContinuationRequired => "provider_continuation_required",
            Self::AuthenticationFailed => "provider_auth_failed",
            Self::TransientUnavailable => "provider_unavailable",
            Self::InvalidRequest => "provider_invalid_request",
            Self::Unknown => "unknown",
        }
    }

    /// Whether this reason states that an allowance is spent rather than momentarily short.
    pub const fn is_exhaustion(self) -> bool {
        matches!(
            self,
            Self::AccountAllowanceExhausted | Self::ModelQuotaExhausted
        )
    }
}

/// How much of a credential a provider's refusal covers.
///
/// Kept separate from [`ProviderReason`] because the two answer different questions: the reason
/// says what the provider refused, the scope says how far the refusal reaches. A spent free-tier
/// allowance and a spent account balance are both "exhausted", and they block very different
/// sets of models.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderScope {
    /// Every model on the credential.
    Account,
    /// The free-model allowance only; paid models on the same credential still serve.
    FreeAllowance,
    /// One model's own allocation.
    Model,
    /// The provider stated no scope this code can substantiate.
    Unknown,
}

impl ProviderScope {
    /// The stable, value-free code carried into logs and decision records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Account => "account",
            Self::FreeAllowance => "free_allowance",
            Self::Model => "model",
            Self::Unknown => "unknown",
        }
    }
}

/// Classify a refusal together with the scope the provider itself stated.
///
/// The scope is taken only from a marker the provider publishes: Google's structured
/// `DailyQuota` condition, OpenRouter's `limit_source`, or a billing code whose published
/// meaning is the account. A scope that is not stated stays [`ProviderScope::Unknown`], and no
/// block is derived from it, because guessing the scope upward is how one model's spent budget
/// takes a whole credential down.
pub fn classify_with_scope(status: u16, body: &str) -> (ProviderReason, ProviderScope) {
    let limit_source = limit_source(body);
    // Google states the scope structurally: its daily quota is allocated either to the project
    // or to one model. That is a configuration fact the body carries, so it is read from the
    // condition rather than inferred from the status or the slug.
    if let Some(google) = crate::google::parse(Some(status), body)
        && google.condition == crate::google::GoogleCondition::DailyQuota
    {
        return match google.quota_scope {
            crate::google::GoogleQuotaScope::Project => (
                ProviderReason::AccountAllowanceExhausted,
                ProviderScope::Account,
            ),
            _ => (ProviderReason::ModelQuotaExhausted, ProviderScope::Model),
        };
    }
    // A 403 that names a budget is an account cap, not a rejected key. Treating it as an auth
    // failure would let a policy refusal be evaded by trying another credential.
    if status == 403
        && let Some(source) = limit_source.as_deref()
    {
        let scope = if source.starts_with("openrouter_free_tier") {
            ProviderScope::FreeAllowance
        } else {
            ProviderScope::Account
        };
        return (ProviderReason::AccountAllowanceExhausted, scope);
    }

    let reason = classify(status, body);
    // A 402 reaches this point as `AccountAllowanceExhausted` from the status alone. That is
    // the right telemetry shape but not enough to authorize a spend: providers answer 402 for
    // a missing payment method, a plan that does not cover the call, a seat or region
    // restriction, and a genuine balance wall alike. Only a body that states a balance fact is
    // affirmative here; an unmarked, generic or ambiguous 402 fails closed as `Unknown`,
    // because this value is what a terminal policy reads.
    //
    // A body that names a credential, permission or policy fact is a contradiction even when a
    // balance phrase co-occurs: two conflicting statements are ambiguous, and ambiguity must
    // fail closed.
    let reason = if status == 402 && reason == ProviderReason::AccountAllowanceExhausted {
        let contradiction = refusal_code(body).as_deref().is_some_and(is_contradiction);
        if contradiction {
            classify_contradiction(&refusal_code(body))
        } else if names_balance_exhaustion(&limit_source, body) {
            ProviderReason::AccountAllowanceExhausted
        } else {
            ProviderReason::Unknown
        }
    } else {
        reason
    };
    let scope = match reason {
        ProviderReason::AccountAllowanceExhausted => match limit_source.as_deref() {
            Some(source) if source.starts_with("openrouter_free_tier") => {
                ProviderScope::FreeAllowance
            }
            _ => ProviderScope::Account,
        },
        ProviderReason::ModelQuotaExhausted => ProviderScope::Model,
        _ => ProviderScope::Unknown,
    };
    (reason, scope)
}

/// The provider's own name for the allowance a refusal drew on, when it published one.
fn limit_source(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            value["error"]["metadata"]["limit_source"]
                .as_str()
                .map(str::to_ascii_lowercase)
        })
}

/// The refusal's own code, from the three spellings providers actually publish.
///
/// Lowered, and unread: no meaning is assigned here. A payment status can arrive with an
/// `error.code` (`invalid_request_error`), an `error.type` (`authentication_error`) or a sibling
/// `error_type`, and which of those is present is provider-specific. Reducing the value to a
/// reason here would flatten exactly the distinction a spend decision needs.
pub fn refusal_code(body: &str) -> Option<String> {
    let value = serde_json::from_str::<serde_json::Value>(body).ok()?;
    value["error"]["code"]
        .as_str()
        .or_else(|| value["error"]["type"].as_str())
        .or_else(|| value["error_type"].as_str())
        .or_else(|| value["error"]["error_type"].as_str())
        .map(str::to_ascii_lowercase)
}

/// Codes providers publish for a request they consider malformed.
///
/// Closed and drawn from published documentation. A 400 carrying something else is not
/// classified here: "the provider said 400" is not evidence that the canonical request was
/// wrong, and calling it invalid is what hides a provider-specific incompatibility.
const MALFORMED_CODES: &[&str] = &[
    "invalid_request_error",
    "invalid_request",
    "invalid_parameter",
    "invalid_value",
    "missing_required_parameter",
    "bad_request",
];

/// Codes that name a continuation the provider needed and did not receive.
const CONTINUATION_CODES: &[&str] = &[
    "missing_reasoning_replay",
    "reasoning_required",
    "previous_response_not_found",
    "previous_response_id_required",
    "missing_tool_result",
    "tool_call_not_found",
];

/// Words that name a capability the provider does not have, in a 400/404/405.
///
/// Matched against the provider's own short `code`/`type` first and its message second. Kept
/// to phrases that a provider uses for an unsupported operation; a bare "unsupported" in free
/// prose is not enough, because that is how a malformed value is described too.
const INCOMPATIBLE_MARKERS: &[&str] = &[
    "unsupported_feature",
    "unsupported_capability",
    "unsupported_parameter",
    "unsupported_value",
    "unsupported_model",
    "not_supported",
    "does_not_support",
    "does not support",
    "unknown_parameter",
    "unknown_field",
    "model_not_found",
    "no_such_model",
    "unrecognized request argument",
];

/// Classify one provider refusal.
///
/// `status` is the HTTP status; `body` is the provider's response body as received. The body is
/// read here and not retained: the returned value carries no message, identifier or credential.
pub fn classify(status: u16, body: &str) -> ProviderReason {
    let document = serde_json::from_str::<serde_json::Value>(body).ok();
    let error = document.as_ref().and_then(|value| value.get("error"));
    let code = error
        .and_then(|error| {
            error
                .get("code")
                .and_then(serde_json::Value::as_str)
                .or_else(|| error.get("type").and_then(serde_json::Value::as_str))
        })
        .map(str::to_ascii_lowercase);
    let message = error
        .and_then(|error| error.get("message").and_then(serde_json::Value::as_str))
        .unwrap_or_default()
        .to_ascii_lowercase();
    let limit_source = error
        .and_then(|error| {
            error
                .get("metadata")
                .and_then(|metadata| metadata.get("limit_source"))
        })
        .and_then(serde_json::Value::as_str)
        .map(str::to_ascii_lowercase);

    match status {
        // Rejected credential or an entitlement that does not cover this use. Both are
        // configuration facts: neither improves by being sent again.
        401 | 403 => ProviderReason::AuthenticationFailed,
        // The account's balance, which every model on the credential shares.
        //
        // Status-first on purpose: this reading feeds the telemetry contract, where "the
        // provider answered 402" is a useful fact about the refusal's shape regardless of why.
        // The narrower, spend-authorizing reading lives in [`classify_with_scope`], which is the
        // one an attempt trace carries.
        402 => ProviderReason::AccountAllowanceExhausted,
        404 | 405 => {
            if names_any(&code, &message, INCOMPATIBLE_MARKERS) {
                ProviderReason::Incompatible
            } else {
                ProviderReason::Unknown
            }
        }
        408 | 425 => ProviderReason::TransientUnavailable,
        429 => {
            if names_exhausted_allowance(limit_source.as_deref(), &code, &message) {
                ProviderReason::AccountAllowanceExhausted
            } else if scopes_limit_to_one_model(body) {
                ProviderReason::ModelQuotaExhausted
            } else {
                ProviderReason::Throttled
            }
        }
        400 | 412 | 422 => {
            if names_any(&code, &message, CONTINUATION_CODES) {
                ProviderReason::ContinuationRequired
            } else if names_any(&code, &message, INCOMPATIBLE_MARKERS) {
                ProviderReason::Incompatible
            } else if code
                .as_deref()
                .is_some_and(|code| MALFORMED_CODES.contains(&code))
            {
                ProviderReason::InvalidRequest
            } else {
                // A 400 the provider did not explain in a term this code knows. Reported as
                // unknown rather than as a malformed canonical request: the request may be
                // perfectly well formed for a provider that expected something else.
                ProviderReason::Unknown
            }
        }
        status if (500..600).contains(&status) => {
            // A provider that masks a permanent condition behind a 5xx names the real cause
            // in a sibling field. That is not a transient infrastructure fault.
            let cause = crate::run::canonical_error_type(body)
                .map(str::to_ascii_lowercase)
                .or(code);
            match cause.as_deref() {
                Some("authentication" | "permission_denied") => {
                    ProviderReason::AuthenticationFailed
                }
                Some("payment_required" | "insufficient_quota") => {
                    ProviderReason::AccountAllowanceExhausted
                }
                _ => ProviderReason::TransientUnavailable,
            }
        }
        _ => ProviderReason::Unknown,
    }
}

/// The bounded reason behind a client error, when it has one.
///
/// Only an upstream refusal carries a provider's own account of itself. Local outcomes — a
/// spent local budget, a minute window, a translation failure — already have codes of their
/// own and must not be dressed up as provider statements.
pub fn reason_code(error: &LlmClientError) -> Option<&'static str> {
    match error {
        LlmClientError::UpstreamHttp { status, body, .. } => {
            Some(classify(status.as_u16(), body).as_str())
        }
        _ => None,
    }
}

/// Words that state a balance or allowance is spent, in providers' published terms.
///
/// Deliberately narrow and payment-specific. This is not a keyword net over provider prose:
/// every phrase here names money or a spend window, and a body that says only "payment
/// required" is not included, because that states a method is missing rather than a balance.
const BALANCE_EXHAUSTION_PHRASES: &[&str] = &[
    "insufficient balance",
    "insufficient_balance",
    "insufficient credit",
    "insufficient_credits",
    "credit balance",
    "credits exhausted",
    "balance_exhausted",
    "balance is too low",
    "exceeded your current quota",
    "billing hard limit",
];

/// Codes that publish a spent balance rather than an unclassified payment status.
const BALANCE_EXHAUSTION_CODES: &[&str] = &[
    "insufficient_quota",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "insufficient_balance",
];

/// Whether a payment-status body states that a spendable balance is spent.
fn names_balance_exhaustion(limit_source: &Option<String>, body: &str) -> bool {
    if limit_source
        .as_deref()
        .is_some_and(|source| source.starts_with("openrouter_free_tier"))
    {
        return true;
    }
    let document = serde_json::from_str::<serde_json::Value>(body).ok();
    let error = document.as_ref().and_then(|value| value.get("error"));
    let code = error
        .and_then(|error| {
            error
                .get("code")
                .and_then(serde_json::Value::as_str)
                .or_else(|| error.get("type").and_then(serde_json::Value::as_str))
        })
        .map(str::to_ascii_lowercase);
    if code
        .as_deref()
        .is_some_and(|code| BALANCE_EXHAUSTION_CODES.contains(&code))
    {
        return true;
    }
    let message = error
        .and_then(|error| error.get("message").and_then(serde_json::Value::as_str))
        .unwrap_or_default()
        .to_ascii_lowercase();
    BALANCE_EXHAUSTION_PHRASES
        .iter()
        .any(|phrase| message.contains(phrase))
}

/// Codes that state a credential, permission or policy fact rather than money.
const PAYMENT_CONTRADICTIONS: &[&str] = &[
    "authentication",
    "authentication_error",
    "authentication_failed",
    "invalid_api_key",
    "unauthenticated",
    "permission_denied",
    "insufficient_permissions",
    "forbidden",
    "content_policy",
    "content_policy_violation",
    "policy_violation",
];

fn is_contradiction(code: &str) -> bool {
    PAYMENT_CONTRADICTIONS.contains(&code)
}

/// The reason a contradiction code implies, for the 402 arm.
fn classify_contradiction(code: &Option<String>) -> ProviderReason {
    match code.as_deref() {
        Some("content_policy" | "content_policy_violation" | "policy_violation") => {
            ProviderReason::Incompatible
        }
        _ => ProviderReason::AuthenticationFailed,
    }
}

/// Whether the provider named an account-wide allowance as spent.
///
/// The OpenRouter marker is the measured one; the billing codes and the free-model sentence are
/// the published spellings of the same fact without it.
fn names_exhausted_allowance(
    limit_source: Option<&str>,
    code: &Option<String>,
    message: &str,
) -> bool {
    if limit_source.is_some_and(|source| source.starts_with("openrouter_free_tier")) {
        return true;
    }
    if code.as_deref().is_some_and(|code| {
        matches!(
            code,
            "credit_balance_exhausted"
                | "organization_spend_limit_exceeded"
                | "project_spend_limit_exceeded"
                | "organization_usage_limit_exceeded"
                | "insufficient_quota"
        )
    }) {
        return true;
    }
    message.contains("free-models-per-day") || message.contains("insufficient_quota")
}

/// Whether the provider scoped a spent quota to one model rather than the account.
///
/// Google's Free tier allocates daily requests per model; a daily `quota_exceeded` there is a
/// statement about that model, not about the pool. The distinction is taken from the provider's
/// structured condition, never from the model slug in the URL.
fn scopes_limit_to_one_model(body: &str) -> bool {
    crate::google::parse(Some(429), body).is_some_and(|error| {
        error.condition == crate::google::GoogleCondition::DailyQuota
            && !error.recovery().stop_candidate_list
    })
}

fn names_any(code: &Option<String>, message: &str, markers: &[&str]) -> bool {
    if let Some(code) = code {
        let code = code.to_ascii_lowercase();
        if markers.contains(&code.as_str()) {
            return true;
        }
    }
    markers.iter().any(|marker| message.contains(marker))
}

/// The error-class label a provider reason contributes to the operational record.
///
/// Deliberately finer than the local classes: `provider_incompatibility` and
/// `provider_invalid_request` answer different questions about the same 400, and an operator
/// deciding whether to change the request or the target needs the difference.
pub fn error_class(reason: ProviderReason) -> &'static str {
    reason.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify_body(status: u16, body: &str) -> ProviderReason {
        classify(status, body)
    }

    #[test]
    fn an_openrouter_free_tier_marker_is_an_account_allowance() {
        let reason = classify_body(
            429,
            r#"{"error":{"code":"rate_limit_exceeded","message":"rate limited","metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#,
        );
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert!(reason.is_exhaustion());
    }

    #[test]
    fn a_free_model_daily_sentence_without_metadata_is_an_account_allowance() {
        let reason = classify_body(
            429,
            r#"{"error":{"code":"upstream_error","type":"upstream_error","message":"Rate limit exceeded: free-models-per-day-high-balance."}}"#,
        );
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
    }

    #[test]
    fn a_published_billing_code_is_an_account_allowance() {
        assert_eq!(
            classify_body(429, r#"{"error":{"code":"insufficient_quota"}}"#),
            ProviderReason::AccountAllowanceExhausted
        );
    }

    #[test]
    fn a_bare_402_is_not_affirmative_exhaustion_evidence() {
        // The acceptance gap: absence of a contradictory code is not proof of a spent budget.
        // A 402 that states nothing about money is ambiguous, and ambiguity must fail closed
        // because this reason authorizes a spend.
        for body in [
            r#"{"error":{"message":"payment required"}}"#,
            r#"{}"#,
            r#""#,
            "not json at all",
            r#"{"error":{"code":"unknown_code","message":"something"}}"#,
        ] {
            let (reason, scope) = classify_with_scope(402, body);
            assert_eq!(
                reason,
                ProviderReason::Unknown,
                "an unmarked 402 must not authorize a terminal spend: {body}"
            );
            assert_eq!(scope, ProviderScope::Unknown);
            assert!(!reason.is_exhaustion());
        }
    }

    #[test]
    fn an_entitlement_or_payment_ambiguity_is_not_exhaustion() {
        for body in [
            r#"{"error":{"code":"payment_required","message":"a payment method is required"}}"#,
            r#"{"error":{"code":"invalid_request_error","message":"payment required"}}"#,
            r#"{"error":{"code":"entitlement_required","message":"plan does not include this"}}"#,
            r#"{"error":{"code":"upgrade_required","message":"upgrade to continue"}}"#,
        ] {
            let (reason, scope) = classify_with_scope(402, body);
            assert_ne!(
                reason,
                ProviderReason::AccountAllowanceExhausted,
                "an entitlement/payment ambiguity must not read as a spent allowance: {body}"
            );
            assert_eq!(scope, ProviderScope::Unknown);
        }
    }

    #[test]
    fn the_measured_deepseek_balance_wall_is_still_affirmative() {
        // The real measured shape, preserved end to end: status 402, generic code, balance
        // message. This must NOT be denied by the narrowing.
        let body = r#"{"error":{"message":"Insufficient Balance","type":"unknown_error","code":"invalid_request_error"}}"#;
        let (reason, scope) = classify_with_scope(402, body);
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(scope, ProviderScope::Account);
        assert!(reason.is_exhaustion());
    }

    #[test]
    fn a_provider_published_balance_marker_is_affirmative() {
        // Bounded, provider-documented markers, not a generic keyword net.
        for body in [
            r#"{"error":{"code":"insufficient_quota","message":"spent"}}"#,
            r#"{"error":{"code":"credit_balance_exhausted"}}"#,
            r#"{"error":{"message":"Insufficient Balance"}}"#,
            r#"{"error":{"message":"Your credit balance is too low to access the API"}}"#,
            r#"{"error":{"metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#,
        ] {
            let (reason, _) = classify_with_scope(402, body);
            assert_eq!(
                reason,
                ProviderReason::AccountAllowanceExhausted,
                "a published balance marker stays affirmative: {body}"
            );
        }
    }

    #[test]
    fn an_unrelated_provider_402_is_not_exhaustion() {
        // A 402 about a feature, a seat or a region says nothing about a spend window.
        for body in [
            r#"{"error":{"code":"region_restricted","message":"not available in your region"}}"#,
            r#"{"error":{"code":"seat_limit","message":"no seats available"}}"#,
            r#"{"error":{"code":"feature_disabled","message":"disabled for this org"}}"#,
        ] {
            assert_ne!(
                classify_with_scope(402, body).0,
                ProviderReason::AccountAllowanceExhausted,
                "an unrelated 402 is not a balance wall: {body}"
            );
        }
    }

    #[test]
    fn a_402_naming_both_auth_and_a_balance_phrase_fails_closed() {
        // Two conflicting statements are ambiguous, not affirmative. A body that says the key
        // is wrong while quoting a balance is exactly the shape a guardrail can imitate, so
        // the spend path must refuse it even though a balance phrase is present.
        let body = r#"{"error":{"code":"authentication_error","message":"Insufficient Balance"}}"#;
        let (reason, scope) = classify_with_scope(402, body);
        assert_ne!(
            reason,
            ProviderReason::AccountAllowanceExhausted,
            "contradiction outranks a co-occurring balance phrase"
        );
        assert_eq!(reason, ProviderReason::AuthenticationFailed);
        assert_eq!(scope, ProviderScope::Unknown);

        // The same conflict with a policy code resolves to the policy reading.
        let body = r#"{"error":{"code":"content_policy_violation","message":"insufficient balance"}}"#;
        let (reason, _) = classify_with_scope(402, body);
        assert_ne!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(reason, ProviderReason::Incompatible);
    }

    #[test]
    fn the_scope_qualified_reading_differs_from_the_telemetry_reading_on_purpose() {
        // classify() must keep its status-first shape: it feeds the log line and the metric,
        // where "the provider answered 402" is the useful fact. Only the scope-qualified
        // reading, which an attempt trace carries, decides spend.
        let bare = r#"{"error":{"message":"payment required"}}"#;
        assert_eq!(classify(402, bare), ProviderReason::AccountAllowanceExhausted);
        assert_eq!(classify_with_scope(402, bare).0, ProviderReason::Unknown);
    }

    #[test]
    fn a_balance_refusal_is_an_account_allowance() {
        assert_eq!(
            classify_body(402, r#"{"error":{"message":"payment required"}}"#),
            ProviderReason::AccountAllowanceExhausted
        );
    }

    #[test]
    fn a_google_daily_quota_scoped_to_one_model_is_model_scoped() {
        // Google's Free tier allocates daily requests per model; the condition names the
        // model, so this must not be reported as the account running out.
        let reason = classify_body(
            429,
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"quota","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}"#,
        );
        assert_eq!(reason, ProviderReason::ModelQuotaExhausted);
        assert!(reason.is_exhaustion());
    }

    #[test]
    fn a_bare_throttle_stays_a_throttle() {
        assert_eq!(
            classify_body(429, r#"{"error":{"code":"rate_limit_exceeded"}}"#),
            ProviderReason::Throttled
        );
        assert_eq!(classify_body(429, ""), ProviderReason::Throttled);
    }

    #[test]
    fn rejected_credentials_and_entitlements_are_authentication() {
        assert_eq!(
            classify_body(401, r#"{"error":{"code":"invalid_api_key"}}"#),
            ProviderReason::AuthenticationFailed
        );
        assert_eq!(
            classify_body(403, r#"{"error":{"message":"forbidden"}}"#),
            ProviderReason::AuthenticationFailed
        );
    }

    #[test]
    fn a_documented_malformed_code_is_an_invalid_request() {
        assert_eq!(
            classify_body(
                400,
                r#"{"error":{"code":"invalid_request_error","message":"bad"}}"#
            ),
            ProviderReason::InvalidRequest
        );
    }

    #[test]
    fn an_unsupported_feature_is_an_incompatibility_not_an_invalid_request() {
        assert_eq!(
            classify_body(
                400,
                r#"{"error":{"code":"unsupported_parameter","message":"unknown field: audio"}}"#
            ),
            ProviderReason::Incompatible
        );
    }

    #[test]
    fn a_missing_continuation_is_its_own_class() {
        assert_eq!(
            classify_body(
                400,
                r#"{"error":{"code":"missing_reasoning_replay","message":"reasoning item required"}}"#
            ),
            ProviderReason::ContinuationRequired
        );
    }

    #[test]
    fn an_unexplained_400_stays_unknown() {
        // The measured DeepSeek shape: a 400 that names neither a documented malformed-request
        // code nor a capability. Guessing "invalid request" here is what hides an
        // incompatibility the operator could otherwise fix.
        assert_eq!(
            classify_body(400, r#"{"error":{"message":"Bad Request"}}"#),
            ProviderReason::Unknown
        );
        assert_eq!(
            classify_body(400, "not json at all"),
            ProviderReason::Unknown
        );
    }

    #[test]
    fn a_five_hundred_is_transient_unless_it_masks_a_permanent_condition() {
        assert_eq!(
            classify_body(503, r#"{"error":{"message":"overloaded"}}"#),
            ProviderReason::TransientUnavailable
        );
        assert_eq!(
            classify_body(
                500,
                r#"{"error":{"code":"server_error","error_type":"payment_required","message":"masked"}}"#
            ),
            ProviderReason::AccountAllowanceExhausted
        );
        assert_eq!(
            classify_body(
                500,
                r#"{"error":{"code":"server_error","error_type":"authentication","message":"masked"}}"#
            ),
            ProviderReason::AuthenticationFailed
        );
    }

    #[test]
    fn the_classification_never_carries_the_body() {
        const LEAKED: &str = "SECRET-request-content";
        let reason = classify_body(
            400,
            &format!(r#"{{"error":{{"code":"invalid_request_error","message":"{LEAKED}"}}}}"#),
        );
        assert_eq!(reason.as_str(), "provider_invalid_request");
        for code in [
            ProviderReason::AccountAllowanceExhausted,
            ProviderReason::ModelQuotaExhausted,
            ProviderReason::Throttled,
            ProviderReason::Incompatible,
            ProviderReason::ContinuationRequired,
            ProviderReason::AuthenticationFailed,
            ProviderReason::TransientUnavailable,
            ProviderReason::InvalidRequest,
            ProviderReason::Unknown,
        ] {
            assert!(!code.as_str().contains(LEAKED));
            assert!(!code.as_str().contains("SECRET"));
        }
    }

    #[test]
    fn a_local_error_carries_no_provider_reason() {
        assert_eq!(
            reason_code(&LlmClientError::MinuteAllowanceThrottled {
                model: "vendor/model".into(),
                scope: "model".to_string(),
                retry_after_secs: 30,
            }),
            None,
            "a local throttle is not a provider statement"
        );
    }

    #[test]
    fn an_openrouter_free_allowance_is_scoped_to_the_free_pool() {
        let (reason, scope) = classify_with_scope(
            429,
            r#"{"error":{"code":"rate_limit_exceeded","message":"rate limited","metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#,
        );
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(scope, ProviderScope::FreeAllowance);
    }

    #[test]
    fn a_billing_code_is_scoped_to_the_account() {
        let (reason, scope) = classify_with_scope(
            429,
            r#"{"error":{"code":"insufficient_quota","message":"spent"}}"#,
        );
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(scope, ProviderScope::Account);
    }

    #[test]
    fn a_bare_throttle_names_no_scope() {
        let (reason, scope) =
            classify_with_scope(429, r#"{"error":{"code":"rate_limit_exceeded"}}"#);
        assert_eq!(reason, ProviderReason::Throttled);
        assert_eq!(scope, ProviderScope::Unknown);
    }

    #[test]
    fn a_google_daily_quota_carries_the_scope_google_stated() {
        let model_scoped = r#"{"error":{"code":"quota_exceeded","message":"daily","details":[
            {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
              {"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier",
               "quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests",
               "quotaDimensions":{"location":"global","model":"gemini-3.6-flash"}}]}]}}"#;
        let (reason, scope) = classify_with_scope(429, model_scoped);
        assert_eq!(reason, ProviderReason::ModelQuotaExhausted);
        assert_eq!(scope, ProviderScope::Model);

        let project_scoped = r#"{"error":{"code":"quota_exceeded","message":"daily","details":[
            {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[
              {"quotaId":"GenerateRequestsPerDayPerProject-FreeTier",
               "quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests",
               "quotaDimensions":{"location":"global"}}]}]}}"#;
        let (reason, scope) = classify_with_scope(429, project_scoped);
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(
            scope,
            ProviderScope::Account,
            "Google stated the project, so the whole credential is blocked"
        );
    }

    #[test]
    fn a_403_that_names_a_budget_is_an_account_cap_not_a_rejected_key() {
        let (reason, scope) = classify_with_scope(
            403,
            r#"{"error":{"code":"forbidden","metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#,
        );
        assert_eq!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(scope, ProviderScope::FreeAllowance);
        assert_ne!(
            reason,
            ProviderReason::AuthenticationFailed,
            "a guardrail must not be evadable by trying another credential"
        );

        let (reason, scope) = classify_with_scope(403, r#"{"error":{"code":"content_policy"}}"#);
        assert_ne!(reason, ProviderReason::AccountAllowanceExhausted);
        assert_eq!(scope, ProviderScope::Unknown);
    }

    #[test]
    fn the_refusal_code_reads_all_three_published_spellings() {
        // `error.code` is the common OpenAI-compatible spelling.
        assert_eq!(
            refusal_code(r#"{"error":{"code":"invalid_api_key"}}"#).as_deref(),
            Some("invalid_api_key")
        );
        // `error.type` is what Anthropic-shaped refusals carry.
        assert_eq!(
            refusal_code(r#"{"error":{"type":"authentication_error"}}"#).as_deref(),
            Some("authentication_error")
        );
        // A sibling `error_type` is OpenRouter's stable identity.
        assert_eq!(
            refusal_code(r#"{"error_type":"payment_required"}"#).as_deref(),
            Some("payment_required")
        );
    }

    #[test]
    fn the_refusal_code_prefers_the_code_field_and_lowers_it() {
        assert_eq!(
            refusal_code(
                r#"{"error":{"code":"Invalid_Api_Key","type":"authentication_error"}}"#
            )
            .as_deref(),
            Some("invalid_api_key"),
            "a body naming both is read by its code, and the value is lowered"
        );
    }

    #[test]
    fn the_refusal_code_is_absent_when_the_body_names_nothing() {
        assert_eq!(refusal_code(r#"{"error":{"message":"Bad Request"}}"#), None);
        assert_eq!(refusal_code(r#"{"error":{"code":429}}"#), None);
        assert_eq!(refusal_code("not json at all"), None);
        assert_eq!(refusal_code(""), None);
    }

    #[test]
    fn the_refusal_code_is_never_reduced_to_a_reason_here() {
        // The measured DeepSeek shape: a payment wall carrying a generic code. Reducing this
        // to a reason at this layer is what would lose the distinction the spend decision needs.
        let body = r#"{"error":{"message":"Insufficient Balance","type":"unknown_error","code":"invalid_request_error"}}"#;
        assert_eq!(refusal_code(body).as_deref(), Some("invalid_request_error"));
        assert_eq!(classify(402, body), ProviderReason::AccountAllowanceExhausted);
    }

    #[test]
    fn a_rejected_key_names_no_scope() {
        let (reason, scope) = classify_with_scope(401, r#"{"error":{"message":"bad key"}}"#);
        assert_eq!(reason, ProviderReason::AuthenticationFailed);
        assert_eq!(scope, ProviderScope::Unknown);
    }
}
