// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host economic authorization over native candidate selection.
//!
//! Native routing answers a capability question: which candidate can serve this request?
//! It is deliberately blind to a second question the deployment must answer before each
//! dispatch: *is this candidate's spend authorized for this request?*
//!
//! This module is that second question, and nothing else. It does not select candidates,
//! rank them, or implement a router. It is a filter the host applies to a transition the
//! native engine has already decided to make, so the native selection and dispatch engine
//! stays the only one.
//!
//! # Why this is not `fallback_reason`
//!
//! Native `fallback_reason` answers "may the route try the next candidate after this
//! failure?" and widens on transport faults, timeouts, 429 and 5xx. That is correct for
//! availability, and it is the wrong question for money: a 429 or a 503 says nothing about
//! whether the *next* candidate is free or paid. Native even documents the distinction it
//! does not make, in `composite.rs`: a local capacity fault must not authorize a metered
//! leg.
//!
//! So escalation is decided here, from typed evidence, and the two questions stay separate:
//!
//! | Evidence | Same candidate retry | Advance to sibling | Paid leg authorized |
//! |---|---|---|---|
//! | genuine account/daily exhaustion | no | yes | **yes**, when policy allows |
//! | model-scoped exhaustion | no | yes | **no** (one slug's budget is not the project's) |
//! | transient 429 / 5xx / timeout / transport | per native | yes | **no** |
//! | ambiguous 402 | no | yes | **no** |
//! | explicit payment / balance 402 | no | yes | **yes** |
//! | auth failure (401 / rejected key) | no | yes | **no** |
//! | request incompatibility (400 / 413 / 422) | no | yes | **no** |
//! | policy refusal | no | yes | **no** |
//! | unreadable allowance state (unknown) | no | yes | **no** |
//!
//! The paid column is the owner's money decision, so it is narrower than "a failure exists".
//! Everything except positively stated exhaustion fails closed.

use switchyard_protocol::client::LlmClientError;
use switchyard_protocol::ModelId;

/// What a failed attempt establishes about the deployment's economic capacity.
///
/// Deliberately five answers rather than two. Collapsing `Unknown` into either side
/// produces a wrong money decision: treating it as exhaustion spends a paid call the owner
/// did not authorize, and treating it as headroom dispatches a request against a cap that
/// is already known to be spent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EconomicVerdict {
    /// The candidate's own budget is positively spent, for the whole scope the provider
    /// counts. Another candidate on a *different* budget may serve.
    Exhausted,
    /// The candidate's own budget is spent for one model only.
    ///
    /// A sibling that names a different physical model is still servable, so the route may
    /// advance. A paid leg is **not** authorized: paying to work around one slug's daily
    /// allocation is a cost the owner did not authorize, which is the distinction the
    /// fork records as `ModelQuota => crosses_to_paid() == false`.
    ModelScoped,
    /// The provider stated a payment or balance problem. Distinct from exhaustion because
    /// a top-up would serve while a spent daily allowance would not.
    PaymentRequired,
    /// The failure establishes nothing economic. Transient faults, ambiguity, auth,
    /// request incompatibility and policy refusals all land here.
    NotEconomic,
    /// The candidate has a configured budget whose accounting state cannot be read.
    ///
    /// Fail-closed: the request is not dispatched unaccounted against a hard cap.
    Unknown,
}

/// Whether a paid leg may be spent in response to `verdict`.
///
/// The single place this decision is made. Every caller routes through it, so "did we just
/// authorize spend?" is answerable by reading one function.
pub const fn authorizes_paid_leg(verdict: EconomicVerdict) -> bool {
    match verdict {
        EconomicVerdict::Exhausted | EconomicVerdict::PaymentRequired => true,
        EconomicVerdict::ModelScoped
        | EconomicVerdict::NotEconomic
        | EconomicVerdict::Unknown => false,
    }
}

/// Whether the route may proceed to a sibling candidate at all.
///
/// Wider than [`authorizes_paid_leg`] because availability is a separate concern: a
/// transient fault on a free leg is still a good reason to try the free sibling. It is
/// only *spend* that this narrows.
pub const fn advances_to_sibling(verdict: EconomicVerdict) -> bool {
    match verdict {
        EconomicVerdict::Exhausted
        | EconomicVerdict::ModelScoped
        | EconomicVerdict::PaymentRequired
        | EconomicVerdict::NotEconomic
        | EconomicVerdict::Unknown => true,
    }
}

/// Classify one failed attempt from its typed error.
///
/// Reads the typed variants the admission layer produces plus the native HTTP shape, and
/// never widens a generic status into exhaustion. A bare 429 with no typed marker is
/// `NotEconomic`: a provider rate limit is a reason to slow down, not a reason to spend.
pub fn classify(error: &LlmClientError) -> EconomicVerdict {
    match error {
        // Positively stated exhaustion. These are the only two admission errors that mean
        // a budget was actually counted and found spent.
        LlmClientError::DailyRequestAllowanceExhausted { group, .. }
        | LlmClientError::ProviderAllowanceExhausted { group, .. } => {
            // An account-scoped counter speaks for the whole group; a model-scoped one
            // does not. The admission layer reports the distinction it observed, so this
            // reads the scope rather than guessing from the variant name.
            if group.is_some() {
                EconomicVerdict::Exhausted
            } else {
                EconomicVerdict::ModelScoped
            }
        }
        // A minute window refilled within a minute. The budget was not spent, so this is
        // the resource that refills, never a reason to escalate onto a paid leg.
        LlmClientError::MinuteAllowanceThrottled { .. }
        | LlmClientError::InputExceedsMinuteWindow { .. } => EconomicVerdict::NotEconomic,
        // A configured budget with unusable accounting. Unknown is not exhausted.
        LlmClientError::DailyRequestAllowanceUnavailable { .. } => EconomicVerdict::Unknown,
        // A transient provider fault. Native retries and advances on these; neither is
        // economic evidence.
        LlmClientError::TemporarilyUnavailable
        | LlmClientError::Transport { .. }
        | LlmClientError::AttemptTimeout { .. }
        | LlmClientError::CoolingDown { .. } => EconomicVerdict::NotEconomic,
        // An empty answer is a provider behaviour, not a spend signal.
        LlmClientError::EmptyAnswer { .. } => EconomicVerdict::NotEconomic,
        // A capability the target does not have. Availability, not money.
        LlmClientError::UnsupportedFeature { .. } => EconomicVerdict::NotEconomic,
        // The one status that carries economic meaning, and only when the body states it.
        // An ambiguous 402 is refused a paid leg: the owner's money is not spent on a
        // failure nobody can explain.
        LlmClientError::UpstreamHttp { status, body, .. } => classify_http(*status, body),
        // Everything else — invalid request, translation, configuration, context window,
        // state limits, policy refusals — is not economic evidence.
        _ => EconomicVerdict::NotEconomic,
    }
}

/// Classify an upstream HTTP failure from the provider's own account of the refusal.
///
/// This deliberately does not re-derive what a status means. The deployment already carries
/// [`crate::provider_reason`], which knows that free-tier exhaustion routinely arrives as a
/// `429` that names an exhausted allowance rather than as a `402`, and that a provider may
/// put the real cause in a sibling field of a `5xx`. A second, narrower reading of the same
/// statuses here silently disagrees with the first, and an earlier revision of this function
/// did exactly that: it read only `402`, so the most common free-tier exhaustion signal
/// carried no economic meaning and the free-to-paid transition was unreachable.
///
/// # Why a `402` is not automatically payment
///
/// A later revision went the other way and treated the status itself as the statement,
/// authorizing spend on any `402` whose body it could not read. Both readings were wrong for
/// the same reason: they answered a money question from a status code.
///
/// Providers answer `402` for a missing payment method, a plan that does not cover the call,
/// a seat or region restriction, and a genuine balance wall alike. Only a body that states a
/// balance fact is affirmative, and a body that names a credential, permission or policy
/// fact is a contradiction that fails closed even when a balance phrase co-occurs. That is
/// the disposition this deployment already reached in its own 402 repair, and the reason
/// [`crate::provider_reason::classify_with_scope`] is the authority here rather than a second
/// classifier: it returns `Unknown` for an unmarked `402` precisely so a spend decision
/// cannot read it.
fn classify_http(status: http::StatusCode, body: &str) -> EconomicVerdict {
    use crate::provider_reason::{ProviderReason, ProviderScope, classify_with_scope};

    let (reason, scope) = classify_with_scope(status.as_u16(), body);
    match reason {
        // A stated balance wall, distinct from a spent window: a top-up would serve, while a
        // spent daily allowance would not. `classify_with_scope` has already established that
        // the body states this affirmatively and contains no contradiction, so the status is
        // no longer doing the work.
        ProviderReason::AccountAllowanceExhausted if status == http::StatusCode::PAYMENT_REQUIRED => {
            EconomicVerdict::PaymentRequired
        }
        // An allowance the provider states is spent. How far it reaches decides whether a
        // paid leg is the answer: a free-allowance or account-wide cap is precisely the
        // condition that makes paying the sanctioned next step, while one model's own
        // allocation is a reason to try a different model, not to spend.
        ProviderReason::AccountAllowanceExhausted => match scope {
            ProviderScope::FreeAllowance | ProviderScope::Account => EconomicVerdict::Exhausted,
            ProviderScope::Model => EconomicVerdict::ModelScoped,
            // The provider said an allowance is spent but would not say which, so no
            // transition is authorized: an unexplained cap does not spend the owner's money.
            ProviderScope::Unknown => EconomicVerdict::Unknown,
        },
        ProviderReason::ModelQuotaExhausted => EconomicVerdict::ModelScoped,
        // Throttles, incompatibility, auth failures, transient faults, contradictory or
        // unmarked payment statuses and unsubstantiated refusals are availability evidence.
        // Native already acts on them; none is money.
        _ => EconomicVerdict::NotEconomic,
    }
}

/// Classify a failure raised by the run loop, which wraps client errors.
///
/// The run loop sees [`switchyard_libsy::LibsyError`]; only the `ClientCall` arm carries a
/// provider interaction, and a local failure is not economic evidence.
pub fn classify_client_error(error: &switchyard_libsy::LibsyError) -> EconomicVerdict {
    match error {
        switchyard_libsy::LibsyError::ClientCall { source, .. } => classify(source),
        _ => EconomicVerdict::NotEconomic,
    }
}

/// The economic tier a candidate belongs to, as declared by the deployment.
///
/// Three answers, not two, for the same reason the fork's `Tariff` has three: an
/// undeclared target is not free just because nobody said it was paid. A selection rule
/// that requires free entitlement must not include `Unknown`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpendTier {
    /// The deployment states this candidate draws on a free allowance.
    Free,
    /// The deployment states every request here is billed.
    Paid,
    /// The deployment states nothing about cost. Never treated as free.
    #[default]
    Unknown,
}

/// Whether a request may be dispatched to `tier` given the route's spend policy.
///
/// Free-first means free before paid, not free *only*: a paid leg is reachable once free
/// capacity is positively exhausted, which is the owner's stated policy. The ordering
/// itself is the route's declared candidate order, so this function only answers
/// reachability and never re-ranks.
pub const fn permits_dispatch(tier: SpendTier, paid_authorized: bool) -> bool {
    match tier {
        SpendTier::Free => true,
        SpendTier::Paid => paid_authorized,
        // An undeclared tier is dispatched only when the request has already established
        // authority to spend, because it cannot be shown to be free.
        SpendTier::Unknown => paid_authorized,
    }
}

/// Whether the route has provably run out of candidates it may still dispatch.
///
/// This answers a question about *dispatchability*, not about money: it reports that no
/// candidate behind this point may be tried under the current spend authority. That is what
/// the caller actually needs — "is there anything left to try" — and it is the only claim
/// the tier vocabulary can support.
///
/// # Why this is not an exhaustion claim
///
/// An earlier revision of this function treated "every remaining candidate is
/// [`SpendTier::Paid`]" as proof that a free allowance was spent, and the caller logged
/// "no eligible candidate remains on an unspent budget". Both were fabrications, and the
/// authority this port follows says so explicitly: the fork's `Tariff` documents
/// [`Tariff::Metered`] as the deployment stating *every request here is billed*, which is a
/// statement about cost and never a statement about a free allowance running out. A route
/// whose candidate list is free-then-paid is all-`Paid` from index 1 even while its free
/// allowance is completely untouched — so a tier-only rule would announce a spent budget on
/// the first skip of an ordinary free-first route.
///
/// The fork keeps the two apart deliberately. `crosses_to_paid` is fed a *credential block*
/// built from a provider's own quota statement, never from a tariff; and
/// `authorize_terminal`'s strict branch re-reads the counter (`allowance_spent`) rather than
/// inferring exhaustion from configuration. Tier data says what a candidate costs. It cannot
/// say whether a budget is at zero, so this function does not claim that it is.
///
/// # The rule
///
/// A candidate counts as dispatchable when [`permits_dispatch`] would let it run under
/// `paid_authorized`. `Free` always counts; `Paid` and `Unknown` count only once spend is
/// authorized. An empty set returns `false`: a route with nothing to try is a route with
/// nothing to try, which the caller reports with its own observed failure rather than as
/// exhaustion. That is stricter than vacuous truth and matches the fork's refusal to read an
/// empty eligible set as a satisfied claim.
pub fn all_eligible_spent<'a, I>(remaining: I, paid_authorized: bool) -> bool
where
    I: IntoIterator<Item = &'a SpendTier>,
{
    let mut any = false;
    for tier in remaining {
        any = true;
        if permits_dispatch(*tier, paid_authorized) {
            return false;
        }
    }
    any
}

/// Renders a verdict for a decision record without exposing provider text.
pub const fn verdict_code(verdict: EconomicVerdict) -> &'static str {
    match verdict {
        EconomicVerdict::Exhausted => "economic_exhausted",
        EconomicVerdict::ModelScoped => "economic_model_scoped",
        EconomicVerdict::PaymentRequired => "economic_payment_required",
        EconomicVerdict::NotEconomic => "economic_not_established",
        EconomicVerdict::Unknown => "economic_unknown",
    }
}

/// A target's declared economic identity, resolved once at load.
#[derive(Clone, Debug)]
pub struct TargetSpend {
    /// The physical model the provider counts.
    pub model: ModelId,
    /// The quota group (provider project) the budget belongs to.
    pub group: String,
    /// The declared spend tier.
    pub tier: SpendTier,
    /// Whether the target's counter is account-scoped rather than per model.
    pub account_scoped: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::StatusCode;

    fn http(status: StatusCode, body: &str) -> LlmClientError {
        LlmClientError::UpstreamHttp {
            status,
            body: body.to_string(),
            headers: Box::new(http::HeaderMap::new()),
        }
    }

    fn exhausted(group: Option<&str>) -> LlmClientError {
        LlmClientError::DailyRequestAllowanceExhausted {
            model: ModelId::from("test-model"),
            limit: 20,
            group: group.map(ToString::to_string),
        }
    }

    #[test]
    fn an_account_scoped_exhaustion_authorizes_a_paid_leg_but_a_model_scoped_one_does_not() {
        let account = classify(&exhausted(Some("google-free")));
        assert_eq!(account, EconomicVerdict::Exhausted);
        assert!(authorizes_paid_leg(account));

        let model = classify(&exhausted(None));
        assert_eq!(model, EconomicVerdict::ModelScoped);
        assert!(
            !authorizes_paid_leg(model),
            "one model's daily budget must never authorize spending on the project"
        );
        // Both still permit a sibling: availability is a separate question from spend.
        assert!(advances_to_sibling(account));
        assert!(advances_to_sibling(model));
    }

    #[test]
    fn a_provider_account_exhaustion_authorizes_spend_only_when_group_scoped() {
        let scoped = classify(&LlmClientError::ProviderAllowanceExhausted {
            model: ModelId::from("m"),
            limit: 1000,
            group: Some("openrouter-free".to_string()),
        });
        assert_eq!(scoped, EconomicVerdict::Exhausted);
        assert!(authorizes_paid_leg(scoped));

        let unscoped = classify(&LlmClientError::ProviderAllowanceExhausted {
            model: ModelId::from("m"),
            limit: 1000,
            group: None,
        });
        assert_eq!(unscoped, EconomicVerdict::ModelScoped);
        assert!(!authorizes_paid_leg(unscoped));
    }

    #[test]
    fn transient_faults_never_authorize_a_paid_leg() {
        for error in [
            LlmClientError::TemporarilyUnavailable,
            LlmClientError::Transport {
                source: "connection reset".into(),
            },
            LlmClientError::AttemptTimeout {
                source: "attempt deadline elapsed".into(),
            },
            LlmClientError::CoolingDown { retry_after_secs: 5 },
        ] {
            let verdict = classify(&error);
            assert_eq!(verdict, EconomicVerdict::NotEconomic, "{error:?}");
            assert!(!authorizes_paid_leg(verdict), "{error:?}");
            assert!(advances_to_sibling(verdict), "{error:?}");
        }
    }

    #[test]
    fn a_bare_429_is_a_throttle_not_an_exhaustion() {
        let verdict = classify(&http(StatusCode::TOO_MANY_REQUESTS, "{}"));
        assert_eq!(verdict, EconomicVerdict::NotEconomic);
        assert!(
            !authorizes_paid_leg(verdict),
            "an ordinary rate limit is not evidence that a budget is spent"
        );
    }

    #[test]
    fn server_errors_and_timeouts_are_not_economic() {
        for status in [
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
            StatusCode::REQUEST_TIMEOUT,
        ] {
            let verdict = classify(&http(status, "upstream exploded"));
            assert_eq!(verdict, EconomicVerdict::NotEconomic, "{status}");
            assert!(!authorizes_paid_leg(verdict), "{status}");
        }
    }

    /// A `402` authorizes spend only when its body states a balance fact.
    ///
    /// This test previously asserted the opposite - that any `402`, including one whose body
    /// explained nothing, authorized the paid leg. That was a regression of a repair this
    /// deployment had already made, and the owner's review named it: an unexplained `402` is
    /// not proof of a spent allowance. Providers answer `402` for a missing payment method, a
    /// plan that does not cover the call, and a seat or region restriction, all of which are
    /// conditions a top-up would not fix and none of which the owner authorized paying around.
    ///
    /// The three bodies below are the ambiguity cases. Each must fail closed, and the test
    /// asserts the verdict rather than only the absence of authorization, so a future change
    /// cannot satisfy it by returning a different permissive value.
    #[test]
    fn an_unexplained_402_does_not_authorize_spend() {
        for body in ["{}", "", "{\"error\":{\"message\":\"nope\"}}", "unknown failure"] {
            let verdict = classify(&http(StatusCode::PAYMENT_REQUIRED, body));
            assert_eq!(
                verdict,
                EconomicVerdict::NotEconomic,
                "an unexplained 402 must carry no economic meaning: {body}"
            );
            assert!(
                !authorizes_paid_leg(verdict),
                "an unexplained 402 must not spend the owner's money: {body}"
            );
        }
    }

    /// A stated balance wall is affirmative, and the measured provider shape proves it.
    ///
    /// DeepSeek's measured wall is
    /// `{"error":{"message":"Insufficient Balance","type":"unknown_error","code":"invalid_request_error"}}`,
    /// which is the case that defeated a required-payment-vocabulary approach: the code is
    /// generic while the message states the balance. It is the last body here and must classify
    /// as affirmative despite its unhelpful code.
    ///
    /// Every fixture is structured JSON on purpose. `provider_reason` reads the refusal's own
    /// fields and treats a body it cannot parse as carrying no evidence, so a bare string like
    /// `Insufficient Balance` is *not* affirmative here — it is indistinguishable from an
    /// unreadable body. Asserting otherwise would demand a substring net over provider prose,
    /// which is exactly the widening this repair exists to avoid.
    #[test]
    fn a_402_stating_a_balance_fact_does_authorize_spend() {
        for body in [
            "{\"error\":{\"code\":\"insufficient_balance\"}}",
            "{\"error\":{\"message\":\"Your credit balance is too low\"}}",
            "{\"error\":{\"message\":\"Insufficient Balance\",\"code\":\"invalid_request_error\",\"type\":\"unknown_error\"}}",
        ] {
            let verdict = classify(&http(StatusCode::PAYMENT_REQUIRED, body));
            assert_eq!(verdict, EconomicVerdict::PaymentRequired, "{body}");
            assert!(authorizes_paid_leg(verdict), "{body}");
        }
    }

    /// A `402` whose body contradicts itself fails closed, even with a balance phrase present.
    ///
    /// Two conflicting statements are ambiguity, not affirmation. A refused key or a policy
    /// stop must not be evaded by spending, and the highest-value shape to catch is the one
    /// that *looks* like a balance wall while also naming an authentication failure.
    #[test]
    fn a_contradictory_402_does_not_authorize_spend() {
        for body in [
            "{\"error\":{\"code\":\"authentication_error\",\"message\":\"Insufficient Balance\"}}",
            "{\"error\":{\"type\":\"permission_denied\",\"message\":\"insufficient credit\"}}",
            "{\"error\":{\"code\":\"content_policy_violation\",\"message\":\"insufficient quota\"}}",
        ] {
            let verdict = classify(&http(StatusCode::PAYMENT_REQUIRED, body));
            assert!(
                !authorizes_paid_leg(verdict),
                "a self-contradicting 402 must not spend: {body}"
            );
        }
    }

    /// The measured shape of real free-tier exhaustion: a `429`, not a `402`.
    ///
    /// This is the regression net for a defect this module shipped for part of one session.
    /// The first classifier read only `402`, so an OpenAI-style `429`
    /// `insufficient_quota` — the ordinary way a free allowance is reported spent —
    /// classified as carrying no economic meaning. The free-to-paid transition then never
    /// happened on any real free tier, while every unit test still passed, because the tests
    /// were written against the same wrong assumption as the code.
    #[test]
    fn a_429_naming_an_exhausted_allowance_authorizes_a_paid_leg() {
        let body = r#"{"error":{"type":"rate_limit_error","code":"insufficient_quota",
            "message":"You exceeded your current quota, please check your plan and billing details."}}"#;
        let verdict = classify(&http(StatusCode::TOO_MANY_REQUESTS, body));
        assert_eq!(verdict, EconomicVerdict::Exhausted);
        assert!(
            authorizes_paid_leg(verdict),
            "a provider that states an allowance is spent has authorized the next step"
        );
    }

    /// A `429` the provider did not structurally scope never authorizes spend.
    ///
    /// This is the conservative direction and it is deliberate. The deployment recognises a
    /// model-scoped cap only when the provider states it structurally (Google's `DailyQuota`
    /// condition); a generic "rate limit reached for model X" sentence is not treated as a
    /// scope claim, because inferring scope from prose is how one slug's spent allowance
    /// takes a whole credential down. Such a refusal therefore stays a throttle: the route
    /// may try a sibling, but nothing has authorized money.
    #[test]
    fn a_429_that_only_mentions_a_model_stays_a_throttle() {
        let body = r#"{"error":{"code":"rate_limit_exceeded",
            "message":"Rate limit reached for model `vendor/one-model` on requests per day (RPD): Limit 20."}}"#;
        let verdict = classify(&http(StatusCode::TOO_MANY_REQUESTS, body));
        assert_eq!(verdict, EconomicVerdict::NotEconomic);
        assert!(
            !authorizes_paid_leg(verdict),
            "a refusal whose scope is only asserted in prose must not spend"
        );
        assert!(
            advances_to_sibling(verdict),
            "availability is a separate question: a free sibling may still serve"
        );
    }

    /// A structurally scoped model quota is `ModelScoped`, which advances but never spends.
    ///
    /// The distinction the fork records is preserved exactly: a spent per-model daily
    /// allocation is a reason to try a different model, not a reason to pay for the same one.
    #[test]
    fn an_admission_model_scoped_exhaustion_advances_without_spending() {
        let verdict = classify(&LlmClientError::ProviderAllowanceExhausted {
            model: ModelId::from("vendor/one-model"),
            limit: 20,
            group: None,
        });
        assert_eq!(verdict, EconomicVerdict::ModelScoped);
        assert!(!authorizes_paid_leg(verdict));
        assert!(advances_to_sibling(verdict));
    }

    /// A free-tier `403` that names the allowance is an account cap, not a rejected key.
    ///
    /// The fork records this explicitly: reading it as an auth failure would let a policy
    /// refusal be evaded by trying another credential, and would also refuse the one
    /// transition the deployment sanctions.
    #[test]
    fn a_403_naming_the_free_allowance_authorizes_a_paid_leg() {
        let body = r#"{"error":{"code":403,"message":"Free model daily limit reached",
            "metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#;
        let verdict = classify(&http(StatusCode::FORBIDDEN, body));
        assert_eq!(verdict, EconomicVerdict::Exhausted);
        assert!(authorizes_paid_leg(verdict));
    }

    #[test]
    fn authentication_and_request_faults_do_not_authorize_spend() {
        for status in [
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::BAD_REQUEST,
            StatusCode::UNPROCESSABLE_ENTITY,
            StatusCode::PAYLOAD_TOO_LARGE,
        ] {
            let verdict = classify(&http(status, "{\"error\":{\"message\":\"no\"}}"));
            assert_eq!(verdict, EconomicVerdict::NotEconomic, "{status}");
            assert!(!authorizes_paid_leg(verdict), "{status}");
        }
    }

    #[test]
    fn an_unreadable_allowance_is_unknown_and_unknown_is_not_exhausted() {
        let verdict = classify(&LlmClientError::DailyRequestAllowanceUnavailable {
            model: ModelId::from("m"),
            reason: "counter unreadable".to_string(),
        });
        assert_eq!(verdict, EconomicVerdict::Unknown);
        assert!(!authorizes_paid_leg(verdict));
        assert_ne!(verdict, EconomicVerdict::Exhausted);
    }

    #[test]
    fn minute_window_limits_advance_the_route_without_authorizing_spend() {
        for error in [
            LlmClientError::MinuteAllowanceThrottled {
                model: ModelId::from("m"),
                scope: "requests".to_string(),
                retry_after_secs: 12,
            },
            LlmClientError::InputExceedsMinuteWindow {
                model: ModelId::from("m"),
                needed: 9_000,
                limit: 8_000,
                margin_permille: 1300,
            },
        ] {
            let verdict = classify(&error);
            assert_eq!(verdict, EconomicVerdict::NotEconomic);
            assert!(!authorizes_paid_leg(verdict));
            assert!(advances_to_sibling(verdict));
        }
    }

    #[test]
    fn an_undeclared_tier_is_never_treated_as_free() {
        assert!(permits_dispatch(SpendTier::Free, false));
        assert!(!permits_dispatch(SpendTier::Paid, false));
        assert!(permits_dispatch(SpendTier::Paid, true));
        assert!(
            !permits_dispatch(SpendTier::Unknown, false),
            "absence of a tariff is not a claim that a request is free"
        );
        assert!(permits_dispatch(SpendTier::Unknown, true));
    }

    /// The route reports "nothing left to try" only when that is literally true.
    ///
    /// This test previously asserted that an all-`Paid` candidate list *is* a spent free
    /// domain, and named itself `exhaustion_is_claimed_only_when_no_eligible_candidate_has_
    /// free_capacity`. Both the assertion and the name encoded a fabrication: `SpendTier::Paid`
    /// is the deployment stating a request is billed, which is a cost fact and not a statement
    /// that any allowance reached zero. A free-then-paid route is all-`Paid` from index 1
    /// while its free allowance is completely untouched, so the old rule announced a spent
    /// budget on the first skip of an ordinary free-first route.
    ///
    /// The fork states the distinction in `Tariff`: `Metered` says "every request here is
    /// billed" and `Unknown` says nothing about cost, and neither is exhaustion. Exhaustion is
    /// only ever claimed from a provider's own quota statement (`crosses_to_paid` is fed a
    /// credential block built from one, and `authorize_terminal` re-reads the counter). So this
    /// function is tested as the dispatchability question it is, and no case here claims a
    /// budget is spent.
    #[test]
    fn remaining_candidates_are_undispatchable_only_when_none_may_run() {
        let free = SpendTier::Free;
        let paid = SpendTier::Paid;
        let unknown = SpendTier::Unknown;

        // Under no spend authority, a free candidate is still dispatchable.
        assert!(!all_eligible_spent([&free, &paid], false));
        // Under no spend authority, nothing left is dispatchable.
        assert!(all_eligible_spent([&paid, &paid], false));
        // An undeclared tier is not free, so it does not make a list dispatchable either.
        assert!(all_eligible_spent([&unknown, &paid], false));
        // With authority granted, the same all-paid list becomes dispatchable - proof that
        // this answers "may anything run", not "is a budget spent".
        assert!(!all_eligible_spent([&paid, &paid], true));
        // A free candidate left is dispatchable regardless of authority.
        assert!(!all_eligible_spent([&free], true));
        // An empty set is not a satisfied claim; the caller reports its own observed failure.
        assert!(!all_eligible_spent(std::iter::empty(), false));
        assert!(!all_eligible_spent(std::iter::empty(), true));
    }

    /// The tier vocabulary cannot express exhaustion, and this is the proof it does not try.
    ///
    /// `permits_dispatch` and `all_eligible_spent` read the same three tiers and must never
    /// disagree about what they mean: `Paid` and `Unknown` are gated by spend authority, and
    /// neither is ever read as evidence that a budget is at zero. This case ties the two
    /// together so a future edit to one cannot silently split them.
    #[test]
    fn the_tier_functions_agree_on_every_tier_and_authority() {
        for tier in [SpendTier::Free, SpendTier::Paid, SpendTier::Unknown] {
            for authorized in [false, true] {
                let single_undispatchable = all_eligible_spent([&tier], authorized);
                let may_run = permits_dispatch(tier, authorized);
                assert_ne!(
                    single_undispatchable, may_run,
                    "a one-candidate route is undispatchable exactly when that candidate may \
                     not run: tier={tier:?} authorized={authorized}"
                );
            }
        }
    }
}
