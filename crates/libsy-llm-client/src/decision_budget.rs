// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared admission for typed decision calls.
//!
//! The LLM path reserves its budgets inside `client::send_once`, at the one point every
//! attempt passes through. The decision path did not: `OpenAiDecisionClient` and
//! `SystemOneClient` each built their own `reqwest::Client` and executed directly, so a
//! routing-time judge call was dispatched without touching a daily counter or a minute
//! window. That is the defect this module closes.
//!
//! The repair deliberately does **not** copy the reservation block into two more files. A
//! duplicated admission seam is how the paths drift apart again, and the drift is invisible
//! until someone is billed. Instead both decision clients hand their send to
//! [`DecisionDispatch::post`], which reserves from the *same* shared
//! [`DailyRequestAllowance`]/[`PacedQuota`] handles the LLM path uses - the counters are
//! owned by configuration and shared by `Arc`, so there is exactly one ledger per
//! (quota group, counter model).
//!
//! # Why the budget is selected by model, not by client
//!
//! A decision client is resolved by *client* name: that is the identity `decision_targets`
//! and the route resolver agree on, and one client may serve several targets that route to
//! different provider models. The counter belongs to the *target*: two targets on one
//! credential can declare different daily caps or different quota groups. [`DecisionBudgets`]
//! therefore holds one [`DecisionBudget`] per provider model, and the dispatch picks the one
//! the outgoing request names. That keeps the resolver's keying intact while giving every
//! target its own ledger.
//!
//! # Reservation semantics, preserved from the LLM path
//!
//! 1. Pacing is reserved first, because the two refusals mean different things and only one
//!    of them is reversible: a minute window refills shortly, so a request refused there
//!    must not also spend a unit of the day's budget.
//! 2. The pacing ticket is released if the daily allowance then refuses, since nothing
//!    reached the provider.
//! 3. A daily reservation is **never** refunded. A decision call that fails below may still
//!    have been read by the provider, so refunding it would let a retrying client exceed the
//!    cap it is trying to respect.
//!
//! # Scope
//!
//! A counter that is account-scoped speaks for its whole group and reports the group on its
//! typed refusal; a model-scoped counter speaks for one model and reports no group. The
//! error construction below mirrors `send_once` exactly, because the economic policy reads
//! `group.is_some()` to decide whether an exhaustion covers a domain or a single model.

use std::collections::BTreeMap;
use std::sync::Arc;

use reqwest::header::HeaderMap;
use reqwest::{StatusCode, Url};
use serde_json::Value;
use switchyard_protocol::ModelId;

use crate::allowance::{DailyRequestAllowance, PacedQuota, PacingError, PacingTicket, ReserveError};
use crate::client::convert_reqwest_error;
use crate::{LlmClientError, Result, metrics};

/// The budgets of every target one decision client serves.
///
/// A decision client is resolved by *client* name, because that is the identity the router and
/// the deployment's `decision_targets` table agree on, and one client may serve several targets
/// that route to different provider models (a judge and an approved-data judge on one endpoint,
/// for instance). The counter, though, belongs to the *target*: two targets on one credential
/// can declare different daily caps or different quota groups. Holding a map keyed by the
/// provider model keeps both facts true at once - one client object, one ledger per target.
///
/// Every target on the client contributes an entry, including targets that declare no limit (as
/// [`DecisionBudget::none`]). That completeness is what makes a missing entry meaningful: if the
/// requested model is absent from a non-empty map, the request is not for a target this client
/// was built to serve, and admission refuses rather than dispatching unaccounted.
#[derive(Clone, Default)]
pub struct DecisionBudgets {
    by_model: BTreeMap<ModelId, DecisionBudget>,
}

impl DecisionBudgets {
    /// A client whose targets all declare no budget.
    pub fn none() -> Self {
        Self::default()
    }

    /// Builds the map from the targets one client serves.
    ///
    /// Refuses two targets that share a provider model but disagree on the counters behind it.
    /// The router cannot tell those targets apart - it resolves a decision call by the model the
    /// request names - so a deployment that gave them different ledgers would have one of the two
    /// silently enforced against the other's budget. Stating the budget once is the only
    /// unambiguous deployment.
    pub fn from_targets(
        targets: impl IntoIterator<Item = (ModelId, DecisionBudget)>,
    ) -> Result<Self> {
        let mut by_model: BTreeMap<ModelId, DecisionBudget> = BTreeMap::new();
        for (model, budget) in targets {
            if let Some(existing) = by_model.get(&model) {
                if !existing.shares_counters_with(&budget) {
                    return Err(LlmClientError::Configuration {
                        message: format!(
                            "two decision targets on one client share provider model {model} \
                             but declare different daily counters; the call path resolves by \
                             model, so one of them would be enforced against the other's \
                             budget - state the budget on the model once"
                        ),
                    });
                }
            }
            by_model.insert(model, budget);
        }
        Ok(Self { by_model })
    }

    /// The budget governing a request for `model`.
    ///
    /// An empty map admits unconditionally, because it means no target on this client declared
    /// a limit at all - the honest state to enforce nothing when nothing was stated. Once any
    /// target on the client declared a budget the map is complete for that client's targets, so
    /// a model absent from it is not one this client was built to serve. Refusing there is the
    /// fail-closed direction: an unknown identity must neither borrow another target's ledger nor
    /// bypass the one it should have drawn on.
    pub fn for_model(&self, model: &ModelId) -> Result<DecisionBudget> {
        match self.by_model.get(model) {
            Some(budget) => Ok(budget.clone()),
            None if self.by_model.is_empty() => Ok(DecisionBudget::none()),
            None => Err(LlmClientError::Configuration {
                message: format!(
                    "decision model {model} has no declared budget on this client; the client \
                     was built for {} target(s) and this request names none of them",
                    self.by_model.len()
                ),
            }),
        }
    }

    /// Whether any target on this client declares a budget.
    pub fn is_declared(&self) -> bool {
        !self.by_model.is_empty()
    }
}

/// One typed decision call: the transport state plus the budgets it must pass through.
pub struct DecisionDispatch<'a> {
    /// The HTTP client the decision client already owns.
    pub client: &'a reqwest::Client,
    /// The full endpoint, including the API path.
    pub endpoint: &'a Url,
    /// The credential, sent as a bearer token and redacted from error bodies.
    pub api_key: &'a str,
    /// The budgets of every target this client serves, keyed by provider model.
    pub budgets: &'a DecisionBudgets,
}

/// A response young enough to decode, with the bytes still unparsed so each decision client
/// keeps its own wire shape.
///
/// Named `Raw...` and not `DecisionResponse` because the protocol already has a typed
/// `DecisionResponse` (the parsed answers). Two types with one name on this crate's public
/// surface would make `use switchyard_llm_client::*` plus `use switchyard_protocol::*`
/// ambiguous at every call site, and the mistake would look like a decoding bug.
pub struct RawDecisionResponse {
    /// The upstream status.
    pub status: StatusCode,
    /// The upstream headers, for error reporting.
    pub headers: HeaderMap,
    /// The raw body bytes.
    pub body: Vec<u8>,
}

impl RawDecisionResponse {
    /// Whether the provider accepted the call.
    pub fn is_success(&self) -> bool {
        self.status.is_success()
    }

    /// The body as lossy text, for an error message.
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

impl DecisionDispatch<'_> {
    /// Admit and execute one decision call, returning the raw response.
    ///
    /// The reservation happens before anything leaves the process, so an exhausted counter
    /// costs nothing at the provider. The caller parses the body, because the two decision
    /// dialects do not share a wire shape and must not be forced through one.
    pub async fn post(&self, payload: &Value, target: &ModelId) -> Result<RawDecisionResponse> {
        // The budget is selected by the model the *request* names, not by the endpoint: one
        // client may serve several targets, and the ledger belongs to the target. An encoded
        // decision payload always carries `model`, so a missing one is a translation defect
        // that must not fall through to an unmetered dispatch.
        let budget = self.budgets.for_model(target)?;
        // Minute window first: a refusal here is reversible and must not spend the day.
        let pacing = budget.reserve_pacing(target, payload)?;

        // Then the daily counter - the local budget this deployment enforces, then the
        // provider's own reported state, in the same order `send_once` uses.
        if let Some(allowance) = budget.allowance.as_ref() {
            match allowance.try_reserve() {
                Ok(()) => {}
                Err(ReserveError::Exhausted) => {
                    budget.release_pacing(pacing);
                    return Err(LlmClientError::DailyRequestAllowanceExhausted {
                        model: target.clone(),
                        limit: allowance.limit(),
                        // An account-scoped counter speaks for its whole group; a
                        // model-scoped one speaks only for this model.
                        group: allowance.is_account_scope().then(|| allowance.group().to_owned()),
                    });
                }
                Err(ReserveError::ProviderExhausted { limit }) => {
                    budget.release_pacing(pacing);
                    return Err(LlmClientError::ProviderAllowanceExhausted {
                        model: target.clone(),
                        limit,
                        group: allowance.is_account_scope().then(|| allowance.group().to_owned()),
                    });
                }
                // The counter could not be read or written. A decision call must not leave
                // the process unaccounted, so this refuses: an accounting fault that
                // dispatched anyway would be a budget that stops being enforceable at the
                // moment it matters. The pacing slot is returned because nothing reached the
                // provider.
                Err(ReserveError::Unusable(reason)) => {
                    budget.release_pacing(pacing);
                    return Err(LlmClientError::DailyRequestAllowanceUnavailable {
                        model: target.clone(),
                        reason,
                    });
                }
                // A reservation path never orders an observation, so this cannot be produced
                // here. Closed as a refusal rather than a panic for the same reason
                // `send_once` does: if the invariant ever breaks, the call must still not be
                // sent unaccounted.
                Err(ReserveError::ObservationRejected { reason }) => {
                    budget.release_pacing(pacing);
                    return Err(LlmClientError::DailyRequestAllowanceUnavailable {
                        model: target.clone(),
                        reason: reason.to_string(),
                    });
                }
            }
        }

        let builder = self
            .client
            .post(self.endpoint.clone())
            .bearer_auth(self.api_key)
            .json(payload);
        let mut response = async {
            let request = builder.build()?;
            if let Some(body) = request.body().and_then(reqwest::Body::as_bytes) {
                crate::payload_capture::record("request", || String::from_utf8_lossy(body));
            }
            self.client.execute(request).await
        }
        .await
        .inspect_err(|_| metrics::record_upstream_attempt(None))
        .map_err(convert_reqwest_error)?;

        let status = response.status();
        let headers = std::mem::take(response.headers_mut());
        let body = response
            .bytes()
            .await
            .inspect_err(|_| metrics::record_upstream_attempt(None))
            .map_err(convert_reqwest_error)?;
        metrics::record_upstream_attempt(Some(status.as_u16()));
        Ok(RawDecisionResponse {
            status,
            headers,
            body: body.to_vec(),
        })
    }
}

/// The typed error for a decision call the provider refused.
///
/// Shares `send_once`'s shape so the economic policy reads one error vocabulary. The body is
/// redacted of the credential before it leaves this module, because a decision error is
/// logged and surfaced exactly like a completion error.
pub fn upstream_refusal(response: RawDecisionResponse, api_key: &str) -> LlmClientError {
    LlmClientError::UpstreamHttp {
        status: response.status,
        body: response.body_text().replace(api_key, "[REDACTED]"),
        headers: Box::new(response.headers),
    }
}

/// The budgets one decision target is admitted against.
///
/// Both members are the deployment's shared handles, never per-call constructions: an
/// `Arc<DailyRequestAllowance>` is created once per (quota group, counter model) and handed
/// to every target drawing on it, so cloning it here is a refcount bump rather than a second
/// ledger. `None` means the deployment declared no such budget for this target, which is the
/// honest state for a target that never stated a limit - not a silent zero.
#[derive(Clone, Debug, Default)]
pub struct DecisionBudget {
    /// The daily counter this target draws on, when one is declared.
    pub allowance: Option<Arc<DailyRequestAllowance>>,
    /// The per-minute governor this target draws on, when one is declared.
    pub pacing: Option<Arc<PacedQuota>>,
}

impl DecisionBudget {
    /// A budget with no counters, for a decision target that declares no limit.
    pub fn none() -> Self {
        Self::default()
    }

    /// Whether this target declares any budget at all.
    pub fn is_declared(&self) -> bool {
        self.allowance.is_some() || self.pacing.is_some()
    }

    /// Whether two budgets draw on the *same* counter objects.
    ///
    /// Identity, not equality of limits: two targets that share one `Arc<DailyRequestAllowance>`
    /// are drawing on one ledger by construction, so they may name the same provider model. Two
    /// targets that built separate counters with equal limits are *not* interchangeable - each
    /// would enforce its own private count - so they must state the budget once instead.
    fn shares_counters_with(&self, other: &Self) -> bool {
        let allowance_same = match (&self.allowance, &other.allowance) {
            (None, None) => true,
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        };
        let pacing_same = match (&self.pacing, &other.pacing) {
            (None, None) => true,
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        };
        allowance_same && pacing_same
    }

    /// Reserve the minute window, returning the ticket to release on a later refusal.
    fn reserve_pacing(&self, target: &ModelId, body: &Value) -> Result<Option<PacingTicket>> {
        let Some(quota) = self.pacing.as_ref() else {
            return Ok(None);
        };
        match quota.reserve(crate::allowance::estimate_input_tokens(body)) {
            Ok(ticket) => Ok(ticket),
            Err(PacingError::Throttled(throttled)) => Err(LlmClientError::MinuteAllowanceThrottled {
                model: target.clone(),
                scope: throttled.scope.as_str().to_string(),
                retry_after_secs: throttled.retry_after.as_secs().max(1),
            }),
            Err(PacingError::ExceedsWindow {
                needed,
                limit,
                margin_permille,
            }) => Err(LlmClientError::InputExceedsMinuteWindow {
                model: target.clone(),
                needed,
                limit,
                margin_permille,
            }),
        }
    }

    /// Release a pacing ticket, because the daily counter then refused and nothing reached
    /// the provider.
    fn release_pacing(&self, ticket: Option<PacingTicket>) {
        if let (Some(quota), Some(ticket)) = (self.pacing.as_ref(), ticket) {
            quota.release(&ticket);
        }
    }
}


#[cfg(test)]
impl DecisionBudget {
    /// A budget holding one real `DailyRequestAllowance`, for the identity tests below.
    ///
    /// Constructing an allowance allocates no file: the counter is only written when
    /// `try_reserve` runs, so these fixtures touch no state.
    fn with_declared_allowance_for_test(self) -> Self {
        Self {
            allowance: Some(Arc::new(DailyRequestAllowance::new_on(
                "test-group",
                ModelId::from("test/model"),
                10,
                std::path::PathBuf::from("/nonexistent/decision-budget-test.json"),
                crate::allowance::DayBoundary::Utc,
            ))),
            pacing: self.pacing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A budget with no counters declares nothing, so a target that never stated a limit is
    /// enforced against nothing rather than against an invented zero.
    #[test]
    fn an_undeclared_budget_declares_nothing() {
        let budget = DecisionBudget::none();
        assert!(!budget.is_declared());
        assert!(budget.allowance.is_none());
        assert!(budget.pacing.is_none());
    }

    /// A client whose targets declared no budget admits any model, because there is nothing
    /// to enforce. This is the honest state for a deployment that never stated a cap.
    #[test]
    fn an_empty_map_admits_unconditionally() {
        let budgets = DecisionBudgets::none();
        assert!(!budgets.is_declared());
        assert!(budgets.for_model(&ModelId::from("any/model")).is_ok());
    }

    /// Once a client holds any declared budget it is complete for that client's targets, so a
    /// model it was not built for is refused instead of borrowing another target's ledger.
    #[test]
    fn an_unknown_model_is_refused_once_any_budget_is_declared() {
        let budgets = DecisionBudgets::from_targets([(
            ModelId::from("judge/model"),
            DecisionBudget::none().with_declared_allowance_for_test(),
        )])
        .expect("distinct models do not conflict");
        assert!(budgets.is_declared());
        budgets
            .for_model(&ModelId::from("judge/model"))
            .expect("the declared model resolves");
        let refused = budgets.for_model(&ModelId::from("other/model"));
        assert!(
            matches!(refused, Err(LlmClientError::Configuration { .. })),
            "an undeclared model on a declared client must be refused, got {refused:?}"
        );
    }

    /// Two targets routing to one provider model must share one ledger, because the call path
    /// resolves by model and cannot tell them apart.
    #[test]
    fn two_targets_on_one_model_with_different_counters_are_refused() {
        let left = DecisionBudget::none().with_declared_allowance_for_test();
        let right = DecisionBudget::none().with_declared_allowance_for_test();
        let refused = DecisionBudgets::from_targets([
            (ModelId::from("shared/model"), left),
            (ModelId::from("shared/model"), right),
        ]);
        assert!(
            matches!(refused, Err(LlmClientError::Configuration { .. })),
            "two separate counters behind one model must be refused at load"
        );
    }

    /// The same counter behind one model is not a conflict: the targets genuinely share it.
    #[test]
    fn two_targets_sharing_one_counter_are_accepted() {
        let shared = DecisionBudget::none().with_declared_allowance_for_test();
        let budgets = DecisionBudgets::from_targets([
            (ModelId::from("shared/model"), shared.clone()),
            (ModelId::from("shared/model"), shared),
        ]);
        assert!(
            budgets.is_ok(),
            "one counter behind one model is the unambiguous deployment"
        );
    }
}
