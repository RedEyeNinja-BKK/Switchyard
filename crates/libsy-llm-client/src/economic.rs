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

/// Whether dispatching to `tier` commits to billed capacity.
///
/// `Paid` is the only declaration that says so. This is the whole reason the vocabulary has three
/// values: [`SpendTier::Unknown`] records that the deployment *did not state* a cost, which is
/// neither a claim that the leg is billed nor a claim that it is free. Reading it as billed
/// refuses capacity the deployment never said cost anything; reading it as free is the error
/// [`permits_dispatch`] exists to prevent.
const fn is_billed(tier: SpendTier) -> bool {
    matches!(tier, SpendTier::Paid)
}

/// Whether advancing from a failed leg to a later candidate is a *new spending decision*.
///
/// This is the question the route needs on a retry, and it is deliberately narrower than
/// [`permits_dispatch`]. Judge every hop with that function instead and the gate refuses every
/// peer of an all-undeclared deployment: `Unknown` never satisfies it without authority, and a
/// failure on an `Unknown` leg cannot latch any, so the route can never fail over at all. That is
/// not hypothetical -- the live deployment declares no tier and no grant on any of its
/// fifty-four targets while running twelve multi-leg routes, so an all-undeclared deployment is
/// the shape this gate actually has to handle.
///
/// Two things make a transition a purchase, and only two:
///
/// * It lands on a leg declared [`SpendTier::Paid`]. That leg is billed, and choosing to be
///   billed is the decision [`permits_dispatch`] gates. This includes `Paid -> Paid`: a second
///   billed call is a second purchase, not a continuation of the first, and it is what makes an
///   absent or explicitly-declined grant mean anything on a paid pool.
/// * It leaves a leg declared [`SpendTier::Free`] for one that is not. Free-first is a promise
///   that the free capacity is tried first, so a later leg not itself shown to be free is exactly
///   what that promise forbids reaching for on the strength of an unrelated failure.
///
/// Everything else is native's failover rule and nothing more. In particular `Unknown -> Unknown`
/// is not a purchase: neither leg is declared to cost anything, so no spending claim is
/// introduced or increased, and the deployment's own candidate order governs. A transition *off*
/// a paid leg is not a new purchase either -- the money was committed at the leg that failed, and
/// moving to a leg not declared billed claims nothing further.
///
/// `None` means no leg has failed yet, so there is no transition to judge; the opening dispatch
/// is [`opening_dispatch_allowed`]'s question, not this one.
pub const fn transition_escalates(from: Option<SpendTier>, to: SpendTier) -> bool {
    match from {
        None => false,
        Some(previous) => {
            is_billed(to) || (matches!(previous, SpendTier::Free) && !matches!(to, SpendTier::Free))
        }
    }
}

/// Whether the *opening* dispatch of a route may go to `tier`.
///
/// The opening dispatch is native's choice of candidate, and native choosing it is not authority
/// to bill for it. A route that declares a free leg anywhere behind a paid opening candidate must
/// try the cheaper one first; otherwise the very first request of an ordinary free-first
/// declaration spends money on the leg the deployment itself marked as costing more.
///
/// `cheaper_alternative_exists` is about the *declaration*, not about a measurement: it is the
/// caller's answer to "does a later candidate declare [`SpendTier::Free`]?". A free leg behind
/// this one does not prove the free budget is unspent — it proves the route never had to buy this
/// request, which is the only claim needed to refuse the spend. Once the free leg is tried and
/// fails, the ordinary [`permits_dispatch`] gate governs, because by then the cost question has
/// evidence behind it.
///
/// A free opening candidate always opens. A `Paid` *or undeclared* one opens only when the
/// declaration offers nothing cheaper behind it. `Unknown` is deferred alongside `Paid` because
/// the deferral is about what the route can prove, not about what it will be billed: an
/// undeclared cost is not a statement that the request is free, so opening on it while a declared
/// free leg sits behind would spend the route's first request on a leg the deployment never
/// said was cheap -- the exact thing a free-first declaration exists to prevent.
pub const fn opening_dispatch_allowed(tier: SpendTier, cheaper_alternative_exists: bool) -> bool {
    match tier {
        SpendTier::Free => true,
        SpendTier::Unknown | SpendTier::Paid => !cheaper_alternative_exists,
    }
}

/// Whether a failure's verdict authorizes spending on a *later* leg, from `tier`.
///
/// Distinct from [`authorizes_paid_leg`], which answers only what the verdict says about money.
/// This asks the narrower question the route actually needs: does *this* failure, observed on a
/// leg of *this* tier, establish that the route may now buy a later leg?
///
/// Two exclusions matter, and both are about not over-reading one failure:
///
/// * A `Paid` leg's exhaustion authorizes nothing further. Every paid leg after it costs the same
///   money on the same account, so spending again is the owner's decision, not an inference from
///   a balance wall. Only free headroom running out is evidence that a paid leg is the next
///   honest step.
/// * A `PaymentRequired` verdict never authorizes paid spend from any tier, because the failing
///   account has already refused on balance and a further call on it cannot fix that.
///
/// A free leg failing for any reason that [`authorizes_paid_leg`] accepts does authorize the
/// transition, which is the whole purpose of the free-then-paid declaration.
pub const fn evidence_authorizes_paid_leg(
    verdict: EconomicVerdict,
    failing_tier: SpendTier,
) -> bool {
    if matches!(verdict, EconomicVerdict::PaymentRequired) {
        return false;
    }
    match failing_tier {
        // Free headroom is the only budget whose exhaustion points at a paid leg.
        SpendTier::Free => authorizes_paid_leg(verdict),
        // Already paid: the next leg is the same decision this one was, not a new one.
        SpendTier::Paid => false,
        // Undeclared cost. The route cannot show the leg it just tried was free, so it cannot
        // show a later paid leg is the honest next step either.
        SpendTier::Unknown => false,
    }
}

/// Whether a hop from `from` to `to` may be dispatched under the route's current authority.
///
/// This is the single predicate the run loop asks in both places it needs the answer: before
/// dispatching a candidate, and when deciding that the route has nothing left to try. Those two
/// questions must never be answered by different rules -- when they were, a refused `Paid` leg
/// followed by an unpriced one made the loop announce that nothing remained while a leg it would
/// happily have dispatched sat behind it. Sharing the function makes that divergence impossible
/// rather than merely unlikely.
///
/// `from` is the tier of the leg whose failure is being left, or `None` on the opening dispatch,
/// where there is no transition to judge. `pool_grant` is the route's own
/// `paid_pool_authorized` declaration, which covers every peer it names that is not declared
/// free.
pub const fn hop_admitted(
    from: Option<SpendTier>,
    to: SpendTier,
    paid_authorized: bool,
    pool_grant: bool,
) -> bool {
    if !transition_escalates(from, to) {
        return true;
    }
    permits_dispatch(to, paid_authorized) || (pool_grant && !matches!(to, SpendTier::Free))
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
/// A candidate counts as reachable when [`hop_admitted`] would let the hop run: the same
/// predicate the dispatch gate itself uses, so "there is nothing left" and "this leg may not be
/// tried" can never contradict each other. `from` is the tier of the failure being left; pass
/// `None` when no leg has failed yet, which makes every candidate reachable because there is no
/// transition to refuse.
///
/// An empty set returns `false`: a route with nothing to try is a route with nothing to try,
/// which the caller reports with its own observed failure rather than as exhaustion. That is
/// stricter than vacuous truth and matches the fork's refusal to read an empty eligible set as a
/// satisfied claim.
pub fn all_eligible_spent<'a, I>(
    remaining: I,
    from: Option<SpendTier>,
    paid_authorized: bool,
    pool_grant: bool,
) -> bool
where
    I: IntoIterator<Item = &'a SpendTier>,
{
    let mut any = false;
    for tier in remaining {
        any = true;
        if hop_admitted(from, *tier, paid_authorized, pool_grant) {
            return false;
        }
    }
    any
}

// ---------------------------------------------------------------------------------------------
// Terminal-spend policy, bridged from the fork's pure decision table
// ---------------------------------------------------------------------------------------------
//
// The fork decides a terminal (paid) leg with one free function, `authorize_terminal`, whose
// inputs are evidence: which targets could serve at all, which are dispatchable right now,
// which attempts failed and why, which allowance domains the deployment declared, which
// credential serves a target, whether a block is quota-scoped, and whether the counter
// governing a target reports no remainder. Native holds that evidence in different places -
// configuration, the router's spend tiers, the run loop's attempts, the allowance handles -
// but has no equivalent policy. These functions are that policy, ported as pure functions
// over native's own types so the decision table is testable without a live route.
//
// The port is a *bridge*, not a transplant: native has no `TerminalPolicy` on a route object
// and no attempt trace the router can read, so the evidence is passed in explicitly. A caller
// assembles it from what it has; the policy reads nothing else.
//
// # Why the outcome vocabulary is an enum and not strings
//
// The fork matches outcome *strings*. Porting that faithfully was the first attempt here, and
// it produced a table whose arms could never fire: the strings were plausible but the fork's
// spellings (`"minute_window"`, `"unavailable"`) are not the ones this codebase emits
// (`"timeout"`, `"transport"`, `"upstream_5xx"`, ...). A string table that matches nothing
// compiles, parses, passes review, and silently refuses every escalation - the most dangerous
// shape a spend policy can take. An enum moves that class of defect into the compiler: a new
// outcome cannot be added without the policy deciding what it means.

/// Which evidence a route accepts as proof that its primary pool cannot serve.
///
/// Ported from the fork's `TerminalPolicy`, which has these same four rules. They differ in
/// what they treat as evidence, and collapsing any two of them changes which requests spend
/// money.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TerminalPolicy {
    /// Any capacity or availability failure of the whole pool. The historical rule, kept by
    /// every route that declares none.
    #[default]
    Capacity,
    /// Quota evidence only: never an outage, a timeout, a transport fault or a credential
    /// refusal. Reserved for the case where the pool's own allowance ran out.
    QuotaOnly,
    /// `Capacity`, minus a credential refusal and minus a fault about this deployment's
    /// accounting or this request's size. Those are deployment faults, and spending a further
    /// leg on them converts a configuration error into cost.
    Availability,
    /// The strictest rule: the terminal leg is spent only when every primary leg reports that
    /// an allowance domain is *exhausted*, and on nothing else. A minute window regains room
    /// by itself; a bare 429 is unclassified; an unreadable ledger is unknown, not spent.
    AllowanceOnly,
}

/// How one attempt ended, in the vocabulary the policy judges.
///
/// The variants are this codebase's own outcome classes, not the fork's strings: the caller
/// classifies a `LlmClientError` with [`AttemptOutcome::of`] and the policy reads the result.
/// Keeping the classification in one place is what stops the two from drifting apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttemptOutcome {
    /// The attempt succeeded. Present so the policy can say what a served leg means (it is
    /// not capacity evidence) instead of relying on absence.
    Served,
    /// This deployment's own daily counter refused the call before it left the process.
    DailyAllowanceExhausted,
    /// The provider itself reported the account's allowance spent.
    ProviderAllowanceExhausted,
    /// This deployment's counter could not be read or written: unknown, never "spent".
    AllowanceUnavailable,
    /// The minute window had no room. Refills on its own within the window.
    MinuteWindow,
    /// The request is larger than the model's whole minute budget, so waiting cannot help.
    MinuteWindowTooSmall,
    /// The provider rejected the credential.
    Authentication,
    /// The provider refused on balance or payment.
    PaymentRequired,
    /// The provider refused on permission, entitlement, policy or region.
    ///
    /// Not a capacity fact under any policy, and kept separate from
    /// [`Self::Authentication`] because the fork's closed list accepts a `401` as capacity
    /// evidence under `Capacity` while it never accepts a `403`. A `403` that *names* an
    /// allowance is a real exhaustion, but it arrives through
    /// [`AttemptEvidence::provider_confirmed_allowance`], where the provider's own statement is
    /// read, rather than through the status code.
    Permission,
    /// The provider answered `429` with nothing that says which limit refused.
    ///
    /// A class of its own rather than a fold into an allowance variant, because the policies
    /// disagree about it: `QuotaOnly` and `Availability` accept a throttle as evidence that a
    /// cheap pool cannot serve, while `AllowanceOnly` refuses it. An unclassified 429 may be a
    /// concurrency limit or a policy answer, and neither is a measured exhaustion, so reading
    /// it as `DailyAllowanceExhausted` would let the strict policy spend a paid leg on a limit
    /// that refills by itself.
    Throttled,
    /// A retryable server fault.
    UpstreamServerError,
    /// A non-retryable upstream fault the classifier could not type.
    UpstreamRefusal,
    /// A transport fault: the request never completed a round trip.
    Transport,
    /// The whole call outlived its budget. Never capacity evidence: the attempt may have been
    /// answered slowly, and the route does not route around a whole-call expiry.
    Timeout,
    /// One attempt elapsed its own bound before producing output. Distinct from [`Self::Timeout`]
    /// and accepted as capacity evidence, because the attempt is pre-commit by construction.
    AttemptTimeout,
    /// The pool had nothing to dispatch to.
    Unavailable,
    /// A failure about the request itself: a policy answer, an invalid response, a malformed
    /// decision. Retrying it elsewhere fails again with a bill attached.
    RequestFault,
}

impl AttemptOutcome {
    /// Classifies a client error into the policy's vocabulary.
    ///
    /// Deliberately narrow: an error this function cannot type becomes [`Self::RequestFault`],
    /// the one class that never authorizes a further leg. An unclassified failure is not
    /// evidence that a pool is out of capacity, and treating it as such is how a spend policy
    /// starts paying for bugs.
    pub fn of(error: &LlmClientError) -> Self {
        match error {
            LlmClientError::DailyRequestAllowanceExhausted { .. } => Self::DailyAllowanceExhausted,
            LlmClientError::ProviderAllowanceExhausted { .. } => Self::ProviderAllowanceExhausted,
            LlmClientError::DailyRequestAllowanceUnavailable { .. } => Self::AllowanceUnavailable,
            LlmClientError::MinuteAllowanceThrottled { .. } => Self::MinuteWindow,
            LlmClientError::InputExceedsMinuteWindow { .. } => Self::MinuteWindowTooSmall,
            LlmClientError::Timeout { .. } => Self::Timeout,
            LlmClientError::AttemptTimeout { .. } => Self::AttemptTimeout,
            LlmClientError::Transport { .. } => Self::Transport,
            // A cooling backend is resting, which is the same fact as `TemporarilyUnavailable`
            // and the same claim another candidate may serve. Leaving it to the fallback arm
            // would classify it as a request fault and refuse a sibling for it.
            LlmClientError::TemporarilyUnavailable | LlmClientError::CoolingDown { .. } => {
                Self::Unavailable
            }
            LlmClientError::UpstreamHttp { status, .. } => match *status {
                http::StatusCode::UNAUTHORIZED => Self::Authentication,
                http::StatusCode::PAYMENT_REQUIRED => Self::PaymentRequired,
                http::StatusCode::TOO_MANY_REQUESTS => Self::Throttled,
                http::StatusCode::FORBIDDEN => Self::Permission,
                status if status.is_server_error() => Self::UpstreamServerError,
                _ => Self::UpstreamRefusal,
            },
            _ => Self::RequestFault,
        }
    }

    /// The stable code recorded for this outcome.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Served => "served",
            Self::DailyAllowanceExhausted => "daily_allowance_exhausted",
            Self::ProviderAllowanceExhausted => "provider_allowance_exhausted",
            Self::AllowanceUnavailable => "daily_allowance_unavailable",
            Self::MinuteWindow => "minute_window",
            Self::MinuteWindowTooSmall => "minute_window_too_small",
            Self::Authentication => "authentication",
            Self::PaymentRequired => "payment_required",
            Self::Permission => "permission_denied",
            Self::Throttled => "http_429",
            Self::UpstreamServerError => "upstream_5xx",
            Self::UpstreamRefusal => "upstream_refusal",
            Self::Transport => "transport",
            Self::Timeout => "timeout",
            Self::AttemptTimeout => "attempt_timeout",
            Self::Unavailable => "unavailable",
            Self::RequestFault => "request_fault",
        }
    }
}

/// One attempt this request actually made, in the terms the policy judges.
///
/// This is a record, not a summary: it keeps the target, the classified outcome and the
/// provider's own scope statement separately, because the terminal policy reads all three and
/// collapsing them loses the distinction that stops a per-model exhaustion from condemning a
/// credential. [`Self::from_error`] is the one place a real failure becomes evidence, so the
/// classification cannot drift between the router and the policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttemptEvidence {
    /// The target that was called.
    pub model: ModelId,
    /// How the attempt ended.
    pub outcome: AttemptOutcome,
    /// Whether the refusal was a structured provider statement about an allowance domain.
    ///
    /// `true` means the provider named an allowance as spent, so the statement is affirmative
    /// evidence about that domain. A bare `429`, a rejected key and an unreadable ledger are
    /// all `false` here even when they are capacity evidence for a looser policy: the point of
    /// the flag is to separate "the provider said the budget is empty" from "the attempt
    /// failed in some way".
    pub provider_confirmed_allowance: bool,
    /// The domain the provider's statement covers, when it made one.
    ///
    /// Kept as the provider's own classification rather than flattened into a bool: a
    /// `Model`-scoped statement speaks for one model and must never cover a sibling that
    /// happens to share the credential, while `Account`/`FreeAllowance` are affirmative for
    /// the domain the policy is judging. `None` means the provider made no scoped statement.
    pub allowance_scope: Option<crate::provider_reason::ProviderScope>,
}

impl AttemptEvidence {
    /// Classifies a real failure into policy evidence for `model`.
    ///
    /// The only classification path: an attempt that a caller records by hand would otherwise
    /// be able to disagree with what the classifier says the same error means.
    pub fn from_error(model: &ModelId, error: &LlmClientError) -> Self {
        let outcome = AttemptOutcome::of(error);
        let allowance_scope = provider_allowance_scope(error);
        Self {
            model: model.clone(),
            outcome,
            provider_confirmed_allowance: allowance_scope.is_some_and(|scope| {
                matches!(
                    scope,
                    crate::provider_reason::ProviderScope::Account
                        | crate::provider_reason::ProviderScope::FreeAllowance
                        | crate::provider_reason::ProviderScope::Model
                )
            }),
            allowance_scope,
        }
    }

    /// Classifies a router failure into evidence for `model`.
    ///
    /// The router wraps every upstream failure in [`switchyard_libsy::LibsyError`], and only the
    /// `ClientCall` arm carries an upstream outcome at all: a routing fault, a missing target or
    /// an exhausted candidate list says nothing about a provider's allowance. Recording those as
    /// `RequestFault` is the fail-closed reading, since no policy accepts that class.
    pub fn from_router_error(model: &ModelId, error: &switchyard_libsy::LibsyError) -> Self {
        match error {
            switchyard_libsy::LibsyError::ClientCall { source, .. } => {
                Self::from_error(model, source)
            }
            _ => Self {
                model: model.clone(),
                outcome: AttemptOutcome::RequestFault,
                provider_confirmed_allowance: false,
                allowance_scope: None,
            },
        }
    }

    /// The stable code recorded for this attempt's outcome.
    pub const fn code(&self) -> &'static str {
        self.outcome.code()
    }
}

/// The provider's own allowance scope statement, when a failure carries one.
///
/// Reads the body of an upstream refusal through [`crate::provider_reason::classify_with_scope`],
/// which is the deployment's single authority on what a provider said. Only the two reasons
/// that name an allowance domain are read as scope evidence: a `Throttled` names a window that
/// refills, and `Unknown`/`Incompatible` name nothing about money. A non-HTTP failure carries no
/// provider statement at all, so it never produces a scope.
fn provider_allowance_scope(error: &LlmClientError) -> Option<crate::provider_reason::ProviderScope> {
    use crate::provider_reason::{ProviderReason, ProviderScope, classify_with_scope};
    let LlmClientError::UpstreamHttp { status, body, .. } = error else {
        return None;
    };
    let (reason, scope) = classify_with_scope(status.as_u16(), body);
    match reason {
        ProviderReason::AccountAllowanceExhausted | ProviderReason::ModelQuotaExhausted => {
            match scope {
                // `Unknown` from the classifier is its word for "a refusal it cannot
                // substantiate", which must not be promoted to a domain claim.
                ProviderScope::Unknown => None,
                scope => Some(scope),
            }
        }
        _ => None,
    }
}

/// Whether an outcome is affirmative capacity evidence under `policy`.
///
/// The closed list a terminal leg may be authorized by, ported variant-for-variant from the
/// fork's `is_capacity_outcome`. Each arm matches over [`AttemptOutcome`] exhaustively rather
/// than with `matches!`, so a new outcome cannot be added without deciding what it means here.
///
/// Three exclusions are deliberate and shared by every policy: a whole-call [`Timeout`] (the
/// attempt may have been answered slowly, and the route does not route around a whole-call
/// expiry), [`AttemptOutcome::RequestFault`] (a request or policy answer retries into the same
/// refusal with a bill attached), and [`AttemptOutcome::Served`] (a leg that answered is not
/// evidence of anything).
///
/// [`Timeout`]: AttemptOutcome::Timeout
pub const fn is_capacity_outcome(outcome: AttemptOutcome, policy: TerminalPolicy) -> bool {
    use AttemptOutcome as O;
    match policy {
        // The historical rule, kept by every route that declares none: any capacity or
        // availability failure of the whole pool. It reads a rejected credential and a refused
        // balance as capacity, which is why it is not the default for a lane that promises to
        // spend only on allowance evidence. `UpstreamRefusal` is excluded: an untyped
        // non-retryable refusal is far more often a request fault than a pool fact.
        TerminalPolicy::Capacity => match outcome {
            O::DailyAllowanceExhausted
            | O::ProviderAllowanceExhausted
            | O::AllowanceUnavailable
            | O::MinuteWindow
            | O::MinuteWindowTooSmall
            | O::Authentication
            | O::PaymentRequired
            | O::Throttled
            | O::UpstreamServerError
            | O::Transport
            | O::Unavailable
            | O::AttemptTimeout => true,
            O::Served | O::Permission | O::UpstreamRefusal | O::Timeout | O::RequestFault => {
                false
            }
        },
        // Allowance exhaustion or a rate throttle, and nothing else. An accounting fault is
        // not a measured exhaustion; a request-size fact is not a capacity fact; 5xx,
        // transport and timeout say the deployment could not reach the pool; auth and payment
        // refused the credential or its balance, which are deployment facts.
        TerminalPolicy::QuotaOnly => match outcome {
            O::DailyAllowanceExhausted
            | O::ProviderAllowanceExhausted
            | O::MinuteWindow
            | O::Throttled => true,
            O::Served
            | O::AllowanceUnavailable
            | O::MinuteWindowTooSmall
            | O::Authentication
            | O::PaymentRequired
            | O::Permission
            | O::UpstreamServerError
            | O::UpstreamRefusal
            | O::Transport
            | O::Timeout
            | O::Unavailable
            | O::AttemptTimeout
            | O::RequestFault => false,
        },
        // `Capacity` minus the credential refusals, the unreadable ledger and the request-size
        // fault. A rejected key or a refused balance is a misconfigured or unpaid deployment:
        // spending a further leg converts a configuration error into cost instead of surfacing
        // it. An unreadable ledger may be entirely unspent, so the honest answer is to fail
        // closed. `minute_window_too_small` is about this request, not the pool. A whole-call
        // timeout is excluded here while a single attempt's timeout is accepted, because the
        // owner's policy names a timed-out attempt as a reason to advance.
        TerminalPolicy::Availability => match outcome {
            O::DailyAllowanceExhausted
            | O::ProviderAllowanceExhausted
            | O::MinuteWindow
            | O::Throttled
            | O::UpstreamServerError
            | O::Transport
            | O::Unavailable
            | O::AttemptTimeout => true,
            O::Served
            | O::AllowanceUnavailable
            | O::MinuteWindowTooSmall
            | O::Authentication
            | O::PaymentRequired
            | O::Permission
            | O::UpstreamRefusal
            | O::Timeout
            | O::RequestFault => false,
        },
        // The strict reading: only an affirmative statement that an allowance domain is at
        // zero for the current window. A minute window regains room on its own; an
        // unclassified 429 may be a concurrency limit or a policy answer; an unreadable ledger
        // is unknown rather than spent. This is the rule a lane uses when it promises to cross
        // only once every primary allowance is genuinely spent.
        TerminalPolicy::AllowanceOnly => match outcome {
            O::DailyAllowanceExhausted | O::ProviderAllowanceExhausted => true,
            O::Served
            | O::AllowanceUnavailable
            | O::MinuteWindow
            | O::MinuteWindowTooSmall
            | O::Authentication
            | O::PaymentRequired
            | O::Permission
            | O::Throttled
            | O::UpstreamServerError
            | O::UpstreamRefusal
            | O::Transport
            | O::Timeout
            | O::Unavailable
            | O::AttemptTimeout
            | O::RequestFault => false,
        },
    }
}

/// Whether every declared allowance domain is affirmatively spent.
///
/// The claim is about the deployment's declared domains, not about what survived the gates: a
/// member excluded for fit, for a rejected key or for an unreadable ledger is precisely a
/// member whose allowance still has to be established. A route that declares none is one
/// domain over its capable set, which is the strongest statement available.
///
/// An empty declared domain is a configuration fault and is never read as spent. Answering
/// "yes" there is how a misconfigured pool would buy the paid leg on its first request.
pub fn declared_domains_exhausted<F>(
    domains: &[Vec<&str>],
    ungrouped: &[&str],
    exhausted: F,
) -> bool
where
    F: Fn(&str) -> bool,
{
    let single: Vec<Vec<&str>>;
    let judged: &[Vec<&str>] = if domains.is_empty() {
        single = vec![ungrouped.to_vec()];
        &single
    } else {
        domains
    };
    !judged.is_empty()
        && judged
            .iter()
            .all(|domain| !domain.is_empty() && domain.iter().all(|model| exhausted(model)))
}

/// The reason a terminal leg may be spent, or `None` when it may not.
///
/// This is the fork's `authorize_terminal` decision table over native evidence. Every branch
/// is a claim about the primary pool; a wrong claim either strands a request the pool could
/// not serve or spends a paid leg it did not need to.
///
/// # Where it is called
///
/// It has exactly one non-test call site, and it is not in the candidate walk: the runner's
/// `terminal_authorization_under` calls it to decide whether the route may
/// enter a *terminal* tier — a model set the route owns, configured by
/// `RouteConfig::terminal_fallback`. That set is tried once the primary pool is provably
/// unable to serve, which is why the question asked here is about the pool and not about the
/// next candidate.
///
/// The distinction matters and is the reason this is not folded into the walk.
/// `call_first_available` walks one flat candidate list and decides each transition per step
/// against [`permits_dispatch`]; asking "is the whole pool unable to serve?" at that point
/// would either end routes early or authorize spend the walk had not evidenced. The walk keeps
/// its own narrower gate ([`evidence_authorizes_paid_leg`] and [`opening_dispatch_allowed`],
/// the two questions step evidence can actually answer), and this table answers the tier
/// question at the tier boundary.
///
/// A route with no `terminal_fallback` therefore never reaches this function, and adding the
/// feature cannot change its behaviour: native selection, state handling and response delivery
/// are untouched on the success path.
#[allow(clippy::too_many_arguments)] // One argument per piece of evidence, varied in tests.
pub fn authorize_terminal(
    capable: &[&str],
    dispatchable: &[&str],
    attempts: &[AttemptEvidence],
    policy: TerminalPolicy,
    declared_domains: &[Vec<&str>],
    credential_of: impl Fn(&str) -> Option<String>,
    quota_blocked: impl Fn(&str) -> bool,
    allowance_spent: impl Fn(&str) -> bool,
) -> Option<&'static str> {
    // Nothing could serve this request even with unlimited capacity, so "exhausted" would be
    // a different claim from the true one.
    if capable.is_empty() {
        return None;
    }
    // The strict branch is decided before the block and attempt branches, because it is the
    // judgement that must not be narrowed by them: a member dropped for fit or a rejected key
    // is still a member of its domain, and its allowance still has to be established.
    let strict = (policy == TerminalPolicy::AllowanceOnly).then(|| {
        let spent_here: Vec<&str> = attempts
            .iter()
            .filter(|attempt| capable.contains(&attempt.model.as_str()))
            .filter(|attempt| {
                is_capacity_outcome(attempt.outcome, policy) || attempt.provider_confirmed_allowance
            })
            .map(|attempt| attempt.model.as_str())
            .collect();
        // Only an established allowance counts. `quota_blocked` is deliberately absent: it is a
        // live admission decision -- "the walk could not call this leg" -- and an inability to
        // call a leg says nothing about whether its allowance is gone. `AllowanceOnly` is
        // documented as firing when every member reports an allowance domain *exhausted* and on
        // nothing else, so consulting a block here would satisfy the strictest policy with the
        // one signal it exists to exclude, and `an_account_scoped_block_explains_a_skipped_leg`
        // pins that.
        //
        // The block still explains an unattempted leg further down, where the question is
        // coverage rather than exhaustion; that is a different branch and a different claim.
        declared_domains_exhausted(declared_domains, capable, |model| {
            spent_here.contains(&model) || allowance_spent(model)
        })
    });
    if dispatchable.is_empty() {
        // Every capable leg is covered by a credential block, so the pool is provably out of
        // capacity without a single request being made. A route that escalates only on quota
        // evidence has to say which block it trusts: a rejected credential and a spent
        // allowance are both "blocked", but only the second is the claim this rule exists for.
        return match strict {
            Some(true) => Some("primary_pool_blocked"),
            Some(false) => None,
            // Only the capacity policy accepts a block as its evidence. `QuotaOnly` and
            // `AllowanceOnly` exist precisely to refuse a block: a live admission block is a
            // statement that the walk could not call the leg, not that its allowance is gone,
            // and the two must not be substituted for one another. Letting a block satisfy the
            // strict policies made them authorize on the one signal they were written to
            // exclude.
            None => (policy == TerminalPolicy::Capacity).then_some("primary_pool_blocked"),
        };
    }
    let primary_attempts: Vec<&AttemptEvidence> = attempts
        .iter()
        .filter(|attempt| capable.contains(&attempt.model.as_str()))
        .collect();
    if primary_attempts.is_empty() && strict.is_none() {
        return None;
    }
    // One leg failing for a reason about the request - a policy answer, a malformed tool call,
    // a stream that broke mid-delivery - keeps the terminal leg out: retrying it elsewhere
    // fails again with a bill attached.
    if !primary_attempts.iter().all(|attempt| {
        is_capacity_outcome(attempt.outcome, policy) || attempt.provider_confirmed_allowance
    }) {
        return None;
    }
    if let Some(spent) = strict {
        return spent.then_some("primary_pool_exhausted");
    }
    // A capable leg can only be left unattempted if the walk stopped early, and it stops early
    // only on a credential-scoped failure. Any unattempted leg must therefore be explained by
    // a credential this request already proved dead.
    let dead: Vec<String> = primary_attempts
        .iter()
        .filter(|attempt| {
            is_credential_scope_outcome(attempt.outcome)
                && is_capacity_outcome(attempt.outcome, policy)
        })
        .filter_map(|attempt| credential_of(attempt.model.as_str()))
        .collect();
    for model in capable.iter().filter(|model| dispatchable.contains(model)) {
        if primary_attempts.iter().any(|a| a.model.as_str() == *model) {
            continue;
        }
        // An allowance block is itself an explanation for an unattempted leg: the walk could not
        // call it, which is why there is no attempt to read. This is the parameter's whole
        // purpose, and without it a route whose peers were all blocked could never show the
        // coverage the strict policies ask for.
        if quota_blocked(model) {
            continue;
        }
        let Some(credential) = credential_of(model) else {
            return None;
        };
        if !dead.contains(&credential) {
            return None;
        }
    }
    Some("primary_pool_exhausted")
}

/// Whether an outcome says the CREDENTIAL is unusable, rather than the request.
///
/// Only used to explain why a capable leg was never called: an unattempted leg is explicable
/// when it shares a credential this request already proved unusable. Which of these classes
/// count as *evidence for a route* is decided by the policy above, so the caller always reads
/// this together with [`is_capacity_outcome`]: a rejected key is credential-scoped but says
/// nothing about an allowance, so it must not explain a skipped leg on a quota-only route.
///
/// The three classes are the fork's `http_401 | http_402 | http_429`, which is the whole
/// point of the predicate: those are refusals a *credential* carries. The two allowance
/// exhaustions are deliberately absent even though native reports them per credential group.
/// [`AttemptOutcome`] alone cannot tell a `group: Some(_)` account-scoped refusal from a
/// `group: None` per-model one, and a spent sibling must never be read as condemning the
/// credential it shares. The account-scoped case is carried by the `quota_blocked` and
/// `allowance_spent` closures in [`authorize_terminal`], which are asked per model.
pub const fn is_credential_scope_outcome(outcome: AttemptOutcome) -> bool {
    matches!(
        outcome,
        AttemptOutcome::Authentication
            | AttemptOutcome::PaymentRequired
            | AttemptOutcome::Throttled
    )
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
        let no_failure = None;

        // Under no spend authority, a free candidate behind a failed free leg is dispatchable.
        assert!(!all_eligible_spent(
            [&free, &paid],
            Some(free),
            false,
            false
        ));
        // With no failure to leave, every candidate is reachable: the opening dispatch is not
        // this function's question, so it must not answer it by refusing.
        assert!(!all_eligible_spent([&paid], no_failure, false, false));
        // Nothing left is dispatchable when the only remaining legs are billed and the route
        // may not spend: `Paid -> Paid` is a second purchase.
        assert!(all_eligible_spent([&paid, &paid], Some(paid), false, false));
        // An unpriced leg behind an unpriced failure is reachable -- this is what lets an
        // all-undeclared deployment fail over, and it is why the strict per-tier rule was wrong.
        assert!(!all_eligible_spent(
            [&unknown, &unknown],
            Some(unknown),
            false,
            false
        ));
        // A billed leg behind an unpriced failure is not reachable without authority, and the
        // unpriced leg behind it is -- so the list is not spent, which is the exact case that
        // used to be truncated.
        assert!(!all_eligible_spent(
            [&paid, &unknown],
            Some(unknown),
            false,
            false
        ));
        // The pool grant reaches a billed leg without any authority.
        assert!(!all_eligible_spent([&paid], Some(unknown), false, true));
        // With authority granted, the all-paid list becomes dispatchable - proof that this
        // answers "may anything run", not "is a budget spent".
        assert!(!all_eligible_spent([&paid, &paid], Some(paid), true, false));
        // A free candidate left is dispatchable regardless of authority.
        assert!(!all_eligible_spent([&free], Some(paid), true, false));
        // An empty set is not a satisfied claim; the caller reports its own observed failure.
        assert!(!all_eligible_spent(
            std::iter::empty(),
            Some(paid),
            false,
            false
        ));
        assert!(!all_eligible_spent(
            std::iter::empty(),
            no_failure,
            true,
            false
        ));
    }

    /// The tier vocabulary cannot express exhaustion, and this is the proof it does not try.
    ///
    /// `hop_admitted` and `all_eligible_spent` must never disagree about what they mean. The
    /// second is the first asked over a list, and this case ties them together across every
    /// tier, authority and grant combination so a future edit to one cannot silently split
    /// them -- the split that truncated a route whose refused leg was followed by a reachable
    /// one.
    #[test]
    fn the_tier_functions_agree_on_every_tier_and_authority() {
        for failed in [
            None,
            Some(SpendTier::Free),
            Some(SpendTier::Paid),
            Some(SpendTier::Unknown),
        ] {
            for tier in [SpendTier::Free, SpendTier::Paid, SpendTier::Unknown] {
                for authorized in [false, true] {
                    for grant in [false, true] {
                        let may_run = hop_admitted(failed, tier, authorized, grant);
                        let single_undispatchable =
                            all_eligible_spent([&tier], failed, authorized, grant);
                        assert_ne!(
                            single_undispatchable, may_run,
                            "a one-candidate route is undispatchable exactly when that candidate \
                             may not run: failed={failed:?} tier={tier:?} \
                             authorized={authorized} grant={grant}"
                        );
                    }
                }
            }
        }
    }

    /// The opening dispatch is never refused for being paid: a route whose declared candidates
    /// are all billed still has to serve its first leg, or it could never run at all.
    #[test]
    fn a_paid_opening_is_admitted_when_no_cheaper_leg_is_declared_behind_it() {
        assert!(opening_dispatch_allowed(SpendTier::Free, false));
        assert!(opening_dispatch_allowed(SpendTier::Free, true));
        assert!(opening_dispatch_allowed(SpendTier::Paid, false));
        assert!(opening_dispatch_allowed(SpendTier::Unknown, false));
    }

    /// Moving between two legs that are not declared billed is native's failover, not a new
    /// spending decision. This is what lets an all-undeclared deployment fail over at all:
    /// judging every such hop with `permits_dispatch` refused every peer, because `Unknown` never
    /// satisfies it without authority and a failure on an `Unknown` leg latches none.
    #[test]
    fn a_transition_between_unbilled_legs_never_escalates() {
        assert!(!transition_escalates(
            Some(SpendTier::Unknown),
            SpendTier::Unknown
        ));
        assert!(!transition_escalates(
            Some(SpendTier::Free),
            SpendTier::Free
        ));
        // Leaving a paid leg claims nothing further: the money was committed at the leg that
        // failed, and the next leg is not declared billed.
        assert!(!transition_escalates(
            Some(SpendTier::Paid),
            SpendTier::Unknown
        ));
    }

    /// Landing on a leg the deployment declared billed is always a purchase, whichever leg it
    /// is leaving. `Paid -> Paid` is included deliberately: a second billed call is a second
    /// purchase, and treating it as a continuation is what would let a paid pool with an absent
    /// or explicitly-declined grant walk its whole candidate list.
    #[test]
    fn landing_on_a_billed_leg_is_always_a_purchase() {
        assert!(transition_escalates(
            Some(SpendTier::Unknown),
            SpendTier::Paid
        ));
        assert!(transition_escalates(Some(SpendTier::Free), SpendTier::Paid));
        assert!(transition_escalates(Some(SpendTier::Paid), SpendTier::Paid));
    }

    /// No failure yet means no transition to judge: the opening dispatch is `opening_dispatch_allowed`'s
    /// question, and answering `true` here would let this rule silently govern it instead.
    #[test]
    fn a_transition_from_no_failure_is_not_an_escalation() {
        for tier in [SpendTier::Free, SpendTier::Unknown, SpendTier::Paid] {
            assert!(!transition_escalates(None, tier), "none -> {tier:?}");
        }
    }

    /// Leaving a declared-free failure to a leg that is not itself proven free is the one
    /// escalation the rule must always catch, because only a free leg's exhaustion may buy it.
    #[test]
    fn leaving_a_free_failure_for_an_unproven_leg_escalates() {
        assert!(transition_escalates(Some(SpendTier::Free), SpendTier::Unknown));
        assert!(transition_escalates(Some(SpendTier::Free), SpendTier::Paid));
        assert!(!transition_escalates(Some(SpendTier::Free), SpendTier::Free));
    }

    /// An undeclared opening candidate is deferred beside a free leg for the same reason a paid
    /// one is: `Unknown` is not a statement that the request is free.
    #[test]
    fn an_undeclared_opening_is_deferred_behind_a_free_leg_too() {
        assert!(!opening_dispatch_allowed(SpendTier::Unknown, true));
        assert!(opening_dispatch_allowed(SpendTier::Unknown, false));
    }

    /// But a paid opening is *deferred* when the route itself declared a free leg behind it,
    /// so an ordinary free-first declaration cannot spend money on its first request.
    #[test]
    fn a_paid_opening_is_deferred_when_a_free_leg_is_declared_behind_it() {
        assert!(!opening_dispatch_allowed(SpendTier::Paid, true));
        assert!(!opening_dispatch_allowed(SpendTier::Unknown, true));
    }

    /// Only a *free* leg's affirmative exhaustion authorizes paid spend. This is the fix for
    /// the one-error latch: a paid leg failing says nothing about free headroom, and a single
    /// failure must not grant the whole route permission to spend.
    #[test]
    fn only_free_leg_exhaustion_authorizes_a_paid_leg() {
        assert!(evidence_authorizes_paid_leg(
            EconomicVerdict::Exhausted,
            SpendTier::Free
        ));
        assert!(!evidence_authorizes_paid_leg(
            EconomicVerdict::Exhausted,
            SpendTier::Paid
        ));
        assert!(!evidence_authorizes_paid_leg(
            EconomicVerdict::Exhausted,
            SpendTier::Unknown
        ));
    }

    /// A payment refusal is a claim about the account's balance. A further call on the same
    /// account cannot satisfy it, so it never authorizes spend - a top-up can.
    #[test]
    fn a_payment_refusal_never_authorizes_spend() {
        for tier in [SpendTier::Free, SpendTier::Paid, SpendTier::Unknown] {
            assert!(
                !evidence_authorizes_paid_leg(EconomicVerdict::PaymentRequired, tier),
                "a 402 on {tier:?} must not authorize a paid leg"
            );
        }
    }

    /// A model-scoped exhaustion leaves a sibling servable and never buys the paid leg: the
    /// fork records the same rule as `ModelQuota => crosses_to_paid() == false`.
    #[test]
    fn a_model_scoped_exhaustion_never_authorizes_spend() {
        assert!(!evidence_authorizes_paid_leg(
            EconomicVerdict::ModelScoped,
            SpendTier::Free
        ));
    }

    // --- the terminal-spend decision table ------------------------------------------------
    //
    // These exercise every branch of `authorize_terminal` without a live route, which is the
    // property the port exists for. Each case names the claim its branch makes.

    /// A policy table that cannot fire is the failure mode this port exists to avoid, so the
    /// outcome class of a real error is asserted directly: a spend policy that misclassifies
    /// its inputs refuses every escalation while looking correct.
    #[test]
    fn attempt_outcomes_are_classified_from_the_real_error_variants() {
        use AttemptOutcome as O;
        assert_eq!(
            O::of(&LlmClientError::DailyRequestAllowanceExhausted {
                model: ModelId::from("m"),
                limit: 10,
                group: None,
            }),
            O::DailyAllowanceExhausted
        );
        assert_eq!(
            O::of(&LlmClientError::MinuteAllowanceThrottled {
                model: ModelId::from("m"),
                scope: "requests_per_minute".into(),
                retry_after_secs: 3,
            }),
            O::MinuteWindow
        );
        assert_eq!(
            O::of(&LlmClientError::UpstreamHttp {
                status: http::StatusCode::UNAUTHORIZED,
                body: String::new(),
                headers: Box::default(),
            }),
            O::Authentication
        );
        assert_eq!(
            O::of(&LlmClientError::UpstreamHttp {
                status: http::StatusCode::PAYMENT_REQUIRED,
                body: String::new(),
                headers: Box::default(),
            }),
            O::PaymentRequired
        );
        assert_eq!(
            O::of(&LlmClientError::UpstreamHttp {
                status: http::StatusCode::BAD_GATEWAY,
                body: String::new(),
                headers: Box::default(),
            }),
            O::UpstreamServerError
        );
        // An error the classifier cannot type must never become capacity evidence.
        assert_eq!(
            O::of(&LlmClientError::Configuration {
                message: "x".into()
            }),
            O::RequestFault
        );
    }

    fn attempt(model: &str, outcome: AttemptOutcome) -> AttemptEvidence {
        AttemptEvidence {
            model: ModelId::from(model),
            outcome,
            provider_confirmed_allowance: false,
            allowance_scope: None,
        }
    }

    /// The measured DeepSeek balance wall, as the router would record it.
    ///
    /// This is the Gate C population: a real 402 whose body states a balance fact. It exists
    /// as a named constructor because the whole point of the rescue is that the *outcome
    /// token alone* does not carry this case -- `PaymentRequired` is not accepted by any
    /// policy -- so the evidence has to be built the way the router builds it, from the body.
    fn measured_balance_wall(model: &str) -> AttemptEvidence {
        let body = r#"{"error":{"message":"Insufficient Balance","type":"unknown_error","code":"invalid_request_error"}}"#;
        AttemptEvidence::from_error(
            &ModelId::from(model),
            &LlmClientError::UpstreamHttp {
                status: http::StatusCode::PAYMENT_REQUIRED,
                body: body.to_string(),
                headers: Box::default(),
            },
        )
    }

    fn no_credentials(_: &str) -> Option<String> {
        None
    }
    fn nothing_blocked(_: &str) -> bool {
        false
    }
    fn nothing_spent(_: &str) -> bool {
        false
    }

    /// Nothing could serve the request at all, so "exhausted" would be a different claim.
    #[test]
    fn an_empty_capable_set_never_authorizes_a_terminal_leg() {
        assert_eq!(
            authorize_terminal(
                &[],
                &[] as &[&str],
                &[],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            None
        );
    }

    /// A request-level failure is not a capacity statement, so a terminal leg must not be
    /// spent on it: it would fail again with a bill attached.
    #[test]
    fn a_request_fault_never_authorizes_a_terminal_leg() {
        let models = ["a", "b"];
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::RequestFault)],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            None
        );
    }

    /// The Gate C defect, as a regression test: a real provider balance exhaustion must open
    /// an `allowance_only` terminal leg.
    ///
    /// Measured production behaviour before this work: a 402 naming a balance became the
    /// outcome token `http_error`, which no policy accepted, so the declared terminal leg was
    /// never consulted and the caller saw the 402. The classification existed and was logged
    /// (`provider_account_allowance_exhausted`) and was then discarded before the gate.
    ///
    /// The outcome token here is `PaymentRequired`, which is likewise accepted by no policy.
    /// The leg opens only through `provider_confirmed_allowance`, which is built from the
    /// provider's own body. So this test fails if that rescue is removed, if the classifier
    /// stops recognising the measured body, or if any policy starts accepting `http_402` as a
    /// bare status (which the owner's rule forbids: an unmarked 402 must fail closed).
    #[test]
    fn a_measured_balance_wall_opens_an_allowance_only_terminal_leg() {
        let models = ["deepseek-flash"];
        let attempts = [measured_balance_wall("deepseek-flash")];
        // Precondition: the token alone is NOT enough. If this ever stops holding, the rescue
        // has been replaced by status-matching and the spend guarantee has changed.
        assert_eq!(
            attempts[0].outcome,
            AttemptOutcome::PaymentRequired,
            "the measured body must classify to a token no policy accepts, or this test \
             is no longer exercising the rescue"
        );
        assert!(
            attempts[0].provider_confirmed_allowance,
            "the measured balance body must substantiate an allowance fact"
        );
        assert!(
            !is_capacity_outcome(attempts[0].outcome, TerminalPolicy::AllowanceOnly),
            "the outcome token must not be capacity evidence on its own"
        );

        // The defect: this returned None, so the declared terminal leg was never called.
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &attempts,
                TerminalPolicy::AllowanceOnly,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            Some("primary_pool_exhausted"),
            "a provider-confirmed balance exhaustion must open the strict terminal leg"
        );

        // ...and the same evidence still must not authorize *paid spend*: opening a terminal
        // tier and spending on a paid leg are separate questions.
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &attempts,
                TerminalPolicy::Availability,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            Some("primary_pool_exhausted"),
        );
    }

    /// An unmarked 402 must still fail closed: the rescue is for substantiated bodies only.
    #[test]
    fn a_bare_402_never_opens_the_strict_terminal_leg() {
        let models = ["a"];
        let bare = AttemptEvidence::from_error(
            &ModelId::from("a"),
            &LlmClientError::UpstreamHttp {
                status: http::StatusCode::PAYMENT_REQUIRED,
                body: String::new(),
                headers: Box::default(),
            },
        );
        assert!(!bare.provider_confirmed_allowance);
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                std::slice::from_ref(&bare),
                TerminalPolicy::AllowanceOnly,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            None,
            "an unexplained 402 must not buy a leg"
        );
    }

    /// Every capable leg failing for capacity reason is the canonical authorization.
    #[test]
    fn a_wholly_capacity_exhausted_pool_authorizes_the_terminal_leg() {
        let models = ["a", "b"];
        let attempts = [
            attempt("a", AttemptOutcome::UpstreamServerError),
            attempt("b", AttemptOutcome::Transport),
        ];
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &attempts,
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            Some("primary_pool_exhausted")
        );
    }

    /// `QuotaOnly` refuses an outage: "cannot reach the pool" is not "the allowance ran out".
    #[test]
    fn quota_only_refuses_an_outage_it_would_not_escalate_from() {
        let models = ["a"];
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::Transport)],
                TerminalPolicy::QuotaOnly,
                &[] as &[Vec<&str>],
                no_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            None
        );
        assert!(is_capacity_outcome(
            AttemptOutcome::Transport,
            TerminalPolicy::Capacity
        ));
        assert!(!is_capacity_outcome(
            AttemptOutcome::Transport,
            TerminalPolicy::QuotaOnly
        ));
    }

    /// A rejected credential is a deployment fault. Escalating spends money on a
    /// configuration error instead of surfacing it, under the two policies built to exclude it.
    #[test]
    fn a_rejected_credential_never_authorizes_a_terminal_leg() {
        for policy in [TerminalPolicy::QuotaOnly, TerminalPolicy::Availability] {
            assert!(
                !is_capacity_outcome(AttemptOutcome::Authentication, policy),
                "authentication must never be capacity evidence under {policy:?}"
            );
        }
        // The historical Capacity rule does read it as capacity, which is why it is not the
        // default for a lane that promises to spend only on allowance evidence.
        assert!(is_capacity_outcome(
            AttemptOutcome::Authentication,
            TerminalPolicy::Capacity
        ));
    }

    /// `Availability` accepts an outage but refuses an unreadable ledger and an impossible
    /// request size: both are deployment or request facts, not capacity.
    #[test]
    fn availability_refuses_an_accounting_fault_and_an_impossible_request() {
        for outcome in [
            AttemptOutcome::AllowanceUnavailable,
            AttemptOutcome::MinuteWindowTooSmall,
        ] {
            assert!(
                !is_capacity_outcome(outcome, TerminalPolicy::Availability),
                "{outcome:?} is not a capacity fact"
            );
        }
        assert!(is_capacity_outcome(
            AttemptOutcome::Transport,
            TerminalPolicy::Availability
        ));
    }

    /// `AllowanceOnly` judges the whole declared domain, including members this request never
    /// dispatched: an unattempted member whose allowance is unspent leaves the domain unknown.
    #[test]
    fn allowance_only_refuses_while_a_declared_domain_member_is_unspent() {
        let models = ["a"];
        let domains = vec![vec!["a", "b"]];
        let spent_a = |model: &str| model == "a";
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::DailyAllowanceExhausted)],
                TerminalPolicy::AllowanceOnly,
                &domains,
                no_credentials,
                nothing_blocked,
                spent_a,
            ),
            None,
            "b's allowance is unestablished, so the domain is not provably spent"
        );
        let spent_all = |_: &str| true;
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::DailyAllowanceExhausted)],
                TerminalPolicy::AllowanceOnly,
                &domains,
                no_credentials,
                nothing_blocked,
                spent_all,
            ),
            Some("primary_pool_exhausted")
        );
    }

    /// A minute window is not allowance exhaustion under the strict rule: it regains room by
    /// itself within the same minute, so crossing on it buys a request to solve a non-problem.
    #[test]
    fn allowance_only_refuses_a_minute_window() {
        assert!(!is_capacity_outcome(
            AttemptOutcome::MinuteWindow,
            TerminalPolicy::AllowanceOnly
        ));
        assert!(is_capacity_outcome(
            AttemptOutcome::MinuteWindow,
            TerminalPolicy::QuotaOnly
        ));
    }

    /// An empty declared domain is a configuration fault and is never read as spent: doing so
    /// would buy the paid leg on a misconfigured pool's first request.
    #[test]
    fn an_empty_declared_domain_is_never_read_as_spent() {
        let empty_domain: Vec<Vec<&str>> = vec![Vec::new()];
        assert!(!declared_domains_exhausted(&empty_domain, &["a"], |_| true));
        let no_domains: Vec<Vec<&str>> = Vec::new();
        let no_members: &[&str] = &[];
        assert!(!declared_domains_exhausted(&no_domains, no_members, |_| true));
    }

    /// With no declaration the capable set is the one domain, which is the strongest
    /// statement available and must be judged as such.
    #[test]
    fn an_undeclared_pool_is_judged_over_its_capable_set() {
        let spent = |model: &str| model == "a";
        let no_domains: Vec<Vec<&str>> = Vec::new();
        assert!(declared_domains_exhausted(&no_domains, &["a"], spent));
        assert!(!declared_domains_exhausted(
            &no_domains,
            &["a", "b"],
            spent
        ));
    }

    /// A wholly blocked pool authorizes under `Capacity` without any call being made, but a
    /// quota-only route must see quota evidence rather than a bare block.
    #[test]
    fn a_wholly_blocked_pool_authorizes_only_on_quota_or_capacity_evidence() {
        let models = ["a"];
        let blocked = |_: &str| true;
        assert_eq!(
            authorize_terminal(
                &models,
                &[] as &[&str],
                &[],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                no_credentials,
                blocked,
                nothing_spent,
            ),
            Some("primary_pool_blocked")
        );
        assert_eq!(
            authorize_terminal(
                &models,
                &[] as &[&str],
                &[],
                TerminalPolicy::QuotaOnly,
                &[] as &[Vec<&str>],
                no_credentials,
                blocked,
                nothing_spent,
            ),
            None,
            "a block alone is not a quota statement"
        );
    }

    /// A capable leg left unattempted is only explicable by a credential this request already
    /// proved dead. Otherwise the pool's unavailability is not provable and the caller keeps
    /// its primary error instead of buying a paid leg on a coverage gap.
    #[test]
    fn an_unexplained_unattempted_leg_refuses_the_terminal_leg() {
        let models = ["a", "b"];
        let some_credentials = |model: &str| Some(format!("credential-{model}"));
        // `b` was never tried and `b`'s credential is not the one that failed.
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::Transport)],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                some_credentials,
                nothing_blocked,
                nothing_spent,
            ),
            None
        );
        // With one shared credential and a *credential* refusal, `a`'s failure explains `b`'s
        // absence: a rejected key condemns every leg behind it that draws on the same key.
        let one_credential = |_: &str| Some("credential-shared".to_string());
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::Authentication)],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                one_credential,
                nothing_blocked,
                nothing_spent,
            ),
            Some("primary_pool_exhausted")
        );
        // A spent *per-model* allowance is not a credential fact and must not explain a
        // sibling's absence, even when both legs share one key: a per-model budget says
        // nothing about the model next to it. The account-scoped case is carried by
        // `quota_blocked`, exercised in `an_account_scoped_block_explains_a_skipped_leg`.
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::DailyAllowanceExhausted)],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                one_credential,
                nothing_blocked,
                nothing_spent,
            ),
            None,
            "a per-model exhaustion must never condemn the credential that carries a sibling"
        );
    }

    /// An account-scoped allowance block is the affirmative form of "this leg cannot be
    /// called", so it does explain an unattempted sibling; a bare credential refusal does not
    /// count as quota evidence for a policy that escalates only on an allowance claim.
    #[test]
    fn an_account_scoped_block_explains_a_skipped_leg() {
        let models = ["a", "b"];
        let both_credential = |_: &str| Some("credential-shared".to_string());
        let both_blocked = |_: &str| true;
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::ProviderAllowanceExhausted)],
                TerminalPolicy::Capacity,
                &[] as &[Vec<&str>],
                both_credential,
                both_blocked,
                nothing_spent,
            ),
            Some("primary_pool_exhausted")
        );
        // The same shape under the strict rule still asks the declared domain, not the block.
        assert_eq!(
            authorize_terminal(
                &models,
                &models,
                &[attempt("a", AttemptOutcome::ProviderAllowanceExhausted)],
                TerminalPolicy::AllowanceOnly,
                &[] as &[Vec<&str>],
                both_credential,
                both_blocked,
                nothing_spent,
            ),
            None,
            "the strict rule refuses while b's allowance is unestablished"
        );
    }

    /// A bare `429` is capacity evidence for the policies that accept a throttle and never for
    /// the strict one: it may be a concurrency limit or a policy answer, and it refills.
    #[test]
    fn a_bare_429_is_never_allowance_exhaustion() {
        for policy in [TerminalPolicy::Capacity, TerminalPolicy::QuotaOnly] {
            assert!(
                is_capacity_outcome(AttemptOutcome::Throttled, policy),
                "a throttle is capacity evidence under {policy:?}"
            );
        }
        assert!(!is_capacity_outcome(
            AttemptOutcome::Throttled,
            TerminalPolicy::AllowanceOnly
        ));
        assert_eq!(
            AttemptOutcome::of(&LlmClientError::UpstreamHttp {
                status: http::StatusCode::TOO_MANY_REQUESTS,
                body: String::new(),
                headers: Box::default(),
            }),
            AttemptOutcome::Throttled,
            "an unclassified 429 must not be flattened into an allowance exhaustion"
        );
    }

    /// A `403` is a permission answer, not a capacity fact, under every policy. A 403 that
    /// *names* an allowance is affirmative, but that arrives through the provider-confirmed
    /// flag where the statement is read rather than through the status code.
    #[test]
    fn a_forbidden_answer_is_never_capacity_evidence() {
        let outcome = AttemptOutcome::of(&LlmClientError::UpstreamHttp {
            status: http::StatusCode::FORBIDDEN,
            body: String::new(),
            headers: Box::default(),
        });
        assert_eq!(outcome, AttemptOutcome::Permission);
        for policy in [
            TerminalPolicy::Capacity,
            TerminalPolicy::QuotaOnly,
            TerminalPolicy::Availability,
            TerminalPolicy::AllowanceOnly,
        ] {
            assert!(
                !is_capacity_outcome(outcome, policy),
                "a permission answer must never authorize a terminal leg under {policy:?}"
            );
        }
    }

    /// A whole-call timeout never routes around the pool; a single attempt's timeout may,
    /// because that attempt is pre-commit and no output can be lost by trying a sibling.
    #[test]
    fn a_whole_call_timeout_is_distinct_from_an_attempt_timeout() {
        assert_eq!(
            AttemptOutcome::of(&LlmClientError::AttemptTimeout {
                source: "probe time bound elapsed".into(),
            }),
            AttemptOutcome::AttemptTimeout
        );
        assert!(!is_capacity_outcome(
            AttemptOutcome::Timeout,
            TerminalPolicy::Capacity
        ));
        assert!(is_capacity_outcome(
            AttemptOutcome::AttemptTimeout,
            TerminalPolicy::Capacity
        ));
        assert!(
            !is_capacity_outcome(AttemptOutcome::Timeout, TerminalPolicy::Availability),
            "Availability accepts a timed-out attempt and still refuses a whole-call expiry"
        );
    }

    /// A served leg is not evidence of anything. The variant exists so the policy states that
    /// rather than relying on its absence from an error vocabulary.
    #[test]
    fn a_served_leg_is_never_capacity_evidence() {
        for policy in [
            TerminalPolicy::Capacity,
            TerminalPolicy::QuotaOnly,
            TerminalPolicy::Availability,
            TerminalPolicy::AllowanceOnly,
        ] {
            assert!(!is_capacity_outcome(AttemptOutcome::Served, policy));
        }
    }

    /// A cooling backend is resting, which is unavailability and not a request fault: leaving
    /// it to the catch-all would refuse a sibling for a model that will serve again shortly.
    #[test]
    fn a_cooling_backend_is_unavailability_not_a_request_fault() {
        assert_eq!(
            AttemptOutcome::of(&LlmClientError::CoolingDown {
                retry_after_secs: 12
            }),
            AttemptOutcome::Unavailable
        );
        assert!(is_capacity_outcome(
            AttemptOutcome::Unavailable,
            TerminalPolicy::Capacity
        ));
    }
}
