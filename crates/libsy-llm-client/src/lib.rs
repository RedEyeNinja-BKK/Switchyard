// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP LLM client that speaks Switchyard's neutral IR directly.
//!
//! [`TranslatingLlmClient`] maps a model name (and the wire format resolved from
//! the request) to a [`Backend`],
//! encodes a [`switchyard_protocol::Request`] to that backend's wire format via
//! `switchyard-translation`, applies auth and forwards caller headers, makes the
//! HTTP call with a shared [`reqwest::Client`], and decodes the wire response
//! back to a [`switchyard_protocol::Response`] — supporting both buffered and
//! streamed responses.
//!
//! [`SystemOneClient`] serves typed decision requests. Register decision targets
//! with [`ClientRouter::new_with_decision_clients`] or
//! [`ClientRouter::single_with_decision_clients`] to serve them alongside LLM calls.
//!
//! [`run()`] pairs the client with a libsy algorithm: it drives
//! [`switchyard_libsy::Algorithm::run_stream`], serves routing-time calls, and makes the terminal
//! answer call from the routing outcome when needed. A host that just wants the answer does not
//! have to drive the step stream itself.

pub mod allowance;
pub mod economic;
pub mod backend;
pub mod google;
pub mod client;
pub mod decision_budget;
pub mod error;
pub mod metrics;
mod observability;
mod observation;
pub mod observed_translation;
mod openai_decisions;
mod payload_capture;
pub mod provider_reason;
mod responses_reasoning;
pub mod run;
mod system_one;

pub use allowance::{
    ACCOUNT_SCOPE_MODEL, AdmissionMargin, DailyRequestAllowance, DayBoundary, ExhaustionBasis,
    GovernorKey, ObservationTicket, PacedQuota, PacingError, PacingScope, PacingTicket,
    ProviderReading, ProviderState, QuotaGovernor, ReserveError, Throttled, WindowLimits,
    account_allowance_path, allowance_path, estimate_input_tokens, reported_input_tokens,
};
pub use backend::{Backend, DEFAULT_MAX_RETRIES, HttpBackendConfig};
pub use client::{AuxiliaryOperation, ModelConfig, TranslatingLlmClient};
pub use economic::{
    AttemptEvidence, AttemptOutcome, EconomicVerdict, SpendTier, TargetSpend, TerminalPolicy,
    all_eligible_spent, authorize_terminal, classify_client_error, declared_domains_exhausted,
    evidence_authorizes_paid_leg, hop_admitted, opening_dispatch_allowed, permits_dispatch,
};
pub use error::{LlmClientError, Result};
pub use observation::{ModelCallObservation, RunObservation, RunObserver};
pub use decision_budget::{
    DecisionBudget, DecisionBudgets, DecisionDispatch, RawDecisionResponse, upstream_refusal,
};
pub use openai_decisions::OpenAiDecisionClient;
pub use payload_capture::with_payload_capture;
pub use responses_reasoning::ResponsesReasoningPolicy;
pub use run::{AttemptTrace, ClientRouter, decide, run, run_with_trace};
pub use switchyard_translation::RawEventStream;
pub use system_one::SystemOneClient;

/// Registers process-wide compatibility gauges with the global meter provider.
pub fn initialize_metrics() {
    metrics::initialize();
}
