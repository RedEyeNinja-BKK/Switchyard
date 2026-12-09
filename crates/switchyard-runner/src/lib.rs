// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared configured routing for Switchyard serving surfaces.
//!
//! WASI builds omit HTTP-backed route execution.

mod algorithm;
#[cfg(not(target_os = "wasi"))]
mod algorithm_factory;
// Gated with the rest of the HTTP-backed surface. Every consumer of this module is already
// non-WASI: `config` and `runner` are gated above and below, and the one external reader -
// the server's capability surfaces - is not a WASI target. The WASM FFI imports
// `AlgorithmSpec` only. Leaving it ungated pulled `switchyard-llm-client` (a non-WASI
// dependency) into a module that WASI builds still compiled.
#[cfg(not(target_os = "wasi"))]
pub mod capability;
#[cfg(not(target_os = "wasi"))]
mod config;
// The decision executor and its wire transport. Both are HTTP- and credential-bearing, so
// they are gated like every other HTTP-backed surface; the WASM FFI imports `AlgorithmSpec`
// and never a decision lane.
#[cfg(not(target_os = "wasi"))]
pub mod decision_executor;
#[cfg(not(target_os = "wasi"))]
pub mod decision_transport;
#[cfg(not(target_os = "wasi"))]
mod eligibility;
#[cfg(not(target_os = "wasi"))]
mod failure;
mod provider_key_redactor;
// Request fit: whether declared capabilities can serve a request. Public because two very
// different callers need one interpretation of it - HTTP ingress before dispatch, and the
// candidate filter before a target is ranked - so "vision", "tools" and preserved provider
// fields mean exactly the same thing in both places.
#[cfg(not(target_os = "wasi"))]
pub mod request_fit;
#[cfg(not(target_os = "wasi"))]
mod route;
#[cfg(not(target_os = "wasi"))]
mod runner;

#[cfg(not(target_os = "wasi"))]
pub use config::{ConfiguredTarget, RouteTargets, TargetModel, api_key_variables, route_targets};
#[cfg(not(target_os = "wasi"))]
pub use eligibility::require_target_labels;

pub use algorithm::{
    AdvisorTriggerConfig, AlgorithmConfigError, AlgorithmSpec, CategoryModelConfig, ClassifierMode,
    ClassifierPolicyConfig, DecisionJudgeRouteConfig, LlmClassifierRouteConfig,
    StageClassifierConfig, StageProfileConfig, StageSettingsConfig, SubagentRouteConfig,
    VgrModeConfig, VgrRouteConfig,
};
#[cfg(not(target_os = "wasi"))]
pub use algorithm_factory::{AlgorithmFactory, ConfiguredAlgorithm};
#[cfg(not(target_os = "wasi"))]
pub use failure::{RouteErrorKind, RouteErrorPhase, RouteErrorSummary, stream_error_summary};
// Re-exported because `Route::new` takes it, so a host wiring routes does not need a libsy dep.
pub use libsy::{RoutingOutcome, RuntimeModels};
pub use provider_key_redactor::ProviderKeyRedactor;
#[cfg(not(target_os = "wasi"))]
pub use route::{
    AuxiliaryTarget, CallerAuthKind, MediaCarrier, ModelCapabilities, Route, RunOutput, RunnerError,
};
#[cfg(not(target_os = "wasi"))]
pub use runner::{DecisionDescription, DecisionTarget, ModelInfo, Runner};
