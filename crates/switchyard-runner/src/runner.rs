// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named route table and server-facing route metadata.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use libsy::RoutingOutcome;
use serde_json::Value;
use switchyard_llm_client::TranslatingLlmClient;
use switchyard_protocol::{ModelId, WireFormat};

use crate::config;
use crate::{ModelCapabilities, Route, RunnerError};

/// Immutable named route table.
pub struct Runner {
    routes: Vec<(ModelId, Route)>,
    fallback_base_url: Option<String>,
    provider_api_keys: Vec<String>,
    model_properties_probes: BTreeMap<ModelId, ModelPropertiesProbe>,
    /// Specialized capability surfaces, keyed by the public id callers request.
    ///
    /// Resolved at load, not looked up per request: an unresolvable capability is dropped
    /// during resolution, so an id that survives to here is one the deployment can actually
    /// serve. Empty is the correct state for a deployment that declares no `[capabilities]`.
    capabilities: BTreeMap<String, crate::capability::ResolvedCapability>,
    /// Decision targets resolved at load and keyed by their configured name.
    ///
    /// A route references decision targets by name for its judges; this map is what lets the
    /// same target be called **directly**, as its own lane, without inventing a route that
    /// exists only to reach it. Keyed by the configured target name, which is the name the
    /// deployment already uses.
    decision_lanes: BTreeMap<String, DecisionLane>,
}

/// One addressable decision lane.
///
/// A decision lane is one model on one client, called once with a typed request. It is not a
/// route: there is nothing to select between, so there is no algorithm, no candidate list and
/// no fallback ordering. A caller that wants selection uses `/v1/decision`; a caller that
/// knows which judge it wants uses this.
#[derive(Clone)]
pub struct DecisionLane {
    /// Configured target name, as the deployment declared it.
    pub name: String,
    /// Provider-side model this lane calls.
    pub model: ModelId,
    /// Fully built client for that model, already translating the wire.
    pub client: Arc<dyn switchyard_protocol::RoutedDecisionClient>,
}

/// Borrowed model metadata returned while listing routes.
pub struct ModelInfo<'a> {
    pub id: &'a ModelId,
    pub algorithm: &'a str,
    pub capabilities: ModelCapabilities,
}

/// Fully resolved routing decision.
pub struct DecisionDescription {
    pub selected: DecisionTarget,
    pub fallbacks: Vec<DecisionTarget>,
    /// Metadata the algorithm attached to the routing outcome, if any.
    pub metadata: Option<libsy::OutcomeMetadata>,
}

/// Non-secret configured target details returned by the decision endpoint.
#[derive(Clone)]
pub struct DecisionTarget {
    pub target: String,
    pub model: ModelId,
    pub format: WireFormat,
    pub base_url: String,
    pub extra_body: BTreeMap<String, Value>,
    /// Effort the target forces, so a caller that dispatches the call itself can apply it.
    pub reasoning_effort: Option<String>,
}

pub(crate) struct ModelPropertiesProbe {
    pub(crate) model: ModelId,
    pub(crate) format: WireFormat,
    pub(crate) client: Arc<TranslatingLlmClient>,
}

impl Runner {
    /// Loads and validates a version-1 deployment TOML file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RunnerError> {
        config::load_runner(path)
    }

    /// Loads and validates a version-1 deployment TOML document.
    ///
    /// Use [`Self::load`] when the deployment is stored in a file.
    pub fn from_toml(source: &str) -> Result<Self, RunnerError> {
        config::runner_from_toml(source)
    }

    /// Builds a runner from named routes in caller-provided order.
    /// Pre-condition: There must be at least one route.
    pub fn new(routes: Vec<(ModelId, Route)>) -> Self {
        Self {
            routes,
            fallback_base_url: None,
            provider_api_keys: Vec::new(),
            model_properties_probes: BTreeMap::new(),
            capabilities: BTreeMap::new(),
            decision_lanes: BTreeMap::new(),
        }
    }

    /// Registers deployment-owned API keys for serving-surface output redaction.
    /// TOML loading registers these automatically; programmatic hosts must supply them.
    pub fn with_provider_api_keys(mut self, keys: Vec<String>) -> Self {
        self.provider_api_keys = keys;
        self
    }

    /// Returns deployment-owned secrets for serving-surface output redactors.
    pub fn provider_api_keys(&self) -> &[String] {
        &self.provider_api_keys
    }

    pub(crate) fn with_fallback_url(mut self, fallback_base_url: Option<String>) -> Self {
        self.fallback_base_url = fallback_base_url;
        self
    }

    pub(crate) fn with_model_properties_probes(
        mut self,
        probes: BTreeMap<ModelId, ModelPropertiesProbe>,
    ) -> Self {
        self.model_properties_probes = probes;
        self
    }

    /// Registers the resolved specialized capability surfaces.
    ///
    /// Takes already-resolved capabilities rather than configuration: resolution is where a
    /// capability without a servable client is dropped and where budgets are attached, and
    /// doing that here would put a second, subtly different resolver on the serving path.
    /// Registers decision targets that may be called directly by name.
    pub fn with_decision_lanes(mut self, lanes: BTreeMap<String, DecisionLane>) -> Self {
        self.decision_lanes = lanes;
        self
    }

    /// Resolves a named decision lane.
    ///
    /// `None` means this deployment does not expose that lane by name. Returning an empty
    /// response would claim an answer nobody produced.
    pub fn decision_lane(&self, name: &str) -> Option<&DecisionLane> {
        self.decision_lanes.get(name)
    }

    /// Names of the decision lanes exposed for direct use, sorted for a stable listing.
    pub fn decision_lane_names(&self) -> impl Iterator<Item = &str> {
        self.decision_lanes.keys().map(String::as_str)
    }

    pub fn with_capabilities(
        mut self,
        capabilities: BTreeMap<String, crate::capability::ResolvedCapability>,
    ) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Resolves a caller-requested capability by its public id.
    ///
    /// `None` means this deployment does not serve that id. It is not an empty capability:
    /// answering an unsupported id with an empty result would claim a value space the
    /// deployment cannot actually produce.
    pub fn capability(&self, id: &str) -> Option<&crate::capability::ResolvedCapability> {
        self.capabilities.get(id)
    }

    /// Every exposed capability, for advertising on the listing surface.
    pub fn capabilities(&self) -> &BTreeMap<String, crate::capability::ResolvedCapability> {
        &self.capabilities
    }

    /// Returns the route registered for a model.
    pub fn route(&self, model: &str) -> Option<&Route> {
        self.routes
            .iter()
            .find(|(id, _)| id.as_str() == model)
            .map(|(_, route)| route)
    }

    /// Iterates over configured routes in caller-provided order.
    pub fn models(&self) -> impl Iterator<Item = ModelInfo<'_>> {
        self.routes.iter().map(|(id, route)| ModelInfo {
            id,
            algorithm: route.algorithm_name(),
            capabilities: route.capabilities(),
        })
    }

    /// Reads one route's configured local backend properties without exposing its credentials.
    pub async fn model_properties(&self, model: &str, timeout: Duration) -> Option<Value> {
        let probe = self.model_properties_probes.get(model)?;
        probe
            .client
            .get_model_properties(&probe.model, probe.format, timeout)
            .await
            .ok()
    }

    /// Returns the validated API root used for unmatched HTTP requests.
    pub fn fallback_base_url(&self) -> Option<&str> {
        self.fallback_base_url.as_deref()
    }

    /// Resolves an outcome to configured target names and non-secret client settings.
    pub fn describe_decision(
        &self,
        model: &ModelId,
        outcome: &RoutingOutcome,
    ) -> Option<DecisionDescription> {
        let route = self.route(model.as_str())?;
        let resolve = |selected: &ModelId| {
            let mut target = route.decision_target(selected)?;
            let mut url = reqwest::Url::parse(&target.base_url).ok()?;
            let query: Vec<_> = url
                .query_pairs()
                .filter(|(name, _)| !matches!(name.as_ref(), "key" | "api_key"))
                .map(|(name, value)| (name.into_owned(), value.into_owned()))
                .collect();
            if query.len() != url.query_pairs().count() {
                url.set_query(None);
                if !query.is_empty() {
                    url.query_pairs_mut().extend_pairs(query);
                }
                // Only the returned metadata changes; inference still needs its credentials.
                target.base_url = url.into();
            }
            Some(target)
        };
        let mut model_ids = outcome.selected_model_ids.iter();
        Some(DecisionDescription {
            selected: resolve(model_ids.next()?)?,
            fallbacks: model_ids.map(resolve).collect::<Option<Vec<_>>>()?,
            metadata: outcome.metadata.clone(),
        })
    }
}
