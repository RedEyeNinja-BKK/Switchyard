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
    /// Decision lanes resolved at load and keyed by their configured logical identity.
    ///
    /// A route references decision targets by name for its judges; this map is what lets the
    /// same set of targets be served as a **lane**, with each target's own eligibility and a
    /// declared order, without inventing a route that exists only to reach them.
    decision_lanes: BTreeMap<String, Lane>,
    /// The lane that serves a request naming no lane. Never inferred from map order.
    default_decision_lane: Option<String>,
    /// Lanes that compose child POLICY lanes, keyed by the composed lane's own name.
    decision_lane_composition: BTreeMap<String, crate::decision_executor::ComposedLane>,
}

/// One addressable decision lane.
///
/// A lane is an ORDERED LIST of physical decision candidates sharing one logical identity,
/// plus the question kinds that identity serves. It is deliberately not a single client: a
/// lane is where eligibility, candidate order and fallback live, so a request that the first
/// candidate cannot serve is answered by the next instead of failing the identity.
///
/// This replaced an earlier shape that held one `model` and one `RoutedDecisionClient` and
/// called it directly. That shape could not express a composition, could not fall back, and
/// exposed configured target names as if they were public routing aliases.
#[derive(Clone)]
pub struct Lane {
    /// The lane's ordered candidates.
    pub resolver: std::sync::Arc<crate::decision_executor::DecisionResolver>,
    /// The question kinds this lane serves. Empty means every kind.
    pub types: Vec<crate::decision_transport::QuestionKind>,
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
            default_decision_lane: None,
            decision_lane_composition: BTreeMap::new(),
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
    /// Registers a decision lane.
    ///
    /// A lane's public identity is its NAME, resolved by [`Runner::named_decision_lane`]. An
    /// unscoped lane is NOT promoted to a default implicitly: which lane happened to be
    /// registered first must never decide a deployment's public identity, and
    /// promotion-by-registration is exactly that. A default is declared explicitly with
    /// [`Runner::with_default_decision_lane`] and is only the fallback for a request that
    /// names no lane at all.
    pub fn with_decision_lane(
        mut self,
        name: impl Into<String>,
        resolver: std::sync::Arc<crate::decision_executor::DecisionResolver>,
        types: Vec<crate::decision_transport::QuestionKind>,
    ) -> Self {
        let name = name.into();
        self.decision_lanes.insert(name, Lane { resolver, types });
        self
    }

    /// Declares the lane that serves a request which names no lane.
    ///
    /// This is a fallback identity, not a routing rule, so it cannot override an explicitly
    /// requested lane. Declaring it is deliberate rather than inferred.
    pub fn with_default_decision_lane(mut self, name: impl Into<String>) -> Self {
        self.default_decision_lane = Some(name.into());
        self
    }

    /// Registers a decision lane that composes child POLICY lanes in declared order.
    ///
    /// The child lanes are resolved in process through the same named-lane mechanism, so a
    /// tier inherits each child's candidate order, question-kind eligibility, failure policy
    /// and telemetry instead of a copied list of physical targets.
    pub fn with_decision_lane_composition(
        mut self,
        name: impl Into<String>,
        children: Vec<String>,
    ) -> Self {
        self.decision_lane_composition.insert(
            name.into(),
            crate::decision_executor::ComposedLane {
                children,
                selection: crate::decision_executor::LaneSelection::Ordered,
            },
        );
        self
    }

    /// Registers a composed decision lane with an explicit selection policy.
    pub fn with_composed_decision_lane(
        mut self,
        name: impl Into<String>,
        lane: crate::decision_executor::ComposedLane,
    ) -> Self {
        self.decision_lane_composition.insert(name.into(), lane);
        self
    }

    /// The configured name of the lane that serves every question kind.
    pub fn decision_lane_name(&self) -> Option<&str> {
        self.default_decision_lane.as_deref()
    }

    /// Resolves the lane a caller named EXPLICITLY, by its own name.
    ///
    /// An explicit identity is authoritative and is never overridden by the default lane or
    /// by any question-kind selection. A request that names a configured lane therefore
    /// executes that lane's own policy, which is what makes independent policy lanes
    /// addressable at the same time instead of contending for one implicit slot.
    pub fn named_decision_lane(&self, requested: &str) -> Option<&Lane> {
        if requested.is_empty() {
            return None;
        }
        self.decision_lanes.get(requested)
    }

    /// A lane's child policy lanes, when it composes other lanes instead of targets.
    pub fn decision_lane_children(&self, lane: &str) -> Option<&[String]> {
        self.decision_lane_composition
            .get(lane)
            .map(|composed| composed.children.as_slice())
    }

    /// A composed lane's selection policy, when it composes other lanes.
    pub fn decision_lane_selection(
        &self,
        lane: &str,
    ) -> Option<crate::decision_executor::LaneSelection> {
        self.decision_lane_composition
            .get(lane)
            .map(|composed| composed.selection)
    }

    /// Every lane's resolver, for a caller resolving a named identity.
    pub fn decision_lane_handles(
        &self,
    ) -> BTreeMap<String, crate::decision_executor::LaneResolverHandle> {
        self.decision_lanes
            .iter()
            .map(|(name, lane)| {
                (
                    name.clone(),
                    crate::decision_executor::LaneResolverHandle {
                        resolver: std::sync::Arc::clone(&lane.resolver),
                    },
                )
            })
            .collect()
    }

    /// The named composition, so a caller can serve a composed lane by its own name.
    pub fn decision_lane_composition_map(
        &self,
    ) -> BTreeMap<String, crate::decision_executor::ComposedLane> {
        self.decision_lane_composition.clone()
    }

    /// Whether the named lane composes child lanes rather than holding physical targets.
    pub fn decision_lane_is_composite(&self, lane: &str) -> bool {
        self.decision_lane_composition.contains_key(lane)
    }

    /// Every decision lane that composes child lanes, for diagnostics and validation.
    pub fn decision_lane_compositions(
        &self,
    ) -> &BTreeMap<String, crate::decision_executor::ComposedLane> {
        &self.decision_lane_composition
    }

    /// Selects the lane that serves a request, by its question kinds.
    ///
    /// A lane scoped to exactly this request's kinds wins over a broader one, so a
    /// type-specific order is never shadowed by the general lane. A request no lane covers
    /// is reported as such rather than falling through to whichever lane happens to be
    /// registered first.
    pub fn lane_for_request(
        &self,
        request: &switchyard_protocol::DecisionRequest,
    ) -> Option<&Lane> {
        // Scoped lanes are considered before the unscoped one, so a type-specific order is
        // never shadowed by the general lane. Registering lanes in a sorted map means
        // iteration order alone must not decide this.
        let mut scoped: Option<&Lane> = None;
        for lane in self.decision_lanes.values() {
            if lane.types.is_empty() {
                continue;
            }
            if !crate::decision_transport::lane_serves(&lane.types, request) {
                continue;
            }
            let best_fit = scoped.map_or(usize::MAX, |current| current.types.len());
            if lane.types.len() < best_fit {
                scoped = Some(lane);
            } else if lane.types.len() == best_fit {
                // Two lanes claim the same kinds; that is ambiguous, so neither is used.
                return None;
            }
        }
        if scoped.is_some() {
            return scoped;
        }
        self.decision_lanes
            .values()
            .find(|lane| crate::decision_transport::lane_serves(&lane.types, request))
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
