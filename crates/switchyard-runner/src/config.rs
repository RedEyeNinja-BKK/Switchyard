// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Version-1 TOML deployment loading for the shared runner.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use libsy::{Algorithm, RuntimeModels};
use parking_lot::Mutex;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use switchyard_llm_client::{
    AdmissionMargin, AuxiliaryOperation, Backend, ClientRouter, DEFAULT_MAX_RETRIES,
    DailyRequestAllowance, DayBoundary, DecisionBudget, DecisionBudgets, GovernorKey,
    HttpBackendConfig, ModelConfig,
    OpenAiDecisionClient, PacedQuota, QuotaGovernor, ResponsesReasoningPolicy, SpendTier,
    SystemOneClient, TranslatingLlmClient, WindowLimits,
};
use switchyard_protocol::{
    LlmClientError, ModelId, RoutedDecisionClient, RoutedLlmClient, WireFormat,
};

use crate::algorithm_factory::AlgorithmAndModels;
use crate::decision_executor;
use crate::decision_transport;
use crate::eligibility::{EligibilityPolicy, validate_labels};
use crate::route::{ExecutionLane, MediaCarrier};
use crate::runner::ModelPropertiesProbe;
use crate::{
    AlgorithmFactory, AlgorithmSpec, AuxiliaryTarget, CallerAuthKind, DecisionTarget,
    ModelCapabilities, Route, Runner, RunnerError,
};

const SUPPORTED_SCHEMA_VERSION: u32 = 1;
const MAX_CONFIGURED_RETRIES: u32 = 10;

/// This function returns a deployment's declared credential variable names without reading their values.
/// It parses the deployment and checks its schema version before returning names from LLM and decision clients.
pub fn api_key_variables(source: &str) -> Result<BTreeSet<String>, RunnerError> {
    let config: DeploymentConfig = toml::from_str(source).map_err(|_| {
        RunnerError::configuration(
            "Could not parse the server config to read credential references.",
        )
    })?;
    if config.schema_version != SUPPORTED_SCHEMA_VERSION {
        return Err(RunnerError::configuration(
            "Unsupported server config schema version.",
        ));
    }
    let mut variables: BTreeSet<_> = config
        .llm_clients
        .values()
        .filter_map(|client| client.api_key_env.clone())
        .collect();
    for client in config.decision_clients.values() {
        variables.insert(client.api_key_env.clone());
    }
    if variables
        .iter()
        .any(|name| name.trim().is_empty() || name.contains(['\0', '=']))
    {
        return Err(RunnerError::configuration(
            "Invalid credential environment variable name.",
        ));
    }
    Ok(variables)
}

/// RouteTargets lists the targets one route calls, as the runner reads them from the server config.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteTargets {
    /// This field names the route's table under `[routes]`.
    pub name: String,
    /// This field holds the public model ID that callers send.
    pub id: ModelId,
    /// This field holds the route's `type`, such as `stage_router`.
    pub kind: &'static str,
    /// This field lists the targets that answer requests, in algorithm order. It includes
    /// targets that only delegated sub-agent work uses.
    pub answer_targets: Vec<ConfiguredTarget>,
    /// This field lists the targets the route calls only to decide, such as a judge or an advisor.
    pub judge_targets: Vec<ConfiguredTarget>,
}

/// ConfiguredTarget names one target that a route uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfiguredTarget {
    pub name: String,
    /// This field holds the client and model from the `[targets]` or `[decision_targets]`
    /// entry with this name. It is `None` when no entry has the name; the server refuses to
    /// start with such a config.
    pub model: Option<TargetModel>,
}

/// TargetModel identifies the model a target sends requests to and the client that serves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetModel {
    pub client: String,
    pub id: ModelId,
}

/// This function lists each route's targets without building clients or reading credentials.
/// It returns the same parse error the server reports for a config that does not match the schema.
pub fn route_targets(source: &str) -> Result<Vec<RouteTargets>, RunnerError> {
    let config: DeploymentConfig = toml::from_str(source).map_err(|error| {
        RunnerError::configuration_source(format!("failed to parse TOML: {error}"), error)
    })?;
    config.check_schema_version()?;
    Ok(config
        .routes
        .iter()
        .map(|(name, route)| RouteTargets {
            name: name.clone(),
            id: route.id.clone(),
            kind: (&route.algorithm).into(),
            answer_targets: config.configured_targets(route.routing_target_names()),
            judge_targets: config.configured_targets(route.algorithm.judge_target_names()),
        })
        .collect())
}

type RunnerResult<T> = Result<T, RunnerError>;

pub(crate) fn load_runner(path: impl AsRef<Path>) -> RunnerResult<Runner> {
    let path = path.as_ref();
    let source = fs::read_to_string(path).map_err(|error| {
        RunnerError::configuration_source(
            format!("failed to read server config {}: {error}", path.display()),
            error,
        )
    })?;
    runner_from_toml(&source).map_err(|error| {
        RunnerError::configuration_source(
            format!("invalid server config {}: {error}", path.display()),
            error,
        )
    })
}

pub(crate) fn runner_from_toml(source: &str) -> RunnerResult<Runner> {
    AlgorithmFactory::from_toml(source)?.config.build()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeploymentConfig {
    schema_version: u32,
    fallback_client: Option<String>,
    #[serde(default)]
    llm_clients: BTreeMap<String, LlmClientConfig>,
    targets: BTreeMap<String, TargetConfig>,
    #[serde(default)]
    decision_clients: BTreeMap<String, DecisionClientConfig>,
    #[serde(default)]
    decision_targets: BTreeMap<String, DecisionTargetConfig>,
    /// Explicitly ordered decision lanes, by the identity a caller may name.
    ///
    /// A lane is the public form of one or more decision targets: the caller names a lane,
    /// and the lane's declared order plus each target's own eligibility decide which backend
    /// answers. Target names are an internal binding and are never exposed as aliases.
    #[serde(default)]
    decision_lanes: BTreeMap<String, DecisionLaneConfig>,
    /// The lane that serves a request naming no lane at all.
    #[serde(default)]
    default_decision_lane: Option<String>,
    /// Decision lanes that compose child POLICY lanes rather than physical targets.
    ///
    /// A tier over families references its families, so each keeps its own identity, stays
    /// independently addressable, and its policy change is inherited rather than copied.
    #[serde(default)]
    decision_lane_composition: BTreeMap<String, DecisionLaneCompositionConfig>,
    /// Specialized capability endpoints, by configuration name.
    ///
    /// Declared here so one deployment document states every surface it serves. The same
    /// shapes are also usable standalone through [`crate::capability::CapabilityDeployment`],
    /// so a host that mounts only the embedding and rerank surfaces need not carry a full
    /// route table.
    #[serde(default)]
    capability_clients: BTreeMap<String, crate::capability::CapabilityClientConfig>,
    /// Caller-visible capabilities, by configuration name.
    #[serde(default)]
    capabilities: BTreeMap<String, crate::capability::CapabilityConfig>,
    routes: BTreeMap<String, RouteConfig>,
    /// Where per-target daily request allowances keep their counters.
    ///
    /// Optional as a whole: a deployment with no `daily_request_limit` has no budget to
    /// account for. Required as soon as one target declares a limit, because an allowance
    /// whose counter cannot be written is a cap nobody is enforcing.
    #[serde(default)]
    quota: Option<QuotaConfig>,
}

/// Accounting for per-target daily request allowances.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QuotaConfig {
    /// Directory holding one counter file per (quota group, model).
    ///
    /// Created if it does not exist. Verified writable at load, so a budget that cannot be
    /// counted is a startup error rather than a silently unenforced cap.
    pub(crate) state_dir: std::path::PathBuf,
}

/// Builds the single daily ledger shared by generation and decision targets.
///
/// Extracted so the two target kinds provably construct counters the same way: one ledger per
/// (quota group, counter model), one limit per counter, and a fail-closed refusal when a
/// declared budget cannot be attached. Duplicating this logic for decision targets is how the
/// second path would come to count differently from the first.
struct AllowanceBuilder<'a> {
    quota: Option<&'a QuotaConfig>,
    allowances: HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
    limits: HashMap<(String, ModelId), (u64, String)>,
}

impl<'a> AllowanceBuilder<'a> {
    fn new(quota: Option<&'a QuotaConfig>) -> Self {
        Self {
            quota,
            allowances: HashMap::new(),
            limits: HashMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)] // Each argument is one declaration field, mirrored from config.
    fn add(
        &mut self,
        target_name: &str,
        kind: &str,
        limit: u64,
        group: String,
        key: (String, ModelId),
        scope: QuotaScopeConfig,
        reset: QuotaResetConfig,
        provider_id: &ModelId,
    ) -> RunnerResult<()> {
        if limit == 0 {
            return Err(RunnerError::configuration(format!(
                "{kind} {target_name} daily_request_limit must be at least 1"
            )));
        }
        let quota = self.quota.ok_or_else(|| {
            RunnerError::configuration(format!(
                "{kind} {target_name} declares daily_request_limit but the deployment \
                 configures no [quota] state_dir; a daily budget has to be counted to be \
                 enforced"
            ))
        })?;
        let (counter_model, path) = match scope {
            QuotaScopeConfig::Account => (
                ModelId::from(switchyard_llm_client::ACCOUNT_SCOPE_MODEL),
                switchyard_llm_client::account_allowance_path(&quota.state_dir, &group),
            ),
            QuotaScopeConfig::Model => (
                provider_id.clone(),
                switchyard_llm_client::allowance_path(
                    &quota.state_dir,
                    &group,
                    provider_id.as_str(),
                ),
            ),
        };
        debug_assert_eq!(key.1, counter_model);
        match self.limits.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(existing) => {
                let (first_limit, first_name) = existing.get();
                if *first_limit != limit {
                    return Err(RunnerError::configuration(format!(
                        "targets {first_name} and {target_name} draw on the same daily \
                         counter ({}) in quota group {group} but declare different \
                         daily_request_limit values ({first_limit} and {limit}); one \
                         counter serves one budget, so state it once",
                        counter_model.as_str()
                    )));
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert((limit, target_name.to_owned()));
                let boundary = match reset {
                    QuotaResetConfig::Pacific => DayBoundary::Pacific,
                    QuotaResetConfig::Utc => DayBoundary::Utc,
                };
                self.allowances.insert(
                    key,
                    Arc::new(DailyRequestAllowance::new_on(
                        group,
                        counter_model,
                        limit,
                        path,
                        boundary,
                    )),
                );
            }
        }
        Ok(())
    }

    fn finish(self) -> HashMap<(String, ModelId), Arc<DailyRequestAllowance>> {
        self.allowances
    }
}

#[derive(Debug)]
pub(crate) struct RouteConfig {
    pub(crate) id: ModelId,
    context_window: Option<u32>,
    tool_calling: Option<bool>,
    reasoning: Option<bool>,
    vision: Option<bool>,
    /// Whether the route promises video input.
    ///
    /// The route flag is the promise its pool makes; a target's flag is the fact about one
    /// endpoint. Kept beside `vision` rather than folded into it because the two modalities
    /// are answered by different provider paths and a pool may span one without the other.
    video: Option<bool>,
    /// The carriers this route promises for video, when it promises video at all.
    ///
    /// Stated on a route only as a narrowing: the effective promise is the union of the
    /// member targets' carriers, so a route cannot advertise a carrier nothing below it
    /// serves.
    video_carrier: Option<MediaCarrier>,
    /// The carriers this route promises for images, when it promises vision at all.
    image_carrier: Option<MediaCarrier>,
    algorithm: AlgorithmSpec,
    infra: Option<libsy::InfraPolicy>,
    eligibility: Option<TargetEligibilityConfig>,
    /// The route's declared terminal legs, in escalation order.
    ///
    /// Absent by default, which is exactly native's behaviour. A route that declares one opts
    /// into the terminal boundary; every other route keeps native's single-pool semantics.
    terminal_fallback: Option<TerminalFallback>,
    /// Which evidence may spend `terminal_fallback`.
    ///
    /// Only meaningful beside a declared leg: configuration refuses the policy without one,
    /// because a policy that governs nothing reads as a guarantee it cannot provide.
    terminal_policy: Option<TerminalPolicy>,
    /// The route's explicit statement that its own pool may spend on its own members.
    ///
    /// Absent by default, which keeps native's rule: only a free leg's affirmative exhaustion
    /// authorizes a metered leg. Declared `true`, it states that the deployment named these
    /// targets as mutually substitutable peers of one paid pool and agrees to keep trying them
    /// after a failure.
    ///
    /// Never inferred from the pool's shape. A pool of metered targets states what a request
    /// costs and nothing about whether the deployment will keep paying; a pool of undeclared
    /// targets states nothing about cost at all. The declaration is the authority in both
    /// cases, and an undeclared pool is grantable because pricing is a separate statement the
    /// deployment may not have made yet. Configuration refuses it beside a **free** member,
    /// where free-first ordering and the free-exhaustion rule must govern instead.
    paid_pool_authorized: Option<bool>,
    /// The policy governing each tier's own boundary.
    ///
    /// Aligned with the tiers and validated at load. An absent or short list is never a silent
    /// downgrade to the route policy: configuration refuses a count that does not match, so a
    /// route either declares every boundary or none.
    terminal_policies: Option<Vec<TerminalPolicy>>,
}

/// One declared terminal leg: a single target, or one tier whose members are peers.
///
/// Untagged so the manifest stays readable. This is the INNER shape - what one tier is - and it
/// is only ever reached through [`TerminalFallback::Tiered`], so seeing `One` here never means
/// "a separate tier", only "a tier written without brackets".
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub(crate) enum TerminalTierSpec {
    /// A tier of one target.
    One(String),
    /// One tier whose members are peers of each other.
    Many(Vec<String>),
}

impl TerminalTierSpec {
    /// The target names in this tier, in declared order.
    fn names(&self) -> Vec<&str> {
        match self {
            Self::One(name) => vec![name.as_str()],
            Self::Many(names) => names.iter().map(String::as_str).collect(),
        }
    }
}

/// A route's declared terminal legs, and whether their order means anything.
///
/// Untagged so that every manifest written before tiers existed keeps its meaning exactly. The
/// distinction is not cosmetic and it is not inferable from the inner type: if this enum did not
/// exist, `["a", "b"]` would deserialise as *two* tiers of one target each, and a route that
/// declares two peers would silently become an escalation from `a` to `b`. Peerage inside one
/// set is decided by the route's own selection policy; only the nested form orders legs, and
/// only the nested form makes a leg wait for its predecessor.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub(crate) enum TerminalFallback {
    /// The historical shape: one leg, whose members are peers of one another.
    Flat(Vec<String>),
    /// Declared escalation order: a tier is reachable only once its predecessor is proved out.
    Tiered(Vec<TerminalTierSpec>),
}

impl TerminalFallback {
    /// The declaration as ordered tiers, flattening the historical one-leg shape into a single
    /// tier so every reader sees one representation.
    fn tiers(&self) -> Vec<TerminalTierSpec> {
        match self {
            Self::Flat(names) => vec![TerminalTierSpec::Many(names.clone())],
            Self::Tiered(tiers) => tiers.clone(),
        }
    }

    /// Every declared target name, in declaration order.
    fn name_refs(&self) -> Vec<&str> {
        match self {
            Self::Flat(names) => names.iter().map(String::as_str).collect(),
            Self::Tiered(tiers) => tiers.iter().flat_map(TerminalTierSpec::names).collect(),
        }
    }
}

/// Which evidence may spend a route's declared terminal fallback.
///
/// A terminal leg exists so that one specific kind of failure does not become the caller's
/// problem. Which kind is a policy decision, and it is not the same decision for every lane: a
/// provider-neutral pool escalates on "nothing in this pool can answer right now", while a lane
/// built to work inside a free allowance escalates only when that allowance is spent.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TerminalPolicy {
    /// Any capacity or availability failure of the whole pool, or a pool wholly covered by a
    /// credential block. The historical rule; every route that declares no policy keeps it.
    #[default]
    Capacity,
    /// Quota evidence only: the terminal leg is spent when the primary pool is demonstrably out
    /// of allowance or throttled, and never on an outage, a timeout, a transport fault or a
    /// credential/permission failure. Those say the deployment cannot reach the pool, not that
    /// the pool's free allowance ran out, and the terminal leg is reserved for the second case.
    QuotaOnly,
    /// Capacity or availability failure of the whole pool, but never a credential refusal and
    /// never a fault about this deployment's accounting or this request's size.
    Availability,
    /// Allowance evidence only, in the strictest sense: the terminal leg is spent when every
    /// primary leg reports that an allowance domain is *exhausted*, and on nothing else.
    AllowanceOnly,
}

impl From<TerminalPolicy> for switchyard_llm_client::TerminalPolicy {
    fn from(policy: TerminalPolicy) -> Self {
        match policy {
            TerminalPolicy::Capacity => Self::Capacity,
            TerminalPolicy::QuotaOnly => Self::QuotaOnly,
            TerminalPolicy::Availability => Self::Availability,
            TerminalPolicy::AllowanceOnly => Self::AllowanceOnly,
        }
    }
}

/// A route's algorithm and model groups with their source configuration.
pub(crate) struct RouteSetup<'a> {
    pub(crate) route_name: &'a str,
    pub(crate) config: &'a RouteConfig,
    pub(crate) algorithm: Arc<dyn Algorithm>,
    pub(crate) models: RuntimeModels,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetEligibilityConfig {
    #[serde(default)]
    require_explicit_requirements: bool,
    #[serde(default)]
    target_alternatives: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    scope: RequirementScope,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RequirementScope {
    #[default]
    Request,
    Task,
}

struct TargetPromptPolicy {
    prompts: HashMap<ModelId, String>,
    routing_answer_target: Option<ModelId>,
}

// Algorithms keep their role names; calls use the selected target's name.
struct ResolvedLlmTarget<'a> {
    name: &'a str,
    config: &'a TargetConfig,
}

type LaneTargets<'a> = BTreeMap<&'a str, ResolvedLlmTarget<'a>>;
type TargetOverrides<'a> = BTreeMap<&'a str, &'a str>;
type LaneDecisions<'a> = BTreeMap<&'a str, ResolvedDecisionTarget<'a>>;

// Replacements bind logical names once; mappings never chain.
fn bound_target<'a>(name: &'a str, overrides: &TargetOverrides<'a>) -> &'a str {
    overrides.get(name).copied().unwrap_or(name)
}

fn callable_targets(algorithm: &AlgorithmSpec) -> BTreeSet<&str> {
    algorithm.callable_target_names().into_iter().collect()
}

fn check_random_targets(
    algorithm: &AlgorithmSpec,
    targets: &LaneTargets<'_>,
    has_overrides: bool,
) -> RunnerResult<()> {
    if matches!(algorithm, AlgorithmSpec::Random { .. }) && has_overrides {
        let mut models = BTreeSet::new();
        for name in algorithm.routing_target_names() {
            let target = targets[name].name;
            if !models.insert(target) {
                return Err(LlmClientError::InvalidRequest {
                    message: format!(
                        "random route alternatives map multiple pool entries to target {target}; use distinct targets"
                    ),
                }
                .into());
            }
        }
    }
    Ok(())
}

// Routing uses target names; telemetry uses provider IDs.
fn build_resolved_algorithm<'a>(
    route_name: &str,
    algorithm: &AlgorithmSpec,
    targets: &LaneTargets<'_>,
    decisions: impl Iterator<Item = (&'a str, &'a ModelId)>,
) -> RunnerResult<AlgorithmAndModels> {
    let model_ids = targets
        .iter()
        .map(|(name, target)| ((*name).to_owned(), ModelId::from(target.name)))
        .chain(decisions.map(|(name, model)| (name.to_owned(), model.clone())))
        .collect();
    let (algorithm, models) = algorithm
        .build_with_runtime_models(route_name, &model_ids)
        .map_err(|error| RunnerError::configuration_source(error.to_string(), error))?;
    let provider_models = targets
        .values()
        .map(|target| (ModelId::from(target.name), target.config.id.clone()))
        .collect();
    Ok((algorithm, models.with_provider_models(provider_models)))
}

pub(crate) type TargetBindings = Vec<(String, String)>;
pub(crate) const MAX_ELIGIBLE_LANES: usize = 128;

// Cache by resolved targets, so equivalent requirements reuse algorithm-owned state.
pub(crate) struct EligibleLanes {
    deployment: Arc<DeploymentConfig>,
    route_name: String,
    clients: Arc<BTreeMap<String, Arc<TranslatingLlmClient>>>,
    decision_clients: Arc<BTreeMap<String, Arc<dyn RoutedDecisionClient>>>,
    lanes: Mutex<BTreeMap<TargetBindings, Arc<ExecutionLane>>>,
}

impl EligibleLanes {
    pub(crate) fn select(
        &self,
        requirements: &BTreeSet<String>,
        standard: &Arc<ExecutionLane>,
    ) -> RunnerResult<Arc<ExecutionLane>> {
        let Some(key) = self
            .deployment
            .select_eligible_targets(&self.route_name, requirements)?
        else {
            return Ok(Arc::clone(standard));
        };
        let mut lanes = self.lanes.lock();
        if let Some(lane) = lanes.get(&key) {
            return Ok(Arc::clone(lane));
        }
        if lanes.len() >= MAX_ELIGIBLE_LANES {
            return Err(LlmClientError::TemporarilyUnavailable.into());
        }
        let algorithm = self
            .deployment
            .bound_algorithm_spec(&self.route_name, &key)?;
        let overrides = key
            .iter()
            .map(|(name, target)| (name.as_str(), target.as_str()))
            .collect();
        let targets = self
            .deployment
            .resolve_lane_targets(&algorithm, &overrides)?;
        check_random_targets(
            &algorithm,
            &targets,
            key.iter().any(|(name, target)| name != target),
        )?;
        let decisions = self.deployment.resolve_decision_targets(
            &self.route_name,
            &algorithm,
            &overrides,
            &self.decision_clients,
        )?;
        // Construction is synchronous; no model I/O or await occurs under this lock.
        let (lane, _) = self.deployment.build_lane(
            &self.route_name,
            &algorithm,
            &targets,
            &decisions,
            &self.clients,
            None,
            // An eligibility alternative lane is not a spend declaration; it inherits none.
            false,
        )?;
        let lane = Arc::new(lane);
        lanes.insert(key, Arc::clone(&lane));
        Ok(lane)
    }
}

struct DecisionTargetMapping<'a> {
    target_name: &'a str,
    model_id: &'a ModelId,
}

#[derive(Clone, Copy)]
struct ResolvedDecisionTarget<'a> {
    model: &'a ModelId,
    client: &'a Arc<dyn RoutedDecisionClient>,
}

impl<'de> Deserialize<'de> for RouteConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut table = toml::Table::deserialize(deserializer)?;
        let id = take_required(&mut table, "id")?;
        let context_window = take_optional(&mut table, "context_window")?;
        let tool_calling = take_optional(&mut table, "tool_calling")?;
        let reasoning = take_optional(&mut table, "reasoning")?;
        let vision = take_optional(&mut table, "vision")?;
        let video = take_optional(&mut table, "video")?;
        let video_carrier = take_optional(&mut table, "video_carrier")?;
        let image_carrier = take_optional(&mut table, "image_carrier")?;
        let infra = take_optional(&mut table, "infra")?;
        let eligibility = take_optional(&mut table, "eligibility")?;
        // Removed *before* the algorithm sees the table: `AlgorithmSpec` is a flattened,
        // `deny_unknown_fields` enum, so a leftover `terminal` key would be read as an unknown
        // algorithm field and the deployment would refuse to load. It is not part of the
        // algorithm either -- the terminal tier is a separate lane the route owns.
        let terminal_fallback = take_optional(&mut table, "terminal_fallback")?;
        let paid_pool_authorized = take_optional(&mut table, "paid_pool_authorized")?;
        let terminal_policy = take_optional(&mut table, "terminal_policy")?;
        let terminal_policies = take_optional(&mut table, "terminal_policies")?;
        let algorithm = AlgorithmSpec::deserialize(toml::Value::Table(table))
            .map_err(serde::de::Error::custom)?;
        Ok(Self {
            id,
            context_window,
            tool_calling,
            reasoning,
            vision,
            video,
            video_carrier,
            image_carrier,
            algorithm,
            infra,
            eligibility,
            terminal_fallback,
            paid_pool_authorized,
            terminal_policy,
            terminal_policies,
        })
    }
}

fn take_required<T, E>(table: &mut toml::Table, name: &'static str) -> Result<T, E>
where
    T: DeserializeOwned,
    E: serde::de::Error,
{
    let value = table.remove(name).ok_or_else(|| E::missing_field(name))?;
    T::deserialize(value).map_err(E::custom)
}

fn take_optional<T, E>(table: &mut toml::Table, name: &'static str) -> Result<Option<T>, E>
where
    T: DeserializeOwned,
    E: serde::de::Error,
{
    table
        .remove(name)
        .map(|value| T::deserialize(value).map_err(E::custom))
        .transpose()
}

impl RouteConfig {
    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            context_window: self.context_window,
            tool_calling: self.tool_calling,
            reasoning: self.reasoning,
            vision: self.vision,
            video: self.video,
            // A stated carrier is meaningful only where the medium is promised: a carrier
            // without the modality would read as configured and promise nothing. Where the
            // modality IS promised and no carrier is stated, the promise is both, matching
            // the rule for every deployment written before carriers existed.
            video_carrier: (self.video == Some(true))
                .then(|| self.video_carrier.unwrap_or(MediaCarrier::DEFAULT)),
            image_carrier: (self.vision == Some(true))
                .then(|| self.image_carrier.unwrap_or(MediaCarrier::DEFAULT)),
            // No route declaration feeds this: continuation state is a wire fact about a
            // target, so a route states nothing and each candidate is judged on its own.
            tool_call_replay: None,
        }
    }

    fn routing_target_names(&self) -> Vec<&str> {
        self.algorithm.routing_target_names()
    }

    /// Every target this route can call, as (declared name, capabilities).
    ///
    /// Routing targets, judge-only targets and eligibility alternatives all count. An
    /// alternative is dispatched to like any other member, so leaving it out would let a
    /// request reach a target the candidate filter never judged: the filter treats a name
    /// it does not find as "declared nothing", which admits the request. The terminal tiers
    /// are added by the caller, because they are built after this map and are reached on the
    /// same terms as the primary pool.
    ///
    /// The key is the target NAME, the routing key the walk iterates. `target.id` is the
    /// provider model and would key every lookup to nothing.
    fn target_capabilities<'a>(
        &'a self,
        targets: &'a BTreeMap<String, TargetConfig>,
    ) -> impl Iterator<Item = (&'a str, ModelCapabilities)> + 'a {
        let mut names = self.callable_target_names();
        if let Some(eligibility) = &self.eligibility {
            names.extend(
                eligibility
                    .target_alternatives
                    .values()
                    .flatten()
                    .map(String::as_str),
            );
        }
        names.into_iter().filter_map(move |name| {
            targets
                .get(name)
                .map(|target| (name, target.capabilities()))
        })
    }

    fn callable_target_names(&self) -> Vec<&str> {
        self.algorithm.callable_target_names()
    }
}

impl DeploymentConfig {
    /// Judges called through a decision target use the default decision settings
    /// when the route omits a `decision` table.
    pub(crate) fn infer_decision_judges(&mut self) {
        for route in self.routes.values_mut() {
            route
                .algorithm
                .infer_decision_judges(|name| self.decision_targets.contains_key(name));
        }
    }

    pub(crate) fn requires_target_admission(&self) -> bool {
        self.routes
            .values()
            .any(|route| route.eligibility.is_some())
    }

    pub(crate) fn eligibility_policy(&self, route_name: &str) -> Option<EligibilityPolicy> {
        let config = self.routes.get(route_name)?.eligibility.as_ref()?;
        Some(EligibilityPolicy::new(
            config.require_explicit_requirements,
            matches!(config.scope, RequirementScope::Task),
        ))
    }

    pub(crate) fn route_target_models(
        &self,
        route_name: &str,
    ) -> RunnerResult<BTreeMap<ModelId, TargetModel>> {
        let route = self
            .routes
            .get(route_name)
            .ok_or_else(|| RunnerError::configuration(format!("unknown route {route_name}")))?;
        route
            .callable_target_names()
            .into_iter()
            .chain(
                route
                    .eligibility
                    .iter()
                    .flat_map(|config| config.target_alternatives.values().flatten())
                    .map(String::as_str),
            )
            .map(|name| {
                if let Some(target) = self.decision_targets.get(name) {
                    Ok((
                        target.id.clone(),
                        TargetModel {
                            client: target.decision_client.clone(),
                            id: target.id.clone(),
                        },
                    ))
                } else {
                    let target = self.targets.get(name).ok_or_else(|| {
                        RunnerError::configuration(format!(
                            "route {route_name} references unknown target {name}"
                        ))
                    })?;
                    Ok((
                        ModelId::from(name),
                        TargetModel {
                            client: target.llm_client.clone(),
                            id: target.id.clone(),
                        },
                    ))
                }
            })
            .collect()
    }

    /// None keeps the standard setup; Some contains eligible target mappings.
    /// An empty selection never falls back to standard targets.
    pub(crate) fn select_eligible_targets(
        &self,
        route_name: &str,
        requirements: &BTreeSet<String>,
    ) -> RunnerResult<Option<TargetBindings>> {
        let route = self
            .routes
            .get(route_name)
            .ok_or_else(|| RunnerError::configuration(format!("unknown route {route_name}")))?;
        let config = route
            .eligibility
            .as_ref()
            .ok_or_else(|| RunnerError::configuration("route has no eligibility configuration"))?;
        let callable = callable_targets(&route.algorithm);
        let bindings: Vec<_> = callable
            .iter()
            .filter_map(|name| {
                std::iter::once(*name)
                    .chain(
                        config
                            .target_alternatives
                            .get(*name)
                            .into_iter()
                            .flatten()
                            .map(String::as_str),
                    )
                    .find(|target| {
                        self.target_labels(target)
                            .is_some_and(|labels| requirements.is_subset(labels))
                    })
                    .map(|target| (*name, target))
            })
            .collect();
        if bindings.len() == callable.len() && bindings.iter().all(|(name, target)| name == target)
        {
            return Ok(None);
        }
        Ok(Some(
            bindings
                .into_iter()
                .map(|(name, target)| (name.to_owned(), target.to_owned()))
                .collect(),
        ))
    }

    fn bound_algorithm_spec(
        &self,
        route_name: &str,
        bindings: &TargetBindings,
    ) -> RunnerResult<AlgorithmSpec> {
        let route = self
            .routes
            .get(route_name)
            .ok_or_else(|| RunnerError::configuration(format!("unknown route {route_name}")))?;
        let allowed = bindings.iter().map(|(name, _)| name.as_str()).collect();
        route.algorithm.restricted_to(&allowed).map_err(|error| {
            LlmClientError::InvalidRequest {
                message: error.to_string(),
            }
            .into()
        })
    }

    pub(crate) fn build_bound_algorithm(
        &self,
        route_name: &str,
        bindings: &TargetBindings,
    ) -> RunnerResult<AlgorithmAndModels> {
        let algorithm = self.bound_algorithm_spec(route_name, bindings)?;
        let overrides = bindings
            .iter()
            .map(|(name, target)| (name.as_str(), target.as_str()))
            .collect();
        let targets = self.resolve_lane_targets(&algorithm, &overrides)?;
        check_random_targets(
            &algorithm,
            &targets,
            bindings.iter().any(|(name, target)| name != target),
        )?;
        let decisions = self
            .resolve_decision_models(route_name, &algorithm, &overrides)?
            .into_iter()
            .map(|mapping| (mapping.target_name, mapping.model_id));
        let (algorithm, models) =
            build_resolved_algorithm(route_name, &algorithm, &targets, decisions)?;
        Ok((algorithm, models.with_target_restriction()))
    }

    fn resolve_decision_models<'a>(
        &'a self,
        route_name: &str,
        algorithm: &'a AlgorithmSpec,
        overrides: &TargetOverrides<'_>,
    ) -> RunnerResult<Vec<DecisionTargetMapping<'a>>> {
        algorithm
            .decision_target_names()
            .into_iter()
            .map(|name| {
                let bound = bound_target(name, overrides);
                let target = self.decision_targets.get(bound).ok_or_else(|| {
                    RunnerError::configuration(format!(
                        "route {route_name} requires unknown decision target {bound}"
                    ))
                })?;
                Ok(DecisionTargetMapping {
                    target_name: name,
                    model_id: &target.id,
                })
            })
            .collect()
    }

    // Host-owned Decision calls identify the model, not the selected target or client.
    pub(crate) fn validate_decision_models(&self, route_name: &str) -> RunnerResult<()> {
        let route = self
            .routes
            .get(route_name)
            .ok_or_else(|| RunnerError::configuration(format!("unknown route {route_name}")))?;
        let mut clients = HashMap::new();
        for name in route.algorithm.decision_target_names() {
            let alternatives = route
                .eligibility
                .as_ref()
                .and_then(|config| config.target_alternatives.get(name));
            for candidate in
                std::iter::once(name).chain(alternatives.into_iter().flatten().map(String::as_str))
            {
                let target = self.decision_targets.get(candidate).ok_or_else(|| {
                    RunnerError::configuration(format!(
                        "route {route_name} requires unknown decision target {candidate}"
                    ))
                })?;
                if clients
                    .insert(&target.id, &target.decision_client)
                    .is_some_and(|client| client != &target.decision_client)
                {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} maps decision model {} to different clients",
                        target.id
                    )));
                }
            }
        }
        Ok(())
    }

    fn target_labels(&self, name: &str) -> Option<&BTreeSet<String>> {
        self.targets
            .get(name)
            .map(|target| &target.labels)
            .or_else(|| self.decision_targets.get(name).map(|target| &target.labels))
    }

    fn check_schema_version(&self) -> RunnerResult<()> {
        if self.schema_version == SUPPORTED_SCHEMA_VERSION {
            return Ok(());
        }
        Err(RunnerError::configuration(format!(
            "unsupported schema_version {}; expected {SUPPORTED_SCHEMA_VERSION}",
            self.schema_version
        )))
    }

    /// This function looks up each name in `[targets]`, then in `[decision_targets]`. The server
    /// rejects a name defined in both, so the lookup order does not change the result.
    fn configured_targets(&self, names: Vec<&str>) -> Vec<ConfiguredTarget> {
        names
            .into_iter()
            .map(|name| ConfiguredTarget {
                name: name.to_string(),
                model: self
                    .targets
                    .get(name)
                    .map(|target| (&target.llm_client, &target.id))
                    .or_else(|| {
                        self.decision_targets
                            .get(name)
                            .map(|target| (&target.decision_client, &target.id))
                    })
                    .map(|(client, id)| TargetModel {
                        client: client.clone(),
                        id: id.clone(),
                    }),
            })
            .collect()
    }

    fn decision_target(&self, name: &str) -> Option<DecisionTarget> {
        let target = self.targets.get(name)?;
        let client = self.llm_clients.get(&target.llm_client)?;
        Some(DecisionTarget {
            target: name.to_string(),
            model: target.id.clone(),
            format: client.format.wire_format(),
            base_url: client.base_url.as_str().to_string(),
            extra_body: target.extra_body.clone(),
            reasoning_effort: target.reasoning_effort.clone(),
        })
    }

    /// Checks route identity and target references without constructing clients.
    pub(crate) fn validate(&self) -> RunnerResult<()> {
        self.check_schema_version()?;

        // The capability sections are validated on every load path, not only the one that
        // builds a Runner. A host assembling algorithms through `AlgorithmFactory` never
        // constructs one, and a dangling capability that only that path accepted would be a
        // declaration the deployment cannot serve, advertised as though it could.
        crate::capability::validate_sections(&self.capability_clients, &self.capabilities)
            .map_err(RunnerError::configuration)?;

        let mut route_names_by_id = HashMap::new();
        for (route_name, config) in &self.routes {
            validate_value("route name", route_name)?;
            validate_value(&format!("route {route_name} id"), &config.id)?;
            if let Some(first_route_name) =
                route_names_by_id.insert(config.id.as_str(), route_name.as_str())
            {
                return Err(RunnerError::configuration(format!(
                    "routes {first_route_name} and {route_name} both use id {}; route ids must be unique",
                    config.id
                )));
            }
        }

        for (name, target) in &self.targets {
            validate_labels(&target.labels)
                .map_err(|error| RunnerError::configuration(error.to_string()))?;
            validate_value("target name", name)?;
            validate_value(&format!("target {name} id"), &target.id)?;
            if !self.llm_clients.contains_key(&target.llm_client) {
                return Err(RunnerError::configuration(format!(
                    "target {name} references unknown llm client {}",
                    target.llm_client
                )));
            }
        }
        let mut decision_approvals = HashMap::new();
        for (name, target) in &self.decision_targets {
            validate_labels(&target.labels)
                .map_err(|error| RunnerError::configuration(error.to_string()))?;
            if decision_approvals
                .insert((&target.decision_client, &target.id), &target.labels)
                .is_some_and(|approved| approved != &target.labels)
            {
                return Err(RunnerError::configuration(format!(
                    "decision target {name} shares a model and client with an alias but disagrees on approval labels"
                )));
            }
            validate_value("decision target name", name)?;
            validate_value(&format!("decision target {name} id"), &target.id)?;
            if self.targets.contains_key(name) {
                return Err(RunnerError::configuration(format!(
                    "target {name} is defined as both an LLM and decision target"
                )));
            }
            // Algorithms route LLM targets by name and decision targets by id.
            if self.targets.contains_key(target.id.as_str()) {
                return Err(RunnerError::configuration(format!(
                    "decision target {name} id {} is also an LLM target name; rename one of them",
                    target.id
                )));
            }
            if !self.decision_clients.contains_key(&target.decision_client) {
                return Err(RunnerError::configuration(format!(
                    "decision target {name} references unknown decision client {}",
                    target.decision_client
                )));
            }
        }
        for (route_name, config) in &self.routes {
            if let Some(eligibility) = &config.eligibility {
                self.validate_eligibility(route_name, &config.algorithm, eligibility)?;
            }
        }
        Ok(())
    }

    /// Resolves each route once; native and host-owned execution share this path.
    pub(crate) fn build_algorithms(&self) -> impl Iterator<Item = RunnerResult<RouteSetup<'_>>> {
        let targets = self.build_targets();
        self.routes.iter().map(move |(route_name, config)| {
            let decision_targets = config.algorithm.decision_target_names();
            for name in config.callable_target_names() {
                let (exists, kind) = if decision_targets.contains(&name) {
                    (self.decision_targets.contains_key(name), "decision")
                } else {
                    (self.targets.contains_key(name), "LLM")
                };
                if !exists {
                    return Err(RunnerError::configuration(format!(
                        "route references unknown target {name}; route {route_name} requires target kind {kind}"
                    )));
                }
            }
            for name in config.routing_target_names() {
                if !self.targets.contains_key(name) {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} completion target {name} must be an LLM target"
                    )));
                }
            }
            if config.context_window == Some(0) {
                return Err(RunnerError::configuration(format!(
                    "route {route_name} context_window must be greater than zero"
                )));
            }
            // A per-request ceiling above a target's whole minute budget can never be
            // admitted, so the pair is refused where both are in scope rather than left
            // to fail at dispatch on a 429 the declaration already predicted.
            if let Some(ceiling) = config.context_window {
                let ceiling = u64::from(ceiling);
                // Only this route's own targets: a sibling route's budget is not this
                // route's declaration, and the deployment-level loop must not judge it.
                for target_name in config.routing_target_names() {
                    let Some(target) = self.targets.get(target_name) else {
                        continue;
                    };
                    if let Some(limit) = target.input_tokens_per_minute {
                        if ceiling > limit {
                            return Err(RunnerError::configuration(format!(
                                "route {route_name} context_window {ceiling} exceeds target \
                                 {target_name} input_tokens_per_minute {limit}; a single \
                                 request larger than the window can never be admitted"
                            )));
                        }
                    }
                }
            }
            let (algorithm, models) = config
                .algorithm
                .build_with_runtime_models(route_name, &targets)
                .map_err(|error| RunnerError::configuration_source(error.to_string(), error))?;
            let models = models.with_provider_models(
                config
                    .callable_target_names()
                    .into_iter()
                    .filter_map(|name| {
                        self.targets
                            .get(name)
                            .map(|target| (ModelId::from(name), target.id.clone()))
                    })
                    .collect(),
            );
            if let Some(infra) = &config.infra {
                if !matches!(&config.algorithm, AlgorithmSpec::LlmClassifier { config }
                    if matches!(config.mode, None | Some(crate::ClassifierMode::Capability))
                        && config.escalation.is_none())
                {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name}: infra requires capability llm_classifier without escalation"
                    )));
                }
                infra.validate().map_err(|error| {
                    RunnerError::configuration_source(format!("route {route_name}: {error}"), error)
                })?;
            }
            Ok(RouteSetup {
                route_name: route_name.as_str(),
                config,
                algorithm,
                models,
            })
        })
    }

    pub(crate) fn validate_target_approvals(&self) -> RunnerResult<()> {
        let mut approvals = HashMap::new();
        for (target_name, target) in &self.targets {
            if let Some((first_name, labels)) = approvals.insert(
                (&target.llm_client, &target.id),
                (target_name, &target.labels),
            ) && labels != &target.labels
            {
                return Err(RunnerError::configuration(format!(
                    "targets {first_name} and {target_name} share a model and llm client but disagree on approval labels"
                )));
            }
        }
        Ok(())
    }

    fn build(self: Arc<Self>) -> RunnerResult<Runner> {
        self.validate()?;
        self.validate_target_approvals()?;

        let mut provider_api_keys = Vec::new();
        // Built once and shared: the dispatch gate reserves against these counters, so one
        // budget has exactly one source of truth. A deployment that declares a limit but
        // cannot attach a counter is refused here rather than dispatching unmetered.
        let allowances = self.build_allowances()?;
        self.validate_minute_windows(&allowances)?;
        // One governor for the whole deployment. Its key is (quota group, physical model),
        // so every alias of one model draws on one minute window - which is what the
        // provider counts.
        let governor = Arc::new(QuotaGovernor::new());
        let clients = Arc::new(self.build_clients(
            &mut provider_api_keys,
            &governor,
            &allowances,
        )?);
        let decision_clients =
            Arc::new(self.build_decision_clients(&mut provider_api_keys, &allowances, &governor)?);
        let fallback_base_url = self.fallback_base_url()?;
        let mut routes = Vec::with_capacity(self.routes.len());
        let mut model_properties_probes = BTreeMap::new();
        for entry in self.build_algorithms() {
            let RouteSetup {
                route_name,
                config,
                algorithm,
                models,
            } = entry?;
            let capabilities = config.capabilities();
            if let AlgorithmSpec::Vgr { config: vgr } = &config.algorithm
                && let Some(probe) =
                    self.build_model_properties_probe(&vgr.efficient_target, &clients)
            {
                model_properties_probes.insert(config.id.clone(), probe);
            }
            let no_overrides = TargetOverrides::new();
            let standard_targets = self.resolve_lane_targets(&config.algorithm, &no_overrides)?;
            let decisions = self.resolve_decision_targets(
                route_name,
                &config.algorithm,
                &no_overrides,
                &decision_clients,
            )?;
            let paid_pool_grant = self.validate_paid_pool_authorization(route_name, config)?;
            let (standard, caller_auth) = self.build_lane(
                route_name,
                &config.algorithm,
                &standard_targets,
                &decisions,
                &clients,
                Some((algorithm, models)),
                paid_pool_grant,
            )?;
            // Captured before the lane moves into the route: the terminal tier's declared domains
            // are claims about the *primary* pool, so validating them needs the primary model set
            // and not the terminal lane's.
            let primary_models = standard
                .models
                .models_for(&switchyard_protocol::Category::Any)
                .to_vec();
            // Judges are included so a judge answer maps to its provider model too.
            let mut target_names = callable_targets(&config.algorithm);
            if let Some(eligibility) = &config.eligibility {
                target_names.extend(
                    eligibility
                        .target_alternatives
                        .values()
                        .flatten()
                        .map(String::as_str),
                );
            }
            let route_targets = target_names
                .into_iter()
                .filter_map(|name| self.decision_target(name))
                .collect();
            // The per-target declarations the candidate filter reads. Keyed by the target
            // NAME, which is the routing key the walk iterates — `target.id` is the provider
            // model and would key every lookup to nothing. A target that declared nothing is
            // simply absent, which narrows nothing. The terminal tiers add their own names
            // below, once they are resolved.
            let mut target_capabilities: HashMap<ModelId, ModelCapabilities> = config
                .target_capabilities(&self.targets)
                .map(|(name, declared)| (ModelId::from(name), declared))
                .collect();
            let mut route = Route::from_lane(standard, caller_auth, capabilities, route_targets)
                .with_infra(config.infra.clone());
            // A policy with no leg to govern reads as a guarantee it cannot provide: the
            // operator sees "availability" and believes a boundary is enforced, while the route
            // has nowhere to cross to. Refused before the declaration is read, so the two can
            // never be loaded apart.
            if config.terminal_fallback.is_none() {
                if config.terminal_policy.is_some() {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} declares terminal_policy but no terminal_fallback; a \
                         policy that governs no leg would read as a guarantee it cannot provide"
                    )));
                }
                if config.terminal_policies.is_some() {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} declares terminal_policies but no terminal_fallback; a \
                         policy that governs no leg would read as a guarantee it cannot provide"
                    )));
                }
            }
            // A terminal tier is built from its own lane, exactly as the standard lane is, so the
            // terminal targets get the same credential resolution, decision clients and runtime
            // model groups as any other lane. Nothing about the primary lane changes.
            if let Some(declaration) = &config.terminal_fallback {
                // The validator answers in target ids and owns every refusal; the lane is built
                // by name. Running both keeps one source of refusals and one vocabulary per
                // consumer.
                self.validate_terminal_fallback(route_name, config, declaration)?;
                let tiers = self.terminal_tier_names(route_name, declaration)?;
                let mut terminal_tiers = Vec::with_capacity(tiers.len());
                for members in &tiers {
                    // Each tier is built as its own lane over the SAME client set and the SAME
                    // runtime-model groups as the primary lane. A terminal leg is an ordinary
                    // target of this route, not a second algorithm: it must get the same
                    // credential resolution, decision clients and accounting as any ranked
                    // candidate, or the leg would be reached without the admission and block
                    // machinery that protects every other one.
                    let spec = AlgorithmSpec::Passthrough {
                        target: members[0].as_str().to_owned(),
                        candidates: members[1..]
                            .iter()
                            .map(|id| id.as_str().to_owned())
                            .collect(),
                        subagents: None,
                    };
                    let names = spec.callable_target_names();
                    // A terminal member is dispatched to exactly like a primary candidate, so
                    // it needs a capability entry on the same terms. Without this the filter
                    // finds no declaration, reads that as "narrows nothing" and admits a
                    // request the tier's member cannot accept - the escalation would then
                    // smuggle a mixed-modality request past the gate the primary pool
                    // correctly refused. Inserted here rather than in the route's own map
                    // because a tier's members are named by the declaration, not by the
                    // primary algorithm.
                    for name in &names {
                        if let Some(target) = self.targets.get(*name) {
                            target_capabilities
                                .insert(ModelId::from(*name), target.capabilities());
                        }
                    }
                    let targets = self.resolve_named_targets(&names)?;
                    let decisions = self.resolve_decision_targets(
                        route_name,
                        &spec,
                        &TargetOverrides::new(),
                        &decision_clients,
                    )?;
                    let (lane, _) = self.build_lane(
                        route_name,
                        &spec,
                        &targets,
                        &decisions,
                        &clients,
                        None,
                        // A terminal tier is already inside the boundary the terminal policy
                        // authorized: entry was granted on the primary pool's own evidence, and
                        // the tier's members are peers the deployment named together for exactly
                        // this escalation. That is two explicit statements, not an inference
                        // from the pool's shape, so the tier's metered peers may advance.
                        true,
                    )?;
                    terminal_tiers.push(Arc::new(lane));
                }
                let policies = match &config.terminal_policies {
                    Some(policies) => policies.iter().copied().map(Into::into).collect(),
                    None => Vec::new(),
                };
                // The counters governing the primary models, resolved through the same
                // derivation the LLM path used to build them. Read-only here: the strict policy
                // asks each counter its own three-state question rather than inferring an answer
                // from a trace.
                //
                // Resolved over the whole capable set, not only declared members, because a
                // route that declares no groups is judged as one implicit domain spanning every
                // capable model. A map built only from declarations would be empty in exactly
                // that case, so every allowance_spent answer would be false and `allowance_only`
                // could never authorize its tier - a policy that loads without error and
                // silently never fires.
                //
                // A model with no counter stays absent. Absence is unknown, never spent: a
                // metered target has no daily allowance to exhaust, so its exhaustion can only
                // come from the provider's own answer inside a request.
                let mut terminal_allowances = HashMap::with_capacity(primary_models.len());
                for model in &primary_models {
                    if let Some(allowance) = self.target_allowance(model.as_str(), &allowances) {
                        terminal_allowances.insert(model.clone(), Arc::clone(allowance));
                    }
                }
                route = route.with_terminal_tiers(
                    terminal_tiers,
                    config.terminal_policy.unwrap_or_default().into(),
                    policies,
                );
                route = route.with_allowance_evidence(
                    Arc::new(terminal_allowances),
                    vec![primary_models.clone()],
                );
            }
            // Attached after the terminal block so the map covers every name this route can
            // physically dispatch to: primary candidates, judge-only targets, eligibility
            // alternatives and terminal-tier members. The candidate filter is the only reader,
            // and a name absent from this map is admitted rather than refused.
            route = route.with_target_capabilities(target_capabilities);
            if let Some(eligibility) = &config.eligibility {
                let policy = EligibilityPolicy::new(
                    eligibility.require_explicit_requirements,
                    matches!(eligibility.scope, RequirementScope::Task),
                );
                route = route.with_eligibility(
                    policy,
                    EligibleLanes {
                        deployment: Arc::clone(&self),
                        route_name: route_name.to_owned(),
                        clients: Arc::clone(&clients),
                        decision_clients: Arc::clone(&decision_clients),
                        lanes: Mutex::new(BTreeMap::new()),
                    },
                );
            }
            routes.push((config.id.clone(), route));
        }
        // Already validated in `validate`, which every load path runs; resolved here because
        // resolution needs the same shapes the Runner serving surface will store.
        //
        // Resolved through the budget-binding path with the SAME governor the completion
        // routes dispatch against, so a capability call and a generation on one project draw
        // on one minute window. `quota.state_dir` is the same directory the target
        // allowances count in, so one deployment has one ledger rather than one per surface.
        // A capability budget that cannot be attached is a startup error: accepting the
        // declaration and dispatching uncounted is the cap nobody enforces.
        let capabilities = crate::capability::resolve_with_budget(
            &crate::capability::CapabilityDeployment {
                clients: self.capability_clients.clone(),
                capabilities: self.capabilities.clone(),
            },
            Some(&governor),
            self.quota.as_ref().map(|quota| quota.state_dir.as_path()),
        )
        .map_err(RunnerError::configuration)?;
        // Decision lanes, built from the SAME resolved target and client maps the routes use.
        // A lane and a route judge pointing at one target share one credential and one set of
        // counters: two clients for one target is how a budget gets charged twice or not at
        // all.
        //
        // An explicit lane is an ordered list of targets, and its identity is its configured
        // name. Configuring a target does not by itself publish that target's name as a
        // caller-visible alias; only a `[decision_lanes.*]` entry does that.
        self.validate_decision_lane_composition()?;
        let mut lane_handles: BTreeMap<String, decision_executor::LaneResolverHandle> =
            BTreeMap::new();
        for (name, lane_config) in &self.decision_lanes {
            let names: Vec<&str> = lane_config.targets.iter().map(String::as_str).collect();
            let Some(resolver) = self.build_decision_resolver(&names, &allowances, &governor)
            else {
                // A declared lane whose targets resolve to nothing is a configuration fault,
                // not an empty lane: serving it would claim an identity with no backend.
                return Err(RunnerError::configuration(format!(
                    "decision lane {name} resolves to no decision targets"
                )));
            };
            lane_handles.insert(
                name.clone(),
                decision_executor::LaneResolverHandle {
                    resolver: Arc::new(resolver),
                },
            );
        }
        let lane_composition = self.resolve_decision_lane_composition(&lane_handles)?;
        if let Some(default) = self.default_decision_lane.as_deref()
            && !lane_handles.contains_key(default)
            && !self.decision_lane_composition.contains_key(default)
        {
            return Err(RunnerError::configuration(format!(
                "default_decision_lane {default} is not a configured decision lane or composition"
            )));
        }

        let mut runner = Runner::new(routes)
            .with_fallback_url(fallback_base_url)
            .with_provider_api_keys(provider_api_keys)
            .with_model_properties_probes(model_properties_probes)
            .with_capabilities(capabilities);
        for (name, lane_config) in &self.decision_lanes {
            let Some(handle) = lane_handles.get(name) else {
                continue;
            };
            runner = runner.with_decision_lane(
                name.clone(),
                Arc::clone(&handle.resolver),
                lane_config.types.clone(),
            );
        }
        if let Some(default) = &self.default_decision_lane {
            runner = runner.with_default_decision_lane(default.clone());
        }
        for (name, lane) in lane_composition {
            runner = runner.with_composed_decision_lane(name, lane);
        }
        Ok(runner)
    }

    /// Rejects a composition that could not be honoured, before anything is served.
    ///
    /// Three faults are refused here rather than at request time: an empty child list, a name
    /// declared both as a target lane and as a composition, and a duplicate or unknown child.
    /// A cycle is refused by [`Self::validate_decision_lane_acyclic`].
    fn validate_decision_lane_composition(&self) -> RunnerResult<()> {
        for (name, composition) in &self.decision_lane_composition {
            let children = &composition.children;
            if children.is_empty() {
                return Err(RunnerError::configuration(format!(
                    "decision lane {name} must list at least one child lane"
                )));
            }
            // A name may not be both a physical lane and a composed lane: the two are
            // different mechanisms, and silently preferring one would make the other's policy
            // unreachable.
            if self.decision_lanes.contains_key(name) {
                return Err(RunnerError::configuration(format!(
                    "decision lane {name} is declared both as a target lane and as a composed lane"
                )));
            }
            let mut seen: Vec<&str> = Vec::new();
            for child in children {
                if child == name {
                    return Err(RunnerError::configuration(format!(
                        "decision lane {name} lists itself as a child"
                    )));
                }
                if seen.contains(&child.as_str()) {
                    return Err(RunnerError::configuration(format!(
                        "decision lane {name} lists child lane {child} more than once"
                    )));
                }
                if !self.decision_lanes.contains_key(child.as_str())
                    && !self.decision_lane_composition.contains_key(child.as_str())
                {
                    return Err(RunnerError::configuration(format!(
                        "decision lane {name} references unknown child lane {child}"
                    )));
                }
                seen.push(child.as_str());
            }
        }
        self.validate_decision_lane_acyclic()
    }

    /// Rejects a composition cycle, so a configuration that would recurse at request time is
    /// refused at load instead.
    fn validate_decision_lane_acyclic(&self) -> RunnerResult<()> {
        /// Depth-first walk with the current path on the stack.
        fn walk(
            composition: &BTreeMap<String, DecisionLaneCompositionConfig>,
            lane: &str,
            path: &mut Vec<String>,
        ) -> Result<(), String> {
            if let Some(start) = path.iter().position(|entry| entry == lane) {
                let mut cycle: Vec<&str> = path[start..].iter().map(String::as_str).collect();
                cycle.push(lane);
                return Err(cycle.join(" -> "));
            }
            let Some(entry) = composition.get(lane) else {
                return Ok(());
            };
            path.push(lane.to_string());
            for child in &entry.children {
                if composition.contains_key(child.as_str()) {
                    walk(composition, child.as_str(), path)?;
                }
            }
            path.pop();
            Ok(())
        }

        let mut lanes: Vec<&String> = self.decision_lane_composition.keys().collect();
        lanes.sort();
        for lane in lanes {
            let mut path = Vec::new();
            if let Err(cycle) = walk(&self.decision_lane_composition, lane.as_str(), &mut path) {
                return Err(RunnerError::configuration(format!(
                    "decision lane composition contains a cycle: {cycle}"
                )));
            }
        }
        Ok(())
    }

    /// Flattens each composed lane into its ordered children once, at load, so a request walks
    /// a precomputed list and a child that could not be built is a load failure.
    fn resolve_decision_lane_composition(
        &self,
        lanes: &BTreeMap<String, decision_executor::LaneResolverHandle>,
    ) -> RunnerResult<Vec<(String, decision_executor::ComposedLane)>> {
        let mut resolved = Vec::with_capacity(self.decision_lane_composition.len());
        for (name, composition) in &self.decision_lane_composition {
            let children = &composition.children;
            let mut ordered = Vec::with_capacity(children.len());
            for child in children {
                // A composed child is legal and is resolved recursively at request time;
                // requiring it to hold targets here would forbid a tier of tiers. It is
                // accepted only if it is itself a composition, and cycles were already
                // rejected above.
                let is_leaf = lanes.contains_key(child.as_str());
                let is_composite = self.decision_lane_composition.contains_key(child.as_str());
                if !is_leaf && !is_composite {
                    return Err(RunnerError::configuration(format!(
                        "decision lane {name} composes child lane {child}, which resolved to no \
                         decision targets"
                    )));
                }
                ordered.push(child.clone());
            }
            resolved.push((
                name.clone(),
                decision_executor::ComposedLane {
                    children: ordered,
                    selection: composition.selection,
                },
            ));
        }
        Ok(resolved)
    }

    /// Builds the ordered candidate list of one decision lane.
    ///
    /// Returns `None` when any named target does not resolve. A lane listing an unresolvable
    /// target is a fault rather than a shorter lane: silently dropping a candidate would make
    /// the remaining order mean something the document does not say.
    fn build_decision_resolver(
        &self,
        target_names: &[&str],
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
        governor: &Arc<QuotaGovernor>,
    ) -> Option<decision_executor::DecisionResolver> {
        let mut candidates = Vec::new();
        for name in target_names {
            let target = self.targets.get(*name)?;
            let client = self.llm_clients.get(&target.llm_client)?;
            let transport = target.decision_transport?;
            let credential = target
                .decision_api_key_env
                .as_deref()
                .map(|variable| std::env::var(variable).ok())
                .unwrap_or(None);
            let url = format!(
                "{}{}",
                target
                    .decision_base_url
                    .clone()
                    .unwrap_or_else(|| client.base_url.as_str().to_string())
                    .trim_end_matches('/'),
                target
                    .decision_path
                    .clone()
                    .unwrap_or_else(|| transport.path().to_string())
            );
            candidates.push(decision_executor::DecisionCandidate {
                name: (*name).to_string(),
                model: target.id.to_string(),
                transport,
                url,
                api_key: credential,
                api_key_env: target.decision_api_key_env.clone(),
                supported_types: target
                    .supported_types
                    .unwrap_or(decision_transport::SupportedTypes::ALL),
                state_forms: target.state_forms,
                budget: self.decision_lane_budget(target, allowances, governor),
            });
        }
        (!candidates.is_empty()).then_some(decision_executor::DecisionResolver { candidates })
    }

    /// The provider budgets one decision backend's calls are charged to.
    ///
    /// A decision call is one request to one physical model, so it draws on exactly the budgets
    /// the same model draws on when it is used for generation: the same quota group, the same
    /// daily counter, the same minute window. Two counters for one model would let a deployment
    /// hold two allowances the provider never granted.
    fn decision_lane_budget(
        &self,
        target: &TargetConfig,
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
        governor: &Arc<QuotaGovernor>,
    ) -> Option<Arc<decision_executor::DecisionBudget>> {
        let group = self.allowance_group(target);
        let allowance = allowances.get(&self.allowance_key(target, &group)).cloned();
        let limits = WindowLimits {
            requests_per_minute: target.requests_per_minute,
            input_tokens_per_minute: target.input_tokens_per_minute,
        };
        let pacing = if limits.is_unlimited() {
            None
        } else {
            Some(Arc::new(PacedQuota::new(
                Arc::clone(governor),
                GovernorKey::new(group, target.id.clone(), "decide"),
                limits,
                self.admission_margin(target),
            )))
        };
        if allowance.is_none() && pacing.is_none() {
            return None;
        }
        Some(Arc::new(decision_executor::DecisionBudget {
            allowance,
            pacing,
        }))
    }

    // Alternatives preserve the router's existing roles and never chain.
    fn validate_eligibility(
        &self,
        route_name: &str,
        algorithm: &AlgorithmSpec,
        config: &TargetEligibilityConfig,
    ) -> RunnerResult<()> {
        if !algorithm.supports_target_restrictions() {
            return Err(RunnerError::configuration(format!(
                "route {route_name} cannot use eligibility with prefill_router"
            )));
        }
        let callable = callable_targets(algorithm);
        for (source, alternatives) in &config.target_alternatives {
            if !callable.contains(source.as_str()) {
                return Err(RunnerError::configuration(format!(
                    "route {route_name} target_alternatives source {source} is not used by the algorithm"
                )));
            }
            if alternatives.is_empty() {
                return Err(RunnerError::configuration(
                    "target alternatives must not be empty",
                ));
            }
            for target in alternatives {
                let same_kind = (self.targets.contains_key(source)
                    && self.targets.contains_key(target))
                    || (self.decision_targets.contains_key(source)
                        && self.decision_targets.contains_key(target));
                if !same_kind {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} alternative {target} must exist and match the target kind of {source}"
                    )));
                }
            }
        }
        for name in callable.into_iter().chain(
            config
                .target_alternatives
                .values()
                .flatten()
                .map(String::as_str),
        ) {
            if let Some(target) = self.targets.get(name)
                && self
                    .llm_clients
                    .get(&target.llm_client)
                    .is_some_and(|client| client.forward_auth)
            {
                return Err(RunnerError::configuration(format!(
                    "route {route_name} cannot use eligibility with forwarded caller authentication"
                )));
            }
        }
        Ok(())
    }

    /// The targets behind an explicit list of names.
    ///
    /// `resolve_lane_targets` derives its names from an algorithm spec, which is the wrong
    /// direction for a terminal tier: the tier is a declared set of targets, and its lane is
    /// synthesised from them. Resolving the names directly keeps the declaration authoritative
    /// and means a typo is a load error rather than a silently shorter tier.
    fn resolve_named_targets<'a>(&'a self, names: &[&'a str]) -> RunnerResult<LaneTargets<'a>> {
        names
            .iter()
            .map(|name| {
                let (resolved_name, config) =
                    self.targets.get_key_value(*name).ok_or_else(|| {
                        RunnerError::configuration(format!(
                            "route references unknown target {name}"
                        ))
                    })?;
                Ok((
                    *name,
                    ResolvedLlmTarget {
                        name: resolved_name.as_str(),
                        config,
                    },
                ))
            })
            .collect()
    }

    /// Resolves and validates a route's declared terminal legs.
    ///
    /// The declaration is checked against the route's own candidate list rather than trusted:
    /// a terminal leg that is also a candidate would be ranked with its peers and would serve
    /// whenever the pool was merely busy, which is the escalation the tier exists to prevent.
    /// Every refusal here names the route and the offending target, because a terminal tier that
    /// silently loses a leg is indistinguishable from one that never had it.
    ///
    /// # The paid-pool grant
    ///
    /// `paid_pool_authorized` lets a walk keep trying peers of one pool after a failure. The
    /// declaration is the authority; the pool's shape never is. An undeclared pool is therefore
    /// grantable, because pricing is a separate statement the deployment may simply not have
    /// made - refusing on that ground would turn a missing cost field into a second, unstated
    /// authorization requirement, and would leave an unpriced pool permanently unable to fail
    /// over.
    ///
    /// One shape is refused, and it is a contradiction rather than a missing declaration: a
    /// **free** member. Free legs are already reachable without authority, and the free-first
    /// and free-exhaustion rules must govern them. Beside a free member the grant would let a
    /// metered peer be bought before that pool's free allowance was tried at all, which is
    /// exactly what those rules exist to prevent.
    ///
    /// A pool of fewer than two targets is also refused. A grant is authority to advance to a
    /// *peer*, so one with no peer authorizes nothing; loading it would let a deployment carry
    /// a spending statement that reads as a guarantee and provides none, the same shape
    /// [`Self::validate_terminal_fallback`] refuses for a policy with no declared leg.
    ///
    /// A route that declares no grant keeps native's rule exactly, which is every route that does
    /// not opt in.
    fn validate_paid_pool_authorization(
        &self,
        route_name: &str,
        config: &RouteConfig,
    ) -> RunnerResult<bool> {
        if config.paid_pool_authorized != Some(true) {
            return Ok(false);
        }
        let pool = config.algorithm.routing_target_names();
        if pool.len() < 2 {
            return Err(RunnerError::configuration(format!(
                "route {route_name} declares paid_pool_authorized but its pool names {} target; \
                 a grant authorizes a transition to a peer, so a pool with no peer \
                 authorizes nothing and would read as a guarantee it cannot provide",
                pool.len()
            )));
        }
        for name in &pool {
            let Some(target) = self.targets.get(*name) else {
                // Unreachable in practice: target resolution runs first and its own refusal is
                // clearer. Kept explicit so this validator never silently passes an unresolved
                // name as if the grant covered it.
                return Err(RunnerError::configuration(format!(
                    "route {route_name} paid_pool_authorized names unknown target {name}"
                )));
            };
            if target.spend_tier == Some(SpendTierConfig::Free) {
                return Err(RunnerError::configuration(format!(
                    "route {route_name} declares paid_pool_authorized but candidate {name} \
                     declares spend_tier = \"free\"; a pool with cheaper capacity must keep \
                     free-first ordering and the free-exhaustion rule, so the grant is refused \
                     rather than allowed to spend past an untried free leg"
                )));
            }
        }
        Ok(true)
    }

    /// Resolves the declared terminal tiers to the configuration NAMES of their members.
    ///
    /// Separate from [`Self::validate_terminal_fallback`] because the two callers need
    /// different things from the same declaration, and conflating them was a defect: the
    /// validator answers in target IDS (what a `ModelId` means on the wire), while a lane is
    /// built by name, because `resolve_named_targets` keys on the `[targets.*]` name. Building
    /// the terminal lane from the ids made every declared terminal leg unresolvable -- the
    /// route failed to load with "references unknown target vendor/terminal-model".
    ///
    /// The validator still runs first and owns every refusal, so this function only has to
    /// answer the same question in the other vocabulary.
    /// Resolves the declared terminal legs to configuration *names*.
    ///
    /// `validate_terminal_fallback` answers in target ids because it also owns the refusals and
    /// the duplicate bookkeeping. A lane, however, is built from names: `AlgorithmSpec` carries
    /// configuration keys and `resolve_named_targets` looks them up directly. Handing ids to the
    /// lane builder therefore failed with "references unknown target vendor/terminal-model".
    fn terminal_tier_names(
        &self,
        route_name: &str,
        declaration: &TerminalFallback,
    ) -> RunnerResult<Vec<Vec<String>>> {
        let tiers = declaration.tiers();
        let mut resolved: Vec<Vec<String>> = Vec::with_capacity(tiers.len());
        for (index, tier) in tiers.iter().enumerate() {
            let names = tier.names();
            let mut tier_names = Vec::with_capacity(names.len());
            for name in names {
                if !self.targets.contains_key(name) {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} terminal_fallback tier {} names unknown target {name}",
                        index + 1
                    )));
                }
                tier_names.push(name.to_string());
            }
            resolved.push(tier_names);
        }
        Ok(resolved)
    }

    fn validate_terminal_fallback(
        &self,
        route_name: &str,
        config: &RouteConfig,
        declaration: &TerminalFallback,
    ) -> RunnerResult<Vec<Vec<ModelId>>> {
        let tiers = declaration.tiers();
        if tiers.is_empty() {
            return Err(RunnerError::configuration(format!(
                "route {route_name} declares terminal_fallback but names no target"
            )));
        }
        // A boundary policy is aligned with the tiers it governs. Declaring fewer policies than
        // tiers would silently leave the rest on the route policy, and declaring more would name
        // a boundary that does not exist; both are states an operator cannot read back, so both
        // are refused.
        if let Some(policies) = &config.terminal_policies
            && policies.len() != tiers.len()
        {
            return Err(RunnerError::configuration(format!(
                "route {route_name} declares {} terminal_policies for {} terminal tiers; a \
                 boundary policy must state one value per tier",
                policies.len(),
                tiers.len()
            )));
        }
        let candidates = config.callable_target_names();
        let mut resolved: Vec<Vec<ModelId>> = Vec::new();
        // Duplicates are refused across the whole declaration, not just inside one tier: a
        // target named twice would be tried twice under two different exhaustion claims, and the
        // second attempt would repeat a call the first one already made.
        let mut seen: Vec<ModelId> = Vec::new();
        for (index, tier) in tiers.iter().enumerate() {
            let names = tier.names();
            if names.is_empty() {
                return Err(RunnerError::configuration(format!(
                    "route {route_name} terminal_fallback tier {} names no target; an empty tier \
                     would escalate past a leg that was never consulted",
                    index + 1
                )));
            }
            let mut tier_ids: Vec<ModelId> = Vec::new();
            for name in names {
                let Some(target) = self.targets.get(name) else {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} terminal_fallback names unknown target {name}"
                    )));
                };
                if candidates.contains(&name) {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} terminal_fallback names {name}, which is also a \
                         candidate; a terminal leg must not be ranked with the primary pool, or \
                         it would serve whenever that pool was merely busy"
                    )));
                }
                if seen.contains(&target.id) {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} terminal_fallback names {name} more than once"
                    )));
                }
                seen.push(target.id.clone());
                tier_ids.push(target.id.clone());
            }
            resolved.push(tier_ids);
        }
        Ok(resolved)
    }

    fn resolve_lane_targets<'a>(
        &'a self,
        algorithm: &'a AlgorithmSpec,
        overrides: &TargetOverrides<'_>,
    ) -> RunnerResult<LaneTargets<'a>> {
        let decisions = algorithm.decision_target_names();
        callable_targets(algorithm)
            .into_iter()
            .filter(|name| !decisions.contains(name))
            .map(|name| {
                let bound = bound_target(name, overrides);
                let (resolved_name, config) =
                    self.targets.get_key_value(bound).ok_or_else(|| {
                        RunnerError::configuration(format!(
                            "route references unknown target {bound}"
                        ))
                    })?;
                Ok((
                    name,
                    ResolvedLlmTarget {
                        name: resolved_name.as_str(),
                        config,
                    },
                ))
            })
            .collect()
    }

    fn resolve_decision_targets<'a>(
        &'a self,
        route_name: &str,
        algorithm: &'a AlgorithmSpec,
        overrides: &TargetOverrides<'_>,
        clients: &'a BTreeMap<String, Arc<dyn RoutedDecisionClient>>,
    ) -> RunnerResult<LaneDecisions<'a>> {
        algorithm
            .decision_target_names()
            .into_iter()
            .map(|name| {
                let bound = bound_target(name, overrides);
                let target = self.decision_targets.get(bound).ok_or_else(|| {
                    RunnerError::configuration(format!(
                        "route {route_name} requires unknown decision target {bound}"
                    ))
                })?;
                let client = clients.get(&target.decision_client).ok_or_else(|| {
                    RunnerError::configuration(format!(
                        "decision target {bound} references unknown decision client {}",
                        target.decision_client
                    ))
                })?;
                Ok((
                    name,
                    ResolvedDecisionTarget {
                        model: &target.id,
                        client,
                    },
                ))
            })
            .collect()
    }

    /// `paid_pool_grant` conveys the route's spend authorization into this lane's router.
    ///
    /// It is a parameter rather than a field read because the declaration that supplies it
    /// differs by call site: a primary lane reads the route's own `paid_pool_authorized`, while
    /// a terminal tier is already inside a boundary the terminal policy authorized and states
    /// its own membership in `terminal_fallback`. Passing it explicitly keeps the two grants
    /// distinguishable at the point where each is decided.
    fn build_lane(
        &self,
        route_name: &str,
        route: &AlgorithmSpec,
        targets: &LaneTargets<'_>,
        decisions: &LaneDecisions<'_>,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
        built: Option<AlgorithmAndModels>,
        paid_pool_grant: bool,
    ) -> RunnerResult<(ExecutionLane, Option<CallerAuthKind>)> {
        let (algorithm, mut models) = if let Some(built) = built {
            built
        } else {
            build_resolved_algorithm(
                route_name,
                route,
                targets,
                decisions.iter().map(|(name, target)| (*name, target.model)),
            )?
        };
        let (route_clients, caller_auth) =
            self.build_route_clients(route_name, route, targets, decisions, clients)?;
        let route_clients = route_clients.with_pool_spend_authorization(paid_pool_grant);
        let anthropic_auxiliary_target =
            self.build_anthropic_auxiliary_target(route, targets, clients);
        let responses_auxiliary_target =
            self.build_responses_auxiliary_target(route, targets, clients);
        if self
            .routes
            .get(route_name)
            .is_some_and(|config| config.eligibility.is_some())
        {
            models = models.with_target_restriction();
        }
        Ok((
            ExecutionLane::new(
                algorithm,
                route_clients,
                anthropic_auxiliary_target,
                responses_auxiliary_target,
                models,
            ),
            caller_auth,
        ))
    }

    fn build_clients(
        &self,
        provider_api_keys: &mut Vec<String>,
        governor: &Arc<QuotaGovernor>,
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
    ) -> RunnerResult<BTreeMap<String, Arc<TranslatingLlmClient>>> {
        let mut models_by_client = self
            .llm_clients
            .keys()
            .map(|name| (name.clone(), Vec::new()))
            .collect::<BTreeMap<String, Vec<ModelConfig>>>();

        for (name, client_config) in &self.llm_clients {
            validate_value("llm client name", name)?;
            if client_config.responses_reasoning.is_some()
                && !matches!(client_config.format, ClientFormat::OpenAiResponses)
            {
                return Err(RunnerError::configuration(format!(
                    "llm client {name} responses_reasoning is only valid for openai_responses"
                )));
            }
            // A client can serve several targets with different budgets, so this first
            // construction is a shape check only: it carries no allowance and is discarded
            // immediately below. The per-target build further down is the one that binds
            // budgets, and it is the one whose backend serves traffic.
            let backend = build_backend(
                name,
                client_config,
                &BTreeMap::new(),
                &BTreeSet::new(),
                None,
                BackendBudgets::default(),
            )?;
            let (Backend::OpenAiChat(config)
            | Backend::OpenAiResponses(config)
            | Backend::Anthropic(config)) = backend;
            if let Some(key) = config.api_key {
                provider_api_keys.push(key);
            }
        }
        for (target_name, target) in &self.targets {
            let client_config = self.llm_clients.get(&target.llm_client).ok_or_else(|| {
                RunnerError::configuration(format!(
                    "target {target_name} references unknown llm client {}",
                    target.llm_client
                ))
            })?;
            let model_configs = models_by_client
                .get_mut(&target.llm_client)
                .ok_or_else(|| {
                    RunnerError::configuration("validated llm client was not initialized")
                })?;
            if let Some(effort) = &target.reasoning_effort {
                if effort.trim().is_empty() {
                    return Err(RunnerError::configuration(format!(
                        "target {target_name} reasoning_effort must not be empty"
                    )));
                }
                // Anthropic rejects any other value with a 400 on every request.
                if matches!(client_config.format, ClientFormat::AnthropicMessages)
                    && !ANTHROPIC_EFFORTS.contains(&effort.as_str())
                {
                    return Err(RunnerError::configuration(format!(
                        "target {target_name} reasoning_effort {effort:?} is not an anthropic_messages effort; use one of {}",
                        ANTHROPIC_EFFORTS.join(", ")
                    )));
                }
            }
            model_configs.push(
                ModelConfig::new(
                    target_name.as_str(),
                    build_backend(
                        &target.llm_client,
                        client_config,
                        &target.extra_body,
                        &target.omit_body_fields,
                        target.reasoning_effort.clone(),
                        // Resolved from configuration for THIS target: a spent daily
                        // counter refuses here, before anything reaches the provider.
                        BackendBudgets {
                            allowance: self.target_allowance(target_name, allowances).cloned(),
                            pacing: self.target_pacing(target, governor),
                            cooldown_group: self.target_cooldown_group(target_name)
                                .map(ToString::to_string),
                        },
                    )?,
                    None,
                )
                .with_responses_reasoning(client_config.responses_reasoning.unwrap_or_default())
                .with_provider_model(target.id.clone()),
            );
        }

        let mut clients = BTreeMap::new();
        for (name, model_configs) in models_by_client {
            let mut client = TranslatingLlmClient::new(&model_configs)
                .map_err(|error| RunnerError::configuration(error.to_string()))?;
            if !self.llm_clients[&name].fallback_on_rate_limit {
                client = client.without_rate_limit_cooldown();
            }
            clients.insert(name, Arc::new(client));
        }
        Ok(clients)
    }

    /// The quota group (provider project) a target's budgets belong to.
    ///
    /// Target declaration first, then the client's default, then the client name. The
    /// group is the provider's billing identity, so two clients that bill one project must
    /// state the same group; keying on the client name would hand that project two budgets.
    fn allowance_group(&self, target: &TargetConfig) -> String {
        target
            .quota_group
            .clone()
            .or_else(|| {
                self.llm_clients
                    .get(&target.llm_client)
                    .and_then(|client| client.quota_group.clone())
            })
            .unwrap_or_else(|| target.llm_client.clone())
    }

    /// Whether a target's daily counter covers the whole credential or one model.
    fn quota_scope(&self, target: &TargetConfig) -> QuotaScopeConfig {
        target
            .quota_scope
            .or_else(|| {
                self.llm_clients
                    .get(&target.llm_client)
                    .and_then(|client| client.quota_scope)
            })
            .unwrap_or_default()
    }

    /// The boundary at which this target's provider day rolls over.
    fn quota_reset(&self, target: &TargetConfig) -> QuotaResetConfig {
        target
            .quota_reset
            .or_else(|| {
                self.llm_clients
                    .get(&target.llm_client)
                    .and_then(|client| client.quota_reset)
            })
            .unwrap_or_default()
    }

    /// The counter identity for a target: `(group, physical model)`.
    ///
    /// An account-scoped counter uses the shared sentinel model so every target in the
    /// group resolves to one ledger; a model-scoped one uses the target's own id.
    fn allowance_key(&self, target: &TargetConfig, group: &str) -> (String, ModelId) {
        let counter_model = match self.quota_scope(target) {
            QuotaScopeConfig::Account => ModelId::from(switchyard_llm_client::ACCOUNT_SCOPE_MODEL),
            QuotaScopeConfig::Model => target.id.clone(),
        };
        (group.to_owned(), counter_model)
    }

    /// The daily allowance this target draws on, if any.
    fn target_allowance<'a>(
        &self,
        target_name: &str,
        allowances: &'a HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
    ) -> Option<&'a Arc<DailyRequestAllowance>> {
        let target = self.targets.get(target_name)?;
        let group = self.allowance_group(target);
        allowances.get(&self.allowance_key(target, &group))
    }

    /// The per-minute pacing budget this target draws on, if any.
    ///
    /// Built from a shared governor keyed on the provider's own identity - quota group plus
    /// physical model - not on the target name or route alias, because that is what the
    /// provider counts. Three aliases for one model must not each be handed the same minute.
    fn target_pacing(
        &self,
        target: &TargetConfig,
        governor: &Arc<QuotaGovernor>,
    ) -> Option<Arc<PacedQuota>> {
        let limits = WindowLimits {
            requests_per_minute: target.requests_per_minute,
            input_tokens_per_minute: target.input_tokens_per_minute,
        };
        if limits.is_unlimited() {
            return None;
        }
        let group = self.allowance_group(target);
        Some(Arc::new(PacedQuota::new(
            Arc::clone(governor),
            GovernorKey::new(group, target.id.clone(), "generate"),
            limits,
            self.admission_margin(target),
        )))
    }

    // ------------------------------------------------ decision-target budget resolution
    //
    // A judge or typed-Decision call is a provider request against the same account the LLM
    // path draws on, so it must be counted from the same ledger. These resolvers mirror the
    // LLM ones rather than introducing a second counting scheme: `build_allowances` creates
    // one `Arc<DailyRequestAllowance>` per (quota group, counter model) and both target kinds
    // look their handle up through the *same* map, so a decision target sharing a group and
    // counter model with an LLM target shares its counter rather than getting a second one.

    /// The quota group a decision target's budgets belong to.
    fn decision_allowance_group(&self, target: &DecisionTargetConfig) -> String {
        target
            .quota_group
            .clone()
            .or_else(|| {
                self.decision_clients
                    .get(&target.decision_client)
                    .and_then(|client| client.quota_group.clone())
            })
            .unwrap_or_else(|| target.decision_client.clone())
    }

    /// Whether a decision target's daily counter covers the whole credential or one model.
    fn decision_quota_scope(&self, target: &DecisionTargetConfig) -> QuotaScopeConfig {
        target
            .quota_scope
            .or_else(|| {
                self.decision_clients
                    .get(&target.decision_client)
                    .and_then(|client| client.quota_scope)
            })
            .unwrap_or_default()
    }

    /// The day boundary a decision target's counter uses.
    fn decision_quota_reset(&self, target: &DecisionTargetConfig) -> QuotaResetConfig {
        target
            .quota_reset
            .or_else(|| {
                self.decision_clients
                    .get(&target.decision_client)
                    .and_then(|client| client.quota_reset)
            })
            .unwrap_or_default()
    }

    /// The map key a decision target's daily counter is filed under.
    fn decision_allowance_key(&self, target: &DecisionTargetConfig, group: &str) -> (String, ModelId) {
        let counter_model = match self.decision_quota_scope(target) {
            QuotaScopeConfig::Account => ModelId::from(switchyard_llm_client::ACCOUNT_SCOPE_MODEL),
            QuotaScopeConfig::Model => target.id.clone(),
        };
        (group.to_owned(), counter_model)
    }

    /// The shared daily allowance a decision target draws on, when one exists.
    ///
    /// Reads the **same** `allowances` map `build_allowances` produced for the LLM path, so a
    /// decision target that declares a limit on a group/model already counted by an LLM
    /// target joins that counter instead of creating an unaccounted second ledger.
    fn decision_target_allowance<'a>(
        &self,
        target: &DecisionTargetConfig,
        allowances: &'a HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
    ) -> Option<Arc<DailyRequestAllowance>> {
        let group = self.decision_allowance_group(target);
        allowances.get(&self.decision_allowance_key(target, &group)).cloned()
    }

    /// The shared per-minute budget a decision target draws on, when one is declared.
    fn decision_target_pacing(
        &self,
        target: &DecisionTargetConfig,
        governor: &Arc<QuotaGovernor>,
    ) -> Option<Arc<PacedQuota>> {
        let limits = WindowLimits {
            requests_per_minute: None,
            input_tokens_per_minute: target.input_tokens_per_minute,
        };
        if limits.is_unlimited() {
            return None;
        }
        let group = self.decision_allowance_group(target);
        Some(Arc::new(PacedQuota::new(
            Arc::clone(governor),
            GovernorKey::new(group, target.id.clone(), "decision"),
            limits,
            target
                .admission_margin_permille
                .and_then(AdmissionMargin::from_permille)
                .unwrap_or(AdmissionMargin::NONE),
        )))
    }

    /// Build the budget one decision target is admitted against.
    fn decision_budget(
        &self,
        target: &DecisionTargetConfig,
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
        governor: &Arc<QuotaGovernor>,
    ) -> DecisionBudget {
        DecisionBudget {
            allowance: self.decision_target_allowance(target, allowances),
            pacing: self.decision_target_pacing(target, governor),
        }
    }

    /// The configured admission pad, or no pad when the target declares none.
    fn admission_margin(&self, target: &TargetConfig) -> AdmissionMargin {
        target
            .admission_margin_permille
            .and_then(AdmissionMargin::from_permille)
            .unwrap_or(AdmissionMargin::NONE)
    }

    /// Reject minute-window declarations that cannot be honoured.
    ///
    /// Checked at load rather than at send, because a request larger than a whole minute's
    /// input budget can never be admitted: discovering that at the dispatch path would spend
    /// eligibility on a 429 that was predictable.
    fn validate_minute_windows(
        &self,
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
    ) -> RunnerResult<()> {
        let _ = allowances;
        let mut windows: HashMap<(String, ModelId), (u64, u64, &str)> = HashMap::new();
        for (target_name, target) in &self.targets {
            if target.requests_per_minute.is_none() && target.input_tokens_per_minute.is_none() {
                continue;
            }
            if target.requests_per_minute == Some(0) || target.input_tokens_per_minute == Some(0) {
                return Err(RunnerError::configuration(format!(
                    "target {target_name} declares a zero per-minute limit; omit the field to \
                     leave that axis unlimited"
                )));
            }
            if let Some(percent) = target.admission_margin_permille {
                if percent < 1_000 {
                    return Err(RunnerError::configuration(format!(
                        "target {target_name} admission_margin_permille {percent} is below \
                         1000; a pad that reserves less than the estimate is an under-count \
                         by construction"
                    )));
                }
            }
            // The per-request ceiling a target's minute budget is judged against is the
            // route's advertised window, and this loop runs on the deployment that holds
            // every route, so the comparison is made where each route is validated.
            let group = self.allowance_group(target);
            let key = self.allowance_key(target, &group);
            let rpm = target.requests_per_minute.unwrap_or(0);
            let tpm = target.input_tokens_per_minute.unwrap_or(0);
            match windows.entry(key) {
                std::collections::hash_map::Entry::Occupied(existing) => {
                    let (first_rpm, first_tpm, first_name) = *existing.get();
                    if first_rpm != rpm || first_tpm != tpm {
                        return Err(RunnerError::configuration(format!(
                            "targets {first_name} and {target_name} draw on the same minute \
                             window in quota group {group} but declare different limits \
                             ({first_rpm}/{first_tpm} and {rpm}/{tpm}); one window serves them \
                             all, so state it once"
                        )));
                    }
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert((rpm, tpm, target_name.as_str()));
                }
            }
        }
        Ok(())
    }

    /// The economic tier this target declares, or `Unknown` when it declares none.
    ///
    /// `Unknown` is never treated as free. That is the whole reason the declaration is
    /// three-valued: an omitted tariff must not make a metered target eligible for a
    /// free-first route.
    fn spend_tier(&self, target: &TargetConfig) -> SpendTier {
        target
            .spend_tier
            .map_or(SpendTier::Unknown, SpendTierConfig::as_llm_client)
    }

    /// One daily allowance per (quota group, counter model) that declares a limit.
    ///
    /// Two targets that draw on the same counter share one ledger entry, because the
    /// provider grants one budget. They must also state the same limit: one counter cannot
    /// serve two different budgets, and silently picking one would let the deployment
    /// advertise a number it does not enforce.
    fn build_allowances(
        &self,
    ) -> RunnerResult<HashMap<(String, ModelId), Arc<DailyRequestAllowance>>> {
        let mut builder = AllowanceBuilder::new(self.quota.as_ref());
        for (target_name, target) in &self.targets {
            let Some(limit) = target.daily_request_limit else {
                continue;
            };
            builder.add(
                target_name,
                "target",
                limit,
                self.allowance_group(target),
                self.allowance_key(target, &self.allowance_group(target)),
                self.quota_scope(target),
                self.quota_reset(target),
                &target.id,
            )?;
        }
        // Decision targets draw on the same ledger. A judge or typed-Decision target that
        // declares a limit on a (quota group, counter model) already counted by a generation
        // target therefore joins that counter rather than acquiring a second, unaccounted one.
        for (target_name, target) in &self.decision_targets {
            let Some(limit) = target.daily_request_limit else {
                continue;
            };
            builder.add(
                target_name,
                "decision target",
                limit,
                self.decision_allowance_group(target),
                self.decision_allowance_key(target, &self.decision_allowance_group(target)),
                self.decision_quota_scope(target),
                self.decision_quota_reset(target),
                &target.id,
            )?;
        }
        Ok(builder.finish())
    }

    /// The declared spend tier of every target, for the router's economic gate.
    ///
    /// Keyed by the target **name**, not by the provider model. This is the namespace the
    /// dispatch loop actually uses: `build_route_clients` inserts each client as
    /// `ModelId::from(target.name)` and `RuntimeModels::selected_model_ids` therefore carries
    /// target names, while the provider identity lives separately under `provider_models` and
    /// is consulted only for telemetry. Keying this map on `target.id` reads as the more
    /// natural choice and is silently wrong: every lookup would miss, every candidate would
    /// resolve to `SpendTier::Unknown`, and the gate would fail closed on every paid leg —
    /// turning an economic filter into a total outage of free-to-paid escalation, with no
    /// error and no log line to say so. Two targets may also share one provider model id, so
    /// a provider-keyed map would lose whichever came last.
    fn spend_tiers(&self) -> HashMap<ModelId, SpendTier> {
        self.targets
            .iter()
            .map(|(name, target)| (ModelId::from(name.clone()), self.spend_tier(target)))
            .collect()
    }

    /// The cooldown group a target joins, when one is declared.
    fn target_cooldown_group(&self, target_name: &str) -> Option<&str> {
        let target = self.targets.get(target_name)?;
        target.cooldown_group.as_deref()
    }

    /// Builds one decision client per configured **decision client**, carrying every target
    /// that names it.
    ///
    /// Keyed by client name, because that is what `resolve_decision_targets` looks up when a
    /// route binds a judge or typed-Decision target, and what the deployment's own validation
    /// already checks. One client may serve several targets that route to different provider
    /// models, so the counters cannot live on the client directly: they live in a
    /// [`DecisionBudgets`] map the dispatch resolves by the request's model. That keeps the
    /// resolver's keying intact while giving each target its own ledger.
    ///
    /// The allowances and governor passed here are the same ones the LLM path uses, so a
    /// judge target that shares a (quota group, counter model) with a generation target is
    /// admitted against that shared counter rather than an unaccounted second ledger.
    fn build_decision_clients(
        &self,
        provider_api_keys: &mut Vec<String>,
        allowances: &HashMap<(String, ModelId), Arc<DailyRequestAllowance>>,
        governor: &Arc<QuotaGovernor>,
    ) -> RunnerResult<BTreeMap<String, Arc<dyn RoutedDecisionClient>>> {
        // Which declared targets each client serves. Keyed by client name because that is what
        // `resolve_decision_targets` looks a decision target up by.
        let mut by_client: BTreeMap<&str, Vec<(&str, &DecisionTargetConfig)>> = BTreeMap::new();
        for (name, target) in &self.decision_targets {
            validate_value("decision target name", name)?;
            by_client
                .entry(target.decision_client.as_str())
                .or_default()
                .push((name.as_str(), target));
        }
        let mut built = BTreeMap::new();
        // Every *configured* client is built, not only the ones a target currently names.
        // A declared client whose credential is missing has to fail at load even if no route
        // uses it yet: discovering that on the first judge call would turn a configuration
        // error into a production incident. It carries no targets, so it enforces no budget.
        for (client_name, config) in &self.decision_clients {
            let targets = by_client
                .get(client_name.as_str())
                .map(Vec::as_slice)
                .unwrap_or_default();
            // Resolve every target's budget first, so a declared limit with no counter behind
            // it is refused at load rather than discovered as a bill.
            let mut budgets = Vec::with_capacity(targets.len());
            // `copied()` because the entries are a pair of shared references; without it each
            // binding would arrive as a reference-to-a-reference and every field read below
            // would depend on auto-deref to be correct.
            for (name, target) in targets.iter().copied() {
                let budget = self.decision_budget(target, allowances, governor);
                if target.daily_request_limit.is_some() && budget.allowance.is_none() {
                    return Err(RunnerError::configuration(format!(
                        "decision target {name} declares daily_request_limit but no daily \
                         counter could be attached to quota group {}; a declared budget that \
                         could not be attached would dispatch unmetered, so this deployment is \
                         refused",
                        self.decision_allowance_group(target)
                    )));
                }
                budgets.push((target.id.clone(), budget));
            }
            // Two targets on one client that route to the same provider model must share one
            // ledger: the call path resolves by model, so it cannot tell them apart.
            let budgets = DecisionBudgets::from_targets(budgets)
                .map_err(|error| RunnerError::configuration(error.to_string()))?;
            let DecisionClientConfig {
                format,
                endpoint,
                api_key_env,
                timeout_ms,
                ..
            } = config;
            if *timeout_ms == 0 {
                return Err(RunnerError::configuration(format!(
                    "decision client {client_name} timeout_ms must be at least 1"
                )));
            }
            let api_key = read_api_key(&format!("decision client {client_name}"), api_key_env)?;
            let timeout = Duration::from_millis(*timeout_ms);
            let client = match format {
                DecisionFormat::SystemOne => SystemOneClient::new(
                    endpoint.0.clone(),
                    api_key.clone(),
                    timeout,
                    budgets,
                )
                .map(|client| Arc::new(client) as Arc<dyn RoutedDecisionClient>),
                DecisionFormat::OpenaiDecisions => OpenAiDecisionClient::new(
                    endpoint.0.clone(),
                    api_key.clone(),
                    timeout,
                    budgets,
                )
                .map(|client| Arc::new(client) as Arc<dyn RoutedDecisionClient>),
            }
            .map_err(|error| RunnerError::configuration(error.to_string()))?;
            provider_api_keys.push(api_key);
            built.insert(client_name.to_owned(), client);
        }
        Ok(built)
    }

    /// Algorithms route on LLM target names, so targets that share a provider model keep
    /// their own settings. The LLM client sends each target's `id` upstream. Decision targets
    /// route on their `id`, which the decision client sends as is.
    fn build_targets(&self) -> BTreeMap<String, ModelId> {
        self.targets
            .keys()
            .map(|name| (name.clone(), ModelId::from(name.as_str())))
            .chain(
                self.decision_targets
                    .iter()
                    .map(|(name, config)| (name.clone(), config.id.clone())),
            )
            .collect()
    }

    /// Builds the client router for one route. The second value is the caller credential family
    /// that the route's forwarding clients need, or `None` when no client forwards the caller's
    /// credential. A request through the other family's APIs fails before any upstream call.
    fn build_route_clients(
        &self,
        route_name: &str,
        route: &AlgorithmSpec,
        targets: &LaneTargets<'_>,
        decisions: &LaneDecisions<'_>,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
    ) -> RunnerResult<(ClientRouter, Option<CallerAuthKind>)> {
        let TargetPromptPolicy {
            prompts,
            routing_answer_target,
        } = self.build_route_target_prompts(route_name, route, targets)?;
        let mut by_model = HashMap::new();
        let mut caller_auth = None;
        let mut has_mixed_families = false;
        let mut forwarding_origins = BTreeSet::new();
        let mut decisions_by_model = HashMap::new();
        for name in route.callable_target_names() {
            if let Some(target) = decisions.get(name) {
                if let Some(previous) =
                    decisions_by_model.insert(target.model.clone(), Arc::clone(target.client))
                    && !Arc::ptr_eq(&previous, target.client)
                {
                    return Err(RunnerError::configuration(format!(
                        "route {route_name} maps decision model {} to different clients",
                        target.model
                    )));
                }
                continue;
            }
            let target = targets.get(name).ok_or_else(|| {
                RunnerError::configuration(format!("route references unknown target {name}"))
            })?;
            let client = clients.get(&target.config.llm_client).ok_or_else(|| {
                RunnerError::configuration(format!("target {name} has no constructed llm client"))
            })?;
            let client_config =
                self.llm_clients
                    .get(&target.config.llm_client)
                    .ok_or_else(|| {
                        RunnerError::configuration(format!(
                            "target {name} references unknown llm client {}",
                            target.config.llm_client
                        ))
                    })?;
            if client_config.forward_auth {
                let target_auth = client_config.format.caller_auth_kind();
                has_mixed_families |= caller_auth.is_some_and(|kind| kind != target_auth);
                caller_auth = Some(target_auth);
                forwarding_origins.insert(client_config.base_url.0.origin().ascii_serialization());
            }
            let client: Arc<dyn RoutedLlmClient> = client.clone();
            by_model.insert(ModelId::from(target.name), client);
        }
        // Only forwarding clients count: an api_key_env client sends the server's own key.
        // Forwarding clients must share one credential family unless they all use the same
        // scheme, host, and port, such as one LLM gateway that accepts the caller's gateway key
        // on every endpoint. Such a route serves Chat Completions and Responses callers because
        // Anthropic clients forward the caller's `authorization` header unchanged.
        if has_mixed_families {
            if forwarding_origins.len() > 1 {
                let origins = Vec::from_iter(forwarding_origins).join(", ");
                return Err(RunnerError::configuration(format!(
                    "route {route_name} cannot forward both Anthropic and OpenAI caller credentials to different origins ({origins}); point all of its forwarding clients at one origin (same scheme, host, and port), such as an LLM gateway, or set api_key_env instead of forward_auth on one provider's clients"
                )));
            }
            caller_auth = Some(CallerAuthKind::OpenAi);
        }
        let completion_targets = route
            .routing_target_names()
            .into_iter()
            .map(|name| ModelId::from(targets[name].name))
            .collect::<Vec<_>>();
        let router = ClientRouter::new_with_decision_clients(
            by_model,
            decisions_by_model,
            prompts,
            routing_answer_target,
            &completion_targets,
        )
        .without_rate_limit_fallback(
            route
                .routing_target_names()
                .into_iter()
                .filter_map(|name| {
                    let target = &targets[name];
                    (!self.llm_clients[&target.config.llm_client].fallback_on_rate_limit)
                        .then(|| ModelId::from(target.name))
                })
                .collect(),
        )
        // Declared spend tiers, so the router's economic gate can refuse a paid
        // transition that free capacity never authorized.
        .with_spend_tiers(self.spend_tiers());
        Ok((router, caller_auth))
    }

    /// Builds the effective prompt policy for this route's completion targets.
    fn build_route_target_prompts(
        &self,
        route_name: &str,
        route: &AlgorithmSpec,
        targets: &LaneTargets<'_>,
    ) -> RunnerResult<TargetPromptPolicy> {
        let mut prompts = HashMap::new();
        for name in route.routing_target_names() {
            let target = targets.get(name).ok_or_else(|| {
                RunnerError::configuration(format!("route references unknown target {name}"))
            })?;
            if let Some(prompt) = &target.config.system_prompt {
                prompts.insert(ModelId::from(target.name), prompt.clone());
            }
        }
        let mut policy = TargetPromptPolicy {
            prompts,
            routing_answer_target: None,
        };
        let Some((response_name, dependency_name)) = route.routing_response_and_dependency() else {
            return Ok(policy);
        };
        let response = &targets[response_name];
        if !policy.prompts.contains_key(response.name) {
            return Ok(policy);
        }
        if std::iter::once(dependency_name)
            .chain(route.judge_target_names())
            .any(|name| {
                targets
                    .get(name)
                    .is_some_and(|dependency| dependency.name == response.name)
            })
        {
            return Err(RunnerError::configuration(format!(
                "route {route_name} cannot apply system_prompt to target {response_name}: it is also the routing-only target"
            )));
        }
        policy.routing_answer_target = Some(ModelId::from(response.name));
        Ok(policy)
    }

    fn fallback_base_url(&self) -> RunnerResult<Option<String>> {
        let Some(name) = &self.fallback_client else {
            return Ok(None);
        };
        let config = self.llm_clients.get(name).ok_or_else(|| {
            RunnerError::configuration(format!(
                "fallback_client references unknown llm client {name}"
            ))
        })?;
        Ok(Some(config.base_url.as_str().to_string()))
    }

    fn build_model_properties_probe(
        &self,
        efficient_target_name: &str,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
    ) -> Option<ModelPropertiesProbe> {
        let efficient_target = self.targets.get(efficient_target_name)?;
        let client_config = self.llm_clients.get(&efficient_target.llm_client)?;
        if !matches!(
            client_config.context_discovery,
            Some(ContextDiscovery::LlamaCpp)
        ) {
            return None;
        }
        let client = clients.get(&efficient_target.llm_client)?;
        Some(ModelPropertiesProbe {
            model: ModelId::from(efficient_target_name),
            format: client_config.format.wire_format(),
            client: Arc::clone(client),
        })
    }

    fn build_anthropic_auxiliary_target(
        &self,
        route: &AlgorithmSpec,
        targets: &LaneTargets<'_>,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
    ) -> Option<AuxiliaryTarget> {
        route
            .routing_target_names()
            .into_iter()
            .enumerate()
            .filter_map(|(index, name)| {
                let config = targets.get(name)?;
                let target = self.build_auxiliary_target(
                    config.name,
                    config.config,
                    clients,
                    AuxiliaryOperation::AnthropicCountTokens,
                )?;
                Some((
                    count_tokens_priority(config.name, &config.config.id),
                    index,
                    target,
                ))
            })
            .min_by_key(|(priority, index, _)| (*priority, *index))
            .map(|(_, _, target)| target)
    }

    fn build_responses_auxiliary_target(
        &self,
        route: &AlgorithmSpec,
        targets: &LaneTargets<'_>,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
    ) -> Option<AuxiliaryTarget> {
        route.routing_target_names().into_iter().find_map(|name| {
            let target = targets.get(name)?;
            self.build_auxiliary_target(
                target.name,
                target.config,
                clients,
                AuxiliaryOperation::ResponsesInputTokens,
            )
        })
    }

    fn build_auxiliary_target(
        &self,
        name: &str,
        target: &TargetConfig,
        clients: &BTreeMap<String, Arc<TranslatingLlmClient>>,
        operation: AuxiliaryOperation,
    ) -> Option<AuxiliaryTarget> {
        let client = clients.get(&target.llm_client)?;
        let model = ModelId::from(name);
        client
            .supports_auxiliary(&model, operation)
            .then(|| AuxiliaryTarget {
                model,
                client: client.clone(),
            })
    }
}

/// Values Anthropic accepts for `output_config.effort`.
const ANTHROPIC_EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

fn count_tokens_priority(target_name: &str, model_id: &ModelId) -> usize {
    let target_name = target_name.to_ascii_lowercase();
    let model_id = model_id.to_ascii_lowercase();
    ["opus", "sonnet", "haiku"]
        .iter()
        .position(|hint| target_name.contains(hint) || model_id.contains(hint))
        .unwrap_or(3)
}

/// A client endpoint, parsed when the config loads rather than checked afterwards.
///
/// Holding a `HttpBaseUrl` is proof the value is an absolute HTTP(S) URL, so no
/// later stage has to re-check it or can forget to.
#[derive(Clone, Debug)]
struct HttpBaseUrl(reqwest::Url);

impl HttpBaseUrl {
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl<'de> Deserialize<'de> for HttpBaseUrl {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        let url = reqwest::Url::parse(raw.trim()).map_err(|error| {
            serde::de::Error::custom(format!("base_url must be an absolute HTTP(S) URL: {error}"))
        })?;
        if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
            return Err(serde::de::Error::custom(
                "base_url must be an absolute HTTP(S) URL",
            ));
        }
        Ok(Self(url))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LlmClientConfig {
    format: ClientFormat,
    base_url: HttpBaseUrl,
    /// Opt-in context discovery for VGR's efficient target. Unset disables discovery.
    context_discovery: Option<ContextDiscovery>,
    api_key_env: Option<String>,
    #[serde(default)]
    forward_auth: bool,
    #[serde(default)]
    extra_headers: BTreeMap<String, String>,
    #[serde(default = "default_max_retries")]
    max_retries: u32,
    #[serde(default = "default_fallback_on_rate_limit")]
    fallback_on_rate_limit: bool,
    /// Cooldown after an exhausted transient completion failure. Defaults to 5 seconds; zero disables it.
    #[serde(default = "default_failure_cooldown_ms")]
    failure_cooldown_ms: u64,
    /// Deadline in milliseconds for all attempts and the complete response. Unset is unbounded.
    timeout_ms: Option<u64>,
    responses_reasoning: Option<ResponsesReasoningPolicy>,
    /// Default quota group for targets on this client; a target may override.
    #[serde(default)]
    quota_group: Option<String>,
    /// Default quota scope for targets on this client; a target may override.
    #[serde(default)]
    quota_scope: Option<QuotaScopeConfig>,
    /// Default day boundary for this client's budgets; a target may override.
    #[serde(default)]
    quota_reset: Option<QuotaResetConfig>,
    /// The documented stand-in this wire accepts for a replayed tool call's signature.
    ///
    /// Set only where the provider validates continuation state on a replayed function call
    /// and documents a literal substitute. Google's OpenAI-compatibility surface returns its
    /// `thought_signature` in `tool_calls[].extra_content` and refuses a replay without it;
    /// declaring this makes Switchyard able to continue a multi-turn tool conversation there.
    ///
    /// A client that omits it sends no continuation state, so targets on it must keep
    /// `tool_call_replay` off — a `true` there would promise a replay the wire cannot send.
    #[serde(default)]
    tool_signature_placeholder: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ContextDiscovery {
    LlamaCpp,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionClientConfig {
    format: DecisionFormat,
    endpoint: HttpBaseUrl,
    api_key_env: String,
    timeout_ms: u64,
    /// The quota group every target on this client joins unless it states its own.
    #[serde(default)]
    quota_group: Option<String>,
    /// The counter scope every target on this client takes unless it states its own.
    #[serde(default)]
    quota_scope: Option<QuotaScopeConfig>,
    /// The day boundary every target on this client takes unless it states its own.
    #[serde(default)]
    quota_reset: Option<QuotaResetConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DecisionFormat {
    SystemOne,
    OpenaiDecisions,
}

/// One explicitly ordered decision lane.
///
/// Candidate order is a routing decision, so it is stated rather than inferred. An ordered
/// list that merely happened to be sorted by name would make a deployment's behaviour depend
/// on target spelling.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DecisionLaneConfig {
    /// Decision targets in preference order. Each must be a decision target, appear once,
    /// and exist.
    pub(crate) targets: Vec<String>,
    /// When set, this lane serves only requests of these question kinds. Different kinds can
    /// genuinely have different best orders, so the split is per type rather than one ranking
    /// applied to everything.
    #[serde(default)]
    pub(crate) types: Vec<decision_transport::QuestionKind>,
}

/// A decision lane composed of child POLICY lanes.
///
/// Children are lane names, not targets. Each child keeps its own question-kind eligibility
/// and failure policy in process, and the parent adds selection between them. Keeping the
/// reference rather than flattening it is what lets a family stay independently addressable
/// and its policy stay single-sourced.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DecisionLaneCompositionConfig {
    /// Child decision lane names in preference order.
    pub(crate) children: Vec<String>,
    /// How this lane selects between its children.
    ///
    /// Absent means [`decision_executor::LaneSelection::Ordered`], the historic behaviour, so
    /// a manifest that does not name a policy keeps its meaning. The policy is stated here
    /// rather than inferred from the lane's name: renaming a lane must not change how it
    /// routes.
    #[serde(default)]
    pub(crate) selection: decision_executor::LaneSelection,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionTargetConfig {
    #[serde(default)]
    labels: BTreeSet<String>,
    id: ModelId,
    decision_client: String,
    /// Requests this decision target may make per provider day, when the provider caps them.
    ///
    /// Declared here for the same reason an LLM target declares it: a routing-time judge call
    /// is a provider request that spends the same account's allowance, and a budget the
    /// deployment cannot state is a budget it cannot enforce. Before this field existed a
    /// decision target could not declare a limit at all, so threading a counter into the
    /// decision clients would have metered nothing while looking wired.
    #[serde(default)]
    daily_request_limit: Option<u64>,
    /// The quota group (provider project) this target's budgets belong to.
    ///
    /// Defaults to the decision client name, then the client's declared group, matching the
    /// LLM path, because the group is the provider's billing identity rather than a target
    /// label.
    #[serde(default)]
    quota_group: Option<String>,
    /// Whether this target's daily counter covers the whole credential or one model.
    #[serde(default)]
    quota_scope: Option<QuotaScopeConfig>,
    /// The boundary at which this provider's day rolls over.
    #[serde(default)]
    quota_reset: Option<QuotaResetConfig>,
    /// The per-request input ceiling and minute budget this target draws on, when declared.
    ///
    /// A judge call carries a question set rather than a chat transcript, but the provider
    /// counts its tokens against the same minute window, so the same governor serves both.
    #[serde(default)]
    input_tokens_per_minute: Option<u64>,
    /// How much larger than its pre-dispatch estimate a decision request is assumed to be.
    #[serde(default)]
    admission_margin_permille: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetConfig {
    #[serde(default)]
    labels: BTreeSet<String>,
    id: ModelId,
    llm_client: String,
    /// Whether this endpoint accepts image input.
    ///
    /// Per **target**, not per route, and that distinction is load-bearing. A route's flag is
    /// the promise its pool makes; a target's flag is the fact about one endpoint. A mixed
    /// pool (a free lane holding both text-only and vision models) is admitted by the route
    /// flag and must still not receive an image on the text-only member, so the candidate
    /// filter reads this declaration rather than the route's.
    ///
    /// Absent is *characterised as unknown*, which permits a text request and refuses media:
    /// a target that never stated it reads images is not one to send an image to.
    #[serde(default)]
    vision: Option<bool>,
    /// Whether this endpoint accepts tool definitions and calls.
    ///
    /// Declared per target as well as per route, and for the same reason as the media flags:
    /// a pool can mix a tool-calling model with one that has none, and the route's flag is
    /// the OR over its members. Absent states nothing, which permits a target that never
    /// declared it — the historical reading, and the one every target written before this
    /// field relies on.
    #[serde(default)]
    tool_calling: Option<bool>,
    /// Whether this endpoint accepts video input.
    ///
    /// Absent is a REFUSAL, unlike every other modality here. Video is the one medium where
    /// silence must not be read as permission: no target carried video before the field
    /// existed, so an undeclared target is one that has not been shown to read it.
    #[serde(default)]
    video: Option<bool>,
    /// Which carriers this endpoint accepts video through, when `video = true`.
    ///
    /// Absent on a video-capable target means both, which is what a deployment written
    /// before carriers existed intends.
    #[serde(default)]
    video_carrier: Option<MediaCarrier>,
    /// Which carriers this endpoint accepts images through, when `vision = true`.
    #[serde(default)]
    image_carrier: Option<MediaCarrier>,
    /// Whether this endpoint can accept a request that REPLAYS an earlier tool call.
    ///
    /// A wire fact, not a route promise. Google's OpenAI-compatibility surface requires a
    /// provider-issued signature on a replayed call; the *client* declaring the documented
    /// placeholder changes that answer, so a target on that client may then state `true`.
    /// `false` skips the target for any request carrying tool lineage, while its
    /// definitional call stays eligible because offering tools needs no signature.
    #[serde(default)]
    tool_call_replay: Option<bool>,
    #[serde(default)]
    extra_body: BTreeMap<String, Value>,
    /// Top-level request fields dropped from the outbound body before `extra_body` is merged.
    /// For providers that reject an otherwise standard field.
    #[serde(default)]
    omit_body_fields: BTreeSet<String>,
    system_prompt: Option<String>,
    /// Reasoning effort forced on every request to this target, replacing the caller's value.
    reasoning_effort: Option<String>,
    /// Requests this target may make per provider day, when the provider caps them.
    ///
    /// Stated on the target rather than the client because the cap is per model within one
    /// project: two targets on one credential routinely have different daily budgets. A
    /// declared limit must be accompanied by a `[quota]` state directory; a spent allowance
    /// removes the target from consideration and the route advances.
    #[serde(default)]
    daily_request_limit: Option<u64>,
    /// Requests permitted in any rolling minute, when the provider publishes a window.
    #[serde(default)]
    requests_per_minute: Option<u64>,
    /// Input tokens permitted in any rolling minute, when the provider publishes a window.
    #[serde(default)]
    input_tokens_per_minute: Option<u64>,
    /// How much larger than its pre-dispatch estimate a request is assumed to be, in
    /// thousandths, when reserved against `input_tokens_per_minute`.
    #[serde(default)]
    admission_margin_permille: Option<u32>,
    /// The deployment's own statement about what a request here costs.
    ///
    /// Three states, because two would be a lie: `free` draws on a free allowance,
    /// `paid` is billed, and absent is unknown - which is never treated as free. A paid
    /// leg becomes reachable only after free capacity is positively exhausted.
    #[serde(default)]
    spend_tier: Option<SpendTierConfig>,
    /// The quota group (provider project) this target's budgets belong to.
    ///
    /// Defaults to the llm client name. Two clients that bill the same project must state
    /// the same group, because one allowance serves the project rather than the client.
    #[serde(default)]
    quota_group: Option<String>,
    /// Whether this target's daily counter covers the whole credential or one model.
    #[serde(default)]
    quota_scope: Option<QuotaScopeConfig>,
    /// The boundary at which the provider's day rolls over.
    #[serde(default)]
    quota_reset: Option<QuotaResetConfig>,
    /// Targets sharing a cooldown group rest together after a transient failure.
    ///
    /// Names a group rather than a target because the usual case is several aliases of one
    /// physical model: when it rate-limits, every alias should rest, not each discover the
    /// same 429 in turn.
    #[serde(default)]
    cooldown_group: Option<String>,
    /// Wire family this target speaks when serving a typed decision call.
    #[serde(default)]
    decision_transport: Option<decision_transport::DecisionTransport>,
    /// Question kinds this target currently answers. A request carrying any other kind
    /// excludes the target before dispatch rather than provoking a provider rejection.
    #[serde(default)]
    supported_types: Option<decision_transport::SupportedTypes>,
    /// State shapes this target accepts. Unset accepts every shape.
    #[serde(default)]
    state_forms: decision_transport::StateForms,
    /// Path for a typed decision call, when the backend does not use its default.
    #[serde(default)]
    decision_path: Option<String>,
    /// Base URL for a typed decision call, when the decision backend is not the
    /// completion endpoint this target's client points at.
    #[serde(default)]
    decision_base_url: Option<String>,
    /// Environment variable holding the decision backend's credential.
    #[serde(default)]
    decision_api_key_env: Option<String>,
}

impl TargetConfig {
    /// What this one endpoint declares it can accept.
    ///
    /// A fact about a target, not a promise about a pool. Kept beside `RouteConfig`'s own
    /// answering method so the two vocabularies cannot drift: a request is admitted by the
    /// route's promise and then dispatched only to a member whose own declaration admits it.
    ///
    /// `context_window` and `reasoning` are route-level promises and are never taken from a
    /// target, so they stay `None` here rather than inheriting a neighbouring target's value.
    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            context_window: None,
            tool_calling: self.tool_calling,
            reasoning: None,
            vision: self.vision,
            video: self.video,
            video_carrier: (self.video == Some(true))
                .then(|| self.video_carrier.unwrap_or(MediaCarrier::DEFAULT)),
            image_carrier: (self.vision == Some(true))
                .then(|| self.image_carrier.unwrap_or(MediaCarrier::DEFAULT)),
            tool_call_replay: self.tool_call_replay,
        }
    }
}

/// The deployment's cost statement for one target.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SpendTierConfig {
    /// Draws on a free allowance.
    Free,
    /// Every request is billed.
    Paid,
}

impl SpendTierConfig {
    const fn as_llm_client(self) -> SpendTier {
        match self {
            Self::Free => SpendTier::Free,
            Self::Paid => SpendTier::Paid,
        }
    }
}

/// Whether a daily counter covers the whole credential or one model.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum QuotaScopeConfig {
    /// One counter for every model on the credential. The default, because it is the
    /// conservative direction: an account-wide counter refuses sooner, and a provider that
    /// counts per model is only *over*-protected by it.
    #[default]
    Account,
    /// One counter per model.
    Model,
}

/// The boundary at which the provider's day rolls over.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum QuotaResetConfig {
    /// Midnight in America/Los_Angeles, which is what the Google free tier uses.
    #[default]
    Pacific,
    /// Midnight UTC.
    Utc,
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum ClientFormat {
    #[serde(rename = "openai_chat")]
    OpenAiChat,
    #[serde(rename = "openai_responses")]
    OpenAiResponses,
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages,
}

impl ClientFormat {
    const fn wire_format(self) -> WireFormat {
        match self {
            Self::OpenAiChat => WireFormat::OpenAiChat,
            Self::OpenAiResponses => WireFormat::OpenAiResponses,
            Self::AnthropicMessages => WireFormat::AnthropicMessages,
        }
    }

    const fn caller_auth_kind(self) -> CallerAuthKind {
        match self {
            Self::AnthropicMessages => CallerAuthKind::Anthropic,
            Self::OpenAiChat | Self::OpenAiResponses => CallerAuthKind::OpenAi,
        }
    }
}

fn build_backend(
    client_name: &str,
    config: &LlmClientConfig,
    extra_body: &BTreeMap<String, Value>,
    omit_body_fields: &BTreeSet<String>,
    reasoning_effort: Option<String>,
    budgets: BackendBudgets,
) -> RunnerResult<Backend> {
    if config.max_retries > MAX_CONFIGURED_RETRIES {
        return Err(RunnerError::configuration(format!(
            "llm client {client_name} max_retries must be at most {MAX_CONFIGURED_RETRIES}"
        )));
    }
    if config.timeout_ms == Some(0) {
        return Err(RunnerError::configuration(format!(
            "llm client {client_name} timeout_ms must be at least 1"
        )));
    }
    if config.forward_auth && config.api_key_env.is_some() {
        return Err(RunnerError::configuration(format!(
            "llm client {client_name} cannot set both forward_auth and api_key_env"
        )));
    }
    // A declared placeholder is a promise that this wire can absorb foreign tool lineage.
    // An empty value would encode `extra_content.google.thought_signature: ""`, which is
    // neither a signature nor the documented placeholder, and the wire would refuse it with
    // the very error the declaration exists to prevent.
    if let Some(placeholder) = config.tool_signature_placeholder.as_deref() {
        if placeholder.trim().is_empty() {
            return Err(RunnerError::configuration(format!(
                "llm client {client_name} tool_signature_placeholder must not be empty"
            )));
        }
        if !matches!(config.format, ClientFormat::OpenAiChat) {
            return Err(RunnerError::configuration(format!(
                "llm client {client_name} tool_signature_placeholder is only meaningful for the openai_chat format"
            )));
        }
    }
    let api_key = config
        .api_key_env
        .as_deref()
        .map(|variable| read_api_key(&format!("llm client {client_name}"), variable))
        .transpose()?;
    let http = HttpBackendConfig {
        base_url: config.base_url.as_str().to_string(),
        api_key,
        forward_auth: config.forward_auth,
        extra_headers: config.extra_headers.clone(),
        extra_body: extra_body.clone(),
        omit_body_fields: omit_body_fields.clone(),
        reasoning_effort,
        max_retries: config.max_retries,
        failure_cooldown: Duration::from_millis(config.failure_cooldown_ms),
        timeout: config.timeout_ms.map(Duration::from_millis),
        // The economic budgets, resolved from configuration rather than defaulted. This is
        // the binding the reviewed driver was missing: without it a target that declares a
        // daily limit would load, validate, and then dispatch unmetered.
        allowance: budgets.allowance,
        pacing: budgets.pacing,
        cooldown_group: budgets.cooldown_group,
        tool_signature_placeholder: config.tool_signature_placeholder.clone(),
        ..Default::default()
    };
    let backend = match config.format {
        ClientFormat::OpenAiChat => Backend::OpenAiChat(http),
        ClientFormat::OpenAiResponses => Backend::OpenAiResponses(http),
        ClientFormat::AnthropicMessages => Backend::Anthropic(http),
    };
    Ok(backend)
}

/// The economic budgets one backend is built with.
///
/// Owned `Arc`s rather than borrows: the ledger is created once per deployment and shared
/// by every target that draws on the same counter, so cloning an `Arc` here is a refcount
/// bump, not a copy of state. That keeps `build_backend` a pure builder with no lifetimes.
#[derive(Clone, Default)]
struct BackendBudgets {
    allowance: Option<std::sync::Arc<DailyRequestAllowance>>,
    pacing: Option<std::sync::Arc<PacedQuota>>,
    cooldown_group: Option<String>,
}

fn read_api_key(client: &str, variable: &str) -> RunnerResult<String> {
    if variable.trim().is_empty() {
        return Err(RunnerError::configuration(format!(
            "{client} api_key_env must not be empty"
        )));
    }
    // A name with `=` is often a pasted `NAME=key` line, so this error omits the name.
    if variable.contains(['\0', '=']) {
        return Err(RunnerError::configuration(format!(
            "{client} api_key_env must not contain '=' or NUL"
        )));
    }
    let api_key = std::env::var(variable).map_err(|error| {
        // VarError can contain the raw credential, so errors report only its category.
        let reason = match error {
            std::env::VarError::NotPresent => "environment variable not found",
            std::env::VarError::NotUnicode(_) => "environment variable is not valid Unicode",
        };
        RunnerError::configuration(format!(
            "{client} could not read api_key_env {variable}: {reason}"
        ))
    })?;
    if api_key.trim().is_empty() {
        return Err(RunnerError::configuration(format!(
            "{client} api_key_env {variable} is empty"
        )));
    }
    Ok(api_key)
}

// A function so that serde default can use it.
const fn default_max_retries() -> u32 {
    DEFAULT_MAX_RETRIES
}

const fn default_fallback_on_rate_limit() -> bool {
    true
}

const fn default_failure_cooldown_ms() -> u64 {
    5000
}

fn validate_value(label: &str, value: &str) -> RunnerResult<()> {
    if value.trim().is_empty() || value.trim() != value {
        return Err(RunnerError::configuration(format!(
            "{label} must be non-empty and have no surrounding whitespace"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_presentation_fields_are_split_from_the_algorithm() {
        let route: RouteConfig = toml::from_str(
            r#"
type = "random"
id = "switchyard/random"
context_window = 128000
tool_calling = true
reasoning = false
targets = ["fast", "strong"]
weights = [1.0, 2.0]
seed = 7
"#,
        )
        .expect("route should deserialize");

        assert_eq!(route.id, "switchyard/random");
        assert_eq!(route.context_window, Some(128_000));
        assert_eq!(route.tool_calling, Some(true));
        assert_eq!(route.reasoning, Some(false));
        assert_eq!(route.algorithm.routing_target_names(), ["fast", "strong"]);
    }

    #[test]
    fn route_algorithm_unknown_fields_are_rejected() {
        let error = toml::from_str::<RouteConfig>(
            r#"
type = "passthrough"
id = "switchyard/fast"
target = "fast"
bogus = true
"#,
        )
        .expect_err("unknown route keys must be rejected");

        assert!(error.to_string().contains("bogus"), "{error}");
    }

    #[test]
    fn deployment_errors_keep_one_path_context() {
        let path = Path::new("/definitely/missing/switchyard-routes.toml");
        let error = match load_runner(path) {
            Ok(_) => panic!("missing config should fail"),
            Err(error) => error,
        };
        let message = error.to_string();

        assert_eq!(message.matches(&path.display().to_string()).count(), 1);
        assert!(message.starts_with("failed to read server config"));
    }
}
#[cfg(test)]
mod deployment_tests {
    use super::*;
    use crate::require_target_labels;
    use serde_json::json;
    use switchyard_protocol::{Category, Request};

    const VALID_CONFIG: &str = r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "https://example.test/v1"

[llm_clients.responses]
format = "openai_responses"
base_url = "https://example.test/v1"

[llm_clients.anthropic]
format = "anthropic_messages"
base_url = "https://example.test"

[targets.classifier]
id = "classifier/model"
llm_client = "primary"

[targets.strong]
id = "strong/model"
llm_client = "responses"

[targets.weak]
id = "weak/model"
llm_client = "anthropic"

[routes.noop]
id = "switchyard/noop"
type = "noop"

[routes.random]
id = "switchyard/random"
type = "random"
targets = ["strong", "weak"]

[routes.classifier]
id = "switchyard/classifier"
type = "llm_classifier"
classifier_target = "classifier"
strong_target = "strong"
weak_target = "weak"
base_threshold = 0.5

[routes.passthrough]
id = "switchyard/passthrough"
type = "passthrough"
target = "weak"

[routes.plan_execute]
id = "switchyard/plan-execute"
type = "stage_router"
capable_target = "strong"
efficient_target = "weak"
picker = "capable_first"
confidence_threshold = 0.0
efficient_hold_turns = -1
capable_system_prompt = "Inspect the task and plan before modifying files."
"#;

    fn decision_eligibility_config() -> String {
        let config = VALID_CONFIG
            .replace(
                "id = \"strong/model\"",
                "id = \"strong/model\"\nlabels = ['private']",
            )
            .replace(
                "id = \"weak/model\"",
                "id = \"weak/model\"\nlabels = ['private']",
            );
        format!(
            r#"{config}

[decision_clients.privacy]
format = "system_one"
endpoint = "https://example.test/v1/systemone"
api_key_env = "PATH"
timeout_ms = 5000

[decision_targets.standard]
id = "decision/standard"
decision_client = "privacy"
labels = ["private"]

[routes.typed]
id = "switchyard/typed"
type = "llm_classifier"
mode = "capability"
classifier_target = "standard"
strong_target = "strong"
weak_target = "weak"

[routes.typed.decision]
cutoff = 0.4

[routes.typed.eligibility]
"#
        )
    }

    fn eligible_pool_config() -> String {
        let config = VALID_CONFIG
            .replace("id = \"strong/model\"", "id = \"strong/model\"\nlabels = ['private']")
            .replace(
                "type = \"passthrough\"\ntarget = \"weak\"",
                "type = \"random\"\ntargets = [\"weak\", \"strong\"]\nweights = [3.0, 1.0]\nseed = 7",
            );
        format!(
            r#"{config}

[routes.passthrough.eligibility]
"#
        )
    }

    #[tokio::test]
    async fn eligibility_requires_approved_roles_and_decision_targets() -> RunnerResult<()> {
        let configured = decision_eligibility_config();
        let runner = Runner::from_toml(&configured)?;
        let route = runner
            .route("switchyard/typed")
            .expect("typed eligible route should exist");
        assert_eq!(
            route.models().models_for(&Category::Judge),
            [ModelId::from("decision/standard")]
        );

        for (config, expected) in [
            (
                configured.replace(
                    "decision_client = \"privacy\"\nlabels = [\"private\"]",
                    "decision_client = \"privacy\"",
                ),
                "required target standard",
            ),
            (
                configured.replace(
                    "id = \"weak/model\"\nlabels = ['private']",
                    "id = \"weak/model\"",
                ),
                "required target weak",
            ),
        ] {
            let runner = Runner::from_toml(&config)?;
            let mut request = Request::default();
            require_target_labels(&mut request, ["private"])?;
            let message = runner
                .route("switchyard/typed")
                .expect("typed route")
                .decide(request)
                .await
                .err()
                .expect("unapproved role must fail before model I/O")
                .to_string();
            assert!(
                message.contains(expected),
                "expected {expected:?}, got {message}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn label_requirements_select_only_approved_targets() -> RunnerResult<()> {
        let configured = eligible_pool_config();
        let runner = Runner::from_toml(&configured)?;
        let route = runner
            .route("switchyard/passthrough")
            .expect("eligible route should exist");

        let mut request = Request::default();
        require_target_labels(&mut request, ["private"])?;
        let outcome = route.decide(request).await?;
        assert_eq!(outcome.selected_model_id()?, "strong");
        assert_eq!(
            &runner
                .describe_decision(&ModelId::from("switchyard/passthrough"), &outcome)
                .expect("selected target metadata")
                .selected
                .target,
            outcome.selected_model_id()?.as_str()
        );
        for (config, route_id, expected) in [
            (
                configured.replace("labels = ['private']", "labels = []"),
                "switchyard/passthrough",
                "without an eligible target",
            ),
            (
                format!("{configured}\n[routes.plan_execute.eligibility]\n"),
                "switchyard/plan-execute",
                "required target weak",
            ),
        ] {
            let runner = Runner::from_toml(&config)?;
            let mut request = Request::default();
            require_target_labels(&mut request, ["private"])?;
            let error = runner
                .route(route_id)
                .expect("configured route")
                .decide(request)
                .await
                .err()
                .expect("no eligible setup");
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn ordinary_routes_reject_label_requirements() -> RunnerResult<()> {
        let runner = Runner::from_toml(VALID_CONFIG)?;
        let ordinary = runner.route("switchyard/random").expect("ordinary route");
        for labels in [&[][..], &["private"][..]] {
            let mut request = Request::default();
            require_target_labels(&mut request, labels)?;
            assert!(ordinary.decide(request).await.is_err());
        }
        Ok(())
    }

    /// The capability sections are part of the deployment document, not a separate file the
    /// host must remember to load. This proves a document that declares them reaches the
    /// runner's serving surface with the settings it declared.
    #[test]
    fn capability_sections_load_into_the_runner() -> RunnerResult<()> {
        let config = format!(
            r#"{VALID_CONFIG}

[capability_clients.embedding_engine]
format = "openai_embeddings"
base_url = "https://engine.test/"
model = "embed-model"
api_key_env = "EMBED_KEY"

[capabilities.local-embedding]
id = "local-embedding"
target = "embedding_engine"
contract = "local-space:v1"
dimensions = 1024
normalization = "L2"
max_batch = 64
"#
        );
        let runner = Runner::from_toml(&config)?;
        let capability = runner
            .capability("local-embedding")
            .expect("resolved capability is reachable by its public id");
        assert_eq!(capability.url, "https://engine.test/v1/embeddings");
        assert_eq!(capability.model, "embed-model");
        assert_eq!(capability.dimensions, Some(1024));
        assert_eq!(capability.contract.as_deref(), Some("local-space:v1"));
        assert_eq!(capability.max_batch, Some(64));

        // The advertised set and the lookup agree: a listed id is a servable one.
        assert!(runner.capabilities().contains_key("local-embedding"));
        assert_eq!(runner.capabilities().len(), 1);
        Ok(())
    }

    /// A deployment that declares no capability sections must load unchanged, and must answer
    /// every capability id with nothing rather than with an empty capability.
    #[test]
    fn a_deployment_without_capability_sections_exposes_none() -> RunnerResult<()> {
        let runner = Runner::from_toml(VALID_CONFIG)?;
        assert!(runner.capabilities().is_empty());
        assert!(runner.capability("local-embedding").is_none());
        Ok(())
    }

    /// A capability naming an unknown client is a load-time error, not a silently absent
    /// surface: the document would otherwise advertise an id the deployment cannot serve.
    #[test]
    fn a_capability_naming_an_unknown_client_fails_the_load() {
        let config = format!(
            r#"{VALID_CONFIG}

[capabilities.dangling]
id = "dangling"
target = "no_such_client"
contract = "space:v1"
dimensions = 8
"#
        );
        // Matched rather than `expect_err`: `Runner` holds the provider API keys, so it
        // deliberately does not derive Debug, and the refusal message is what is under test.
        let error = match Runner::from_toml(&config) {
            Ok(_) => panic!("load must refuse it"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains("no_such_client"),
            "the refusal must name the missing client, got: {message}"
        );
    }

    /// The same refusal must hold on the factory path, which builds algorithms without ever
    /// constructing a Runner. Validating only in the Runner path would leave this host
    /// accepting a capability declaration it cannot serve.
    #[test]
    fn a_dangling_capability_fails_the_factory_path_too() {
        let config = format!(
            r#"{VALID_CONFIG}

[capabilities.dangling]
id = "dangling"
target = "no_such_client"
contract = "space:v1"
dimensions = 8
"#
        );
        let error = AlgorithmFactory::from_toml(&config)
            .expect("parsing succeeds; validation happens when algorithms are built")
            .build_configured()
            .err()
            .expect("the factory path must refuse a dangling capability");
        assert!(
            error.to_string().contains("no_such_client"),
            "the refusal must name the missing client, got: {error}"
        );
    }

    /// Two capability sections sharing one id would collapse in the resolved map, so the load
    /// refuses them instead of silently serving whichever was written last.
    #[test]
    fn duplicate_capability_ids_fail_the_load() {
        let config = format!(
            r#"{VALID_CONFIG}

[capability_clients.engine]
format = "openai_embeddings"
base_url = "https://engine.test"
model = "m"

[capabilities.first]
id = "shared"
target = "engine"
contract = "space:v1"
dimensions = 8

[capabilities.second]
id = "shared"
target = "engine"
contract = "space:v1"
dimensions = 8
"#
        );
        // Matched rather than `expect_err`: `Runner` holds the provider API keys, so it
        // deliberately does not derive Debug, and the refusal message is what is under test.
        let error = match Runner::from_toml(&config) {
            Ok(_) => panic!("load must refuse it"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains("both declare id shared"),
            "the refusal must name the duplicated id, got: {message}"
        );
    }

    fn alternative_config(algorithm: &str) -> String {
        let globals = VALID_CONFIG.split("[routes.noop]").next().expect("globals");
        let mut config = globals.to_string();
        for name in ["weak", "strong", "classifier"] {
            config.push_str(&format!(
                "\n[targets.approved_{name}]\nid = 'approved/{name}'\nllm_client = 'primary'\nlabels = ['private']\n"
            ));
        }
        config.push_str(&format!(
            "\n[routes.test]\nid = 'route'\n{algorithm}\n[routes.test.eligibility.target_alternatives]\n"
        ));
        let spec: AlgorithmSpec = toml::from_str(algorithm).expect("test algorithm");
        for name in spec
            .callable_target_names()
            .into_iter()
            .collect::<BTreeSet<_>>()
        {
            config.push_str(&format!("{name} = ['approved_{name}']\n"));
        }
        config
    }

    // Alternatives preserve fixed roles and selected-target metadata.
    #[tokio::test]
    async fn alternatives_preserve_router_roles() -> RunnerResult<()> {
        for (algorithm, initial) in [
            ("type = 'passthrough'\ntarget = 'weak'", "weak"),
            (
                "type = 'stage_router'\ncapable_target = 'strong'\nefficient_target = 'weak'\npicker = 'capable_first'\nconfidence_threshold = 0.0",
                "strong",
            ),
        ] {
            let runner = Runner::from_toml(&alternative_config(algorithm))?;
            let route = runner.route("route").expect("route");
            let standard = route.decide(Request::default()).await?;
            assert_eq!(standard.selected_model_id()?.as_str(), initial);
            let mut request = Request::default();
            require_target_labels(&mut request, ["private"])?;
            let outcome = route.decide(request).await?;
            assert_eq!(outcome.selected_model_id()?, &format!("approved_{initial}"));
            assert!(
                outcome
                    .selected_model_ids
                    .iter()
                    .all(|model| model.starts_with("approved_"))
            );
            let description = runner
                .describe_decision(&ModelId::from("route"), &outcome)
                .expect("mapped metadata");
            assert_eq!(description.selected.target, format!("approved_{initial}"));
        }
        Ok(())
    }

    // Invalid references fail at load; unavailable approved bindings fail at admission.
    #[tokio::test]
    async fn alternatives_reject_invalid_bindings() -> RunnerResult<()> {
        let config = alternative_config(
            "type = 'auto'\ncapable_target = 'strong'\nefficient_target = 'weak'",
        );
        for (invalid, expected) in [
            (
                format!("{config}typo = ['approved_weak']\n"),
                "not used by the algorithm",
            ),
            (
                config.replace("weak = ['approved_weak']", "weak = ['missing']"),
                "must exist and match the target kind",
            ),
            (
                config.replace("weak = ['approved_weak']", "weak = []"),
                "target alternatives must not be empty",
            ),
            (
                config.replace(
                    "[llm_clients.primary]",
                    "[llm_clients.primary]\nforward_auth = true",
                ),
                "forwarded caller authentication",
            ),
        ] {
            let message = error_message(&invalid);
            assert!(
                message.contains(expected),
                "expected {expected:?}, got {message}"
            );
        }
        let random =
            alternative_config("type = 'random'\ntargets = ['weak', 'strong']\nweights = [0, 1]")
                .replace("strong = ['approved_strong']", "strong = ['approved_weak']");
        for (source, expected) in [
            (
                config.replace("weak = ['approved_weak']", "weak = ['strong']"),
                "required target weak",
            ),
            (random, "multiple pool entries to target approved_weak"),
        ] {
            let runner = Runner::from_toml(&source)?;
            let mut request = Request::default();
            require_target_labels(&mut request, ["private"])?;
            let error = runner
                .route("route")
                .expect("configured route")
                .decide(request)
                .await
                .err()
                .expect("invalid eligible bindings");
            assert!(error.to_string().contains(expected), "{error}");
        }
        Runner::from_toml(&config.replace("id = 'approved/weak'", "id = 'weak/model'"))?;
        let shared_model =
            alternative_config("type = 'random'\ntargets = ['weak', 'strong']\nweights = [0, 1]")
                .replace("id = 'approved/strong'", "id = 'approved/weak'");
        let runner = Runner::from_toml(&shared_model)?;
        let mut request = Request::default();
        require_target_labels(&mut request, ["private"])?;
        assert_eq!(
            runner
                .route("route")
                .expect("route")
                .decide(request)
                .await?
                .selected_model_id()?,
            "approved_strong"
        );
        let wrong_kind = format!(
            "{}\n[routes.typed.eligibility.target_alternatives]\nstandard = ['weak']\n",
            decision_eligibility_config()
        );
        assert!(error_message(&wrong_kind).contains("must exist and match the target kind"));
        Ok(())
    }

    // A secondary verifier must not inherit the answer target's prompt after binding.
    #[tokio::test]
    async fn alternatives_reject_prompted_vgr_secondary_judge_alias() -> RunnerResult<()> {
        let source = alternative_config(
            "type = 'vgr'\nefficient_target = 'weak'\ncapable_target = 'strong'\njudge_target = 'strong'\ncapable_judge_target = 'classifier'",
        )
        .replace(
            "classifier = ['approved_classifier']",
            "classifier = ['approved_weak']",
        )
        .replace(
            "[targets.approved_weak]",
            "[targets.approved_weak]\nsystem_prompt = 'Answer the user.'",
        );
        let runner = Runner::from_toml(&source)?;
        let mut request = Request::default();
        require_target_labels(&mut request, ["private"])?;
        let error = runner
            .route("route")
            .expect("VGR route")
            .decide(request)
            .await
            .err()
            .expect("secondary judge alias must fail before model I/O");
        assert!(matches!(error, RunnerError::Configuration { .. }));
        assert!(error.to_string().contains("routing-only target"), "{error}");
        Ok(())
    }

    #[test]
    fn factory_decision_ids_identify_one_client_across_alternatives() -> RunnerResult<()> {
        let source = format!(
            r#"{}
[decision_clients.other]
format = "system_one"
endpoint = "https://private.example.test/v1/decisions"
api_key_env = "PATH"
timeout_ms = 5000

[decision_targets.alternative]
id = "decision/alternative"
decision_client = "other"
labels = ["private"]

[routes.typed.eligibility.target_alternatives]
standard = ["alternative"]
"#,
            decision_eligibility_config()
        );
        AlgorithmFactory::from_toml(&source)?.build_configured()?;

        let shared_id = source.replace("decision/alternative", "decision/standard");
        let ambiguous = shared_id.replace(
            "decision_client = \"privacy\"\nlabels = [\"private\"]",
            "decision_client = \"privacy\"",
        );
        Runner::from_toml(&ambiguous)?;
        let later_alternative = format!(
            r#"{}
[decision_targets.later]
id = "decision/standard"
decision_client = "other"
labels = ["private", "customer_data"]
"#,
            source.replace("[\"alternative\"]", "[\"alternative\", \"later\"]")
        );
        for source in [&ambiguous, &later_alternative] {
            let error = AlgorithmFactory::from_toml(source)?
                .build_configured()
                .err()
                .expect("ambiguous endpoint must fail during construction");
            assert!(
                error
                    .to_string()
                    .contains("maps decision model decision/standard to different clients"),
                "{error}"
            );
        }

        let same_client = shared_id.replace(
            "decision_client = \"other\"",
            "decision_client = \"privacy\"",
        );
        AlgorithmFactory::from_toml(&same_client)?.build_configured()?;
        let separate_routes = format!(
            r#"{}
[routes.other]
id = "switchyard/other"
type = "llm_classifier"
classifier_target = "alternative"
strong_target = "strong"
weak_target = "weak"
"#,
            shared_id.replace("standard = [\"alternative\"]", "")
        );
        AlgorithmFactory::from_toml(&separate_routes)?.build_configured()?;
        Ok(())
    }

    // Decision IDs remain provider keys, so bindings cannot give one ID two clients.
    #[tokio::test]
    async fn alternatives_reject_ambiguous_composite_decision_clients() -> RunnerResult<()> {
        let source = decision_eligibility_config().replace(
            "decision_client = \"privacy\"\nlabels = [\"private\"]",
            "decision_client = \"privacy\"",
        );
        let source = format!(
            r#"{source}
[decision_clients.other]
format = "system_one"
endpoint = "http://127.0.0.1:1/decisions"
api_key_env = "PATH"
timeout_ms = 1

[decision_targets.secondary]
id = "decision/secondary"
decision_client = "privacy"

[decision_targets.approved_primary]
id = "decision/shared"
decision_client = "privacy"
labels = ["private"]

[decision_targets.approved_secondary]
id = "decision/shared"
decision_client = "other"
labels = ["private"]

[routes.ambiguous]
id = "switchyard/ambiguous"
type = "composite"
classifier = {{ target = "standard", classify_trigger = "user_turn", decision = {{ cutoff = 0.4 }} }}
stage = {{ capable_target = "strong", efficient_target = "weak", confidence_threshold = 0.5 }}
efficient = {{ classifier = {{ target = "secondary", decision = {{ cutoff = 0.4 }} }} }}

[routes.ambiguous.eligibility.target_alternatives]
standard = ["approved_primary"]
secondary = ["approved_secondary"]
"#
        );
        let runner = Runner::from_toml(&source)?;
        let mut request = Request::default();
        require_target_labels(&mut request, ["private"])?;
        let factory_error = AlgorithmFactory::from_toml(&source)?
            .build_configured()
            .err()
            .expect("ambiguous factory decisions must fail during construction");
        let error = runner
            .route("switchyard/ambiguous")
            .expect("composite route")
            .decide(request)
            .await
            .err()
            .expect("ambiguous decision clients must fail before model I/O");
        for error in [error, factory_error] {
            assert!(matches!(error, RunnerError::Configuration { .. }));
            assert!(
                error
                    .to_string()
                    .contains("maps decision model decision/shared to different clients"),
                "{error}"
            );
        }
        let standard_alias = source.replace(
            "id = \"decision/secondary\"\ndecision_client = \"privacy\"",
            "id = \"decision/standard\"\ndecision_client = \"other\"",
        );
        let ungoverned = standard_alias
            .split_once("[routes.ambiguous.eligibility.target_alternatives]")
            .expect("alternatives fixture")
            .0;
        for source in [standard_alias.as_str(), ungoverned] {
            let error = AlgorithmFactory::from_toml(source)?
                .build_configured()
                .err()
                .expect("ambiguous standard decisions must fail during construction");
            assert!(
                error
                    .to_string()
                    .contains("maps decision model decision/standard to different clients"),
                "{error}"
            );
        }
        Ok(())
    }

    #[test]
    fn eligibility_rejects_unknown_fields_and_invalid_scope() {
        let configured = eligible_pool_config();
        for (invalid, expected) in [
            (
                configured.replace("labels = ['private']", "label = ['private']"),
                "unknown field `label`",
            ),
            (
                configured.replace(
                    "[routes.passthrough.eligibility]",
                    "[routes.passthrough.eligible]",
                ),
                "unknown field `eligible`",
            ),
            (
                decision_eligibility_config().replace(
                    "[decision_targets.standard]",
                    "[decision_targets.standard]\nlabel = ['private']",
                ),
                "unknown field `label`",
            ),
            (
                format!("{configured}\nrequire_explicit_requirement = true\n"),
                "unknown field `require_explicit_requirement`",
            ),
            (
                format!("{configured}\nscope = 'tenant'\n"),
                "unknown variant `tenant`",
            ),
        ] {
            let message = error_message(&invalid);
            assert!(
                message.contains(expected),
                "expected {expected:?}, got {message}"
            );
        }
    }

    #[test]
    fn eligibility_rejects_conflicting_approvals_and_forwarded_auth() {
        let configured = eligible_pool_config();
        for (invalid, expected) in [
            (
                format!(
                    "{configured}\n[targets.alias]\nid = \"strong/model\"\nllm_client = \"responses\"\n"
                ),
                "disagree on approval labels",
            ),
            (
                format!(
                    "{}\n[decision_targets.alias]\nid = \"decision/standard\"\ndecision_client = \"privacy\"\n",
                    decision_eligibility_config()
                ),
                "disagrees on approval labels",
            ),
            (
                configured.replace(
                    "[llm_clients.responses]\nformat = \"openai_responses\"",
                    "[llm_clients.responses]\nformat = \"openai_responses\"\nforward_auth = true",
                ),
                "cannot use eligibility with forwarded caller authentication",
            ),
            (
                alternative_config(
                    "type = 'prefill_router'\ntargets = ['weak']\ncheckpoint = 'unused'",
                ),
                "cannot use eligibility with prefill_router",
            ),
        ] {
            let message = error_message(&invalid);
            assert!(
                message.contains(expected),
                "expected {expected:?}, got {message}"
            );
        }
    }

    #[test]
    fn public_runner_from_toml_builds_a_deployment() -> RunnerResult<()> {
        let config = format!(
            "{VALID_CONFIG}\n[routes.classifier.infra]\n\
             max_signal_age_ms = 1000\nmin_waiting_requests = 4\nmax_capable_inflight = 2"
        );
        let runner = Runner::from_toml(&config)?;
        assert!(
            Runner::from_toml(
                &config.replace("min_waiting_requests = 4", "min_waiting_requests = 0")
            )
            .is_err()
        );

        let classifier = runner
            .route("switchyard/classifier")
            .expect("classifier route should exist");
        let models = classifier.models();
        assert_eq!(
            models.models_for(&Category::Judge),
            [ModelId::from("classifier")]
        );
        assert_eq!(
            models.models_for(&Category::Efficient),
            [ModelId::from("weak")]
        );
        assert_eq!(
            models.models_for(&Category::Capable),
            [ModelId::from("strong")]
        );
        assert_eq!(
            models.models_for(&Category::Any),
            [ModelId::from("weak"), ModelId::from("strong")]
        );
        let plan_execute = runner
            .route("switchyard/plan-execute")
            .expect("plan-execute route should exist");
        assert_eq!(
            plan_execute.models().models_for(&Category::Capable),
            [ModelId::from("strong")]
        );
        assert_eq!(
            plan_execute.models().models_for(&Category::Efficient),
            [ModelId::from("weak")]
        );
        assert!(runner.route("switchyard/passthrough").is_some());
        Ok(())
    }

    /// Both the TOML and JSON parsers must reject the removed `plan_execute` type.
    #[test]
    fn removed_plan_execute_type_is_rejected() {
        let route = r#"
type = "plan_execute"
capable_target = "strong"
efficient_target = "weak"
"#;
        let config = format!("{VALID_CONFIG}\n[routes.obsolete]\nid = \"obsolete\"\n{route}");
        assert!(error_message(&config).contains("unknown variant `plan_execute`"));

        let error = serde_json::from_str::<AlgorithmSpec>(
            r#"{"type":"plan_execute","capable_target":"strong","efficient_target":"weak"}"#,
        )
        .expect_err("the removed algorithm must be rejected");
        assert!(error.to_string().contains("unknown variant `plan_execute`"));
    }

    /// TOML and JSON parsers must reject old `plan_execute` fields on `stage_router` routes.
    /// Changing only the route type must not load a route that ignores its handoff settings.
    #[test]
    fn stage_rejects_obsolete_plan_execute_settings() {
        let stage = json!({
            "type": "stage_router", "capable_target": "strong", "efficient_target": "weak",
            "picker": "capable_first", "confidence_threshold": 0.0,
            "efficient_hold_turns": -1, "capable_system_prompt": "Plan before editing.",
        });
        assert!(serde_json::from_str::<AlgorithmSpec>(&stage.to_string()).is_ok());
        for (field, value, toml_value) in [
            ("planning_prompt", json!("plan"), r#""plan""#),
            ("handoff_prompt", json!("execute"), r#""execute""#),
            ("planner_reasoning_as_text", json!(true), "true"),
            ("execution_trigger", json!("edit"), r#""edit""#),
            (
                "judge",
                json!({"target": "classifier"}),
                r#"{ target = "classifier" }"#,
            ),
        ] {
            let mut invalid = stage.clone();
            invalid[field] = value;
            let error = serde_json::from_str::<AlgorithmSpec>(&invalid.to_string())
                .expect_err("obsolete fields must be rejected");
            assert!(error.to_string().contains(field), "{error}");
            let error = error_message(&format!("{VALID_CONFIG}\n{field} = {toml_value}\n"));
            assert!(error.contains(field), "{error}");
        }
    }

    #[test]
    fn duplicate_route_ids_are_rejected() {
        let config = format!(
            r#"{VALID_CONFIG}

[routes.duplicate]
id = "switchyard/passthrough"
type = "passthrough"
target = "strong"
"#
        );

        let error = error_message(&config);

        assert!(
            error.contains(
                "routes duplicate and passthrough both use id switchyard/passthrough; route ids must be unique"
            ),
            "{error}"
        );
    }

    fn error_message(toml: &str) -> String {
        match runner_from_toml(toml) {
            Ok(_) => "configuration unexpectedly succeeded".to_string(),
            Err(error) => error.to_string(),
        }
    }

    fn vgr_config() -> String {
        format!(
            r#"{VALID_CONFIG}

[routes.vgr]
id = "switchyard/vgr"
type = "vgr"
efficient_target = "weak"
capable_target = "strong"
judge_target = "classifier"
mode = "active"
active_approval = "prospective-validation-and-canary-approved"
task_typing = false
"#
        )
    }

    #[test]
    fn vgr_compaction_is_opt_in_from_toml() -> RunnerResult<()> {
        for setting in ["", "compact_handoff = false", "compact_handoff = true"] {
            let source = format!("{}\nagentic_handoff = true\n{setting}\n", vgr_config());
            let parsed: DeploymentConfig = toml::from_str(&source).expect("valid VGR config");
            let AlgorithmSpec::Vgr { config } = &parsed.routes["vgr"].algorithm else {
                panic!("expected VGR route");
            };
            assert_eq!(config.compact_handoff, setting.ends_with("= true"));
            assert!(runner_from_toml(&source)?.route("switchyard/vgr").is_some());
        }
        Ok(())
    }

    #[test]
    fn vgr_route_builds_and_rejects_unsafe_configuration() -> RunnerResult<()> {
        let runner = runner_from_toml(&vgr_config())?;
        assert!(runner.route("switchyard/vgr").is_some());

        let compact = format!("{}\ncompact_handoff = true\n", vgr_config());
        assert!(error_message(&compact).contains("compact_handoff requires agentic_handoff"));
        let compact = format!("{compact}\nagentic_handoff = true\n");
        assert!(
            runner_from_toml(&compact)?
                .route("switchyard/vgr")
                .is_some()
        );

        let identical_ids = vgr_config().replace(
            "efficient_target = \"weak\"",
            "efficient_target = \"strong\"",
        );
        assert!(error_message(&identical_ids).contains("distinct efficient and capable model IDs"));

        let bad_approval =
            vgr_config().replace("prospective-validation-and-canary-approved", "approved");
        assert!(error_message(&bad_approval).contains("approval attestation"));

        let missing_target = vgr_config().replace(
            "efficient_target = \"weak\"",
            "efficient_target = \"missing\"",
        );
        assert!(error_message(&missing_target).contains("unknown target missing"));

        let zero_cooldown = format!("{}breaker_cooldown_seconds = 0\n", vgr_config());
        assert!(
            error_message(&zero_cooldown).contains("breaker_cooldown_seconds must be a positive")
        );
        Ok(())
    }

    #[test]
    fn vgr_local_server_example_builds_and_rejects_unknown_discovery() -> RunnerResult<()> {
        let example = include_str!("../../../examples/vgr-local-servers.toml");
        let runner = runner_from_toml(example)?;
        assert!(runner.route("switchyard/vgr").is_some());
        assert!(runner.route("switchyard/only-efficient").is_some());
        let parsed: DeploymentConfig = toml::from_str(example).expect("valid VGR example");
        assert!(matches!(
            &parsed.routes["auxiliary"].algorithm,
            AlgorithmSpec::Passthrough { target, .. } if target == "efficient"
        ));
        let invalid = example.replace(
            "context_discovery = \"llama_cpp\"",
            "context_discovery = \"guess\"",
        );
        assert!(error_message(&invalid).contains("unknown variant `guess`"));
        Ok(())
    }

    fn with_subagent_llm_classifier(config: &str, route: &str, extra: &str) -> String {
        let mut configured = config.to_string();
        configured.push_str(&format!("\n[routes.{route}.subagents]\n"));
        configured.push_str(
            r#"type = "llm_classifier"
mode = "custom"
models = { judge = ["classifier"], capable = ["strong"], efficient = ["weak"], any = ["strong", "weak"] }
default_target = "efficient"
prompt = "Select a target for this delegated task."
response_schema = '{"type":"object","properties":{"target":{"type":"string","enum":["capable","efficient"]}},"required":["target"],"additionalProperties":false}'
policy = { type = "target_selector", selector = "/target" }
classify_trigger = "new_session""#,
        );
        configured.push_str(extra);
        configured
    }

    #[test]
    fn subagent_models_stay_separate_from_the_parent_tiers() -> RunnerResult<()> {
        // The sub-agent target is also the parent's capable tier. Merged into one group it
        // would be indistinguishable from that tier, and delegated work would follow the
        // parent's ordering instead of its own configured target.
        let runner = runner_from_toml(&with_subagent_passthrough(&stage_config(), "stage"))?;
        let models = runner
            .route("switchyard/stage")
            .expect("stage route should exist")
            .models();

        assert_eq!(
            models.subagent_models_for(&Category::Any),
            [ModelId::from("strong")]
        );
        assert_eq!(
            models.models_for(&Category::Any),
            [ModelId::from("strong"), ModelId::from("weak")]
        );
        Ok(())
    }

    fn with_subagent_passthrough(config: &str, route: &str) -> String {
        format!("{config}\n[routes.{route}.subagents]\ntype = \"passthrough\"\ntarget = \"strong\"")
    }

    fn stage_config() -> String {
        format!(
            r#"{VALID_CONFIG}
[targets.stage_judge]
id = "stage-judge/model"
llm_client = "primary"

[routes.stage]
id = "switchyard/stage"
type = "stage_router"
capable_target = "strong"
efficient_target = "weak"
picker = "efficient_first"
confidence_threshold = 1.0
capable_hold_turns = 2

[routes.stage.tool_semantics]
observe = ["lookup_customer"]
mutate = ["send_payment"]
plan = ["create_workflow"]
new = ["send_message"]

[routes.stage.classifier]
target = "stage_judge"
base_threshold = 0.5
"#
        )
    }

    fn composite_config() -> String {
        format!(
            r#"{VALID_CONFIG}
[targets.tier_judge]
id = "tier-judge/model"
llm_client = "primary"

[routes.composed]
id = "switchyard/hier"
type = "composite"

[routes.composed.classifier]
target = "tier_judge"
base_threshold = 0.5
classify_trigger = "user_turn"

[routes.composed.stage]
capable_target = "strong"
efficient_target = "weak"
confidence_threshold = 0.5
capable_hold_turns = 2

[routes.composed.stage.tool_semantics]
new = ["send_message"]
"#
        )
    }

    #[test]
    fn stage_and_composite_validate_hold_turns() {
        let composite =
            composite_config().replace("capable_hold_turns = 2", "capable_hold_turns = 0");
        for source in [
            stage_config(),
            stage_config().replace("efficient_first", "capable_first"),
            composite_config(),
            format!("{composite}\n[routes.composed.efficient]\ncapable_hold_turns = 2"),
            format!("{composite}\n[routes.composed.capable]\ncapable_hold_turns = 2"),
        ] {
            for field in ["capable_hold_turns", "efficient_hold_turns"] {
                for (turns, valid) in [
                    (-2_i64, false),
                    (-1, true),
                    (0, true),
                    (3, true),
                    (i64::from(u32::MAX), true),
                    (i64::from(u32::MAX) + 1, false),
                ] {
                    let configured =
                        source.replace("capable_hold_turns = 2", &format!("{field} = {turns}"));
                    let result = AlgorithmFactory::from_toml(&configured)
                        .and_then(|factory| factory.build());
                    assert_eq!(result.is_ok(), valid, "{field} = {turns}");
                    if let Err(error) = result {
                        assert!(error.to_string().contains(field), "{error}");
                    }
                }
            }
        }
    }

    #[test]
    fn composite_decision_judge_reuses_capability_validation() {
        let source = composite_config().replace(
            "[routes.composed.classifier]\ntarget = \"tier_judge\"\nbase_threshold = 0.5",
            "[routes.composed.classifier]\ntarget = \"tier_judge\"",
        ) + r#"
[routes.composed.classifier.decision]
cutoff = 0.4
instructions = "candidate comparison"
"#;
        for (source, valid) in [
            (source.clone(), true),
            (
                source.replace(
                    "target = \"tier_judge\"",
                    "target = \"tier_judge\"\nbase_threshold = 0.5",
                ),
                false,
            ),
            (source.replace("cutoff = 0.4", "cutoff = 1.1"), false),
        ] {
            let deployment: DeploymentConfig = toml::from_str(&source).unwrap();
            let spec = &deployment.routes["composed"].algorithm;
            assert_eq!(spec.classifier_targets().next().unwrap().0, "tier_judge");
            assert_eq!(
                spec.build_with_runtime_models("composed", &deployment.build_targets())
                    .is_ok(),
                valid
            );
        }
    }

    #[test]
    fn decision_target_judges_use_default_decision_settings() -> RunnerResult<()> {
        let source = format!(
            r#"{VALID_CONFIG}
[decision_clients.decisions]
format = "openai_decisions"
endpoint = "https://example.test/v1/decisions"
api_key_env = "PATH"
timeout_ms = 5000

[decision_targets.judge]
id = "decision/judge"
decision_client = "decisions"

[routes.judged]
id = "switchyard/judged"
type = "llm_classifier"
classifier_target = "judge"
strong_target = "strong"
weak_target = "weak"

[routes.staged]
id = "switchyard/staged"
type = "stage_router"
capable_target = "strong"
efficient_target = "weak"
picker = "efficient_first"
confidence_threshold = 1.0

[routes.staged.classifier]
target = "judge"

[routes.composed]
id = "switchyard/composed"
type = "composite"

[routes.composed.classifier]
target = "judge"
classify_trigger = "user_turn"

[routes.composed.stage]
capable_target = "strong"
efficient_target = "weak"

[routes.composed.efficient.classifier]
target = "judge"
"#
        );
        let factory = AlgorithmFactory::from_toml(&source)?;
        let routes = &factory.config.routes;
        for route in ["judged", "staged", "composed"] {
            let judges: Vec<_> = routes[route].algorithm.classifier_targets().collect();
            assert!(!judges.is_empty(), "{route}");
            assert!(
                judges
                    .iter()
                    .all(|(target, decision)| *target == "judge" && decision.is_some()),
                "{route}"
            );
        }
        // LLM judges keep their capability settings.
        assert!(
            routes["classifier"]
                .algorithm
                .classifier_targets()
                .all(|(_, d)| d.is_none())
        );
        factory.build()?;
        runner_from_toml(&source)?;
        Ok(())
    }

    #[test]
    fn composite_custom_judge_builds_and_rejects_capability_settings() -> RunnerResult<()> {
        let source = composite_config().replace(
            "base_threshold = 0.5\nclassify_trigger",
            r#"mode = "custom"
prompt = 'Select efficient or capable.'
response_schema = '{"type":"object","properties":{"decision":{"type":"object","properties":{"target":{"type":"string","enum":["efficient","capable"]}},"required":["target"],"additionalProperties":false}},"required":["decision"],"additionalProperties":false}'
policy = { type = "target_selector", selector = "/decision/target" }
classify_trigger"#,
        );
        runner_from_toml(&source)?;
        runner_from_toml(
            &source.replace("mode = \"custom\"", "mode = \"custom\"\nfail_open = true"),
        )?;
        for (setting, expected) in [
            (
                "base_threshold = 0.5",
                "composite custom classifier cannot use capability thresholds",
            ),
            (
                "fail_open = false",
                "composite custom classifiers always fail open",
            ),
        ] {
            let invalid = source.replace(
                "mode = \"custom\"",
                &format!("mode = \"custom\"\n{setting}"),
            );
            assert!(error_message(&invalid).contains(expected));
        }
        Ok(())
    }

    #[test]
    fn composite_route_builds_and_claims_both_tiers_and_its_judge() -> RunnerResult<()> {
        let runner = runner_from_toml(&composite_config())?;
        assert!(
            runner
                .models()
                .any(|model| model.id.as_str() == "switchyard/hier")
        );
        Ok(())
    }

    #[test]
    fn builds_all_supported_algorithm_types() -> RunnerResult<()> {
        let state = runner_from_toml(VALID_CONFIG)?;
        // The model id array is sorted alphabetically
        assert_eq!(
            state
                .models()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            [
                "switchyard/classifier",
                "switchyard/noop",
                "switchyard/passthrough",
                "switchyard/plan-execute",
                "switchyard/random",
            ]
        );
        Ok(())
    }

    #[test]
    fn stage_rejects_ambiguous_or_non_additive_tool_semantics() {
        for (configured, expected) in [
            (
                stage_config().replace(
                    "mutate = [\"send_payment\"]",
                    "mutate = [\"LOOKUP_CUSTOMER\"]",
                ),
                "appears in both tool_semantics.observe and tool_semantics.mutate",
            ),
            (
                stage_config().replace("new = [\"send_message\"]", "new = [\"Read\"]"),
                "already has built-in semantics and cannot be reclassified",
            ),
            (
                stage_config().replace("observe = [\"lookup_customer\"]", "observe = [\" \"]"),
                "contains an empty tool name",
            ),
        ] {
            let message = error_message(&configured);
            assert!(
                message.contains(expected),
                "expected {expected:?} in error, got: {message}"
            );
        }
    }

    #[test]
    fn passthrough_and_stage_accept_subagent_routing() -> RunnerResult<()> {
        let stage = stage_config();
        let stage_with_classifier = with_subagent_llm_classifier(&stage, "stage", "");
        let parsed: DeploymentConfig = toml::from_str(&stage_with_classifier).map_err(|error| {
            RunnerError::configuration(format!("failed to parse stage config: {error}"))
        })?;
        let Some(stage_route) = parsed.routes.get("stage") else {
            return Err(RunnerError::configuration("stage route is missing"));
        };
        let callable_targets = stage_route.callable_target_names();
        for expected in ["strong", "weak", "stage_judge", "classifier"] {
            assert!(callable_targets.contains(&expected));
        }

        for configured in [
            with_subagent_llm_classifier(VALID_CONFIG, "passthrough", ""),
            with_subagent_passthrough(VALID_CONFIG, "passthrough"),
            stage_with_classifier,
            with_subagent_passthrough(&stage, "stage"),
        ] {
            runner_from_toml(&configured)?;
        }
        Ok(())
    }

    // A routing-only judge cannot inherit the answer target's system prompt.
    #[test]
    fn rejects_prompted_answer_target_used_as_routing_only_target() {
        let configured = VALID_CONFIG
            .replace(
                "classifier_target = \"classifier\"",
                "classifier_target = \"weak\"",
            )
            .replace(
                "id = \"weak/model\"\nllm_client = \"anthropic\"",
                "id = \"weak/model\"\nllm_client = \"anthropic\"\nsystem_prompt = \"answer prompt\"",
            )
            .replace(
                "base_threshold = 0.5",
                "base_threshold = 0.5\nescalation = { confirmations = 1 }",
            );

        assert_eq!(
            error_message(&configured),
            "route classifier cannot apply system_prompt to target weak: it is also the routing-only target"
        );
    }

    #[test]
    fn rejects_invalid_unreferenced_llm_client() {
        for (settings, expected) in [
            (
                "base_url = \"not a url\"",
                "base_url must be an absolute HTTP(S) URL",
            ),
            (
                "base_url = \"https://example.test\"\ntimeout_ms = 0",
                "timeout_ms must be at least 1",
            ),
        ] {
            let invalid = format!(
                "{VALID_CONFIG}\n[llm_clients.unused]\nformat = \"openai_chat\"\n{settings}"
            );
            let message = error_message(&invalid);
            assert!(message.contains(expected), "unexpected error: {message}");
        }
    }

    #[test]
    fn an_escalation_table_switches_the_classifier_route_to_escalation() -> RunnerResult<()> {
        // Present: the classifier target judges the weak tier's reply each turn instead of
        // picking a tier ahead of it. The route builds either way, so the assertion is that
        // the knob parses and its settings reach the algorithm's validation.
        let escalating = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nescalation = { confirmations = 2 }",
        );
        runner_from_toml(&escalating)?;

        let reversible = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nescalation = { confirmations = 2, deescalation = { strong_min_calls = 3, confirmations = 2, strong_max_calls = 6, weak_cooldown_calls = 8 } }",
        );
        runner_from_toml(&reversible)?;

        // A setting that would starve the judge is rejected here rather than on the first
        // request, the same as any other unusable route configuration.
        let starved = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nescalation = { confirmations = 0 }",
        );
        assert!(error_message(&starved).contains("confirmations must be at least 1"));

        Ok(())
    }

    #[test]
    fn unmatched_steps_is_a_capability_setting() -> RunnerResult<()> {
        // Accepted on a capability route; the value range is checked by the algorithm.
        runner_from_toml(&VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nunmatched_steps = 2",
        ))?;
        assert!(
            error_message(&VALID_CONFIG.replace(
                "base_threshold = 0.5",
                "base_threshold = 0.5\nunmatched_steps = 3",
            ))
            .contains("unmatched_steps must be 0, 1, or 2")
        );

        // Rejected on an escalation route, including the implicit form where the
        // `escalation` table alone selects the mode: the key is new, so no existing
        // configuration relies on it being ignored there.
        assert!(
            error_message(&VALID_CONFIG.replace(
                "base_threshold = 0.5",
                "base_threshold = 0.5\nunmatched_steps = 2\nescalation = { confirmations = 2 }",
            ))
            .contains("mode escalation cannot use capability routing settings")
        );
        Ok(())
    }

    #[test]
    fn a_target_reasoning_effort_parses_on_every_client_format() -> RunnerResult<()> {
        let strong = "[targets.strong]\nid = \"strong/model\"\nllm_client = \"responses\"";
        let weak = "[targets.weak]\nid = \"weak/model\"\nllm_client = \"anthropic\"";
        assert!(VALID_CONFIG.contains(strong) && VALID_CONFIG.contains(weak));

        let forced = VALID_CONFIG.replace(strong, &format!("{strong}\nreasoning_effort = \"max\""));
        runner_from_toml(&forced)?;

        let blank = VALID_CONFIG.replace(strong, &format!("{strong}\nreasoning_effort = \" \""));
        assert!(error_message(&blank).contains("reasoning_effort must not be empty"));

        let anthropic = VALID_CONFIG.replace(weak, &format!("{weak}\nreasoning_effort = \"high\""));
        runner_from_toml(&anthropic)?;

        let minimal =
            VALID_CONFIG.replace(weak, &format!("{weak}\nreasoning_effort = \"minimal\""));
        assert!(
            error_message(&minimal).contains("is not an anthropic_messages effort"),
            "{}",
            error_message(&minimal)
        );
        Ok(())
    }

    #[test]
    fn decision_target_ids_must_not_match_llm_target_names() {
        let configured = format!(
            "{VALID_CONFIG}\n[decision_clients.decisions]\nformat = \"system_one\"\nendpoint = \"https://example.test/decisions\"\napi_key_env = \"PATH\"\ntimeout_ms = 5000\n\n[decision_targets.judge]\nid = \"strong\"\ndecision_client = \"decisions\"\n"
        );
        let message = error_message(&configured);
        assert!(
            message.contains("decision target judge id strong is also an LLM target name"),
            "{message}"
        );
    }

    #[test]
    fn classifier_judge_completion_caps_are_configurable() -> RunnerResult<()> {
        let capability = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nmax_output_tokens = 512",
        );
        runner_from_toml(&capability)?;

        let escalation = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nmax_output_tokens = 256\nescalation = { confirmations = 2 }",
        );
        runner_from_toml(&escalation)?;
        Ok(())
    }

    #[test]
    fn classifier_prompts_are_configurable_in_both_modes() -> RunnerResult<()> {
        let capability = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nprompt = \"custom capability rubric\"",
        );
        runner_from_toml(&capability)?;

        let escalation = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nprompt = \"custom trajectory rubric\"\nescalation = { confirmations = 2 }",
        );
        runner_from_toml(&escalation)?;

        let empty = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nprompt = \"   \"",
        );
        assert!(error_message(&empty).contains("classifier prompt must not be empty"));

        let schema_placeholder = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nprompt = \"{{RESPONSE_SCHEMA}}\"",
        );
        assert!(
            error_message(&schema_placeholder)
                .contains("Switchyard supplies the schema automatically")
        );
        Ok(())
    }

    #[test]
    fn mode_custom_rejects_capability_fields() {
        let mixed = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "mode = \"custom\"\nbase_threshold = 0.5",
        );

        assert!(
            error_message(&mixed)
                .contains("mode custom cannot use capability or escalation fields")
        );
    }

    #[test]
    fn stage_router_rejects_an_unknown_field() {
        let config = stage_config().replace(
            "picker = \"efficient_first\"",
            "picker = \"efficient_first\"\nmagic = true",
        );
        assert!(error_message(&config).contains("unknown field"));
    }

    #[test]
    fn auto_route_builds_a_stage_router_with_no_extra_fields() -> RunnerResult<()> {
        let config = format!(
            r#"{VALID_CONFIG}
[routes.auto]
id = "switchyard/auto"
type = "auto"
capable_target = "strong"
efficient_target = "weak"
"#
        );
        let runner = runner_from_toml(&config)?;
        assert!(runner.route("switchyard/auto").is_some());
        Ok(())
    }

    #[test]
    fn composite_stage_block_rejects_an_unknown_field() {
        let config = composite_config().replace(
            "confidence_threshold = 0.5",
            "confidence_threshold = 0.5\nmagic = true",
        );
        assert!(error_message(&config).contains("unknown field"));
    }

    #[test]
    fn rejects_unknown_fields_and_algorithm_types() {
        let unknown_field =
            VALID_CONFIG.replace("schema_version = 1", "schema_version = 1\nmagic = true");
        assert!(error_message(&unknown_field).contains("unknown field"));

        let nested_completion_cap = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nescalation = { max_output_tokens = 256 }",
        );
        assert!(error_message(&nested_completion_cap).contains("unknown field"));

        let unknown_classifier_field = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.5\nclassifier_magic = true",
        );
        assert!(error_message(&unknown_classifier_field).contains("unknown field"));

        let target_capability = VALID_CONFIG.replace(
            "llm_client = \"responses\"",
            "llm_client = \"responses\"\ncontext_window = 1000000",
        );
        assert!(error_message(&target_capability).contains("unknown field `context_window`"));

        let unknown_algorithm = VALID_CONFIG.replace("type = \"noop\"", "type = \"imaginary\"");
        assert!(error_message(&unknown_algorithm).contains("unknown variant"));
    }

    #[test]
    fn rejects_unknown_stage_classifier_fields() {
        // Nested classifier typos must fail instead of silently using a default.
        let config = format!(
            r#"{VALID_CONFIG}

[routes.stage]
id = "switchyard/stage"
type = "stage_router"
capable_target = "strong"
efficient_target = "weak"
picker = "efficient_first"
confidence_threshold = 1.0

[routes.stage.classifier]
target = "classifier"
base_threshold = 0.5
classifier_magic = true
"#
        );

        let error = error_message(&config);
        assert!(
            error.contains("unknown field `classifier_magic`"),
            "{error}"
        );
    }

    #[test]
    fn rejects_invalid_references_and_parameters() {
        let cases = [
            (
                VALID_CONFIG.replace("llm_client = \"primary\"", "llm_client = \"missing\""),
                "unknown llm client missing",
            ),
            (
                VALID_CONFIG.replace(
                    "targets = [\"strong\", \"weak\"]",
                    "targets = [\"strong\", \"missing\"]",
                ),
                "unknown target missing",
            ),
            (
                VALID_CONFIG.replace(
                    "targets = [\"strong\", \"weak\"]",
                    "targets = [\"strong\", \"weak\"]\nweights = [0, 0]",
                ),
                "at least one weight must be positive",
            ),
            (
                VALID_CONFIG.replace(
                    "targets = [\"strong\", \"weak\"]",
                    "targets = [\"strong\", \"strong\"]",
                ),
                "targets must be unique, strong is repeated",
            ),
            (
                VALID_CONFIG.replace(
                    "targets = [\"strong\", \"weak\"]",
                    "targets = [\"strong\", \"weak\"]\nweights = [1]",
                ),
                "expected 2 weights, got 1",
            ),
            (
                VALID_CONFIG.replace("base_threshold = 0.5", "base_threshold = 1.5"),
                "base_threshold must be between 0 and 1",
            ),
            (
                VALID_CONFIG.replace("classifier_target = \"classifier\"\n", ""),
                "route references unknown target",
            ),
            (
                VALID_CONFIG.replace(
                    "classifier_target = \"classifier\"",
                    "classifier_target = \"\"",
                ),
                "route references unknown target",
            ),
            (
                VALID_CONFIG.replace(
                    "classifier_target = \"classifier\"",
                    "classifier_target = \"   \"",
                ),
                "route references unknown target",
            ),
            (
                VALID_CONFIG.replace(
                    "base_threshold = 0.5",
                    "base_threshold = 0.5\nthreshold_step = -0.1",
                ),
                "threshold_step must be finite and greater than or equal to 0",
            ),
            (
                VALID_CONFIG.replace(
                    "base_threshold = 0.5",
                    "base_threshold = 0.8\nthreshold_step = 0.11",
                ),
                "base_threshold + 2 * threshold_step must be at most 1",
            ),
            (
                VALID_CONFIG.replace(
                    "base_threshold = 0.5",
                    "base_threshold = 0.5\nmax_output_tokens = 0\nescalation = { confirmations = 2 }",
                ),
                "max_output_tokens must be at least 1",
            ),
            (
                VALID_CONFIG.replace(
                    "base_threshold = 0.5",
                    "base_threshold = 0.5\nmessage_hash_fallback = true",
                ),
                "message_hash_fallback requires classify_trigger = new_session",
            ),
            (
                with_subagent_llm_classifier(
                    VALID_CONFIG,
                    "passthrough",
                    "\nmessage_hash_fallback = true",
                ),
                "cannot use message_hash_fallback",
            ),
            (
                with_subagent_llm_classifier(VALID_CONFIG, "passthrough", "")
                    .replace("mode = \"custom\"", "mode = \"capability\""),
                "mode capability cannot use custom classifier fields",
            ),
            (
                VALID_CONFIG.replace(
                    "base_threshold = 0.5",
                    "escalation = { confirmations = 2 }\nclassify_trigger = \"user_turn\"",
                ),
                "mode escalation cannot use classify_trigger",
            ),
            (
                VALID_CONFIG.replace("schema_version = 1", "schema_version = 2"),
                "unsupported schema_version 2",
            ),
            (
                VALID_CONFIG.replace("[targets.strong]", "[targets.\" strong \"]"),
                "target name must be non-empty and have no surrounding whitespace",
            ),
            (
                VALID_CONFIG.replace(
                    "targets = [\"strong\", \"weak\"]",
                    "targets = [\"strong\", \"weak\"]\ncontext_window = 0",
                ),
                "route random context_window must be greater than zero",
            ),
        ];

        for (toml, expected) in cases {
            let error = AlgorithmFactory::from_toml(&toml)
                .and_then(|factory| factory.build())
                .err()
                .expect("invalid configuration should fail")
                .to_string();
            assert!(
                error.contains(expected),
                "expected error containing {expected}, got {error}"
            );
        }
    }

    #[test]
    fn accepts_duplicate_target_model_ids_on_one_client() -> RunnerResult<()> {
        // Two targets share one model id on one client. The client keeps one and drops the
        // other, so the build warns and still succeeds, and both routes resolve. Serving one
        // model under two route names this way is allowed; pointing both routes at one target
        // is the tidier form.
        const SAME_MODEL_TWO_ROUTES: &str = r#"
schema_version = 1

[llm_clients.primary]
format = "openai_chat"
base_url = "https://example.test/v1"

[targets.fast]
id = "gpt-4o"
llm_client = "primary"

[targets.smart]
id = "gpt-4o"
llm_client = "primary"

[routes.fast]
id = "switchyard/fast"
type = "passthrough"
target = "fast"

[routes.smart]
id = "switchyard/smart"
type = "passthrough"
target = "smart"
"#;
        let state = runner_from_toml(SAME_MODEL_TWO_ROUTES)?;
        assert_eq!(
            state
                .models()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            ["switchyard/fast", "switchyard/smart"]
        );
        Ok(())
    }

    #[test]
    fn accepts_same_model_id_on_different_llm_clients() -> RunnerResult<()> {
        // One model may be served through different clients in separate routes.
        const CROSS_PROVIDER: &str = r#"
schema_version = 1

[llm_clients.openai]
format = "openai_chat"
base_url = "https://example.test/v1"

[llm_clients.azure]
format = "openai_chat"
base_url = "https://azure.test/v1"

[targets.openai]
id = "gpt-4o"
llm_client = "openai"

[targets.azure]
id = "gpt-4o"
llm_client = "azure"

[routes.openai]
id = "switchyard/openai-gpt4o"
type = "passthrough"
target = "openai"

[routes.azure]
id = "switchyard/azure-gpt4o"
type = "passthrough"
target = "azure"
"#;
        runner_from_toml(CROSS_PROVIDER)?;
        Ok(())
    }

    #[test]
    fn accepts_relative_weights_and_seed() -> RunnerResult<()> {
        let weighted = VALID_CONFIG.replace(
            "targets = [\"strong\", \"weak\"]",
            "targets = [\"strong\", \"weak\"]\nweights = [1, 3]\nseed = 42",
        );
        runner_from_toml(&weighted)?;
        Ok(())
    }

    #[test]
    fn accepts_new_session_trigger_with_message_hash_fallback() -> RunnerResult<()> {
        let configured = VALID_CONFIG.replace(
            "base_threshold = 0.5",
            "base_threshold = 0.25\nthreshold_step = 0.1\nclassify_trigger = \"new_session\"\nmessage_hash_fallback = true",
        );
        runner_from_toml(&configured)?;
        Ok(())
    }

    #[test]
    fn target_extra_body_is_parsed_and_applied_to_its_backend() -> RunnerResult<()> {
        let configured = VALID_CONFIG.replacen(
            "llm_client = \"primary\"",
            "llm_client = \"primary\"\n\
             extra_body = { service_tier = \"priority\", \
             chat_template_kwargs = { enable_thinking = false } }",
            1,
        );
        let config: DeploymentConfig = toml::from_str(&configured).map_err(|error| {
            RunnerError::configuration(format!("failed to parse config: {error}"))
        })?;
        let Some(target) = config.targets.get("classifier") else {
            return Err(RunnerError::configuration("classifier target is missing"));
        };
        let Some(client) = config.llm_clients.get("primary") else {
            return Err(RunnerError::configuration("primary llm client is missing"));
        };
        let backend = build_backend(
            "primary",
            client,
            &target.extra_body,
            &target.omit_body_fields,
            None,
            BackendBudgets::default(),
        )?;

        assert_eq!(
            backend.extra_body().get("service_tier"),
            Some(&json!("priority"))
        );
        assert_eq!(
            backend
                .extra_body()
                .get("chat_template_kwargs")
                .and_then(|value| value.get("enable_thinking")),
            Some(&json!(false))
        );
        Ok(())
    }

    #[test]
    fn target_omit_body_fields_is_parsed_and_applied_to_its_backend() -> RunnerResult<()> {
        let configured = VALID_CONFIG.replacen(
            "llm_client = \"primary\"",
            "llm_client = \"primary\"\n\
             omit_body_fields = [\"max_output_tokens\"]",
            1,
        );
        let config: DeploymentConfig = toml::from_str(&configured).map_err(|error| {
            RunnerError::configuration(format!("failed to parse config: {error}"))
        })?;
        let Some(target) = config.targets.get("classifier") else {
            return Err(RunnerError::configuration("classifier target is missing"));
        };
        let Some(client) = config.llm_clients.get("primary") else {
            return Err(RunnerError::configuration("primary llm client is missing"));
        };
        let backend = build_backend(
            "primary",
            client,
            &target.extra_body,
            &target.omit_body_fields,
            None,
            BackendBudgets::default(),
        )?;

        assert!(backend.omit_body_fields().contains("max_output_tokens"));
        Ok(())
    }

    #[test]
    fn client_deadline_defaults_and_rejects_zero() -> RunnerResult<()> {
        for (setting, expected) in [
            ("", None),
            ("timeout_ms = 1500", Some(1500)),
            ("timeout_ms = 0", Some(0)),
        ] {
            let source = format!(
                "format = \"openai_chat\"\nbase_url = \"https://example.test/v1\"\n{setting}"
            );
            let config: LlmClientConfig = toml::from_str(&source).expect("valid deadline config");
            let backend = build_backend("test", &config, &BTreeMap::new(), &BTreeSet::new(), None, BackendBudgets::default());
            if expected == Some(0) {
                assert!(backend.is_err());
            } else {
                assert_eq!(backend?.timeout(), expected.map(Duration::from_millis));
            }
        }
        Ok(())
    }

    #[test]
    fn retry_budget_defaults_and_accepts_an_override() -> RunnerResult<()> {
        let default: DeploymentConfig = toml::from_str(VALID_CONFIG).map_err(|error| {
            RunnerError::configuration(format!("failed to parse default config: {error}"))
        })?;
        let Some(primary) = default.llm_clients.get("primary") else {
            return Err(RunnerError::configuration("primary llm client is missing"));
        };
        assert_eq!(primary.max_retries, DEFAULT_MAX_RETRIES);

        let explicit = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\nmax_retries = 0",
            1,
        );
        let config: DeploymentConfig = toml::from_str(&explicit).map_err(|error| {
            RunnerError::configuration(format!("failed to parse explicit retry config: {error}"))
        })?;
        let Some(primary) = config.llm_clients.get("primary") else {
            return Err(RunnerError::configuration("primary llm client is missing"));
        };
        assert_eq!(primary.max_retries, 0);

        let maximum = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            &format!(
                "base_url = \"https://example.test/v1\"\nmax_retries = {MAX_CONFIGURED_RETRIES}"
            ),
            1,
        );
        let config: DeploymentConfig = toml::from_str(&maximum).map_err(|error| {
            RunnerError::configuration(format!("failed to parse maximum retry config: {error}"))
        })?;
        let Some(primary) = config.llm_clients.get("primary") else {
            return Err(RunnerError::configuration("primary llm client is missing"));
        };
        assert_eq!(primary.max_retries, MAX_CONFIGURED_RETRIES);
        Ok(())
    }

    #[test]
    fn responses_reasoning_defaults_and_accepts_drop() -> RunnerResult<()> {
        let default: DeploymentConfig = toml::from_str(VALID_CONFIG).map_err(|error| {
            RunnerError::configuration(format!("failed to parse config: {error}"))
        })?;
        let responses = default
            .llm_clients
            .get("responses")
            .ok_or_else(|| RunnerError::configuration("responses llm client is missing"))?;
        assert_eq!(responses.responses_reasoning, None);

        let configured = VALID_CONFIG.replacen(
            "[llm_clients.responses]\nformat = \"openai_responses\"\nbase_url = \"https://example.test/v1\"",
            "[llm_clients.responses]\nformat = \"openai_responses\"\nbase_url = \"https://example.test/v1\"\nresponses_reasoning = \"drop\"",
            1,
        );
        let config: DeploymentConfig = toml::from_str(&configured).map_err(|error| {
            RunnerError::configuration(format!("failed to parse config: {error}"))
        })?;
        let responses = config
            .llm_clients
            .get("responses")
            .ok_or_else(|| RunnerError::configuration("responses llm client is missing"))?;
        assert_eq!(
            responses.responses_reasoning,
            Some(ResponsesReasoningPolicy::Drop)
        );
        runner_from_toml(&configured)?;
        Ok(())
    }

    #[test]
    fn responses_reasoning_rejects_other_formats() {
        let invalid = VALID_CONFIG.replacen(
            "format = \"openai_chat\"",
            "format = \"openai_chat\"\nresponses_reasoning = \"drop\"",
            1,
        );
        assert!(
            error_message(&invalid)
                .contains("responses_reasoning is only valid for openai_responses")
        );
    }

    #[test]
    fn responses_reasoning_rejects_unreferenced_other_format() {
        let invalid = format!(
            "{VALID_CONFIG}\n[llm_clients.unused]\nformat = \"openai_chat\"\nbase_url = \"https://example.test/v1\"\nresponses_reasoning = \"drop\"\n"
        );
        assert!(
            error_message(&invalid)
                .contains("responses_reasoning is only valid for openai_responses")
        );
    }

    #[test]
    fn rejects_headers_that_switchyard_sets() {
        let cases = [
            (
                "base_url = \"https://example.test/v1\"",
                "base_url = \"https://example.test/v1\"\n\
                 extra_headers = { AUTHORIZATION = \"Bearer custom-key\" }",
                "AUTHORIZATION",
            ),
            (
                "base_url = \"https://example.test\"",
                "base_url = \"https://example.test\"\n\
                 extra_headers = { \"X-Api-Key\" = \"custom-key\" }",
                "X-Api-Key",
            ),
            (
                "base_url = \"https://example.test\"",
                "base_url = \"https://example.test\"\n\
                 extra_headers = { \"ANTHROPIC-VERSION\" = \"custom-version\" }",
                "ANTHROPIC-VERSION",
            ),
        ];

        for (original, replacement, header) in cases {
            let configured = VALID_CONFIG.replacen(original, replacement, 1);
            let error = error_message(&configured);
            assert!(
                error.contains(&format!("extra_headers cannot set {header:?}")),
                "expected {header} to be rejected, got: {error}"
            );
        }
    }

    #[test]
    fn accepts_additional_headers() -> RunnerResult<()> {
        let configured = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\n\
             extra_headers = { X-Inference-Priority = \"batch\" }",
            1,
        );

        runner_from_toml(&configured)?;
        Ok(())
    }

    #[test]
    fn retry_budget_rejects_negative_values() {
        let invalid = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\nmax_retries = -1",
            1,
        );
        assert!(error_message(&invalid).contains("max_retries"));
    }

    #[test]
    fn retry_budget_rejects_excessive_values() {
        let invalid = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\nmax_retries = 11",
            1,
        );
        assert!(
            error_message(&invalid).contains("llm client primary max_retries must be at most 10")
        );
    }

    #[test]
    fn api_key_environment_reference_is_validated() {
        let missing = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\napi_key_env = \"SWITCHYARD_CONFIG_TEST_KEY_THAT_IS_NOT_SET\"",
            1,
        );
        assert!(error_message(&missing).contains("SWITCHYARD_CONFIG_TEST_KEY_THAT_IS_NOT_SET"));

        const EMPTY_KEY_ENV: &str = "SWITCHYARD_CONFIG_TEST_EMPTY_KEY";
        unsafe {
            // "unsafe" is for concurrent reads and writes, very rare
            std::env::set_var(EMPTY_KEY_ENV, "");
        }
        let empty = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            &format!("base_url = \"https://example.test/v1\"\napi_key_env = \"{EMPTY_KEY_ENV}\""),
            1,
        );
        let message = error_message(&empty);
        unsafe {
            std::env::remove_var(EMPTY_KEY_ENV);
        }
        assert!(message.contains("is empty"));

        // macOS reads `FOO` for the name `FOO=x`, so the config would use another variable. A
        // name with `=` is often a pasted `NAME=key` line, so the error leaves it out.
        let with_equals = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\napi_key_env = \"NVIDIA_API_KEY=DUMMY_SECRET_DO_NOT_LOG\"",
            1,
        );
        let message = error_message(&with_equals);
        assert!(message.contains("llm client primary api_key_env must not contain '=' or NUL"));
        assert!(!message.contains("DUMMY_SECRET_DO_NOT_LOG"), "{message}");
    }

    // `VarError::NotUnicode` holds the variable's value, so printing that error prints the key.
    #[cfg(any(unix, windows))]
    #[test]
    fn invalid_unicode_api_key_is_not_printed() {
        const RAW_KEY_ENV: &str = "SWITCHYARD_CONFIG_TEST_RAW_KEY";
        #[cfg(unix)]
        let raw = {
            use std::os::unix::ffi::OsStringExt;
            let mut bytes = b"DUMMY_SECRET_DO_NOT_LOG".to_vec();
            bytes.push(0xff);
            std::ffi::OsString::from_vec(bytes)
        };
        #[cfg(windows)]
        let raw = {
            use std::os::windows::ffi::OsStringExt;
            let mut words: Vec<_> = "DUMMY_SECRET_DO_NOT_LOG".encode_utf16().collect();
            words.push(0xd800);
            std::ffi::OsString::from_wide(&words)
        };
        unsafe {
            // "unsafe" is for concurrent reads and writes, very rare
            std::env::set_var(RAW_KEY_ENV, raw);
        }
        let result = read_api_key("llm client fixture", RAW_KEY_ENV);
        unsafe {
            std::env::remove_var(RAW_KEY_ENV);
        }
        let error = result.expect_err("invalid Unicode credential").to_string();
        assert!(error.contains("not valid Unicode"), "{error}");
        assert!(!error.contains("DUMMY_SECRET_DO_NOT_LOG"), "{error}");
    }

    #[test]
    fn forward_auth_rejects_conflicting_credentials() {
        let competing_auth = VALID_CONFIG.replacen(
            "base_url = \"https://example.test/v1\"",
            "base_url = \"https://example.test/v1\"\n\
                 forward_auth = true\n\
                 api_key_env = \"UNUSED_TEST_KEY\"",
            1,
        );
        assert!(
            error_message(&competing_auth).contains("cannot set both forward_auth and api_key_env")
        );

        let static_auth = VALID_CONFIG.replacen(
            "base_url = \"https://example.test\"",
            "base_url = \"https://example.test\"\n\
                 forward_auth = true\n\
                 extra_headers = { Authorization = \"static-value\" }",
            1,
        );
        assert!(error_message(&static_auth).contains("extra_headers cannot set \"Authorization\""));

        let static_beta = static_auth.replace("Authorization", "anthropic-beta");
        assert!(
            error_message(&static_beta).contains("extra_headers cannot set \"anthropic-beta\"")
        );

        for header in ["chatgpt-account-id", "x-openai-fedramp"] {
            let static_context = VALID_CONFIG.replacen(
                "base_url = \"https://example.test/v1\"",
                &format!(
                    "base_url = \"https://example.test/v1\"\n\
                     forward_auth = true\n\
                     extra_headers = {{ \"{header}\" = \"static-value\" }}"
                ),
                1,
            );
            assert!(
                error_message(&static_context)
                    .contains(&format!("extra_headers cannot set \"{header}\""))
            );
        }
    }

    /// Returns a config whose `mixed` route has a GPT target on a Responses client and a Claude
    /// target on a Messages client at `messages_url`. Its `claude` route uses Claude only.
    fn mixed_forwarding_config(messages_url: &str) -> String {
        format!(
            r#"
schema_version = 1

[llm_clients.responses]
format = "openai_responses"
base_url = "https://gateway.example.test/v1"
forward_auth = true

[llm_clients.messages]
format = "anthropic_messages"
base_url = "{messages_url}"
forward_auth = true

[targets]
gpt = {{ id = "gpt/model", llm_client = "responses" }}
claude = {{ id = "claude/model", llm_client = "messages" }}

[routes.mixed]
id = "switchyard/mixed"
type = "random"
targets = ["gpt", "claude"]

[routes.claude]
id = "switchyard/claude"
type = "passthrough"
target = "claude"
"#
        )
    }

    /// A forwarding route can mix OpenAI and Anthropic clients only when they all use the same
    /// scheme, host, and port.
    #[test]
    fn forwarding_route_mixes_formats_only_on_one_host() -> RunnerResult<()> {
        // Same host, different paths: the mixed route serves OpenAI callers, and the route that
        // uses only the Messages client keeps serving Messages callers.
        let runner = runner_from_toml(&mixed_forwarding_config("https://gateway.example.test"))?;
        let caller_auth = |id| runner.route(id).and_then(Route::caller_auth);
        assert_eq!(
            caller_auth("switchyard/mixed"),
            Some(CallerAuthKind::OpenAi)
        );
        assert_eq!(
            caller_auth("switchyard/claude"),
            Some(CallerAuthKind::Anthropic)
        );

        // A different host, port, or scheme fails, and the error names it.
        for other in [
            "https://api.anthropic.test",
            "https://gateway.example.test:8443",
            "http://gateway.example.test",
        ] {
            let error = error_message(&mixed_forwarding_config(other));
            assert!(
                error.contains("different origins") && error.contains(other),
                "{error}"
            );
        }
        Ok(())
    }

    const ADVISOR_CONFIG: &str = r#"
schema_version = 1

[llm_clients.anthropic]
format = "anthropic_messages"
base_url = "https://example.test"

[targets.executor]
id = "executor/model"
llm_client = "anthropic"

[targets.advisor]
id = "advisor/model"
llm_client = "anthropic"

[routes.gated]
id = "switchyard/advisor"
type = "advisor"
executor_target = "executor"
advisor_target = "advisor"
"#;

    #[test]
    fn advisor_route_parses_with_defaults_and_builds() -> RunnerResult<()> {
        let state = runner_from_toml(ADVISOR_CONFIG)?;
        let route = state
            .route("switchyard/advisor")
            .expect("advisor route should exist");
        let models = route.models();
        // The gate calls the executor through `efficient`; `any` keeps it in the
        // route's last-resort pool.
        assert_eq!(
            models.models_for(&Category::Efficient),
            [ModelId::from("executor")]
        );
        assert_eq!(
            models.models_for(&Category::Any),
            [ModelId::from("executor")]
        );
        assert_eq!(
            models.models_for(&Category::Judge),
            [ModelId::from("advisor")]
        );
        assert_eq!(
            state
                .models()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            ["switchyard/advisor"]
        );
        Ok(())
    }

    #[test]
    fn advisor_route_accepts_every_gate_knob() -> RunnerResult<()> {
        let tuned = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            concat!(
                "advisor_target = \"advisor\"\n",
                "reviewer_system_prompt = \"review it\"\n",
                "redo_feedback_prefix = \"REVIEWER SAYS: \"\n",
                "gate_trigger = \"pattern\"\n",
                "gate_trigger_pattern = 'task_complete[\"\\s>:]*true'\n",
                "max_reviews = 2\n",
                "gate_stall_turns = 40\n",
                "gate_min_tool_results = 1\n",
                "advisor_max_tokens = 1024\n",
                "advisor_temperature = 0.0\n",
                "transcript_max_chars = 100000\n",
                "fail_open = false\n",
                "context_window = 200000\n",
                "tool_calling = true\n",
                "reasoning = true",
            ),
        );
        runner_from_toml(&tuned)?;
        Ok(())
    }

    #[test]
    fn advisor_route_rejects_unknown_keys() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"advisor\"\nbogus_field = 1",
        );
        assert!(error_message(&invalid).contains("bogus_field"));
    }

    #[test]
    fn advisor_route_requires_both_targets() {
        let missing = ADVISOR_CONFIG.replace("advisor_target = \"advisor\"\n", "");
        assert!(error_message(&missing).contains("advisor_target"));
    }

    #[test]
    fn advisor_route_rejects_unknown_target() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"missing\"",
        );
        assert!(error_message(&invalid).contains("missing"));
    }

    #[test]
    fn advisor_route_rejects_invalid_pattern() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"advisor\"\ngate_trigger = \"pattern\"\ngate_trigger_pattern = \"(unclosed\"",
        );
        assert!(error_message(&invalid).contains("not a valid regex"));
    }

    #[test]
    fn advisor_route_rejects_pattern_without_pattern_trigger() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"advisor\"\ngate_trigger_pattern = \"done\"",
        );
        assert!(
            error_message(&invalid)
                .contains("gate_trigger_pattern requires gate_trigger = \"pattern\"")
        );
    }

    #[test]
    fn advisor_route_pattern_trigger_requires_pattern() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"advisor\"\ngate_trigger = \"pattern\"",
        );
        assert!(error_message(&invalid).contains("non-empty gate_trigger_pattern"));
    }

    #[test]
    fn advisor_route_rejects_zero_max_reviews() {
        let invalid = ADVISOR_CONFIG.replace(
            "advisor_target = \"advisor\"",
            "advisor_target = \"advisor\"\nmax_reviews = 0",
        );
        assert!(error_message(&invalid).contains("max_reviews must be at least 1"));
    }
}
