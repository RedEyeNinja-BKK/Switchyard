// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One configured algorithm and the clients that serve its targets.

use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use libsy::{Algorithm, LibsyError, RoutingOutcome, RuntimeModels};
use serde::Deserialize;
use serde_json::Value;
use switchyard_llm_client::{
    AuxiliaryOperation, ClientRouter, DailyRequestAllowance, RunObserver, TerminalPolicy,
    TranslatingLlmClient,
};
use switchyard_protocol::{
    LlmClientError, ModelId, Request, Response, RoutedLlmClient, WireFormat,
};
use thiserror::Error;

use crate::DecisionTarget;
use crate::config::EligibleLanes;
use crate::eligibility::{EligibilityPolicy, has_target_requirements};
use crate::request_fit;

/// Capabilities declared for one route or one target.
///
/// `GET /v1/models` includes `context_window`, `tool_calling`, and `vision` in each
/// standard `data` entry, using `null` for unset values. It omits `reasoning`.
/// The server rejects tool inputs, reasoning controls, or images when the
/// corresponding declaration is explicitly `false` for the selected route.
///
/// The same struct describes a **target**, and that is deliberate. A route is a promise
/// about the set of targets behind it; a target is a fact about one endpoint. A pool whose
/// members disagree about modality (a free pool carrying both text-only and vision models)
/// cannot be described by the route-level flags alone, because the route flag is the OR over
/// its pool — it admits an image and then dispatches it to a member that cannot read one.
/// Carrying the target-level declaration in the same shape is what lets the candidate filter
/// and the `/v1/models` projection read one vocabulary.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelCapabilities {
    pub context_window: Option<u32>,
    pub tool_calling: Option<bool>,
    /// Whether the routed model accepts reasoning controls, as declared in config.
    pub reasoning: Option<bool>,
    /// Whether the routed model accepts image input, as declared in config.
    pub vision: Option<bool>,
    /// Whether the routed model accepts video input, as declared in config.
    ///
    /// Deliberately separate from `vision`: an image-capable target need not be
    /// video-capable, and the providers that serve the two are not the same. Absent means
    /// "cannot accept video", which is the one modality where absence is a refusal rather
    /// than a permission.
    pub video: Option<bool>,
    /// Which video carriers the model accepts, when video is declared.
    ///
    /// Only meaningful alongside `video = Some(true)`; a target declaring video must state
    /// its carriers, because "can read video" without saying which carrier leaves the same
    /// ambiguity the boolean has. Absent on a video-capable target means both carriers,
    /// matching the image rule for deployments that predate the distinction.
    pub video_carrier: Option<MediaCarrier>,
    /// Which image carriers the model accepts, when vision is declared.
    ///
    /// Absent means both, because a deployment that predates carriers declares images and
    /// means both.
    pub image_carrier: Option<MediaCarrier>,
    /// Whether this endpoint can accept a request that replays an earlier tool call.
    ///
    /// A wire fact, not a route promise, and narrower than `tool_calling`: a surface can
    /// accept tool definitions and still be unable to continue a transaction. `false` skips
    /// the target for a request carrying tool lineage; absence states nothing and admits it.
    pub tool_call_replay: Option<bool>,
}

/// The two ways media reaches a provider, which are not the same capability.
///
/// A data URL and an `https://` URL are served by different provider paths: one is fetched
/// by the provider from this deployment's request, the other by the provider on its own.
/// A target that reads inline bytes may be unable to fetch a remote URL at all, so a single
/// boolean would promise a carrier the endpoint does not have.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MediaCarrier {
    /// Inline bytes in the request: a `data:` URL or base64 payload.
    Inline,
    /// The provider fetches the media itself from a URL.
    Remote,
    /// Both carriers are served.
    #[default]
    Both,
}

impl MediaCarrier {
    /// The carrier a request is checked against when the config states none.
    ///
    /// A route or target that predates carriers declared a medium and meant both, so the
    /// default must be the permissive end rather than an empty set.
    pub const DEFAULT: Self = Self::Both;

    /// Whether this carrier set admits a request carrying `remote` media.
    pub const fn admits_remote(self) -> bool {
        matches!(self, Self::Remote | Self::Both)
    }

    /// Whether this carrier set admits a request carrying inline media.
    pub const fn admits_inline(self) -> bool {
        matches!(self, Self::Inline | Self::Both)
    }

    /// The individual carriers this set covers, so a caller can require each one.
    pub const fn carriers(self) -> &'static [Self] {
        match self {
            Self::Inline => &[Self::Inline],
            Self::Remote => &[Self::Remote],
            Self::Both => &[Self::Inline, Self::Remote],
        }
    }

    /// Whether this carrier set covers `carrier`.
    ///
    /// Distinct from equality on purpose: asking whether a set *includes* a carrier is the
    /// question a route's promise asks of its targets, and `Both` is the only set that
    /// includes `Both`.
    pub const fn includes(self, carrier: Self) -> bool {
        match carrier {
            Self::Both => matches!(self, Self::Both),
            Self::Inline => self.admits_inline(),
            Self::Remote => self.admits_remote(),
        }
    }

    /// The carriers covered by either set.
    ///
    /// This is the union a composite needs: it can serve a request only through one of its
    /// children, so what it can promise is what the children between them accept. `Inline`
    /// and `Remote` together are `Both`, and `Both` absorbs the other two.
    pub const fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Both, _) | (_, Self::Both) => Self::Both,
            (Self::Inline, Self::Remote) | (Self::Remote, Self::Inline) => Self::Both,
            (carrier, _) => carrier,
        }
    }
}

/// Caller credential family required by a forwarded-auth route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CallerAuthKind {
    Anthropic,
    OpenAi,
}

impl CallerAuthKind {
    /// Stable provider name used by the server compatibility API.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
        }
    }

    const fn accepts(self, wire_format: WireFormat) -> bool {
        matches!(
            (self, wire_format),
            (Self::Anthropic, WireFormat::AnthropicMessages)
                | (
                    Self::OpenAi,
                    WireFormat::OpenAiChat | WireFormat::OpenAiResponses
                )
        )
    }
}

/// Exact upstream model and client used for an auxiliary provider operation.
#[derive(Clone)]
pub struct AuxiliaryTarget {
    pub model: ModelId,
    pub client: Arc<TranslatingLlmClient>,
}

/// Error returned while loading or executing configured routes.
#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("{message}")]
    Configuration {
        message: String,
        #[source]
        source: Option<Box<dyn Error + Send + Sync>>,
    },
    #[error("unknown route model {0:?}")]
    UnknownRouteModel(String),
    #[error("caller format is incompatible with {} credentials", .0.as_str())]
    IncompatibleCallerFormat(CallerAuthKind),
    #[error("route has no compatible target for the auxiliary operation")]
    AuxiliaryUnsupported,
    #[error(transparent)]
    Algorithm(#[from] LibsyError),
    #[error(transparent)]
    Client(#[from] LlmClientError),
}

impl RunnerError {
    pub(crate) fn configuration(message: impl Into<String>) -> Self {
        Self::Configuration {
            message: message.into(),
            source: None,
        }
    }

    pub(crate) fn configuration_source(
        message: impl Into<String>,
        source: impl Error + Send + Sync + 'static,
    ) -> Self {
        Self::Configuration {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }
}

/// A configured algorithm and the per-target clients its calls resolve through.
pub(crate) struct ExecutionLane {
    algorithm: Arc<dyn Algorithm>,
    // Resolves each offloaded call to the client configured for the target the algorithm
    // selected. A route is a synthetic model with no upstream of its own, so this is a
    // per-target lookup, never one client serving the whole route.
    clients: ClientRouter,
    anthropic_auxiliary_target: Option<AuxiliaryTarget>,
    responses_auxiliary_target: Option<AuxiliaryTarget>,
    // Read by the configuration builder, which needs the primary pool's model set before
    // the lane is moved into its route: the terminal tiers' declared domains are claims
    // about that pool, so validating them cannot use the terminal lane's models.
    pub(crate) models: Arc<RuntimeModels>,
}

impl ExecutionLane {
    pub(crate) fn new(
        algorithm: Arc<dyn Algorithm>,
        clients: ClientRouter,
        anthropic_auxiliary_target: Option<AuxiliaryTarget>,
        responses_auxiliary_target: Option<AuxiliaryTarget>,
        models: RuntimeModels,
    ) -> Self {
        Self {
            algorithm,
            clients,
            anthropic_auxiliary_target,
            responses_auxiliary_target,
            models: Arc::new(models),
        }
    }
}

struct EligibilityExecution {
    policy: EligibilityPolicy,
    lanes: EligibleLanes,
}

/// A route's declared terminal legs, and the boundary policy governing each one.
///
/// The terminal legs are kept out of the ranked candidate set on purpose: they are a last
/// resort, not a peer. A leg written as a candidate would be ranked with its peers and would
/// serve whenever the pool was merely busy, which is the escalation the tier exists to prevent.
///
/// A tier is a *set* rather than a single target because the members of one tier are peers of
/// one another: `smart-nt` is the shape this exists for - two provider-neutral free leaves
/// compete as one pool, and a metered leg is reached only when none of them can answer.
pub(crate) struct TerminalTiers {
    /// One lane per declared tier, in escalation order.
    pub(crate) lanes: Vec<Arc<ExecutionLane>>,
    /// Which evidence may spend the first tier.
    pub(crate) policy: TerminalPolicy,
    /// The policy governing each tier's own boundary, aligned with `lanes`.
    ///
    /// An absent or short list is not a silent downgrade: configuration refuses a count that
    /// does not match, so what is stored is either the full declaration or nothing.
    pub(crate) policies: Vec<TerminalPolicy>,
}

impl TerminalTiers {
    /// The policy that governs the boundary leaving `tier`.
    fn policy_leaving(&self, tier: usize) -> TerminalPolicy {
        self.policies.get(tier).copied().unwrap_or(self.policy)
    }
}

/// A configured route with optional target eligibility checks.
#[derive(Clone)]
pub struct Route {
    standard: Arc<ExecutionLane>,
    eligibility: Option<Arc<EligibilityExecution>>,
    targets: Arc<HashMap<ModelId, DecisionTarget>>,
    caller_auth: Option<CallerAuthKind>,
    capabilities: ModelCapabilities,
    infra: Option<libsy::InfraPolicy>,
    terminal: Option<Arc<TerminalTiers>>,
    /// The counters governing this route's targets, by runtime model id.
    ///
    /// Read-only on this path: the strict terminal policy asks each counter its own three-state
    /// question rather than inferring an answer from an attempt's outcome. A model with no
    /// counter is absent, and absence is unknown, never spent.
    allowances: Arc<HashMap<ModelId, Arc<DailyRequestAllowance>>>,
    /// The route's allowance domains, as groups of primary model ids.
    ///
    /// Empty means one domain over the capable set, which is the strongest statement a
    /// deployment that never grouped its targets can make.
    ///
    /// Configuration always supplies exactly one domain spanning the whole primary model set,
    /// and that costs the rule nothing: the strict predicate requires *every* member of *every*
    /// domain to be spent, so a partition of a set and the set itself give the same answer.
    /// The plural shape is kept because it is the vocabulary the rule is written in and because
    /// a grouping declaration should not have to change the policy to be honoured. No config
    /// path produces more than one domain today; this note is the record of that rather than a
    /// claim to the contrary.
    domains: Vec<Vec<ModelId>>,
    /// What each target of this route declares it can accept.
    ///
    /// The route's own `capabilities` is the promise its pool makes; this is the fact about
    /// each member. A mixed pool (a free lane holding both text-only and vision models) is
    /// admitted by the route flag and must still not receive an image on the text-only member,
    /// which is why the candidate list is narrowed per request from these declarations rather
    /// than from the route's.
    target_capabilities: Arc<HashMap<ModelId, ModelCapabilities>>,
}

/// The selected model and untouched response produced by a route execution.
pub struct RunOutput {
    pub selected_model: ModelId,
    pub response: Response,
}

impl Route {
    /// Creates a fully configured execution route.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        algorithm: Arc<dyn Algorithm>,
        clients: ClientRouter,
        caller_auth: Option<CallerAuthKind>,
        capabilities: ModelCapabilities,
        anthropic_auxiliary_target: Option<AuxiliaryTarget>,
        responses_auxiliary_target: Option<AuxiliaryTarget>,
        targets: Vec<DecisionTarget>,
        models: RuntimeModels,
    ) -> Self {
        let models = models.with_provider_models(
            targets
                .iter()
                .map(|target| (ModelId::from(target.target.as_str()), target.model.clone()))
                .collect(),
        );
        Self::from_lane(
            ExecutionLane::new(
                algorithm,
                clients,
                anthropic_auxiliary_target,
                responses_auxiliary_target,
                models,
            ),
            caller_auth,
            capabilities,
            targets,
        )
    }

    pub(crate) fn from_lane(
        lane: ExecutionLane,
        caller_auth: Option<CallerAuthKind>,
        capabilities: ModelCapabilities,
        targets: Vec<DecisionTarget>,
    ) -> Self {
        let targets = targets
            .into_iter()
            .map(|target| (ModelId::from(target.target.as_str()), target))
            .collect();
        Self {
            standard: Arc::new(lane),
            eligibility: None,
            targets: Arc::new(targets),
            caller_auth,
            capabilities,
            infra: None,
            terminal: None,
            allowances: Arc::new(HashMap::new()),
            domains: Vec::new(),
            // Empty until configuration supplies per-target declarations, which reads as
            // "nothing was declared" and narrows nothing.
            target_capabilities: Arc::new(HashMap::new()),
        }
    }

    /// Attaches the per-target capability declarations the candidate filter reads.
    pub(crate) fn with_target_capabilities(
        mut self,
        capabilities: HashMap<ModelId, ModelCapabilities>,
    ) -> Self {
        self.target_capabilities = Arc::new(capabilities);
        self
    }

    /// Attaches a separately authorized terminal tier.
    ///
    /// The policy, the declared domains and the scope map all describe the *primary* pool, which
    /// is the pool the terminal tier is a fallback for. They are resolved at configuration time so
    /// the execution path only has to supply what the request itself measured.
    pub(crate) fn with_terminal_tiers(
        mut self,
        lanes: Vec<Arc<ExecutionLane>>,
        policy: TerminalPolicy,
        policies: Vec<TerminalPolicy>,
    ) -> Self {
        self.terminal = Some(Arc::new(TerminalTiers {
            lanes,
            policy,
            policies,
        }));
        self
    }

    /// Attaches the counters and declared allowance domains the terminal policy judges against.
    ///
    /// Separate from `with_terminal_tiers` because a route without a terminal leg still has
    /// counters, and because the domains are a statement about the *primary* pool: they are
    /// resolved from the route's own group declaration, not from the tier it escalates to.
    pub(crate) fn with_allowance_evidence(
        mut self,
        allowances: Arc<HashMap<ModelId, Arc<DailyRequestAllowance>>>,
        domains: Vec<Vec<ModelId>>,
    ) -> Self {
        self.allowances = allowances;
        self.domains = domains;
        self
    }

    pub(crate) fn with_eligibility(
        mut self,
        policy: EligibilityPolicy,
        lanes: EligibleLanes,
    ) -> Self {
        self.eligibility = Some(Arc::new(EligibilityExecution { policy, lanes }));
        self
    }

    fn select_lane(&self, request: &Request) -> Result<Arc<ExecutionLane>, RunnerError> {
        if let Some(eligibility) = &self.eligibility {
            let required = eligibility.policy.admit(request)?;
            let lane = if required.required_labels().is_empty() {
                Arc::clone(&self.standard)
            } else {
                eligibility
                    .lanes
                    .select(required.required_labels(), &self.standard)?
            };
            tracing::debug!(
                switchyard.route = request.llm_request.model.as_deref().unwrap_or_default(),
                switchyard.algorithm = self.algorithm_name(),
                eligibility.required_label_count = required.required_labels().len(),
                "eligible targets selected"
            );
            return Ok(lane);
        }
        if has_target_requirements(request) {
            return Err(LlmClientError::InvalidRequest {
                message: "route does not accept target requirements".to_string(),
            }
            .into());
        }
        Ok(Arc::clone(&self.standard))
    }

    /// Returns the configured libsy algorithm name.
    pub fn algorithm_name(&self) -> &str {
        self.standard.algorithm.name()
    }

    /// Returns model-list capability metadata.
    pub fn capabilities(&self) -> ModelCapabilities {
        self.capabilities
    }

    /// Returns the forwarded caller credential family.
    pub fn caller_auth(&self) -> Option<CallerAuthKind> {
        self.caller_auth
    }

    /// Returns non-secret metadata for a configured LLM target, including judges.
    pub fn target(&self, selected: &ModelId) -> Option<&DecisionTarget> {
        self.targets.get(selected)
    }

    /// Resolves a selected model to this route's non-secret target metadata.
    pub(crate) fn decision_target(&self, model: &ModelId) -> Option<DecisionTarget> {
        self.target(model).cloned()
    }

    /// The provider model that serves `selected`, or `selected` itself when it names no
    /// target of this route.
    pub fn provider_model<'a>(&'a self, selected: &'a ModelId) -> &'a ModelId {
        self.targets
            .get(selected)
            .map(|target| &target.model)
            .unwrap_or(selected)
    }

    /// Returns the models grouped for the standard execution lane.
    pub fn models(&self) -> &RuntimeModels {
        &self.standard.models
    }

    /// Rejects a caller format incompatible with forwarded credentials.
    pub fn check_caller_format(&self, input_format: WireFormat) -> Result<(), RunnerError> {
        if let Some(kind) = self.caller_auth
            && !kind.accepts(input_format)
        {
            return Err(RunnerError::IncompatibleCallerFormat(kind));
        }
        Ok(())
    }

    /// Whether a primary attempt record authorizes entering the first terminal tier.
    ///
    /// This is the actual terminal authorization boundary. It asks the policy about the *primary
    /// pool* using the evidence the request itself produced or the deployment declared, and
    /// nothing inferred from tiers:
    ///
    /// * the capable set - the primary models this request could be dispatched to at all;
    /// * dispatchability - every capable target, since the primary walk has already finished, so
    ///   anything it did not dispatch is explained by the trace rather than by a live block;
    /// * the attempt record - which targets were tried, how each ended, and what the provider
    ///   said about its allowance;
    /// * declared group membership, which is the route's own statement of its allowance domains.
    ///
    /// `capable` is the lane's model set AFTER the per-target gate has run, which is the set the
    /// walk was allowed to try. The un-narrowed lane would be the wrong set in both directions:
    /// a member withheld for this request still counts as pool membership, so its absence from
    /// the attempt record reads as a coverage gap the trace cannot explain, and a pool the gate
    /// emptied is not empty, so the policy's "nothing could serve this request even with
    /// unlimited capacity" refusal never fires and a paid leg is bought for a request the free
    /// pool never had a chance at.
    ///
    /// A request whose category selects nothing, or whose every member the gate withheld, is
    /// never terminal-worthy: an empty capable set is a request-fit fact, and the policy refuses
    /// it by construction.
    ///
    /// A route that declares no groups is one domain over its capable set, which is the
    /// strongest statement its configuration supports.
    fn terminal_authorization(
        &self,
        tier: &TerminalTiers,
        admitted: &RuntimeModels,
        trace: &switchyard_llm_client::AttemptTrace,
        domains: &[Vec<ModelId>],
    ) -> Option<&'static str> {
        self.terminal_authorization_under(tier.policy, admitted, trace, domains)
    }

    /// [`Self::terminal_authorization`] under an explicit boundary policy.
    ///
    /// The policy is a parameter rather than a field read because the boundary being crossed
    /// decides it: the entry claim is the route's own, and every later claim is about the tier
    /// being left. A terminal tier is one domain, so callers judging a tier pass nothing and the
    /// tier's capable set is judged whole.
    fn terminal_authorization_under(
        &self,
        policy: TerminalPolicy,
        admitted: &RuntimeModels,
        trace: &switchyard_llm_client::AttemptTrace,
        domains: &[Vec<ModelId>],
    ) -> Option<&'static str> {
        let capable_models = admitted.models_for(&switchyard_protocol::Category::Any);
        let capable: Vec<&str> = capable_models.iter().map(ModelId::as_str).collect();
        // The walk has ended, so every capable target is dispatchable in the sense the policy
        // asks about: what stopped a target being tried is in the trace, not a live block this
        // function could re-read. Reporting the full capable set is therefore the honest answer,
        // and the policy's own coverage rule decides whether the trace explains the gaps.
        let dispatchable: Vec<&str> = capable.clone();
        switchyard_llm_client::authorize_terminal(
            &capable,
            &dispatchable,
            trace.attempts(),
            policy,
            &domains
                .iter()
                .map(|group| group.iter().map(ModelId::as_str).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            // The credential that serves a target, as far as the deployment states it. The
            // counter's own quota group is that identity: two targets sharing one counter are
            // drawing on one provider budget by construction, which is exactly the fact the
            // coverage rule needs. A target with no counter has no stated credential here, and
            // answering `None` keeps the policy's fail-closed branch rather than inventing one.
            |model| {
                self.allowances
                    .get(&ModelId::from(model))
                    .map(|allowance| allowance.group().to_string())
            },
            // No primary target is quota-blocked at this point. A block is a live admission
            // decision owned by the walk, and the walk has already consumed every one of them by
            // finishing; re-reading a block here would report a state this call cannot observe.
            |_model| false,
            // The counter's own three-state answer. `spent_today` returns `Some(true)` only when
            // the ledger is readable and at zero, `Some(false)` when it has room, and `None` when
            // it cannot be read. Only the affirmative reading counts: an unreadable ledger also
            // reports no remainder, so reading the figure alone would turn "this deployment
            // cannot say" into "the budget is spent" and buy the terminal tier on a broken file.
            |model| {
                self.allowances
                    .get(&ModelId::from(model))
                    .is_some_and(|allowance| allowance.spent_today() == Some(true))
            },
        )
    }

    /// The per-target gate for one request, as a reusable predicate.
    ///
    /// Every path that physically dispatches applies this, not only [`Self::execute`]: an
    /// admission rule enforced on one path and not another is a rule the other path opts
    /// out of.
    ///
    /// A name missing from the map is a target that cannot declare at all — `[decision_targets]`
    /// carries no capability fields, so its judges are absent by construction — and it is
    /// judged on the empty declaration rather than admitted outright. Admitting it was wrong in
    /// the one direction that matters: an unknown target then accepted video, which a target
    /// that declared nothing refuses. Refusing it would take the judge and the text-only legacy
    /// lanes down. The empty declaration answers both — text and images behave exactly as they
    /// always have, and a medium nobody declared capable is refused. Audio stays undecided here
    /// by design: it travels on its own lanes and is not this predicate's question.
    ///
    /// `Copy` is part of the return contract, not an incidental property. The terminal walk
    /// narrows once per tier, so a caller restricted to one use would be forced to derive a
    /// second gate — and two gates are exactly how a rule ends up enforced on one path and
    /// not another. It holds because every capture is a shared reference.
    fn admits<'a>(
        request: &'a Request,
        capabilities: &'a HashMap<ModelId, ModelCapabilities>,
    ) -> impl Fn(&ModelId) -> bool + Copy + 'a {
        move |model: &ModelId| {
            // An undeclared target is characterised as having declared nothing, not as unknown:
            // absent fields already mean "states nothing" on every target that has an entry, so
            // reading an absent *entry* the same way is one rule instead of two.
            let declared = capabilities.get(model).copied().unwrap_or_default();
            request_fit::unsupported_capability(
                declared,
                &request.llm_request,
                request.raw_request.as_ref().unwrap_or(&Value::Null),
            )
            .is_none()
        }
    }

    /// Executes the configured route without consuming or proxying streamed responses.
    ///
    /// The primary lane is always tried first, exactly as native does. A terminal declaration
    /// changes only what happens when that walk fails: instead of returning the primary failure
    /// immediately, the route asks [`Self::terminal_authorization`] whether the pool's own
    /// evidence proves it could not serve, and only then walks the declared tiers in order.
    ///
    /// Three properties are deliberate:
    ///
    /// * Native selection, state handling and response delivery are untouched. On the success
    ///   path this function is the old behaviour plus an unused record.
    /// * An algorithm is never re-run. Each terminal tier is a separate execution with its own
    ///   request preparation; nothing replays the primary decision.
    /// * A partially delivered response is never retried. The primary lane returns `Ok` as soon
    ///   as an attempt produces a response - including a stream - so a failure reaching this
    ///   point is pre-commit by construction, the same boundary native's fallback already uses.
    ///
    /// A tier that answers with a failure may be followed by the next one, but only on that
    /// tier's own evidence: whether the next boundary may be crossed is a fact about the legs
    /// just tried, not a claim carried over from the boundary above.
    pub async fn execute(
        &self,
        request: Request,
        observer: Option<RunObserver>,
    ) -> Result<RunOutput, RunnerError> {
        // The per-target gate. The route's own declaration decides whether this request may be
        // served at all (the server checks that at ingress); this decides which members of the
        // pool may receive it. A member that declared itself unable to accept the request is
        // not a candidate, and skipping it is a routing fact rather than a failure: the walk
        // continues to a member that can, and reports no candidate only when none can.
        let admit = Self::admits(&request, &self.target_capabilities);
        let lane = self.select_lane(&request)?;
        // The pool this request may actually use. Bound once and shared by dispatch and by the
        // terminal claim below: the two must judge the same set, or the claim is made about a
        // pool the walk was never allowed to try. `retaining_targets` consumes its receiver, so
        // the narrowed lane is built here rather than at each use.
        let admitted = Arc::new((*lane.models).clone().retaining_targets(admit));
        // The caller-owned buffer: it survives the failed walk, which is the only reason the
        // terminal question can be asked at all.
        let mut trace = switchyard_llm_client::AttemptTrace::default();
        let primary = switchyard_llm_client::run_with_trace(
            Arc::clone(&lane.algorithm),
            lane.clients.clone(),
            request.clone(),
            Arc::clone(&admitted),
            observer.clone(),
            &mut trace,
        )
        .await;
        let Some(tiers) = self.terminal.as_deref() else {
            let (selected_model, response) = primary?;
            return Ok(RunOutput {
                selected_model,
                response,
            });
        };
        let mut last_error = match primary {
            Ok((selected_model, response)) => {
                return Ok(RunOutput {
                    selected_model,
                    response,
                });
            }
            Err(error) => RunnerError::Algorithm(error),
        };
        // The entry claim is the route's own policy over the primary pool. It is judged on the
        // narrowed set, because that is the pool this request could reach: a member the gate
        // withheld was never a candidate, so its absence from the attempt record is the gate's
        // decision rather than a gap in coverage, and a pool emptied entirely by the gate is a
        // request-fit fact that refuses the claim by construction.
        let mut authorization =
            self.terminal_authorization(tiers, &admitted, &trace, &self.domains);
        // The narrowed view of the tier just walked. Each boundary is judged on the set that
        // tier's own walk was allowed to try, for the same reason the entry claim is: a member
        // withheld for this request was never a candidate, so judging it as pool membership
        // turns the gate's own decision into an unexplained coverage gap.
        let mut tier_admitted = admitted;
        for (index, tier) in tiers.lanes.iter().enumerate() {
            if index > 0 {
                // Judge the tier just left, on that tier's own attempts. `trace` currently holds
                // them: the failure path below swaps each tier's record in, so this is the
                // evidence the previous iteration produced and not a carry-over from the
                // primary walk. A tier is one domain, so nothing is declared and its capable set
                // is judged whole.
                authorization = self.terminal_authorization_under(
                    tiers.policy_leaving(index - 1),
                    &tier_admitted,
                    &trace,
                    &[],
                );
            }
            let Some(reason) = authorization else {
                // The pool's unavailability is not provable, so the caller keeps the failure it
                // actually saw rather than a terminal attempt nothing authorized.
                return Err(last_error);
            };
            tracing::info!(
                switchyard.terminal.authorization = reason,
                switchyard.terminal.tier = index + 1,
                switchyard.terminal.attempts = trace.attempts().len(),
                "primary pool proven unable to serve; entering terminal tier"
            );
            let mut tier_trace = switchyard_llm_client::AttemptTrace::default();
            // A terminal tier is judged by the same per-target gate as the primary pool: a
            // member that cannot accept this request is not a candidate here either, so an
            // escalation cannot smuggle in a target the pool above correctly refused. The
            // narrowed set is bound so the NEXT boundary judges exactly what this tier could
            // reach, rather than the declaration it was built from.
            let narrowed = Arc::new((*tier.models).clone().retaining_targets(admit));
            tier_admitted = Arc::clone(&narrowed);
            let attempt = switchyard_llm_client::run_with_trace(
                Arc::clone(&tier.algorithm),
                tier.clients.clone(),
                request.clone(),
                narrowed,
                observer.clone(),
                &mut tier_trace,
            )
            .await;
            match attempt {
                Ok((selected_model, response)) => {
                    return Ok(RunOutput {
                        selected_model,
                        response,
                    });
                }
                Err(error) => {
                    last_error = RunnerError::Algorithm(error);
                    // The tier's own record becomes the evidence for the next boundary. Swap it
                    // into the trace the loop judges from, so the claim is about THIS tier.
                    trace = tier_trace;
                }
            }
        }
        Err(last_error)
    }

    /// Completes routing-time calls without serving a post-routing completion.
    pub async fn decide(&self, request: Request) -> Result<RoutingOutcome, RunnerError> {
        let lane = self.select_lane(&request)?;
        // Routing-time calls are physical dispatches too. The judge and any coordinator a
        // classifier reaches must be judged by the same capability gate as a completion
        // candidate, or a mixed-modality request could be decided by a target that could
        // neither be asked nor charged for it.
        // Narrowing happens before `request` moves into the call: the predicate borrows it,
        // and `decide` consumes it by value.
        let models = {
            let admit = Self::admits(&request, &self.target_capabilities);
            Arc::new((*lane.models).clone().retaining_targets(admit))
        };
        switchyard_llm_client::decide(
            Arc::clone(&lane.algorithm),
            lane.clients.clone(),
            request,
            models,
        )
        .await
        .map_err(RunnerError::from)
    }

    pub(crate) fn with_infra(mut self, infra: Option<libsy::InfraPolicy>) -> Self {
        self.infra = infra;
        self
    }

    /// Apply the optional queue policy to a completed task decision.
    ///
    /// The host must hold its in-flight accounting lock through this call and the
    /// increment for the selected model. Ordinary `decide` leaves task routing unchanged.
    pub fn apply_infra(
        &self,
        outcome: &mut RoutingOutcome,
        signals: &switchyard_protocol::InfraSignals,
    ) -> Result<bool, RunnerError> {
        match &self.infra {
            Some(policy) => {
                let lane = self.select_lane(&outcome.request)?;
                let admit = Self::admits(&outcome.request, &self.target_capabilities);
                if outcome
                    .selected_model_ids
                    .iter()
                    .any(|model| {
                        !lane
                            .models
                            .models_for(&switchyard_protocol::Category::Any)
                            .contains(model)
                    })
                {
                    return Err(LlmClientError::InvalidRequest {
                        message: "target requirements changed after the routing decision".into(),
                    }
                    .into());
                }
                // A target that became unable to accept this request between the decision and
                // the dispatch must not be queued for it. Refused on the same terms the
                // dispatcher applies, so the queue never holds work the gate below would
                // reject.
                if outcome.selected_model_ids.iter().any(|model| !admit(model)) {
                    return Err(LlmClientError::InvalidRequest {
                        message: "target cannot accept this request after the routing decision"
                            .into(),
                    }
                    .into());
                }
                // The policy promotes the capable tier out of the lane it is given, so that
                // lane must be the same narrowed view the dispatcher will use. Handing it the
                // un-narrowed models let a promotion install a capable target that had already
                // been excluded for this request: the precheck above judges only the ids the
                // routing decision produced, and a spillover introduces a new one after it.
                // Narrowing first makes the promotion choose among targets that can serve.
                let admitted = Arc::new((*lane.models).clone().retaining_targets(admit));
                // A lane that declared only one category is malformed, and the policy is the
                // component that reports it, so that case must still reach the policy. A lane
                // that declared both but has a category left empty *only after narrowing* is a
                // different fact: the gate removed every member this request could use, so the
                // policy has no tier to cross between and no spillover can exist. Telling the
                // two apart keeps a malformed lane loud instead of silently routing as if
                // nothing were wrong.
                let both_declared = !lane
                    .models
                    .models_for(&switchyard_protocol::Category::Efficient)
                    .is_empty()
                    && !lane
                        .models
                        .models_for(&switchyard_protocol::Category::Capable)
                        .is_empty();
                let both_survived = !admitted
                    .models_for(&switchyard_protocol::Category::Efficient)
                    .is_empty()
                    && !admitted
                        .models_for(&switchyard_protocol::Category::Capable)
                        .is_empty();
                if both_declared && !both_survived {
                    return Ok(false);
                }
                policy
                    .apply(outcome, &admitted, signals)
                    .map_err(Into::into)
            }
            None => Ok(false),
        }
    }

    /// Routes with a host-owned client for routing-time LLM calls, such as judges.
    ///
    /// The host owns transport, credentials, and target request settings. Configured
    /// HTTP clients, target prompts, and decision clients are not used on this path.
    /// Algorithm state is retained for each target setup. No post-routing completion
    /// is dispatched. Target eligibility still applies to the host-owned path.
    pub async fn decide_with_client(
        &self,
        request: Request,
        client: Arc<dyn RoutedLlmClient>,
    ) -> Result<RoutingOutcome, RunnerError> {
        let lane = self.select_lane(&request)?;
        let models = {
            let admit = Self::admits(&request, &self.target_capabilities);
            Arc::new((*lane.models).clone().retaining_targets(admit))
        };
        switchyard_llm_client::decide(
            Arc::clone(&lane.algorithm),
            ClientRouter::single(client),
            request,
            models,
        )
        .await
        .map_err(RunnerError::from)
    }

    /// Executes a model-bearing provider operation through a compatible target.
    pub async fn call_auxiliary(
        &self,
        request: Request,
        operation: AuxiliaryOperation,
    ) -> Result<Value, RunnerError> {
        let lane = self.select_lane(&request)?;
        let target = match operation {
            AuxiliaryOperation::AnthropicCountTokens => &lane.anthropic_auxiliary_target,
            AuxiliaryOperation::ResponsesInputTokens | AuxiliaryOperation::ResponsesCompact => {
                &lane.responses_auxiliary_target
            }
        }
        .as_ref()
        .ok_or(RunnerError::AuxiliaryUnsupported)?;
        // An auxiliary operation is a physical dispatch to one pinned target. Counting
        // another model's tokens, or compacting another model's history, is a call made
        // against that model's own limits, so the same capability gate applies before the
        // request leaves. Refused rather than skipped: this path has no alternate to walk to.
        let admit = Self::admits(&request, &self.target_capabilities);
        if !admit(&target.model) {
            return Err(RunnerError::AuxiliaryUnsupported);
        }
        target
            .client
            .call_auxiliary(&target.model, request, operation)
            .await
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use switchyard_protocol::{
        ContentBlock, ImageSource, InfraSignals, MediaSource, Message, ModelInfraSignals, PoolLoad,
        Role, text_request,
    };

    use super::*;
    use crate::{Runner, require_target_labels};

    const PASSTHROUGH: &str = "type = 'passthrough'\ntarget = 'fast'";

    fn config(algorithm: &str) -> String {
        let mut source = String::from(
            "schema_version = 1\n[llm_clients.primary]\nformat = 'openai_chat'\nbase_url = 'https://example.test/v1'\n",
        );
        for name in ["fast", "capable", "judge"] {
            source.push_str(&format!(
                "\n[targets.{name}]\nid = '{name}'\nllm_client = 'primary'\nlabels = []\n\
                 [targets.approved_{name}]\nid = 'approved/{name}'\nllm_client = 'primary'\nlabels = ['private', 'customer_data']\n"
            ));
        }
        source.push_str(&format!(
            "\n[routes.test]\nid = 'route'\n{algorithm}\n\
             [routes.test.eligibility]\nscope = 'request'\n\
             [routes.test.eligibility.target_alternatives]\n"
        ));
        let spec: crate::AlgorithmSpec = toml::from_str(algorithm).expect("test algorithm");
        for target in spec.callable_target_names() {
            source.push_str(&format!("{target} = ['approved_{target}']\n"));
        }
        source
    }

    fn request(task: &str, labels: &[&str]) -> Request {
        let mut request = Request::default();
        request.metadata.get_or_insert_default().task_id = Some(task.into());
        require_target_labels(&mut request, labels).expect("trusted requirements");
        request
    }

    #[test]
    fn resolved_bindings_reuse_the_algorithm_and_standard_setup() {
        let source = config(PASSTHROUGH);
        let runner = Runner::from_toml(&source).expect("eligible route");
        let route = runner.route("route").expect("route");
        let cloned = route.clone();
        let private = route
            .select_lane(&request("one", &["private"]))
            .expect("private");
        let both = route
            .select_lane(&request("two", &["private", "customer_data"]))
            .expect("both labels");
        assert!(Arc::ptr_eq(&private, &both));
        assert!(Arc::ptr_eq(&private.algorithm, &both.algorithm));
        assert!(!Arc::ptr_eq(&private, &route.standard));
        assert_eq!(
            private.models.provider_model(&"approved_fast".into()),
            "approved/fast"
        );
        let shared = cloned
            .select_lane(&request("three", &["private"]))
            .expect("cloned route");
        assert!(Arc::ptr_eq(&private, &shared));

        let runner = Runner::from_toml(&source.replace("labels = []", "labels = ['private']"))
            .expect("standard models already approved");
        let route = runner.route("route").expect("route");
        let approved = route
            .select_lane(&request("one", &["private"]))
            .expect("approved");
        assert!(Arc::ptr_eq(&approved, &route.standard));
    }

    #[test]
    fn infra_rechecks_task_requirements_and_spills_only_to_approved_models() {
        let algorithm = "type = 'llm_classifier'\nclassifier_target = 'judge'\n\
            strong_target = 'capable'\nweak_target = 'fast'\nbase_threshold = 0.5";
        let source = format!(
            "{}\n[routes.test.infra]\nmax_signal_age_ms = 1000\n\
             min_waiting_requests = 4\nmax_capable_inflight = 2\n",
            config(algorithm).replace("scope = 'request'", "scope = 'task'")
        );
        let runner = Runner::from_toml(&source).expect("eligible queue policy");
        let route = runner.route("route").expect("route");
        let signals: InfraSignals = [
            ("fast", 8),
            ("capable", 0),
            ("approved_fast", 8),
            ("approved_capable", 0),
        ]
        .into_iter()
        .map(|(model, waiting)| {
            (
                model.into(),
                ModelInfraSignals {
                    load: Some(PoolLoad {
                        sampled_at: std::time::Instant::now(),
                        min_waiting: waiting,
                        max_waiting: waiting,
                        running: 0,
                    }),
                    ..Default::default()
                },
            )
        })
        .collect();

        let mut stale = RoutingOutcome::route_to("fast".into(), vec![], request("task", &[]));
        route
            .select_lane(&request("task", &["private"]))
            .expect("retain private");
        route
            .select_lane(&request("task", &["customer_data"]))
            .expect("accumulate requirements");
        let error = route
            .apply_infra(&mut stale, &signals)
            .expect_err("stale decision");
        assert!(
            error.to_string().contains("requirements changed"),
            "{error}"
        );

        for (task, initial, expected) in [
            ("other", "fast", "capable"),
            ("task", "approved_fast", "approved_capable"),
        ] {
            let mut outcome = RoutingOutcome::route_to(initial.into(), vec![], request(task, &[]));
            assert!(
                route
                    .apply_infra(&mut outcome, &signals)
                    .expect("approved spillover")
            );
            assert_eq!(
                outcome.selected_model_id().expect("selected model"),
                expected
            );
        }
    }

    #[tokio::test]
    async fn content_and_provider_metadata_do_not_classify_the_request() {
        let runner = Runner::from_toml(&config(PASSTHROUGH)).expect("eligible route");
        let route = runner.route("route").expect("route");
        let mut request = Request::default();
        request.llm_request.messages.push(Message::text(
            Role::User,
            "Synthetic confidential customer records.",
        ));
        request.raw_request = Some(json!({
            "metadata": {"switchyard.internal.required_target_labels": "[\"private\"]"},
            "restricted": true
        }));
        let ordinary = route
            .decide(request.clone())
            .await
            .expect("unmarked request");
        assert_eq!(ordinary.selected_model_id().expect("model"), "fast");
        require_target_labels(&mut request, ["private"]).expect("trusted requirements");
        let approved = route.decide(request).await.expect("approved request");
        assert_eq!(
            approved.selected_model_id().expect("model"),
            "approved_fast"
        );
    }

    /// A target absent from the capability map is judged as having declared nothing.
    ///
    /// This is the shape `[decision_targets]` produces: it has no capability fields, so its
    /// judges never enter the map. The three states are pinned together because the useful
    /// content is the comparison between them — an absent entry must answer exactly as an
    /// entry that declared nothing, and differently from one that promised the medium.
    ///
    /// The video case is the one that was wrong. Admitting absent entries made a target
    /// nothing was known about accept video, which a target that had declared nothing already
    /// refused: the less a deployment said about a target, the more it was allowed to receive.
    #[test]
    fn an_absent_capability_entry_answers_as_a_declared_nothing() {
        let capabilities: HashMap<ModelId, ModelCapabilities> = HashMap::new();
        let mut video_request = Request {
            llm_request: text_request(None, "describe this clip"),
            ..Request::default()
        };
        video_request.llm_request.messages = vec![Message::new(
            Role::User,
            vec![ContentBlock::Video {
                source: MediaSource::Url {
                    url: "https://example.test/clip.mp4".into(),
                    media_type: None,
                },
            }],
        )];
        let admit = Route::admits(&video_request, &capabilities);
        let absent = ModelId::from("judge");
        // A judge is absent from the map by construction; an entry that declared nothing is
        // the other half of the comparison.
        let declared_nothing: HashMap<ModelId, ModelCapabilities> =
            [(absent.clone(), ModelCapabilities::default())].into();
        let admit_declared_nothing = Route::admits(&video_request, &declared_nothing);
        assert_eq!(
            admit(&absent),
            admit_declared_nothing(&absent),
            "an absent entry and a declared-nothing entry must answer alike"
        );
        assert!(
            !admit(&absent),
            "an undeclared target must not accept video: absence states nothing, and a medium \
             nobody declared capable is refused"
        );

        // The positive control, without which a predicate that refused video outright would
        // satisfy the assertions above: a target that DID declare video must be admitted, so the
        // refusal is shown to be about the declaration rather than about the medium.
        let declared_video: HashMap<ModelId, ModelCapabilities> = [(
            absent.clone(),
            ModelCapabilities {
                video: Some(true),
                ..Default::default()
            },
        )]
        .into();
        assert!(
            Route::admits(&video_request, &declared_video)(&absent),
            "a target that declared video must admit a video request"
        );

        // The same absence must still admit text and images, or the judge and the legacy
        // text-only lanes would stop serving the requests they have always served.
        let mut image_request = Request {
            llm_request: text_request(None, "describe this screenshot"),
            ..Request::default()
        };
        image_request.llm_request.messages = vec![Message::new(
            Role::User,
            vec![ContentBlock::Image {
                source: ImageSource::Base64 {
                    media_type: Some("image/png".into()),
                    data: "iVBORw0KGgo=".into(),
                },
            }],
        )];
        assert!(
            Route::admits(&image_request, &capabilities)(&absent),
            "an absent entry states nothing about images, so an image request is permitted"
        );
        let text = Request {
            llm_request: text_request(None, "hello"),
            ..Request::default()
        };
        assert!(
            Route::admits(&text, &capabilities)(&absent),
            "an absent entry must still admit text"
        );
    }
}
