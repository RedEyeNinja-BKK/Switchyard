// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration for specialized capability surfaces: embeddings, reranking,
//! speech, transcription, live streaming, music and spatial reasoning.
//!
//! These are not completion routes. They expose a contract (an embedding space, a
//! reranking budget, a voice and container) over an HTTP or WebSocket endpoint, and they
//! deliberately carry no routing, eligibility or fallback machinery: a request either
//! satisfies its declared contract or fails.
//!
//! Two embedding clients that agree on `dimensions` are still not interchangeable.
//! Vectors are only comparable within the space that produced them, so the contract
//! id travels with the client and is reported to callers rather than inferred.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use switchyard_llm_client::{
    AdmissionMargin, DailyRequestAllowance, GovernorKey, PacedQuota, QuotaGovernor, WindowLimits,
    allowance_path,
};

/// Widest vector `gemini-embedding-2` can produce.
pub const GEMINI_EMBEDDING_V2_MAX_DIMENSIONS: u32 = 3072;

/// Narrowest vector `gemini-embedding-2` can produce.
pub const GEMINI_EMBEDDING_V2_MIN_DIMENSIONS: u32 = 128;

/// Input-token limit `gemini-embedding-2` publishes.
pub const GEMINI_EMBEDDING_V2_INPUT_TOKENS: u32 = 8192;

/// Maximum thinking budget Google's Live API accepts, in tokens.
pub const GEMINI_LIVE_MAX_THINKING_BUDGET: u32 = 32768;

/// Whether a declared string is a plausible prebuilt voice name.
///
/// The shape is checked, not the catalogue: the provider is the authority on which names
/// exist, and an unknown name comes back as the provider's own error rather than as a
/// guessed list that would rot the moment a voice is added.
pub fn is_voice_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// One specialized capability endpoint.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityClientConfig {
    /// Wire contract this endpoint speaks.
    pub format: CapabilityFormat,
    /// Base URL of the capability service.
    pub base_url: String,
    /// Provider-side model or engine identifier.
    pub model: String,
    /// Path appended to `base_url` when the contract is not at its default path.
    #[serde(default)]
    pub endpoint_path: Option<String>,
    /// Environment variable holding this client's credential.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Deadline for one call, in seconds. Unset is the client's own default.
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
    /// Provider-side project whose counters this client's calls are charged to.
    ///
    /// The provider caps requests per project and physical model, so two clients that name
    /// one project and one model are one budget. Unset means this client is its own group,
    /// which keeps a single-client deployment unchanged.
    #[serde(default)]
    pub quota_group: Option<String>,
    /// Requests permitted per provider day for this client's physical model.
    ///
    /// One counter per (quota group, model), persisted under `[quota] state_dir`, so every
    /// capability of the model draws on one budget. A bounded fan-out spends one unit per
    /// physical call, not one per caller request.
    ///
    /// Enforced at dispatch by [`CapabilityBudget`]: a physical call that cannot reserve is
    /// refused with 429 and never reaches the provider.
    #[serde(default)]
    pub daily_request_limit: Option<u64>,
    /// Physical calls permitted per rolling minute for this client's model.
    ///
    /// Keyed on the wire, not the capability: `capability_budget_key` derives it from
    /// `format`, so a speech call does not spend an embedding window on the same model.
    #[serde(default)]
    pub requests_per_minute: Option<u64>,
    /// Input tokens permitted per rolling minute for this client's model.
    ///
    /// A physical call reserves its input's byte count, which is a sound upper bound on its
    /// token count, so the window cannot be over-spent by an underestimate. See
    /// [`CapabilityBudget`] for why that is the reason the admission margin is zero here.
    #[serde(default)]
    pub input_tokens_per_minute: Option<u64>,
    /// How this endpoint treats the data handed to it, as the operator declares it.
    ///
    /// This is a DECLARATION and it carries no gate. The egress filter that used to read it
    /// was removed on 2026-11-21 at the operator's direction, after it refused 27 of 29
    /// otherwise eligible requests; it is not coming back through this field. The key is
    /// accepted so a manifest written while that filter existed still loads, and so the
    /// declaration stays visible to the operator. Nothing in this crate refuses a request
    /// because of it.
    #[serde(default)]
    pub privacy: Option<EndpointPrivacy>,
}

/// How an endpoint treats the data handed to it.
///
/// Declared per endpoint, never inferred from a URL or a host name. Named to match the fork
/// declaration it replaces, so a manifest round-trips unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointPrivacy {
    /// The endpoint runs inside the operator's own boundary.
    Internal,
    /// A third party's free tier, which may retain or train on submitted content.
    ///
    /// Recorded, not enforced: see [`CapabilityClientConfig::privacy`].
    ThirdPartyFree,
}

impl CapabilityClientConfig {
    /// Full request URL for this client.
    pub fn url(&self, default_path: &str) -> String {
        let path = self
            .endpoint_path
            .clone()
            .unwrap_or_else(|| default_path.to_string());
        format!(
            "{}{}",
            self.base_url.trim_end_matches('/'),
            if path.starts_with('/') {
                path
            } else {
                format!("/{path}")
            }
        )
    }
}

/// Wire contract a specialized endpoint speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityFormat {
    /// OpenAI-compatible `POST /embeddings`.
    OpenaiEmbeddings,
    /// Cohere/Jina-compatible reranking over `POST /rerank`.
    CohereJinaRerank,
    /// Google `POST /v1beta/models/{model}:embedContent`.
    ///
    /// One content per request. The synchronous `:batchEmbedContents` form also exists, but
    /// its availability and response shape are not qualified here, so a caller's batch is a
    /// bounded fan-out of single-content calls rather than one wide request. "No bulk form"
    /// is not a statement about Google's API.
    GoogleEmbedContent,
    /// Google `:embedContent` as `gemini-embedding-2` speaks it.
    ///
    /// A different codec, not a version bump: output width is a request field
    /// (`output_dimensionality`, 128..=3072) rather than a fixed property of the model,
    /// `task_type` is unsupported so a task travels as a text prefix, the input limit is
    /// 8,192 tokens, and vectors below full width are auto-normalised by the model. Vectors
    /// from this dialect are not comparable with `google_embed_content` output.
    GoogleEmbedContentV2,
    /// Google `:generateContent` asked for an AUDIO modality: speech synthesis.
    ///
    /// Not a chat lane with a different output type. The request carries the text and a
    /// voice, the response carries one `inlineData` blob of raw PCM, and a TTS model has its
    /// own tiny request budget (three per minute, ten per day on this Free project). Serving
    /// it as chat text - or falling back to a chat model when it is unavailable - would spend
    /// the wrong quota and hand back something the caller did not ask for.
    GoogleSpeech,
    /// Google `:generateContent` that reads inline audio and answers text.
    ///
    /// The audio is a typed payload (container + bytes), not a chat attachment, so the
    /// container is part of the contract: the surface parses it to bound duration and token
    /// cost, and refuses a container it cannot measure rather than forwarding an unbounded
    /// request.
    GoogleTranscribe,
    /// Google's stateful bidirectional Live API (`BidiGenerateContent`) over WebSocket.
    ///
    /// Not a stateless HTTP generateContent call: the first message over the connection must
    /// be a `BidiGenerateContentSetup`, and both sides stream JSON frames until one side
    /// closes. The credential travels in the WebSocket URL as a `key=` query parameter, so it
    /// is never rendered into client-visible request bodies or logs.
    ///
    /// Model-specific fields (response modalities, thinking config, system instruction) are
    /// declared per capability so the setup message is built locally and the caller cannot
    /// override them.
    GoogleLive,
    /// Google's stateful `BidiGenerateMusic` session (`Lyria Realtime`) over WebSocket.
    ///
    /// A different protocol from `BidiGenerateContent`, not a variant of it: the setup
    /// message carries only `model`, and every semantic control (weighted prompts, the
    /// generation config, playback) is a *separate* client message afterwards.
    GoogleMusic,
    /// Google `:generateContent` specialised for embodied spatial reasoning (Robotics ER).
    ///
    /// Not a chat lane with an image attached: the request is a scene plus a spatial task,
    /// the instruction carries an exact JSON contract for that task, and the response is
    /// parsed and validated against it. Free text is refused rather than returned, because a
    /// caller that asked for coordinates and received prose has been handed something it
    /// cannot use. Nothing this surface does actuates equipment: it returns coordinates.
    GoogleRoboticsSpatial,
}

/// The header a capability credential is presented under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapabilityAuth {
    /// `Authorization: Bearer <key>`.
    Bearer,
    /// `x-goog-api-key: <key>`.
    GoogleApiKey,
}

impl CapabilityFormat {
    /// Whether this format produces embedding vectors.
    pub fn serves_embeddings(self) -> bool {
        matches!(
            self,
            Self::OpenaiEmbeddings | Self::GoogleEmbedContent | Self::GoogleEmbedContentV2
        )
    }

    /// Whether this format answers a rerank request.
    pub fn serves_rerank(self) -> bool {
        matches!(self, Self::CohereJinaRerank)
    }

    /// Whether this format synthesises speech from text.
    pub fn serves_speech(self) -> bool {
        matches!(self, Self::GoogleSpeech)
    }

    /// Whether this format transcribes audio into text.
    pub fn serves_transcription(self) -> bool {
        matches!(self, Self::GoogleTranscribe)
    }

    /// Whether this format opens a Live streaming session.
    pub fn serves_live(self) -> bool {
        matches!(self, Self::GoogleLive)
    }

    /// Whether this format generates music on a streaming session.
    pub fn serves_music(self) -> bool {
        matches!(self, Self::GoogleMusic)
    }

    /// Whether this format answers a structured spatial question about a scene.
    pub fn serves_spatial(self) -> bool {
        matches!(self, Self::GoogleRoboticsSpatial)
    }

    /// How this format's credential is presented.
    ///
    /// The credential is a property of the wire, not a preference: Google reads its Live and
    /// Music key from the WebSocket URL's `key=` query parameter, and its HTTP surfaces from
    /// `x-goog-api-key`; a bearer token on either wire is an authentication failure that
    /// looks like a bad credential.
    pub fn auth(self) -> CapabilityAuth {
        match self {
            Self::GoogleEmbedContent
            | Self::GoogleEmbedContentV2
            | Self::GoogleSpeech
            | Self::GoogleTranscribe
            | Self::GoogleLive
            | Self::GoogleMusic
            | Self::GoogleRoboticsSpatial => CapabilityAuth::GoogleApiKey,
            Self::OpenaiEmbeddings | Self::CohereJinaRerank => CapabilityAuth::Bearer,
        }
    }

    /// Whether this format reaches the provider over a WebSocket rather than HTTP.
    pub fn is_streaming_session(self) -> bool {
        matches!(self, Self::GoogleLive | Self::GoogleMusic)
    }

    /// Default request path, when the client declares none.
    ///
    /// Google names the model inside the path, so this is the set of formats whose default
    /// path depends on the configured model. A format that does not is unaffected by the
    /// argument, which is why every caller passes one.
    pub fn default_path(self, model: &str) -> String {
        match self {
            Self::OpenaiEmbeddings => "/v1/embeddings".to_string(),
            Self::CohereJinaRerank => "/v1/rerank".to_string(),
            Self::GoogleEmbedContent | Self::GoogleEmbedContentV2 => {
                format!("/v1beta/models/{model}:embedContent")
            }
            Self::GoogleSpeech | Self::GoogleTranscribe | Self::GoogleRoboticsSpatial => {
                format!("/v1beta/models/{model}:generateContent")
            }
            Self::GoogleLive => {
                // The Live endpoint names a generative service method, not a model, and
                // carries the credential as a query parameter. The surface builds the full
                // wss:// URL from base_url, this path and the live key.
                "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
                    .to_string()
            }
            Self::GoogleMusic => {
                // A different generative service method on the same WebSocket host. Named
                // here rather than in the surface so a client that declares an explicit
                // endpoint_path still overrides it like every other format.
                "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateMusic"
                    .to_string()
            }
        }
    }
}

/// A caller-visible capability: which endpoint serves it, under which contract.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityConfig {
    /// Capability identifier callers request.
    pub id: String,
    /// Name of the `capability_clients` entry that serves it.
    pub target: String,
    /// Identifier of the value space this capability produces.
    ///
    /// Vectors from different spaces are not comparable, so a change here invalidates
    /// every previously stored vector. Two capabilities may share `dimensions` and still
    /// need distinct contract ids.
    #[serde(default)]
    pub contract: Option<String>,
    /// Vector width this capability produces.
    #[serde(default)]
    pub dimensions: Option<u32>,
    /// Vector normalization applied by the engine.
    #[serde(default)]
    pub normalization: Option<String>,
    /// Largest batch one request may carry.
    #[serde(default)]
    pub max_batch: Option<u32>,
    /// Largest candidate set one rerank request may carry.
    #[serde(default)]
    pub max_candidates: Option<u32>,
    /// Results returned per rerank request.
    #[serde(default)]
    pub top_n: Option<u32>,
    /// Longest document text one rerank request may carry, in characters.
    #[serde(default)]
    pub max_doc_chars: Option<u32>,
    /// Longest query text one rerank request may carry, in characters.
    #[serde(default)]
    pub max_query_chars: Option<u32>,
    /// Input-token limit of one input, as the provider publishes it.
    ///
    /// Required for the Google embedding, speech and spatial formats. The surface enforces
    /// a byte budget derived from it, because a provider token limit can only be bounded
    /// locally through a quantity that is provably at least as large as the token count.
    #[serde(default)]
    pub max_input_tokens: Option<u32>,
    /// Instruction prefix prepended to every input, for a task-specific space.
    ///
    /// `gemini-embedding-2` has no `task_type` field, so a retrieval task travels as text in
    /// front of the input. Because the prefix changes the vectors, it is part of the value
    /// space and must be declared here - beside the contract it belongs to - rather than
    /// chosen per request. The value is used verbatim: no separator is invented, so the
    /// operator writes the exact prefix the model's documentation prescribes.
    #[serde(default)]
    pub task_prefix: Option<String>,
    /// Voice a speech capability speaks in when the caller names none.
    ///
    /// A prebuilt Google voice name, passed through verbatim. The surface validates its
    /// shape, not the catalogue.
    #[serde(default)]
    pub voice: Option<String>,
    /// Output audio container a speech capability serves: `wav` or `pcm`.
    ///
    /// The engine returns raw PCM; `wav` is that same PCM with a RIFF header this surface
    /// writes. Compressed containers are refused because producing them would require an
    /// encoder that is not part of this deployment, and mislabelling PCM as `mp3` would be
    /// worse than refusing.
    #[serde(default)]
    pub audio_format: Option<String>,
    /// Sample rate of the engine's audio output, in hertz.
    ///
    /// Declared so the surface can check the rate the provider reports in its `inlineData`
    /// MIME type against what the caller is promised. A WAV header written at the wrong rate
    /// plays back at the wrong speed, so this is verified rather than assumed.
    #[serde(default)]
    pub audio_sample_rate: Option<u32>,
    /// Longest audio one transcription request may carry, in seconds.
    ///
    /// Audio tokens are proportional to duration, so duration is what the per-minute token
    /// budget is spent in. It is parsed from the container rather than estimated from size:
    /// a size bound would admit hours of low-bitrate audio.
    #[serde(default)]
    pub max_audio_seconds: Option<u32>,
    /// Largest audio payload one transcription request may carry, in raw bytes.
    ///
    /// Separate from the duration bound: this is the provider's inline-request ceiling, and
    /// an over-size body is refused before it is base64-encoded and sent.
    #[serde(default)]
    pub max_audio_bytes: Option<u64>,
    /// Largest scene image one spatial request may carry, in raw bytes.
    ///
    /// The probe is a vision model, so the image is most of the request's cost and the
    /// caller's own upload is the only unbounded quantity in the contract.
    #[serde(default)]
    pub max_image_bytes: Option<u64>,
    /// Largest total audio a streaming music session may deliver, in raw bytes.
    ///
    /// A music session has no request/response boundary to bound: the provider streams
    /// chunks for as long as the caller leaves it playing. This is the delivered-audio
    /// ceiling, declared per capability because the Free-tier budget it protects is shared
    /// with every other lane.
    #[serde(default)]
    pub max_session_audio_bytes: Option<u64>,
    /// The response modalities this Live capability produces.
    ///
    /// Declared once per capability so the setup message is built locally and the caller
    /// cannot ask for a modality this deployment does not serve.
    #[serde(default)]
    pub response_modalities: Option<Vec<String>>,
    /// System instruction prepended to every session, part of the capability's contract.
    ///
    /// Travels verbatim in the setup message; no separator is invented.
    #[serde(default)]
    pub system_instruction: Option<String>,
    /// Thinking budget for Live variants that expose it (Extended Thinking).
    ///
    /// `None` means the model's native default; `Some(0)` means disabled. A budget above the
    /// model's published maximum is refused at load rather than sent to fail on every call.
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    /// Thinking level for Live variants that expose a level rather than a token budget.
    ///
    /// Gemini 3.x Live models reject `thinkingBudget` outright (the session closes with code
    /// 1007 "Thinking budget is not supported for this model") and require `thinkingLevel`
    /// instead. The two controls are mutually exclusive: declaring both is refused, because
    /// only one of them would take effect and the other would be a lie about the session's
    /// shape.
    #[serde(default)]
    pub thinking_level: Option<String>,
    /// Further engines this capability may be served by, in declared order.
    ///
    /// The declared `target` is tried first and these after it. Unlike a completion route
    /// this is not a routing decision: every candidate must serve the SAME surface as the
    /// primary, because an embedding vector or a rerank score is only meaningful inside the
    /// space that produced it. A candidate exists so one engine's outage can be answered by
    /// an engine that produces the identical value space - `smart-rerank` keeps a local
    /// engine first and the free engine behind it - not so a caller can be handed a
    /// different answer.
    ///
    /// Only a server-side failure advances the walk. A 4xx is the caller's own answer and
    /// is returned as-is: retrying a malformed request against a second engine would spend
    /// a second provider call to collect the same complaint.
    #[serde(default)]
    pub candidates: Vec<String>,
}

/// Whether two formats answer the same kind of request.
///
/// Exactly the same wire, not merely the same family. Six separate formats now share the
/// `serves_*` families loosely - `google_embed_content` and `google_embed_content_v2` both
/// "serve embeddings" and their vectors are not comparable; `google_speech` and
/// `google_transcribe` both carry audio in opposite directions - so comparing family flags
/// would let one candidate answer with a value the caller cannot use. Comparing the format
/// itself is the only rule that cannot admit that, and it is what the one production
/// candidate pair (`reranker-local` -> `reranker-free`, both `cohere_jina_rerank`) already
/// satisfies.
fn same_surface(target: CapabilityFormat, candidate: CapabilityFormat) -> bool {
    target == candidate
}

impl CapabilityConfig {
    /// Whether a Live session for this capability produces audio the caller hears.
    ///
    /// `max_session_audio_bytes` bounds DELIVERED audio, so it is only meaningful on a
    /// session that delivers some. A transcription or translation session answers in text;
    /// its exposure is the audio it consumes, which this field does not measure.
    fn delivers_audio(&self) -> bool {
        self.response_modalities
            .as_ref()
            .is_some_and(|modalities| modalities.iter().any(|m| m == "AUDIO"))
    }
}

/// Configured capability endpoints and the capabilities that name them.
///
/// `deny_unknown_fields` is deliberate. A manifest spells these tables
/// `[capability_clients.*]` and `[capabilities.*]`, and the alias below reads that spelling.
/// Without the refusal a further rename would not fail: every field here carries
/// `#[serde(default)]`, so a document whose tables were all unrecognized would deserialize to
/// two empty maps and `validate` would succeed for a deployment that declares nothing.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityDeployment {
    /// Endpoints, by configuration name.
    #[serde(default, alias = "capability_clients")]
    pub clients: BTreeMap<String, CapabilityClientConfig>,
    /// Caller-visible capabilities, by configuration name.
    #[serde(default)]
    pub capabilities: BTreeMap<String, CapabilityConfig>,
}

impl CapabilityDeployment {
    /// Checks that every capability resolves, declares the fields its format requires, and
    /// that distinct clients keep distinct contracts.
    pub fn validate(&self) -> Result<(), String> {
        validate_sections(&self.clients, &self.capabilities)
    }
}

/// Validation shared by the standalone deployment and a route deployment's own sections.
///
/// Takes the two maps rather than a `CapabilityDeployment` so a caller that stores them as
/// separate fields - e.g. `DeploymentConfig` - validates the exact declarations it holds
/// without cloning them into a second struct just to check them.
pub(crate) fn validate_sections(
    clients: &BTreeMap<String, CapabilityClientConfig>,
    capabilities: &BTreeMap<String, CapabilityConfig>,
) -> Result<(), String> {
    // The resolved map callers look capabilities up in is keyed by `id`, not by the section
    // name, so two sections sharing one id would silently overwrite each other and the
    // deployment would advertise one surface while serving another's settings. Checked here
    // rather than in resolution because resolution's job is to drop unservable capabilities,
    // not to invent a ranking between two that both resolve.
    let mut ids: BTreeMap<&str, &str> = BTreeMap::new();
    for (name, capability) in capabilities {
        if let Some(previous) = ids.insert(&capability.id, name)
            && previous != name
        {
            return Err(format!(
                "capabilities {previous} and {name} both declare id {}; callers request \
                 a capability by its id, so two declarations of one id would serve the \
                 later one and silently drop the earlier",
                capability.id
            ));
        }
    }

    for (name, capability) in capabilities {
        let client_name = &capability.target;
        let Some(client) = clients.get(client_name) else {
            return Err(format!(
                "capability {name} references unknown capability client {client_name}"
            ));
        };
        // A dangling or wrong-surface candidate would narrow the walk silently instead of
        // refusing the document: resolution drops what it cannot resolve, so nothing later
        // would report that a declared fallback never existed.
        let mut seen: BTreeMap<&str, ()> = BTreeMap::new();
        seen.insert(client_name.as_str(), ());
        for candidate_name in &capability.candidates {
            if candidate_name == client_name {
                return Err(format!(
                    "capability {name} names {client_name} as both target and candidate; one \
                     engine is not a fallback for itself"
                ));
            }
            let Some(candidate) = clients.get(candidate_name) else {
                return Err(format!(
                    "capability {name} lists unknown candidate client {candidate_name}"
                ));
            };
            if !same_surface(client.format, candidate.format) {
                return Err(format!(
                    "capability {name} target {client_name} ({:?}) and candidate \
                     {candidate_name} ({:?}) serve different surfaces, so the candidate cannot \
                     answer for the target",
                    client.format, candidate.format
                ));
            }
            if seen.insert(candidate_name.as_str(), ()).is_some() {
                return Err(format!(
                    "capability {name} lists candidate {candidate_name} twice; declaration \
                     order is the walk order, so a repeat would spend a second provider call \
                     on an engine that already failed"
                ));
            }
        }
        match client.format {
            CapabilityFormat::OpenaiEmbeddings => {
                if capability.dimensions.is_none() {
                    return Err(format!(
                        "capability {name} serves an embedding endpoint and must declare dimensions"
                    ));
                }
                if capability.contract.is_none() {
                    return Err(format!(
                        "capability {name} serves an embedding endpoint and must declare contract, \
                         because vectors from different engines are not comparable"
                    ));
                }
            }
            CapabilityFormat::CohereJinaRerank => {
                if capability.max_candidates.is_none() {
                    return Err(format!(
                        "capability {name} serves a rerank endpoint and must declare max_candidates"
                    ));
                }
                if let (Some(top_n), Some(max_candidates)) =
                    (capability.top_n, capability.max_candidates)
                    && top_n > max_candidates
                {
                    return Err(format!(
                        "capability {name} top_n {top_n} exceeds max_candidates {max_candidates}"
                    ));
                }
            }
            CapabilityFormat::GoogleEmbedContent => {
                if capability.contract.is_none() {
                    return Err(format!(
                        "capability {name} serves an embedding endpoint and must declare contract, \
                         because vectors from different engines are not comparable"
                    ));
                }
                if capability.dimensions.is_none() {
                    return Err(format!(
                        "capability {name} serves a google embedding endpoint and must declare \
                         dimensions, the width this space produces"
                    ));
                }
                // 2,048 tokens on this model. Without the number the surface could only
                // truncate silently or send and hope, and both are worse than refusing the
                // configuration.
                if capability.max_input_tokens.is_none() {
                    return Err(format!(
                        "capability {name} serves a google embedding endpoint and must declare \
                         max_input_tokens, because an input longer than the model's limit must be \
                         refused rather than truncated"
                    ));
                }
            }
            CapabilityFormat::GoogleEmbedContentV2 => {
                if capability.contract.is_none() {
                    return Err(format!(
                        "capability {name} serves an embedding endpoint and must declare contract, \
                         because vectors from different engines are not comparable"
                    ));
                }
                // This model's width is a request field, so the declaration is the
                // output_dimensionality actually sent. Outside the model's range the engine
                // would refuse every call, and a width the caller was promised but never
                // received is worse than a load failure.
                let Some(dimensions) = capability.dimensions else {
                    return Err(format!(
                        "capability {name} serves a gemini-embedding-2 endpoint and must declare \
                         dimensions, which is the output_dimensionality sent with every call"
                    ));
                };
                if !(GEMINI_EMBEDDING_V2_MIN_DIMENSIONS..=GEMINI_EMBEDDING_V2_MAX_DIMENSIONS)
                    .contains(&dimensions)
                {
                    return Err(format!(
                        "capability {name} declares dimensions {dimensions}, outside the \
                         {GEMINI_EMBEDDING_V2_MIN_DIMENSIONS}..={GEMINI_EMBEDDING_V2_MAX_DIMENSIONS} \
                         range gemini-embedding-2 accepts"
                    ));
                }
                // Vectors below full width are normalised by the model. Declaring it is how
                // the surface knows to check the norm it actually receives; leaving it
                // undeclared would make the value space a claim nobody verified.
                if capability.normalization.is_none() {
                    return Err(format!(
                        "capability {name} serves a gemini-embedding-2 endpoint and must declare \
                         normalization, so the received vectors can be checked against it"
                    ));
                }
                let Some(max_input_tokens) = capability.max_input_tokens else {
                    return Err(format!(
                        "capability {name} serves a gemini-embedding-2 endpoint and must declare \
                         max_input_tokens, because an input past the model's limit must be refused \
                         rather than truncated"
                    ));
                };
                if max_input_tokens > GEMINI_EMBEDDING_V2_INPUT_TOKENS {
                    return Err(format!(
                        "capability {name} declares max_input_tokens {max_input_tokens}, above the \
                         {GEMINI_EMBEDDING_V2_INPUT_TOKENS}-token limit of gemini-embedding-2; a \
                         declared limit above the model's own promises input the engine will refuse"
                    ));
                }
            }
            CapabilityFormat::GoogleSpeech => {
                let Some(max_input_tokens) = capability.max_input_tokens else {
                    return Err(format!(
                        "capability {name} serves a speech endpoint and must declare \
                         max_input_tokens, because text past the model's input limit has to be \
                         refused rather than truncated mid-sentence"
                    ));
                };
                if max_input_tokens == 0 {
                    return Err(format!(
                        "capability {name} declares max_input_tokens = 0, which would refuse every \
                         request"
                    ));
                }
                let Some(voice) = capability.voice.as_deref() else {
                    return Err(format!(
                        "capability {name} serves a speech endpoint and must declare a default \
                         voice, because a request that names none would otherwise have one \
                         invented for it"
                    ));
                };
                if !is_voice_name(voice) {
                    return Err(format!(
                        "capability {name} declares voice {voice:?}, which is not a voice name \
                         (letters, digits, hyphen or underscore)"
                    ));
                }
                match capability.audio_format.as_deref() {
                    Some("wav") | Some("pcm") => {}
                    Some(other) => {
                        return Err(format!(
                            "capability {name} declares audio_format {other:?}; this surface \
                             produces wav and pcm only, because any other container would need an \
                             encoder it does not ship"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "capability {name} serves a speech endpoint and must declare \
                             audio_format (wav or pcm)"
                        ));
                    }
                }
                match capability.audio_sample_rate {
                    Some(0) => {
                        return Err(format!(
                            "capability {name} declares audio_sample_rate = 0, which would produce \
                             a WAV container with no timing"
                        ));
                    }
                    Some(_) => {}
                    None => {
                        return Err(format!(
                            "capability {name} serves a speech endpoint and must declare \
                             audio_sample_rate, so the rate the provider reports can be checked \
                             against the one the caller is promised"
                        ));
                    }
                }
            }
            CapabilityFormat::GoogleTranscribe => {
                // The instruction is part of the contract: without it the model is asked to
                // "do something" with audio, and different callers would silently get
                // different behaviour from the same capability id.
                if capability.task_prefix.as_deref().is_none_or(str::is_empty) {
                    return Err(format!(
                        "capability {name} serves a transcription endpoint and must declare \
                         task_prefix, the instruction sent with every recording"
                    ));
                }
                if capability.max_audio_seconds.is_none() {
                    return Err(format!(
                        "capability {name} serves a transcription endpoint and must declare \
                         max_audio_seconds, because audio tokens are proportional to duration and \
                         an unbounded input would spend a budget nobody can plan for"
                    ));
                }
                if capability.max_audio_bytes.is_none() {
                    return Err(format!(
                        "capability {name} serves a transcription endpoint and must declare \
                         max_audio_bytes, the provider's inline request ceiling"
                    ));
                }
            }
            CapabilityFormat::GoogleLive => {
                // A Live session is stateful and typed: the setup message is built from the
                // capability declaration, not per-request, so every field that shapes the
                // session must be declared here and never overridden by a caller.
                let Some(modalities) = &capability.response_modalities else {
                    return Err(format!(
                        "capability {name} serves a Live endpoint and must declare \
                         response_modalities, the output types this session produces"
                    ));
                };
                if modalities.is_empty() {
                    return Err(format!(
                        "capability {name} declares an empty response_modalities list; name at \
                         least one output modality"
                    ));
                }
                for modality in modalities {
                    if !matches!(modality.as_str(), "AUDIO" | "TEXT") {
                        return Err(format!(
                            "capability {name} declares response_modality {modality:?}, but a Live \
                             session only serves AUDIO or TEXT"
                        ));
                    }
                }
                if let Some(budget) = capability.thinking_budget
                    && budget > GEMINI_LIVE_MAX_THINKING_BUDGET
                {
                    return Err(format!(
                        "capability {name} declares thinking budget {budget}, above the \
                         {GEMINI_LIVE_MAX_THINKING_BUDGET}-token maximum; a budget the model \
                         rejects would fail every session"
                    ));
                }
                if let Some(level) = &capability.thinking_level {
                    if !matches!(level.as_str(), "MINIMAL" | "LOW" | "MEDIUM" | "HIGH") {
                        return Err(format!(
                            "capability {name} declares thinking level {level:?}, but a Live \
                             session only serves MINIMAL, LOW, MEDIUM or HIGH"
                        ));
                    }
                    if capability.thinking_budget.is_some() {
                        return Err(format!(
                            "capability {name} declares both thinking_budget and thinking_level; a \
                             Live session takes one thinking control, not two"
                        ));
                    }
                }
                if capability
                    .system_instruction
                    .as_deref()
                    .is_some_and(str::is_empty)
                {
                    return Err(format!(
                        "capability {name} declares an empty system_instruction; state the exact \
                         instruction text, or omit the field"
                    ));
                }
                // A Live session is stateful, so a resource it produces without bound has no
                // request boundary to stop it, and the wall-clock ceiling is always required.
                // The audio ceiling is required only where audio is actually DELIVERED:
                // `max_session_audio_bytes` bounds the output stream the surface accounts as
                // it forwards chunks, so on a TEXT-only session it would guard a stream that
                // never exists. A transcript session's real exposure is its input, which this
                // field does not measure; demanding it here would be a limit that can never
                // fire, and the production candidate's four transcription and translation
                // capabilities are exactly that shape.
                if capability.delivers_audio() {
                    let Some(limit) = capability.max_session_audio_bytes else {
                        return Err(format!(
                            "capability {name} delivers audio over a Live session and must \
                             declare max_session_audio_bytes, the delivered audio one session \
                             may produce; a stateful session has no request boundary to bound it"
                        ));
                    };
                    if limit == 0 {
                        return Err(format!(
                            "capability {name} declares max_session_audio_bytes = 0, which would \
                             deliver no audio at all"
                        ));
                    }
                } else if capability.max_session_audio_bytes == Some(0) {
                    // Harmless on its own, but it means the declaration is lying about a
                    // stream this session does not have, so it is refused rather than kept.
                    return Err(format!(
                        "capability {name} declares max_session_audio_bytes = 0 while delivering \
                         no audio; state a positive ceiling with an AUDIO response modality, or \
                         omit the field"
                    ));
                }
                if client.timeout_seconds.is_none() {
                    return Err(format!(
                        "capability client {client_name} serves a Live session and must declare \
                         timeout_seconds, the wall-clock ceiling of one session"
                    ));
                }
            }
            CapabilityFormat::GoogleMusic => {
                // A music session has no request boundary, so the ceiling on what one session
                // may deliver has to be declared rather than inferred. Without it a single
                // caller could hold the project's 15-per-minute window open indefinitely.
                let Some(limit) = capability.max_session_audio_bytes else {
                    return Err(format!(
                        "capability {name} serves a music session and must declare \
                         max_session_audio_bytes, the delivered audio one session may produce; a \
                         session has no request boundary to bound it"
                    ));
                };
                if limit == 0 {
                    return Err(format!(
                        "capability {name} declares max_session_audio_bytes = 0, which would \
                         deliver no audio at all"
                    ));
                }
                if client.timeout_seconds.is_none() {
                    return Err(format!(
                        "capability client {client_name} serves a music session and must declare \
                         timeout_seconds, the wall-clock ceiling of one session"
                    ));
                }
                // The Live setup fields shape a BidiGenerateContent session. A music setup
                // carries only `model`, so any of these would be a promise no message can
                // carry.
                for (field, present) in [
                    (
                        "response_modalities",
                        capability.response_modalities.is_some(),
                    ),
                    (
                        "system_instruction",
                        capability.system_instruction.is_some(),
                    ),
                    ("thinking_budget", capability.thinking_budget.is_some()),
                    ("thinking_level", capability.thinking_level.is_some()),
                ] {
                    if present {
                        return Err(format!(
                            "capability {name} declares {field}, which only google_live sends; a \
                             BidiGenerateMusic setup carries the model and nothing else, so the \
                             value would be inert"
                        ));
                    }
                }
            }
            CapabilityFormat::GoogleRoboticsSpatial => {
                let Some(max_input_tokens) = capability.max_input_tokens else {
                    return Err(format!(
                        "capability {name} serves a spatial endpoint and must declare \
                         max_input_tokens, the model's own input-token limit, so an over-size \
                         scene is refused locally rather than by the provider"
                    ));
                };
                if max_input_tokens == 0 {
                    return Err(format!(
                        "capability {name} declares max_input_tokens = 0, which would refuse every \
                         request"
                    ));
                }
                let Some(max_image_bytes) = capability.max_image_bytes else {
                    return Err(format!(
                        "capability {name} serves a spatial endpoint and must declare \
                         max_image_bytes, the largest scene it accepts, because the image is the \
                         only unbounded part of the request"
                    ));
                };
                if max_image_bytes == 0 {
                    return Err(format!(
                        "capability {name} declares max_image_bytes = 0, which would refuse every \
                         scene"
                    ));
                }
            }
        }

        // A task prefix is text the model reads, so it is configuration for one wire only. On
        // any other capability it would silently change nothing while appearing to define the
        // space.
        if capability.task_prefix.is_some()
            && !matches!(
                client.format,
                CapabilityFormat::GoogleEmbedContentV2 | CapabilityFormat::GoogleTranscribe
            )
        {
            return Err(format!(
                "capability {name} declares task_prefix, which only google_embed_content_v2 and \
                 google_transcribe consume; this client's wire has no slot for it, so the value \
                 would be inert"
            ));
        }
        if capability.task_prefix.as_deref().is_some_and(str::is_empty) {
            return Err(format!(
                "capability {name} declares an empty task_prefix; state the exact instruction \
                 text, or omit the field for the model's generic space"
            ));
        }

        // Speech and transcription configuration on a lane that cannot speak or listen would
        // read as a capability the deployment does not have, so each field is refused on a
        // wire with no slot for it rather than silently ignored.
        if client.format != CapabilityFormat::GoogleSpeech {
            for (field, present) in [
                ("voice", capability.voice.is_some()),
                ("audio_format", capability.audio_format.is_some()),
                ("audio_sample_rate", capability.audio_sample_rate.is_some()),
            ] {
                if present {
                    return Err(format!(
                        "capability {name} declares {field}, which only google_speech consumes; \
                         this client's wire does not synthesise audio, so the value would be inert"
                    ));
                }
            }
        }
        if client.format != CapabilityFormat::GoogleTranscribe {
            for (field, present) in [
                ("max_audio_seconds", capability.max_audio_seconds.is_some()),
                ("max_audio_bytes", capability.max_audio_bytes.is_some()),
            ] {
                if present {
                    return Err(format!(
                        "capability {name} declares {field}, which only google_transcribe \
                         consumes; this client's wire does not accept audio, so the value would be \
                         inert"
                    ));
                }
            }
        }
        // The two streaming/scene bounds are declared once each, on the wire that can enforce
        // them. Anywhere else they would read as a configured ceiling that no code path
        // consults.
        for (field, present, allowed) in [
            (
                "max_session_audio_bytes",
                capability.max_session_audio_bytes.is_some(),
                // Both streaming wires account the audio they deliver, so both can enforce
                // this ceiling: a music session, and a Live session with an AUDIO modality.
                matches!(
                    client.format,
                    CapabilityFormat::GoogleMusic | CapabilityFormat::GoogleLive
                ),
            ),
            (
                "max_image_bytes",
                capability.max_image_bytes.is_some(),
                client.format == CapabilityFormat::GoogleRoboticsSpatial,
            ),
        ] {
            if present && !allowed {
                return Err(format!(
                    "capability {name} declares {field}, which this client's wire has no slot for; \
                     the value would be inert"
                ));
            }
        }
        // The Live setup fields shape a BidiGenerateContent session and nothing else.
        if client.format != CapabilityFormat::GoogleLive {
            for (field, present) in [
                (
                    "response_modalities",
                    capability.response_modalities.is_some(),
                ),
                (
                    "system_instruction",
                    capability.system_instruction.is_some(),
                ),
                ("thinking_budget", capability.thinking_budget.is_some()),
                ("thinking_level", capability.thinking_level.is_some()),
            ] {
                if present {
                    return Err(format!(
                        "capability {name} declares {field}, which only google_live sends; this \
                         client's wire has no session setup to carry it, so the value would be \
                         inert"
                    ));
                }
            }
        }
        // `max_input_tokens` bounds an input payload on the wires that send one. Reranking
        // bounds its inputs in characters and the OpenAI embedding wire declares no token
        // limit at all, so a token limit there would read as an enforced ceiling that nothing
        // measures.
        if capability.max_input_tokens.is_some()
            && !matches!(
                client.format,
                CapabilityFormat::GoogleEmbedContent
                    | CapabilityFormat::GoogleEmbedContentV2
                    | CapabilityFormat::GoogleSpeech
                    | CapabilityFormat::GoogleRoboticsSpatial
            )
        {
            return Err(format!(
                "capability {name} declares max_input_tokens, which only the google embedding, \
                 speech and spatial wires consume; this client's wire has no token budget to \
                 enforce, so the value would be inert"
            ));
        }
        // An audio lane is not a vector space. A width or normalization here would describe an
        // embedding contract the lane never produces.
        if matches!(
            client.format,
            CapabilityFormat::GoogleSpeech
                | CapabilityFormat::GoogleTranscribe
                | CapabilityFormat::GoogleLive
                | CapabilityFormat::GoogleMusic
                | CapabilityFormat::GoogleRoboticsSpatial
        ) && (capability.dimensions.is_some()
            || capability.normalization.is_some()
            || capability.max_batch.is_some())
        {
            return Err(format!(
                "capability {name} serves an audio or spatial endpoint and declares embedding \
                 fields (dimensions, normalization or max_batch), which describe a vector \
                 contract this lane does not produce"
            ));
        }

        // A zero budget is a refusal of every call, which is never what an operator meant to
        // write. Stated once, at load, rather than discovered as a permanent 429 on the first
        // request.
        for (field, value) in [
            ("daily_request_limit", client.daily_request_limit),
            ("requests_per_minute", client.requests_per_minute),
            ("input_tokens_per_minute", client.input_tokens_per_minute),
        ] {
            if value == Some(0) {
                return Err(format!(
                    "capability client {client_name} declares {field} = 0, which would refuse \
                     every call"
                ));
            }
        }
    }

    // One engine serving two capabilities may be deliberate, but two engines sharing one
    // contract id would make stored vectors ambiguous, so the id must be unique per engine
    // rather than per capability name.
    let mut contract_engines: BTreeMap<&str, BTreeMap<&str, ()>> = BTreeMap::new();
    for capability in capabilities.values() {
        let Some(contract) = capability.contract.as_deref() else {
            continue;
        };
        let engines = contract_engines.entry(contract).or_default();
        engines.insert(capability.target.as_str(), ());
        for candidate in &capability.candidates {
            engines.insert(candidate.as_str(), ());
        }
    }
    for (contract, engines) in contract_engines {
        if engines.len() > 1 {
            let names: Vec<&str> = engines.into_keys().collect();
            return Err(format!(
                "capabilities share embedding contract {contract} but name different clients \
                 {}; vectors from different engines are not comparable, so each contract \
                 belongs to exactly one client",
                names.join(" and ")
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deployment(source: &str) -> CapabilityDeployment {
        toml::from_str(source).expect("capability fixture parses")
    }

    const CLIENTS: &str = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://engine-a.test"
model = "a"
"#;

    #[test]
    fn an_embedding_capability_must_declare_dimensions_and_a_contract() {
        let missing_contract = deployment(&format!(
            "{CLIENTS}\n[capabilities.space]\nid = \"space\"\ntarget = \"engine_a\"\ndimensions = 1024\n"
        ));
        assert!(
            missing_contract
                .validate()
                .expect_err("a contract is required")
                .contains("must declare contract")
        );

        let missing_dimensions = deployment(&format!(
            "{CLIENTS}\n[capabilities.space]\nid = \"space\"\ntarget = \"engine_a\"\ncontract = \"space:v1\"\n"
        ));
        assert!(
            missing_dimensions
                .validate()
                .expect_err("dimensions are required")
                .contains("must declare dimensions")
        );

        let complete = deployment(&format!(
            "{CLIENTS}\n[capabilities.space]\nid = \"space\"\ntarget = \"engine_a\"\ncontract = \"space:v1\"\ndimensions = 1024\n"
        ));
        complete
            .validate()
            .expect("a complete embedding capability is valid");
    }

    #[test]
    fn two_spaces_of_equal_width_keep_separate_contracts() {
        // The real case: both engines emit 1024-dimension vectors, which is exactly why
        // width cannot stand in for identity.
        let source = format!(
            "{CLIENTS}\n[clients.engine_b]\nformat = \"openai_embeddings\"\nbase_url = \"https://engine-b.test\"\nmodel = \"b\"\n\
             \n[capabilities.space_a]\nid = \"space_a\"\ntarget = \"engine_a\"\ncontract = \"space:a:v1\"\ndimensions = 1024\n\
             \n[capabilities.space_b]\nid = \"space_b\"\ntarget = \"engine_b\"\ncontract = \"space:b:v1\"\ndimensions = 1024\n"
        );
        deployment(&source)
            .validate()
            .expect("distinct contracts are valid");

        let shared = format!(
            "{CLIENTS}\n[clients.engine_b]\nformat = \"openai_embeddings\"\nbase_url = \"https://engine-b.test\"\nmodel = \"b\"\n\
             \n[capabilities.space_a]\nid = \"space_a\"\ntarget = \"engine_a\"\ncontract = \"space:v1\"\ndimensions = 1024\n\
             \n[capabilities.space_b]\nid = \"space_b\"\ntarget = \"engine_b\"\ncontract = \"space:v1\"\ndimensions = 1024\n"
        );
        assert!(
            deployment(&shared)
                .validate()
                .expect_err("one contract cannot name two engines")
                .contains("not comparable")
        );
    }

    #[test]
    fn rerank_limits_are_carried_and_bounded() {
        let source = r#"
[clients.reranker]
format = "cohere_jina_rerank"
base_url = "https://reranker.test"
model = "r"

[capabilities.rerank]
id = "rerank"
target = "reranker"
max_candidates = 64
top_n = 5
max_doc_chars = 1024
max_query_chars = 512
"#;
        let loaded = deployment(source);
        loaded
            .validate()
            .expect("a complete rerank capability is valid");
        let rerank = &loaded.capabilities["rerank"];
        assert_eq!(rerank.max_candidates, Some(64));
        assert_eq!(rerank.top_n, Some(5));
        assert_eq!(rerank.max_doc_chars, Some(1024));
        assert_eq!(rerank.max_query_chars, Some(512));

        let inverted = r#"
[clients.reranker]
format = "cohere_jina_rerank"
base_url = "https://reranker.test"
model = "r"

[capabilities.rerank]
id = "rerank"
target = "reranker"
max_candidates = 2
top_n = 5
"#;
        assert!(
            deployment(inverted)
                .validate()
                .expect_err("top_n cannot exceed max_candidates")
                .contains("exceeds max_candidates")
        );
    }

    #[test]
    fn an_unknown_target_fails_rather_than_serving_nothing() {
        let dangling = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://engine-a.test"
model = "a"

[capabilities.space]
id = "space"
target = "missing"
contract = "space:v1"
dimensions = 1024
"#;
        assert!(
            deployment(dangling)
                .validate()
                .expect_err("a dangling target must not load")
                .contains("unknown capability client")
        );
    }

    #[test]
    fn an_explicit_path_overrides_the_format_default() {
        let client = CapabilityClientConfig {
            format: CapabilityFormat::CohereJinaRerank,
            base_url: "https://service.test/".to_string(),
            model: "m".to_string(),
            endpoint_path: Some("/v1/rerank".to_string()),
            api_key_env: None,
            timeout_seconds: None,
            quota_group: None,
            daily_request_limit: None,
            requests_per_minute: None,
            input_tokens_per_minute: None,
            privacy: None,
        };
        assert_eq!(client.url("/rerank"), "https://service.test/v1/rerank");

        let default_path = CapabilityClientConfig {
            endpoint_path: None,
            ..client
        };
        assert_eq!(default_path.url("/rerank"), "https://service.test/rerank");
    }
}
/// The budgets one capability's physical calls draw on.
///
/// Both are keyed by the provider's own identity - quota group and physical model - not by
/// the caller-visible capability id, so two capabilities over one model share one counter.
/// The feature axis separates wires: a speech call does not spend an embedding window on the
/// same model, because the provider counts those separately and a fan-out of N physical calls
/// must not silently consume N chat or embedding slots.
///
/// The admission margin is `AdmissionMargin::NONE`, and not because margins do not matter.
/// A route estimates characters over four, a shape measured wrong in both directions, which
/// is why routes carry a configurable pad. A capability reserves its input's BYTE count
/// instead, and a token's surface form is at least one byte, so the estimate is already a
/// sound upper bound on the token count. A margin on top of a provable bound would only
/// refuse traffic that fits.
///
/// `resolve_with_budget` constructs these once per accounting key, not once per capability:
/// two instances over one counter path would each hold a different `limit`, and the file lock
/// would serialise their writes without ever reconciling the disagreement.
#[derive(Debug)]
pub struct CapabilityBudget {
    /// Persistent per-provider-day request counter, when a daily limit is declared.
    pub allowance: Option<Arc<DailyRequestAllowance>>,
    /// Rolling per-minute request and input-token window, when either is declared.
    pub pacing: Option<Arc<PacedQuota>>,
}

impl CapabilityBudget {
    /// The wire's accounting name on the governor's feature axis.
    ///
    /// Derived from the format rather than fixed at `embed`: an embedding call and a speech
    /// call on one model are different provider budgets, and one literal for all eight
    /// formats would let a speech fan-out spend the embedding window.
    pub fn feature_for(format: CapabilityFormat) -> &'static str {
        match format {
            CapabilityFormat::OpenaiEmbeddings
            | CapabilityFormat::GoogleEmbedContent
            | CapabilityFormat::GoogleEmbedContentV2 => "embed",
            CapabilityFormat::CohereJinaRerank => "rerank",
            CapabilityFormat::GoogleSpeech => "speech",
            CapabilityFormat::GoogleTranscribe => "transcribe",
            CapabilityFormat::GoogleLive => "live",
            CapabilityFormat::GoogleMusic => "music",
            CapabilityFormat::GoogleRoboticsSpatial => "spatial",
        }
    }
}

/// One engine a resolved capability may be served by.
///
/// A serving surface reads everything it needs from here, so walking a capability's engines
/// changes only which `url`/`model`/credential receives the request and never how the
/// request was built or checked.
#[derive(Clone, Debug)]
pub struct CapabilityTarget {
    /// Configuration name of the client.
    pub client: String,
    /// Wire contract this engine speaks.
    pub format: CapabilityFormat,
    /// Full request URL.
    pub url: String,
    /// Provider-side model or engine id.
    pub model: String,
    /// Environment variable holding the credential, when the engine needs one.
    pub api_key_env: Option<String>,
    /// Deadline for one call to this engine.
    pub timeout_seconds: Option<u64>,
    /// The budgets this engine's physical calls are charged to.
    pub budget: Option<Arc<CapabilityBudget>>,
}

/// A capability resolved for serving: the endpoint, its contract, and its limits.
///
/// This is the runtime form. `Deployment::validate` checks configuration; this is what
/// a serving surface dispatches against, so a contract that validated cannot be lost
/// between load and dispatch.
#[derive(Clone, Debug)]
pub struct ResolvedCapability {
    /// Caller-visible capability id.
    pub id: String,
    /// Configuration name of the serving client.
    pub client: String,
    /// Wire contract the client speaks.
    pub format: CapabilityFormat,
    /// Full request URL.
    pub url: String,
    /// Provider-side model or engine id.
    pub model: String,
    /// Environment variable holding the credential, when the client needs one.
    pub api_key_env: Option<String>,
    /// Deadline for one call to this engine. Unset uses the surface default.
    pub timeout_seconds: Option<u64>,
    /// Caller-visible contract identity, for embeddings.
    pub contract: Option<String>,
    /// Vector width, for embeddings.
    pub dimensions: Option<u32>,
    /// Vector normalization, for embeddings.
    pub normalization: Option<String>,
    /// Largest batch one request may carry, for embeddings.
    pub max_batch: Option<u32>,
    /// Largest candidate set, for reranking.
    pub max_candidates: Option<u32>,
    /// Results returned per rerank request.
    pub top_n: Option<u32>,
    /// Longest document text, in characters, for reranking.
    pub max_doc_chars: Option<u32>,
    /// Longest query text, in characters, for reranking.
    pub max_query_chars: Option<u32>,
    /// Instruction text prepended to every input, for a prefix-defined space.
    pub task_prefix: Option<String>,
    /// Provider-published input-token limit of one input.
    pub max_input_tokens: Option<u32>,
    /// Default voice a speech capability speaks in.
    pub voice: Option<String>,
    /// Output audio container a speech capability serves (`wav` or `pcm`).
    pub audio_format: Option<String>,
    /// Sample rate of the engine's audio output, in hertz.
    pub audio_sample_rate: Option<u32>,
    /// Longest audio one transcription request may carry, in seconds.
    pub max_audio_seconds: Option<u32>,
    /// Largest audio payload one transcription request may carry, in raw bytes.
    pub max_audio_bytes: Option<u64>,
    /// Largest scene image one spatial request may carry, in raw bytes.
    pub max_image_bytes: Option<u64>,
    /// Largest total audio a streaming music session may deliver, in raw bytes.
    pub max_session_audio_bytes: Option<u64>,
    /// The output modalities this Live session serves (`AUDIO`, `TEXT`, or both).
    ///
    /// Declared per capability so the setup message is built locally and the caller cannot
    /// request a modality this deployment does not serve.
    pub response_modalities: Option<Vec<String>>,
    /// System instruction that shapes every session, part of the capability's contract.
    pub system_instruction: Option<String>,
    /// Thinking budget for Extended Thinking variants, in tokens.
    pub thinking_budget: Option<u32>,
    /// Thinking level for variants that take a level instead of a budget (`MINIMAL`..`HIGH`).
    pub thinking_level: Option<String>,
    /// Every engine that may answer this capability, primary first.
    ///
    /// Always non-empty on a resolved capability. The scalar `client`/`url`/`model`/
    /// `api_key_env`/`timeout_seconds` fields on `self` are the PRIMARY target's values,
    /// kept because they read as "the engine this capability declares"; a surface that
    /// walks engines uses this list.
    ///
    /// Each entry carries its own `budget`, so a capability whose candidates bill to
    /// different projects is charged correctly per engine rather than against whichever
    /// engine happened to be declared first.
    pub targets: Vec<CapabilityTarget>,
}

impl ResolvedCapability {
    /// Whether this capability answers embedding requests.
    pub fn serves_embeddings(&self) -> bool {
        self.format.serves_embeddings()
    }

    /// Whether this capability answers rerank requests.
    pub fn serves_rerank(&self) -> bool {
        self.format.serves_rerank()
    }

    /// Whether this capability synthesises speech from text.
    pub fn serves_speech(&self) -> bool {
        self.format.serves_speech()
    }

    /// Whether this capability transcribes audio into text.
    pub fn serves_transcription(&self) -> bool {
        self.format.serves_transcription()
    }

    /// Whether this capability opens a Live streaming session.
    pub fn serves_live(&self) -> bool {
        self.format.serves_live()
    }

    /// Whether this capability generates music on a streaming session.
    pub fn serves_music(&self) -> bool {
        self.format.serves_music()
    }

    /// Whether this capability answers a structured spatial question.
    pub fn serves_spatial(&self) -> bool {
        self.format.serves_spatial()
    }
}

/// Resolves configuration into the serving form and binds each capability's declared budget.
///
/// `governor` is the deployment's one minute-window governor, shared with the completion
/// routes so a capability call and a generation on the same project draw on one ledger.
/// `quota_state_dir` is where a daily counter is persisted; a client that declares
/// `daily_request_limit` without it is refused rather than left uncounted, because a budget
/// that cannot be written cannot be enforced.
///
/// Counters are constructed once per accounting key and shared by reference. Two
/// capabilities over one model - `gemini-embedding-2` and `smart-gemini-embedding` in the
/// production manifest - are one provider budget; constructing one allowance per capability
/// would give each its own `limit` over one counter file, and the file lock would serialise
/// the writes without ever reconciling the two limits.
pub fn resolve_with_budget(
    deployment: &CapabilityDeployment,
    governor: Option<&Arc<QuotaGovernor>>,
    quota_state_dir: Option<&Path>,
) -> Result<BTreeMap<String, ResolvedCapability>, String> {
    // Two identities, because the provider has two, and they are not the same shape.
    //
    //   daily counter : one FILE per (quota group, physical model) - `allowance_path` takes
    //                   no feature - so every wire sharing that file is one budget and must
    //                   agree on one ceiling.
    //   rolling window: per (quota group, physical model, wire), because the provider counts
    //                   a speech request separately from an embedding request on one model.
    //
    // Filing both under the three-component identity was the defect: two features over one
    // model each got their own daily entry, so they could declare 1,000 and 10 against the
    // same counter file and neither check would notice. The daily ledger below is keyed on
    // the real counter identity; the window map keeps the wire, and is validated there.
    let mut budgets: BTreeMap<(String, String, &'static str), Arc<CapabilityBudget>> =
        BTreeMap::new();
    let mut daily: BTreeMap<(String, String), DailyLedgerEntry> = BTreeMap::new();
    let mut windows: BTreeMap<(String, String, &'static str), (WindowDeclaration, String)> =
        BTreeMap::new();
    let mut resolved = BTreeMap::new();
    for (name, capability) in &deployment.capabilities {
        let Some(client) = deployment.clients.get(&capability.target) else {
            // An unresolvable capability is absent rather than empty: a surface that
            // reported one would answer for a space it cannot serve. Validation refuses
            // this document long before resolution sees it.
            continue;
        };
        let mut targets = Vec::with_capacity(1 + capability.candidates.len());
        targets.push(build_target(
            name,
            &capability.target,
            client,
            governor,
            quota_state_dir,
            &mut budgets,
            &mut daily,
            &mut windows,
        )?);
        for candidate_name in &capability.candidates {
            let Some(candidate) = deployment.clients.get(candidate_name) else {
                continue;
            };
            targets.push(build_target(
                name,
                candidate_name,
                candidate,
                governor,
                quota_state_dir,
                &mut budgets,
                &mut daily,
                &mut windows,
            )?);
        }
        let primary = &targets[0];
        resolved.insert(
            capability.id.clone(),
            ResolvedCapability {
                id: capability.id.clone(),
                client: primary.client.clone(),
                format: primary.format,
                url: primary.url.clone(),
                model: primary.model.clone(),
                api_key_env: primary.api_key_env.clone(),
                timeout_seconds: primary.timeout_seconds,
                contract: capability.contract.clone(),
                dimensions: capability.dimensions,
                normalization: capability.normalization.clone(),
                max_batch: capability.max_batch,
                max_candidates: capability.max_candidates,
                top_n: capability.top_n,
                max_doc_chars: capability.max_doc_chars,
                max_query_chars: capability.max_query_chars,
                task_prefix: capability.task_prefix.clone(),
                max_input_tokens: capability.max_input_tokens,
                voice: capability.voice.clone(),
                audio_format: capability.audio_format.clone(),
                audio_sample_rate: capability.audio_sample_rate,
                max_audio_seconds: capability.max_audio_seconds,
                max_audio_bytes: capability.max_audio_bytes,
                max_image_bytes: capability.max_image_bytes,
                max_session_audio_bytes: capability.max_session_audio_bytes,
                response_modalities: capability.response_modalities.clone(),
                system_instruction: capability.system_instruction.clone(),
                thinking_budget: capability.thinking_budget,
                thinking_level: capability.thinking_level.clone(),
                targets,
            },
        );
    }
    Ok(resolved)
}

/// Resolves one client into the dispatchable form, binding its budget.
#[allow(clippy::too_many_arguments)] // Each argument is one resolution input, not a design.
fn build_target(
    capability_name: &str,
    client_name: &str,
    client: &CapabilityClientConfig,
    governor: Option<&Arc<QuotaGovernor>>,
    quota_state_dir: Option<&Path>,
    budgets: &mut BTreeMap<(String, String, &'static str), Arc<CapabilityBudget>>,
    daily: &mut BTreeMap<(String, String), DailyLedgerEntry>,
    windows: &mut BTreeMap<(String, String, &'static str), (WindowDeclaration, String)>,
) -> Result<CapabilityTarget, String> {
    let budget = capability_budget(
        capability_name,
        client_name,
        client,
        governor,
        quota_state_dir,
        budgets,
        daily,
        windows,
    )?;
    Ok(CapabilityTarget {
        client: client_name.to_string(),
        format: client.format,
        url: client.url(&client.format.default_path(&client.model)),
        model: client.model.clone(),
        api_key_env: client.api_key_env.clone(),
        timeout_seconds: client.timeout_seconds,
        budget,
    })
}

/// The rolling-window declaration, which is per (quota group, physical model, wire).
type WindowDeclaration = (Option<u64>, Option<u64>);

/// The one daily ledgers a deployment's capabilities filed, by real counter identity.
///
/// Holds every declaration that reached a counter file, so a later client over the same file
/// can be compared against it - including the wire it came from, because two wires disagreeing
/// on one file is exactly the case that had no check.
struct DailyLedgerEntry {
    limit: u64,
    /// The one handle every wire over this counter draws on.
    allowance: Arc<DailyRequestAllowance>,
    /// The first client name that declared it.
    client: String,
    /// The wire that first declared it, for the refusal message.
    feature: &'static str,
}

/// A limit as it should read in an error: `unset` rather than `None`.
fn describe_limit(limit: Option<u64>) -> String {
    match limit {
        Some(value) => value.to_string(),
        None => "unset".to_string(),
    }
}

/// The budget one client's physical calls draw on, from its declarations.
///
/// Two identities, and they are reconciled separately on purpose:
///
/// - **Daily allowance**: one counter file per (quota group, physical model). `allowance_path`
///   takes no feature, so every wire over one model shares the file. They must therefore
///   agree on one ceiling, and `daily` is keyed on exactly that pair.
/// - **Rolling window**: per (quota group, physical model, wire). A speech fan-out does not
///   spend an embedding window on the same model, because the provider counts them apart.
///   `windows` is keyed on the `GovernorKey` it will actually be reserved against.
///
/// The daily handle is constructed once per counter file and shared by `Arc`, so two
/// capabilities over one model - `gemini-embedding-2` and `smart-gemini-embedding` in the
/// production manifest, or an embedding wire and a speech wire over one model - spend one
/// ledger. Constructing one per capability would give each its own `limit` over one file, and
/// the file lock would serialise the writes without ever reconciling the disagreement.
fn capability_budget(
    capability_name: &str,
    client_name: &str,
    client: &CapabilityClientConfig,
    governor: Option<&Arc<QuotaGovernor>>,
    quota_state_dir: Option<&Path>,
    budgets: &mut BTreeMap<(String, String, &'static str), Arc<CapabilityBudget>>,
    daily: &mut BTreeMap<(String, String), DailyLedgerEntry>,
    windows: &mut BTreeMap<(String, String, &'static str), (WindowDeclaration, String)>,
) -> Result<Option<Arc<CapabilityBudget>>, String> {
    let group = client
        .quota_group
        .clone()
        .unwrap_or_else(|| client_name.to_string());
    let feature = CapabilityBudget::feature_for(client.format);
    let window_key = (group.clone(), client.model.clone(), feature);
    // The real persisted-counter identity: `allowance_path` is called with exactly these two
    // components. If this key and that path ever diverge, the reconciliation would police a
    // file nobody writes, so the path is built from this pair and only this pair.
    let counter_key = (group.clone(), client.model.clone());

    // ---- daily allowance: one FILE per (group, model), reconciled across every wire ----
    //
    // Three cases, and the middle one is the one a per-wire check got wrong:
    //
    //   1. nothing filed and this client declares a limit  -> create the one handle;
    //   2. something filed                                 -> DRAW ON IT, whether or not this
    //      client restated the number. A wire that omits the declaration is not a wire with
    //      no budget: the counter file is shared, so omitting it and then dispatching freely
    //      would spend the declared budget unbounded and make the ceiling depend on which
    //      wire was busy. Restating it with a different number is refused.
    //   3. nothing filed and this client declares nothing  -> unbounded, correctly.
    let allowance = match daily.get(&counter_key) {
        Some(existing) => {
            // Only a restated, DIFFERENT number is a conflict. Omitting the declaration is
            // joining an existing budget, not contradicting it.
            if let Some(limit) = client.daily_request_limit
                && existing.limit != limit
            {
                return Err(format!(
                    "capability clients {} ({} wire) and {client_name} ({feature} wire) share \
                     one daily counter ({} on model {}) but declare different \
                     daily_request_limit values ({} and {limit}); one counter file serves one \
                     budget, so state the daily limit once per quota group and model",
                    existing.client, existing.feature, counter_key.0, counter_key.1, existing.limit,
                ));
            }
            Some(Arc::clone(&existing.allowance))
        }
        None => match client.daily_request_limit {
            None => None,
            Some(limit) => {
                if limit == 0 {
                    return Err(format!(
                        "capability client {client_name} declares daily_request_limit = 0, which \
                         would refuse every call; disable the lane instead"
                    ));
                }
                let state_dir = quota_state_dir.ok_or_else(|| {
                    format!(
                        "capability {capability_name} declares daily_request_limit but the \
                         deployment configures no [quota] state_dir; a daily budget has to be \
                         counted to be enforced"
                    )
                })?;
                // One handle per counter file, ever. A second `DailyRequestAllowance` over
                // the same path would hold its own `limit` in memory while the file lock
                // serialised the writes, so the effective ceiling would depend on which wire
                // called last. Reuse is what makes the reconciliation an invariant.
                let handle = Arc::new(DailyRequestAllowance::new(
                    group.clone(),
                    switchyard_protocol::ModelId::new(client.model.clone()),
                    limit,
                    allowance_path(state_dir, &group, &client.model),
                ));
                daily.insert(
                    counter_key,
                    DailyLedgerEntry {
                        limit,
                        allowance: Arc::clone(&handle),
                        client: client_name.to_string(),
                        feature,
                    },
                );
                Some(handle)
            }
        },
    };

    // ---- rolling window: validated independently at the `GovernorKey` it is reserved
    // against, which is (group, model, wire) - one wire's window is not another's.
    //
    // Same shape of rule as the daily counter, for the same reason: a client that lands on an
    // existing window reserves against the SAME governor key, so it cannot be "unbounded"
    // merely because it omitted the declaration. Omitting joins the window; restating it with
    // a different number is refused, because one window cannot be two limits.
    let window = WindowLimits {
        requests_per_minute: client.requests_per_minute,
        input_tokens_per_minute: client.input_tokens_per_minute,
    };
    let declaration: WindowDeclaration =
        (window.requests_per_minute, window.input_tokens_per_minute);
    match windows.entry(window_key.clone()) {
        std::collections::btree_map::Entry::Occupied(existing) => {
            let (first, first_client) = existing.get();
            // A restated declaration must match; an omitted one joins. Comparing the raw pair
            // would have refused `100 vs unset`, which is a client opting into the window, not
            // contradicting it.
            let restated = declaration;
            let conflicts = (declaration.0.is_some() && declaration.0 != first.0)
                || (declaration.1.is_some() && declaration.1 != first.1);
            if conflicts {
                return Err(format!(
                    "capability clients {first_client} and {client_name} reserve against the \
                     same per-minute window ({} on model {} for {feature}) but declare different \
                     limits (requests/minute {} vs {}, input tokens/minute {} vs {}); one window \
                     serves one budget, so state it once per quota group, model and wire",
                    window_key.0,
                    window_key.1,
                    describe_limit(first.0),
                    describe_limit(restated.0),
                    describe_limit(first.1),
                    describe_limit(restated.1),
                ));
            }
        }
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert((declaration, client_name.to_string()));
        }
    }

    // A client that lands on an existing window shares that budget object outright. Its
    // daily declaration has already been reconciled above, so the early return cannot skip a
    // check.
    if let Some(existing) = budgets.get(&window_key) {
        return Ok(Some(Arc::clone(existing)));
    }

    let pacing = if window.is_unlimited() {
        None
    } else {
        let governor = governor.ok_or_else(|| {
            format!(
                "capability {capability_name} declares a per-minute budget, which needs the \
                 deployment's quota governor"
            )
        })?;
        Some(Arc::new(PacedQuota::new(
            Arc::clone(governor),
            GovernorKey::new(
                group,
                switchyard_protocol::ModelId::new(client.model.clone()),
                feature,
            ),
            window,
            AdmissionMargin::NONE,
        )))
    };
    if allowance.is_none() && pacing.is_none() {
        return Ok(None);
    }
    let budget = Arc::new(CapabilityBudget { allowance, pacing });
    budgets.insert(window_key, Arc::clone(&budget));
    Ok(Some(budget))
}

#[cfg(test)]
mod resolve_tests {
    use super::*;

    /// Parses a capability fixture without resolving it.
    ///
    /// This module was split out of `tests`, which kept this helper; the tests here parse a
    /// fixture before resolving it, so they need their own.
    fn deployment(source: &str) -> CapabilityDeployment {
        toml::from_str(source).expect("capability fixture parses")
    }

    /// Resolves a fixture that may declare budgets through the binding path.
    ///
    /// The tests below assert things orthogonal to budgets - contract survival, declared
    /// order, per-wire settings - over fixtures that DO declare daily and per-minute limits,
    /// because a fixture that omits them would not look like the manifest this code serves.
    /// [`resolve_with_budget`] refuses to bind a budget it was given no governor for, so the
    /// tests bind one against a scratch counter directory instead of weakening the rule.
    fn resolve_fixture(deployment: &CapabilityDeployment) -> BTreeMap<String, ResolvedCapability> {
        let state_dir = scratch_dir("fixture");
        let governor = Arc::new(QuotaGovernor::new());
        resolve_with_budget(deployment, Some(&governor), Some(&state_dir))
            .expect("fixture budgets must bind")
    }

    const SOURCE: &str = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://a.test"
model = "Qwen3-Embedding-0.6B"

[clients.engine_b]
format = "openai_embeddings"
base_url = "https://b.test"
model = "lfm"

[clients.reranker]
format = "cohere_jina_rerank"
base_url = "https://r.test"
model = "qwen3-reranker"
timeout_seconds = 120

[capabilities.space_a]
id = "switchyard-embedding-local"
target = "engine_a"
contract = "localclaw-embedding-space:v1"
dimensions = 1024
normalization = "L2"
max_batch = 64

[capabilities.space_b]
id = "switchyard-embedding-free"
target = "engine_b"
contract = "localclaw-embedding-space:lfm2.5-350m-v1"
dimensions = 1024
normalization = "L2"
max_batch = 64

[capabilities.rerank]
id = "switchyard-rerank-local"
target = "reranker"
max_candidates = 64
top_n = 5
max_doc_chars = 1024
max_query_chars = 512
"#;

    fn resolved() -> BTreeMap<String, ResolvedCapability> {
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        resolve_fixture(&deployment)
    }

    /// The point of keeping two embedding capabilities is that dispatch must be able to
    /// tell them apart. Equal width is not identity, so the contract must survive.
    #[test]
    fn dispatch_distinguishes_two_embedding_spaces_of_equal_width() {
        let resolved = resolved();
        let local = &resolved["switchyard-embedding-local"];
        let free = &resolved["switchyard-embedding-free"];
        assert_eq!(local.dimensions, free.dimensions);
        assert_ne!(local.contract, free.contract);
        assert_eq!(
            local.contract.as_deref(),
            Some("localclaw-embedding-space:v1")
        );
        assert_eq!(
            free.contract.as_deref(),
            Some("localclaw-embedding-space:lfm2.5-350m-v1")
        );
        assert_ne!(local.url, free.url, "each space reaches its own engine");
    }

    #[test]
    fn dispatch_carries_the_rerank_contract_and_limits() {
        let resolved = resolved();
        let rerank = &resolved["switchyard-rerank-local"];
        assert_eq!(rerank.max_candidates, Some(64));
        assert_eq!(rerank.top_n, Some(5));
        assert_eq!(rerank.max_doc_chars, Some(1024));
        assert_eq!(rerank.max_query_chars, Some(512));
        assert_eq!(rerank.format, CapabilityFormat::CohereJinaRerank);
        assert_eq!(rerank.url, "https://r.test/v1/rerank");
    }

    /// A capability naming a missing client must not appear at all: a surface that
    /// resolved to nothing would otherwise report an empty capability rather than fail.
    #[test]
    fn an_unresolvable_capability_is_absent_rather_than_empty() {
        let source = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://a.test"
model = "a"

[capabilities.space]
id = "space"
target = "engine_a"
contract = "space:v1"
dimensions = 8

[capabilities.dangling]
id = "dangling"
target = "missing"
contract = "other:v1"
dimensions = 8
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        assert!(
            deployment.validate().is_err(),
            "load-time validation must catch it"
        );
        let resolved = resolve_fixture(&deployment);
        assert!(resolved.contains_key("space"));
        assert!(!resolved.contains_key("dangling"));
    }

    #[test]
    fn two_capabilities_sharing_one_id_are_refused_rather_than_silently_collapsed() {
        // The resolved map is keyed by id, so a duplicate id would overwrite and the earlier
        // declaration would stop being reachable without any diagnostic. This is the hole the
        // capability binding opened: before the sections were wired from DeploymentConfig the
        // map was built only by hand, and duplicate ids could not arise from a document.
        let source = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://a.test"
model = "a"

[capabilities.first]
id = "shared"
target = "engine_a"
contract = "space:v1"
dimensions = 8

[capabilities.second]
id = "shared"
target = "engine_a"
contract = "space:v1"
dimensions = 8
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("a duplicated capability id must be refused");
        assert!(
            error.contains("both declare id shared"),
            "the refusal must name the duplicated id, got: {error}"
        );

        // Control: distinct ids with one shared contract and one engine are legitimate, so a
        // guard that fired on this correct declaration would be a broken guard, not a strict one.
        let control = source.replace(
            "[capabilities.second]\nid = \"shared\"",
            "[capabilities.second]\nid = \"other\"",
        );
        let deployment: CapabilityDeployment = toml::from_str(&control).expect("parses");
        assert!(
            deployment.validate().is_ok(),
            "two ids on one engine are valid and must not be refused"
        );
    }

    #[test]
    fn a_resolved_capability_keeps_the_settings_its_client_declares() {
        // `with_capabilities` hands the runner what `resolve` produced, so the accessor's
        // contract is exactly resolve's: keyed by public id, carrying the URL the client's
        // format implies. Asserting the URL here proves the declaration actually reached the
        // serving surface rather than only parsing.
        let source = r#"
[clients.engine_a]
format = "openai_embeddings"
base_url = "https://a.test/"
model = "a-model"
api_key_env = "A_KEY"

[capabilities.space]
id = "space"
target = "engine_a"
contract = "space:v1"
dimensions = 8
max_batch = 32
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        deployment.validate().expect("valid");
        let resolved = resolve_fixture(&deployment);
        let space = resolved.get("space").expect("resolved by public id");
        assert_eq!(space.url, "https://a.test/v1/embeddings");
        assert_eq!(space.model, "a-model");
        assert_eq!(space.dimensions, Some(8));
        assert_eq!(space.max_batch, Some(32));
        assert_eq!(space.api_key_env.as_deref(), Some("A_KEY"));
    }

    #[test]
    fn a_candidate_is_resolved_after_its_target_in_declared_order() {
        // `smart-rerank` in the production candidate is exactly this shape: a local engine
        // first and the free engine behind it. Declaration order IS the walk order, so the
        // resolved list must preserve it rather than sorting by name.
        let source = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local-reranker"

[clients.free]
format = "cohere_jina_rerank"
base_url = "https://free.test"
model = "free-reranker"
api_key_env = "FREE_KEY"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["free"]
max_candidates = 64
top_n = 5
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        deployment.validate().expect("valid");
        let resolved = resolve_fixture(&deployment);
        let rerank = &resolved["smart-rerank"];
        let order: Vec<&str> = rerank.targets.iter().map(|t| t.client.as_str()).collect();
        assert_eq!(order, ["local", "free"], "declaration order is the walk order");
        assert_eq!(rerank.targets[0].url, "https://local.test/v1/rerank");
        assert_eq!(rerank.targets[1].url, "https://free.test/v1/rerank");
        assert_eq!(rerank.targets[1].api_key_env.as_deref(), Some("FREE_KEY"));
        // The scalar fields keep describing the PRIMARY, so an existing reader that means
        // "the engine this capability declares" is not silently handed the fallback.
        assert_eq!(rerank.client, "local");
        assert_eq!(rerank.url, "https://local.test/v1/rerank");
        assert_eq!(rerank.model, "local-reranker");
    }

    #[test]
    fn a_candidate_that_serves_another_surface_is_refused() {
        // An embedding fallback for a rerank capability would make the walk able to answer a
        // rerank request with vectors - a different kind of number, not a degraded answer.
        // Proves the guard by mutating only the candidate's format.
        let source = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local-reranker"

[clients.embedder]
format = "openai_embeddings"
base_url = "https://embed.test"
model = "an-embedder"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["embedder"]
max_candidates = 64
top_n = 5
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("a cross-surface candidate must be refused");
        assert!(
            error.contains("serve different surfaces"),
            "the refusal must name the reason, got: {error}"
        );

        // Control: the same document with a rerank candidate is valid, so the guard is not
        // firing on candidates in general.
        let control = source.replace(
            "format = \"openai_embeddings\"\nbase_url = \"https://embed.test\"",
            "format = \"cohere_jina_rerank\"\nbase_url = \"https://embed.test\"",
        );
        let deployment: CapabilityDeployment = toml::from_str(&control).expect("parses");
        assert!(
            deployment.validate().is_ok(),
            "a same-surface candidate must remain valid"
        );
    }

    #[test]
    fn a_candidate_naming_an_unknown_client_is_refused_at_load() {
        // Resolution drops an unresolvable candidate, so without this check the walk would
        // silently lose its fallback and report the primary's failure as the end of the road.
        let source = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local-reranker"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["nowhere"]
max_candidates = 64
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("a dangling candidate must be refused");
        assert!(
            error.contains("unknown candidate client nowhere"),
            "the refusal must name the dangling client, got: {error}"
        );
    }

    #[test]
    fn a_target_named_as_its_own_candidate_is_refused() {
        let source = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local-reranker"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["local"]
max_candidates = 64
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("self-candidacy must be refused");
        assert!(
            error.contains("both target and candidate"),
            "the refusal must name the shape, got: {error}"
        );
    }

    #[test]
    fn a_candidate_listed_twice_is_refused() {
        // A repeat would spend a second provider call on an engine that has already failed,
        // and the walk would report the same failure twice as if it had tried two engines.
        let source = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local-reranker"

[clients.free]
format = "cohere_jina_rerank"
base_url = "https://free.test"
model = "free-reranker"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["free", "free"]
max_candidates = 64
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("a repeated candidate must be refused");
        assert!(
            error.contains("lists candidate free twice"),
            "the refusal must name the repeated client, got: {error}"
        );

        // Control: the same document listing it once is valid, so the guard is not simply
        // refusing every candidate-bearing capability.
        let control = source.replace("candidates = [\"free\", \"free\"]", "candidates = [\"free\"]");
        let deployment: CapabilityDeployment = toml::from_str(&control).expect("parses");
        assert!(deployment.validate().is_ok(), "one candidate must remain valid");
    }

    #[test]
    fn two_candidates_keep_their_declared_order_not_their_alphabetical_order() {
        // Sorting candidates would silently reorder the walk. TWO candidates declared in
        // reverse alphabetical order, because one candidate cannot distinguish a sort: a
        // single-element list is its own sorted order, so a sort mutant survives it. This is
        // the fixture shape that makes the difference observable.
        let source = r#"
[clients.primary]
format = "cohere_jina_rerank"
base_url = "https://primary.test"
model = "p"

[clients.zeta]
format = "cohere_jina_rerank"
base_url = "https://zeta.test"
model = "z"

[clients.alpha]
format = "cohere_jina_rerank"
base_url = "https://alpha.test"
model = "a"

[capabilities.rerank]
id = "r"
target = "primary"
candidates = ["zeta", "alpha"]
max_candidates = 8
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        deployment.validate().expect("valid");
        let resolved = resolve_fixture(&deployment);
        let order: Vec<&str> = resolved["r"].targets.iter().map(|t| t.client.as_str()).collect();
        assert_eq!(
            order,
            ["primary", "zeta", "alpha"],
            "the declared primary comes first and candidates follow in declaration order"
        );
    }

    #[test]
    fn an_embedding_contract_may_not_span_a_target_and_its_candidate() {
        // Vectors are only comparable inside the space that produced them. Two engines under
        // one contract id would make a stored vector ambiguous, and the fallback is exactly
        // how a second engine arrives under one capability.
        let source = r#"
[clients.primary]
format = "openai_embeddings"
base_url = "https://primary.test"
model = "p"

[clients.fallback]
format = "openai_embeddings"
base_url = "https://fallback.test"
model = "f"

[capabilities.space]
id = "space"
target = "primary"
candidates = ["fallback"]
contract = "one-space:v1"
dimensions = 1024
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        let error = deployment
            .validate()
            .expect_err("one contract across two engines must be refused");
        assert!(
            error.contains("different clients"),
            "the refusal must name the conflict, got: {error}"
        );
    }

    #[test]
    fn the_privacy_declaration_is_accepted_and_carries_no_gate() {
        // The egress filter was removed at the operator's direction on 2026-11-21. The key
        // still arrives in the production manifest on four servable clients, so it must
        // parse; what must NOT exist is any gate that reads it. This asserts the parse and
        // the absence of a gate in the same place, so a future edit that reintroduces one
        // has to delete this name.
        let source = r#"
[clients.free]
format = "openai_embeddings"
base_url = "https://free.test"
model = "free-embedder"
privacy = "third_party_free"

[capabilities.space]
id = "space"
target = "free"
contract = "space:v1"
dimensions = 8
"#;
        let deployment: CapabilityDeployment = toml::from_str(source).expect("parses");
        deployment.validate().expect("a declared privacy is valid");
        let resolved = resolve_fixture(&deployment);
        let space = &resolved["space"];
        // Resolution reaches the engine that declared it: the declaration must not make the
        // capability disappear, which is what an enforcing gate bolted into validation or
        // resolution would do.
        assert_eq!(space.targets.len(), 1);
        assert_eq!(space.targets[0].url, "https://free.test/v1/embeddings");
    }

    // ---- Google capability formats -------------------------------------------------
    //
    // Every case below is driven by the same principle the rest of this module follows: a
    // declaration that no code path consults is refused at load rather than accepted and
    // ignored, because an inert declaration reads to the operator as a configured behaviour
    // the deployment does not have.

    const GOOGLE_CLIENT: &str = r#"
[clients.gemini]
format = "google_embed_content"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-001"
api_key_env = "SWITCHYARD_GEMINI_API_KEY"
quota_group = "google-ai-studio-free"
requests_per_minute = 100
input_tokens_per_minute = 30000
daily_request_limit = 1000
"#;

    #[test]
    fn a_google_embedding_space_carries_its_contract_width_and_input_limit() {
        let source = format!(
            "{GOOGLE_CLIENT}\n[capabilities.gemini-embedding]\nid = \"gemini-embedding\"\ntarget = \"gemini\"\n\
             contract = \"google-embedding-space:gemini-embedding-001-v1\"\ndimensions = 3072\n\
             normalization = \"L2\"\nmax_batch = 16\nmax_input_tokens = 2048\n"
        );
        let loaded = deployment(&source);
        loaded
            .validate()
            .expect("a complete google embedding space is valid");
        let resolved = resolve_fixture(&loaded);
        let space = &resolved["gemini-embedding"];
        assert_eq!(space.format, CapabilityFormat::GoogleEmbedContent);
        // Google names the model in the path, so a format-constant path would 404. This is
        // the assertion that proves default_path actually receives the client's model.
        assert_eq!(
            space.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
        );
        assert_eq!(space.max_input_tokens, Some(2048));
        assert!(space.serves_embeddings());

        // Control: dropping only the input limit must be refused, so the guard is reading
        // the field rather than objecting to the format.
        let no_limit = source.replace("max_input_tokens = 2048\n", "");
        assert!(
            deployment(&no_limit)
                .validate()
                .expect_err("google embedding requires max_input_tokens")
                .contains("must declare max_input_tokens")
        );
    }

    #[test]
    fn an_embedding_2_space_is_bounded_by_the_model_range_and_token_limit() {
        let client = GOOGLE_CLIENT.replace(
            "format = \"google_embed_content\"",
            "format = \"google_embed_content_v2\"",
        );
        let base = format!(
            "{client}\n[capabilities.embedding-2]\nid = \"embedding-2\"\ntarget = \"gemini\"\n\
             contract = \"google-embedding-space:gemini-embedding-2-v1\"\ndimensions = 3072\n\
             normalization = \"L2\"\nmax_input_tokens = 8192\n"
        );
        deployment(&base)
            .validate()
            .expect("a full-width embedding-2 space is valid");

        // 4,096 is a plausible width an operator would guess and the model does not accept;
        // accepting it would promise the caller a width every call refuses.
        let too_wide = base.replace("dimensions = 3072", "dimensions = 4096");
        assert!(
            deployment(&too_wide)
                .validate()
                .expect_err("widths above the model range must be refused")
                .contains("outside the 128..=3072 range")
        );

        let too_narrow = base.replace("dimensions = 3072", "dimensions = 64");
        assert!(
            deployment(&too_narrow)
                .validate()
                .expect_err("widths below the model range must be refused")
                .contains("outside the 128..=3072 range")
        );

        // A declared token limit above the model's own promises input the engine will refuse.
        let too_generous = base.replace("max_input_tokens = 8192", "max_input_tokens = 16384");
        assert!(
            deployment(&too_generous)
                .validate()
                .expect_err("a token limit above the model's must be refused")
                .contains("above the 8192-token limit")
        );
    }

    #[test]
    fn a_speech_capability_declares_a_voice_a_container_and_a_rate() {
        let client = GOOGLE_CLIENT.replace(
            "format = \"google_embed_content\"",
            "format = \"google_speech\"",
        );
        let base = format!(
            "{client}\n[capabilities.tts]\nid = \"tts\"\ntarget = \"gemini\"\n\
             voice = \"Kore\"\naudio_format = \"wav\"\naudio_sample_rate = 24000\n\
             max_input_tokens = 8192\n"
        );
        let loaded = deployment(&base);
        loaded
            .validate()
            .expect("a complete speech capability is valid");
        let resolved = resolve_fixture(&loaded);
        assert!(resolved["tts"].serves_speech());
        assert_eq!(resolved["tts"].voice.as_deref(), Some("Kore"));
        assert_eq!(resolved["tts"].audio_format.as_deref(), Some("wav"));
        assert_eq!(resolved["tts"].audio_sample_rate, Some(24000));
        // `generateContent` is the wire, not a chat lane: the model is in the path.
        assert!(resolved["tts"].url.ends_with(":generateContent"));

        // A compressed container would need an encoder this deployment does not ship, and
        // labelling PCM as mp3 would be worse than refusing it.
        let mp3 = base.replace("audio_format = \"wav\"", "audio_format = \"mp3\"");
        assert!(
            deployment(&mp3)
                .validate()
                .expect_err("a container the surface cannot produce must be refused")
                .contains("produces wav and pcm only")
        );

        // A rate of zero writes a WAV header with no timing.
        let no_timing = base.replace("audio_sample_rate = 24000", "audio_sample_rate = 0");
        assert!(
            deployment(&no_timing)
                .validate()
                .expect_err("a zero sample rate must be refused")
                .contains("no timing")
        );

        // An empty voice would be sent as a nameless speaker.
        let nameless = base.replace("voice = \"Kore\"", "voice = \"\"");
        assert!(
            deployment(&nameless)
                .validate()
                .expect_err("an empty voice must be refused")
                .contains("not a voice name")
        );
    }

    #[test]
    fn a_transcription_capability_declares_its_instruction_and_audio_bounds() {
        let client = GOOGLE_CLIENT.replace(
            "format = \"google_embed_content\"",
            "format = \"google_transcribe\"",
        );
        let base = format!(
            "{client}\n[capabilities.transcribe]\nid = \"transcribe\"\ntarget = \"gemini\"\n\
             task_prefix = \"Transcribe this recording verbatim.\"\nmax_audio_seconds = 300\n\
             max_audio_bytes = 15728640\n"
        );
        let loaded = deployment(&base);
        loaded
            .validate()
            .expect("a complete transcription capability is valid");
        let resolved = resolve_fixture(&loaded);
        assert!(resolved["transcribe"].serves_transcription());
        assert_eq!(
            resolved["transcribe"].task_prefix.as_deref(),
            Some("Transcribe this recording verbatim.")
        );
        assert_eq!(resolved["transcribe"].max_audio_seconds, Some(300));
        assert_eq!(resolved["transcribe"].max_audio_bytes, Some(15_728_640));

        // The instruction is part of the contract: without it the same capability id would
        // behave differently for different callers.
        let no_instruction = base.replace(
            "task_prefix = \"Transcribe this recording verbatim.\"\n",
            "",
        );
        assert!(
            deployment(&no_instruction)
                .validate()
                .expect_err("a transcription capability requires task_prefix")
                .contains("must declare task_prefix")
        );

        // Duration is what the token budget is spent in, and size cannot stand in for it:
        // hours of low-bitrate audio fit under a byte bound.
        let no_duration = base.replace("max_audio_seconds = 300\n", "");
        assert!(
            deployment(&no_duration)
                .validate()
                .expect_err("a transcription capability requires max_audio_seconds")
                .contains("must declare max_audio_seconds")
        );
    }

    #[test]
    fn a_live_capability_serves_a_modality_and_one_thinking_control() {
        let client = GOOGLE_CLIENT
            .replace(
                "format = \"google_embed_content\"",
                "format = \"google_live\"",
            )
            .replace(
                "model = \"gemini-embedding-001\"",
                "model = \"gemini-3.8-live\"",
            );
        // A Live session is stateful, so both ceilings are declared: the wall-clock ceiling
        // on the client and the delivered-audio ceiling on the capability.
        let live_client = client.replace(
            "api_key_env = \"SWITCHYARD_GEMINI_API_KEY\"",
            "api_key_env = \"SWITCHYARD_GEMINI_API_KEY\"\ntimeout_seconds = 300",
        );
        let base = format!(
            "{live_client}\n[capabilities.live]\nid = \"live\"\ntarget = \"gemini\"\n\
             response_modalities = [\"AUDIO\"]\nsystem_instruction = \"You are a helpful assistant.\"\n\
             max_session_audio_bytes = 33554432\n"
        );
        let loaded = deployment(&base);
        loaded
            .validate()
            .expect("a complete Live capability is valid");

        // A stateful session has no request boundary, so an undeclared audio ceiling is the
        // one field that would let a caller hold a session open at the deployment's expense.
        let no_ceiling = base.replace("max_session_audio_bytes = 33554432\n", "");
        assert!(
            deployment(&no_ceiling)
                .validate()
                .expect_err("a Live capability requires max_session_audio_bytes")
                .contains("must declare max_session_audio_bytes")
        );
        // Zero is not a ceiling, it is a promise to deliver nothing.
        let zero_ceiling =
            base.replace("max_session_audio_bytes = 33554432", "max_session_audio_bytes = 0");
        assert!(
            deployment(&zero_ceiling)
                .validate()
                .expect_err("a zero audio ceiling would admit no audio")
                .contains("would deliver no audio at all")
        );
        // The ceiling bounds DELIVERED audio, so a session that delivers none does not need
        // it. Four production capabilities are exactly this shape -- transcription and
        // translation answer in text -- and a rule that demanded the field of them would
        // refuse a deployment whose sessions can never reach it.
        let text_only = base.replace("response_modalities = [\"AUDIO\"]",
                                     "response_modalities = [\"TEXT\"]")
                             .replace("max_session_audio_bytes = 33554432\n", "");
        deployment(&text_only)
            .validate()
            .expect("a TEXT-only Live session needs no delivered-audio ceiling");
        // The wall-clock ceiling is the client's, and a Live client without one has no bound
        // on how long one caller may hold the project's window.
        let no_timeout = format!(
            "{client}\n[capabilities.live]\nid = \"live\"\ntarget = \"gemini\"\n\
             response_modalities = [\"AUDIO\"]\nsystem_instruction = \"You are a helpful assistant.\"\n\
             max_session_audio_bytes = 33554432\n"
        );
        assert!(
            deployment(&no_timeout)
                .validate()
                .expect_err("a Live client requires timeout_seconds")
                .contains("must declare timeout_seconds")
        );
        let resolved = resolve_fixture(&loaded);
        assert!(resolved["live"].serves_live());
        assert_eq!(
            resolved["live"].response_modalities.as_deref(),
            Some(&["AUDIO".to_string()][..])
        );
        // The Live endpoint is a generative service method, not a model path.
        assert!(
            resolved["live"].url.ends_with("BidiGenerateContent"),
            "got {}",
            resolved["live"].url
        );

        let bad_modality = base.replace("[\"AUDIO\"]", "[\"VIDEO\"]");
        assert!(
            deployment(&bad_modality)
                .validate()
                .expect_err("a modality the session cannot produce must be refused")
                .contains("only serves AUDIO or TEXT")
        );

        // Gemini 3.x rejects thinkingBudget and requires thinkingLevel. One control, not two:
        // declaring both would take one and leave the other a lie.
        let both = base.replace(
            "system_instruction = \"You are a helpful assistant.\"",
            "system_instruction = \"You are a helpful assistant.\"\nthinking_budget = 0\nthinking_level = \"HIGH\"",
        );
        assert!(
            deployment(&both)
                .validate()
                .expect_err("two thinking controls must be refused")
                .contains("one thinking control, not two")
        );

        // The level vocabulary is the model's, not free text.
        let bad_level = base.replace(
            "system_instruction = \"You are a helpful assistant.\"",
            "system_instruction = \"You are a helpful assistant.\"\nthinking_level = \"EXTREME\"",
        );
        assert!(
            deployment(&bad_level)
                .validate()
                .expect_err("an unknown thinking level must be refused")
                .contains("only serves MINIMAL, LOW, MEDIUM or HIGH")
        );

        // A budget past the published maximum fails every session, so it is refused here
        // rather than discovered on the first call.
        let too_much = base.replace(
            "system_instruction = \"You are a helpful assistant.\"",
            "system_instruction = \"You are a helpful assistant.\"\nthinking_budget = 65536",
        );
        assert!(
            deployment(&too_much)
                .validate()
                .expect_err("a thinking budget past the maximum must be refused")
                .contains("above the 32768-token maximum")
        );
    }

    #[test]
    fn a_music_session_declares_its_delivered_audio_ceiling() {
        let client = GOOGLE_CLIENT
            .replace(
                "format = \"google_embed_content\"",
                "format = \"google_music\"",
            )
            .replace(
                "model = \"gemini-embedding-001\"",
                "model = \"lyria-realtime-exp\"",
            )
            // `GOOGLE_CLIENT` carries no `timeout_seconds`, so replacing that token was a
            // silent no-op; a music client must actually declare it.
            .replace(
                "api_key_env = \"SWITCHYARD_GEMINI_API_KEY\"",
                "api_key_env = \"SWITCHYARD_GEMINI_API_KEY\"\ntimeout_seconds = 300",
            );
        let base = format!(
            "{client}\n[capabilities.music]\nid = \"music\"\ntarget = \"gemini\"\n\
             max_session_audio_bytes = 33554432\n"
        );
        let loaded = deployment(&base);
        loaded
            .validate()
            .expect("a complete music capability is valid");
        let resolved = resolve_fixture(&loaded);
        assert!(resolved["music"].serves_music());
        assert!(
            resolved["music"].url.ends_with("BidiGenerateMusic"),
            "got {}",
            resolved["music"].url
        );

        // A music session has no request boundary, so without this ceiling one caller could
        // hold the project's minute window open indefinitely.
        let unbounded =
            format!("{client}\n[capabilities.music]\nid = \"music\"\ntarget = \"gemini\"\n");
        assert!(
            deployment(&unbounded)
                .validate()
                .expect_err("a music session requires a delivered-audio ceiling")
                .contains("must declare max_session_audio_bytes")
        );

        // The Live setup fields carry no meaning in a BidiGenerateMusic setup, which sends
        // only the model; accepting them would promise a session shape no message expresses.
        let with_modalities = base.replace(
            "max_session_audio_bytes = 33554432",
            "max_session_audio_bytes = 33554432\nresponse_modalities = [\"AUDIO\"]",
        );
        assert!(
            deployment(&with_modalities)
                .validate()
                .expect_err("a Live-only field on a music lane must be refused")
                .contains("which only google_live sends")
        );
    }

    #[test]
    fn a_spatial_capability_declares_its_scene_bounds() {
        let client = GOOGLE_CLIENT.replace(
            "format = \"google_embed_content\"",
            "format = \"google_robotics_spatial\"",
        );
        let base = format!(
            "{client}\n[capabilities.spatial]\nid = \"spatial\"\ntarget = \"gemini\"\n\
             max_input_tokens = 131072\nmax_image_bytes = 8388608\n"
        );
        let loaded = deployment(&base);
        loaded
            .validate()
            .expect("a complete spatial capability is valid");
        let resolved = resolve_fixture(&loaded);
        assert!(resolved["spatial"].serves_spatial());
        assert_eq!(resolved["spatial"].max_image_bytes, Some(8_388_608));

        let no_image_bound = base.replace("max_image_bytes = 8388608\n", "");
        assert!(
            deployment(&no_image_bound)
                .validate()
                .expect_err("a spatial capability requires max_image_bytes")
                .contains("must declare max_image_bytes")
        );
    }

    #[test]
    fn a_field_the_wire_cannot_carry_is_refused_rather_than_ignored() {
        // The general rule, proved on the cases the production manifest actually exercises.
        let embedding = format!(
            "{GOOGLE_CLIENT}\n[capabilities.space]\nid = \"space\"\ntarget = \"gemini\"\n\
             contract = \"space:v1\"\ndimensions = 3072\nmax_input_tokens = 2048\n\
             voice = \"Kore\"\n"
        );
        assert!(
            deployment(&embedding)
                .validate()
                .expect_err("a voice on an embedding lane must be refused")
                .contains("which only google_speech consumes")
        );

        let rerank_client = r#"
[clients.reranker]
format = "cohere_jina_rerank"
base_url = "https://reranker.test"
model = "r"
"#;
        let rerank = format!(
            "{rerank_client}\n[capabilities.rerank]\nid = \"rerank\"\ntarget = \"reranker\"\n\
             max_candidates = 8\ntop_n = 3\nmax_input_tokens = 2048\n"
        );
        assert!(
            deployment(&rerank)
                .validate()
                .expect_err("a token limit on a rerank lane must be refused")
                .contains("has no token budget to enforce")
        );

        // The vector-contract rule asks what the WIRE produces, so the case has to be an audio
        // lane. Building it on `GOOGLE_CLIENT` proved nothing: that client is
        // `google_embed_content`, where `dimensions` is a required field. The document was
        // refused one branch earlier for the voice, so the assertion never reached the rule it
        // named and its expected message belonged to a branch the fixture could not enter.
        let speech_client = GOOGLE_CLIENT.replace(
            "format = \"google_embed_content\"",
            "format = \"google_speech\"",
        );
        let embedding_fields_on_audio = format!(
            "{speech_client}\n[capabilities.tts]\nid = \"tts\"\ntarget = \"gemini\"\n\
             voice = \"Kore\"\naudio_format = \"wav\"\naudio_sample_rate = 24000\n\
             max_input_tokens = 8192\ndimensions = 1024\n"
        );
        // Asserted against the message the branch actually emits: "fields ... which describe".
        // The singular "describes" this used to name was never emitted by any branch, so the
        // assertion could not have passed in any configuration -- and because the fixture was
        // also wrong (an embedding client, refused one branch earlier), nothing surfaced it.
        assert!(
            deployment(&embedding_fields_on_audio)
                .validate()
                .expect_err("embedding fields on an audio lane must be refused")
                .contains("describe a vector contract this lane does not produce")
        );

        // Control: the same embedding declaration without the voice is valid, so the guard is
        // not simply refusing every field it knows about.
        let control = format!(
            "{GOOGLE_CLIENT}\n[capabilities.space]\nid = \"space\"\ntarget = \"gemini\"\n\
             contract = \"space:v1\"\ndimensions = 3072\nmax_input_tokens = 2048\n"
        );
        deployment(&control)
            .validate()
            .expect("the control declaration is valid");
    }

    #[test]
    fn a_table_name_the_reader_does_not_know_is_refused_not_read_as_empty() {
        // The failure this guards is silent by construction. Every field of the deployment is
        // `#[serde(default)]`, so a document whose table headers were renamed - or whose
        // excerpt was copied from a manifest that spells them differently - deserializes to
        // two empty maps. `validate` then has no capability to complain about and returns
        // `Ok` for a deployment that declares nothing at all. Measured: the production
        // fixture used the manifest's `[capability_clients.*]` header while this type read
        // `clients`, and the first symptom was a bogus "references unknown capability client"
        // error on the alphabetically-first id, not a parse failure.
        let source = "\
[clients.engine_a]\nformat = \"openai_embeddings\"\nbase_url = \"https://engine-a.test\"\n\
model = \"a\"\n\n[capabilities.space]\nid = \"space\"\ntarget = \"engine_a\"\n\
contract = \"space:v1\"\ndimensions = 8\n";
        deployment(&source)
            .validate()
            .expect("the control document is valid under the recognized spelling");

        let misspelled = source
            .replace("[capability_clients.", "[capability_endpoints.")
            .replace("[clients.", "[endpoints.");
        assert!(
            toml::from_str::<CapabilityDeployment>(&misspelled).is_err(),
            "an unknown table name must be a parse error, not an empty deployment"
        );
    }

    #[test]
    fn a_zero_budget_is_refused_because_it_would_refuse_every_call() {
        let zero_daily =
            GOOGLE_CLIENT.replace("daily_request_limit = 1000", "daily_request_limit = 0");
        let source = format!(
            "{zero_daily}\n[capabilities.space]\nid = \"space\"\ntarget = \"gemini\"\n\
             contract = \"space:v1\"\ndimensions = 3072\nmax_input_tokens = 2048\n"
        );
        assert!(
            deployment(&source)
                .validate()
                .expect_err("a zero daily limit must be refused")
                .contains("would refuse every call")
        );
    }

    #[test]
    fn a_candidate_must_speak_the_same_wire_and_not_merely_the_same_family() {
        // With seven formats, "both serve embeddings" stopped meaning "interchangeable":
        // google_embed_content and google_embed_content_v2 are two different codecs whose
        // vectors are not comparable. A family-level comparison would have admitted exactly
        // that pair, so the rule is format equality.
        let source = r#"
[clients.v1]
format = "google_embed_content"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-001"

[clients.v2]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"

[capabilities.space]
id = "space"
target = "v1"
candidates = ["v2"]
contract = "space:v1"
dimensions = 3072
max_input_tokens = 2048
"#;
        let error = deployment(source)
            .validate()
            .expect_err("two embedding codecs must not be each other's fallback");
        assert!(
            error.contains("serve different surfaces"),
            "the refusal must name the surface conflict, got: {error}"
        );

        // The production case must still be valid: one rerank engine behind another.
        let control = r#"
[clients.local]
format = "cohere_jina_rerank"
base_url = "https://local.test"
model = "local"

[clients.free]
format = "cohere_jina_rerank"
base_url = "https://free.test"
model = "free"

[capabilities.rerank]
id = "smart-rerank"
target = "local"
candidates = ["free"]
max_candidates = 64
top_n = 5
"#;
        deployment(control)
            .validate()
            .expect("the production candidate shape must remain valid");
    }

    #[test]
    fn a_credential_belongs_to_the_wire_not_to_a_preference() {
        // Google's HTTP surfaces read x-goog-api-key; its Live and Music surfaces read `key=`
        // from the WebSocket URL. A bearer token on either is an auth failure that looks like
        // a bad credential, so the header is a property of the format.
        assert_eq!(
            CapabilityFormat::OpenaiEmbeddings.auth(),
            CapabilityAuth::Bearer
        );
        assert_eq!(
            CapabilityFormat::CohereJinaRerank.auth(),
            CapabilityAuth::Bearer
        );
        for format in [
            CapabilityFormat::GoogleEmbedContent,
            CapabilityFormat::GoogleEmbedContentV2,
            CapabilityFormat::GoogleSpeech,
            CapabilityFormat::GoogleTranscribe,
            CapabilityFormat::GoogleLive,
            CapabilityFormat::GoogleMusic,
            CapabilityFormat::GoogleRoboticsSpatial,
        ] {
            assert_eq!(
                format.auth(),
                CapabilityAuth::GoogleApiKey,
                "{format:?} presents its credential as x-goog-api-key"
            );
        }
        // Only the two bidirectional surfaces are streaming sessions.
        assert!(CapabilityFormat::GoogleLive.is_streaming_session());
        assert!(CapabilityFormat::GoogleMusic.is_streaming_session());
        assert!(!CapabilityFormat::GoogleSpeech.is_streaming_session());
    }

    #[test]
    fn each_google_format_reaches_its_own_endpoint() {
        // A path that is right for one format is a 404 for another, and Google names the
        // model inside the path, so the model has to reach default_path. Asserting every pair
        // is what stops a copy-paste of the wrong template.
        assert_eq!(
            CapabilityFormat::GoogleEmbedContent.default_path("m"),
            "/v1beta/models/m:embedContent"
        );
        assert_eq!(
            CapabilityFormat::GoogleEmbedContentV2.default_path("m"),
            "/v1beta/models/m:embedContent"
        );
        assert_eq!(
            CapabilityFormat::GoogleSpeech.default_path("m"),
            "/v1beta/models/m:generateContent"
        );
        assert_eq!(
            CapabilityFormat::GoogleTranscribe.default_path("m"),
            "/v1beta/models/m:generateContent"
        );
        assert_eq!(
            CapabilityFormat::GoogleRoboticsSpatial.default_path("m"),
            "/v1beta/models/m:generateContent"
        );
        assert!(
            CapabilityFormat::GoogleLive
                .default_path("m")
                .ends_with("BidiGenerateContent")
        );
        assert!(
            CapabilityFormat::GoogleMusic
                .default_path("m")
                .ends_with("BidiGenerateMusic")
        );
        // The HTTP formats and the session formats must not share a path: sending an
        // embedding request to the WebSocket path (or the reverse) fails in a way that looks
        // like a provider outage.
        assert_ne!(
            CapabilityFormat::GoogleLive.default_path("m"),
            CapabilityFormat::GoogleMusic.default_path("m")
        );
    }

    #[test]
    fn the_production_capability_sections_load_and_resolve() {
        // The acceptance criterion for this slice: the capability half of the real
        // production candidate manifest - 36 clients and 38 capabilities over eight formats -
        // must parse, validate and resolve. Before this slice it could not even parse,
        // because every one of the seven Google formats was unknown to the schema.
        // `include_str!` resolves relative to this file's directory (`src/`), so the fixture
        // is one level up, not two: `../../tests` reached `crates/tests`, which does not exist.
        //
        // The fixture is a VERBATIM excerpt, so it keeps the manifest's own table names
        // (`[capability_clients.*]`, `[capabilities.*]`) rather than this type's field names.
        // That is the point: it proves the reader accepts the spelling a real manifest uses.
        let source = include_str!("../tests/fixtures/production-capability-sections.toml");
        let deployment: CapabilityDeployment =
            toml::from_str(source).expect("production sections parse");
        deployment
            .validate()
            .expect("the production capability sections must validate");
        // Resolved through the budget-binding path, not `resolve`: this fixture declares
        // daily and per-minute limits on 30 of its clients, and `resolve` correctly refuses
        // to bind a budget it was not given a governor and counter directory for. The
        // scratch directory is what makes the binding real rather than nominal.
        let state_dir = scratch_dir("production");
        let governor = Arc::new(QuotaGovernor::new());
        let resolved = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect("the production capability budgets must bind");
        assert_eq!(resolved.len(), 38, "every capability must resolve");
        // The one production candidate pair, and the one rerank capability behind it.
        let rerank = &resolved["smart-rerank"];
        assert_eq!(rerank.targets.len(), 2);
        assert_eq!(rerank.targets[0].client, "reranker-local");
        assert_eq!(rerank.targets[1].client, "reranker-free");
        let live = resolved
            .values()
            .filter(|capability| capability.serves_live())
            .count();
        assert_eq!(live, 12, "twelve Live capabilities");
        assert_eq!(
            resolved.values().filter(|c| c.serves_speech()).count(),
            8,
            "eight speech capabilities"
        );
        assert_eq!(
            resolved.values().filter(|c| c.serves_music()).count(),
            2,
            "two music capabilities"
        );
    }

    /// A counter directory no other test in this process shares.
    ///
    /// The daily counters are files with locks in them, so two tests over one directory are
    /// two tests over one budget: the second would observe the first's spend and its
    /// assertions would pass or fail for the wrong reason.
    fn scratch_dir(label: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = format!(
            "{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            label
        );
        let directory = std::env::temp_dir()
            .join("switchyard-capability-budget-tests")
            .join(unique);
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("counter directory");
        directory
    }

    /// Two capabilities over one physical model draw on ONE daily counter.
    ///
    /// This is the production shape: `gemini-embedding-2` and `smart-gemini-embedding` are
    /// two caller-visible ids over one provider model on one project, and the owner's limit
    /// is per model per project. Resolving one allowance per capability would give each its
    /// own ceiling over one counter file — the file lock would serialise the writes and never
    /// reconcile the two limits, so the real bound would be whichever capability spent last.
    #[test]
    fn two_capabilities_over_one_model_share_one_daily_counter() {
        const SOURCE: &str = r#"
[clients.engine]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 1000

[capabilities.narrow]
id = "gemini-embedding-2"
target = "engine"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192

[capabilities.wide]
id = "smart-gemini-embedding"
target = "engine"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let state_dir = scratch_dir("shared");
        let governor = Arc::new(QuotaGovernor::new());
        let resolved = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect("budgets bind");

        let narrow = resolved["gemini-embedding-2"].targets[0]
            .budget
            .as_ref()
            .expect("a declared daily limit binds a budget");
        let wide = resolved["smart-gemini-embedding"].targets[0]
            .budget
            .as_ref()
            .expect("a declared daily limit binds a budget");
        // One allocation, not two that happen to point at one path: the spend is a property
        // of the shared counter, so a second instance would be a second limit.
        assert!(
            Arc::ptr_eq(narrow, wide),
            "both capabilities must draw on one budget"
        );
        // And the spend is really shared, not merely co-located.
        narrow
            .allowance
            .as_ref()
            .expect("allowance")
            .try_reserve()
            .expect("first call fits");
        assert_eq!(
            wide.allowance.as_ref().expect("allowance").remaining(),
            999,
            "a call through one capability must spend the other's budget"
        );
    }

    /// One counter, one limit: a second declaration over the same counter is refused.
    ///
    /// Without this, two capabilities over one model could declare 1,000 and 10; the file
    /// lock would serialise their writes and both `limit`s would live in memory, so the
    /// effective cap would depend on which capability made the last call.
    ///
    /// Two clients rather than two capabilities of one client, because validation permits a
    /// renewal-shaped declaration: a client is a section, and one model can legitimately be
    /// declared twice while an operator migrates a key or an endpoint path. The two sections
    /// must still count against one provider budget, so the disagreement has to be refused by
    /// the resolution that owns the counter, not by the validation that owns the sections.
    #[test]
    fn two_limits_over_one_counter_are_refused_rather_than_silently_reconciled() {
        const SOURCE: &str = r#"
[clients.narrow]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 1000

[clients.wide]
format = "google_embed_content"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 10

[capabilities.narrow]
id = "gemini-embedding-2"
target = "narrow"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192

[capabilities.wide]
id = "gemini-embedding-001-v2-shape"
target = "wide"
contract = "google-embedding-space:gemini-embedding-2-other-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment
            .validate()
            .expect("the two sections are individually valid");
        let state_dir = scratch_dir("conflict");
        let governor = Arc::new(QuotaGovernor::new());
        let error = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect_err("two ceilings over one counter must be refused");
        // The exact reason, not merely a refusal: a different failure here would mean the
        // disagreement was noticed for some other reason and this rule is not what bites.
        assert!(
            error.contains("daily_request_limit values (1000 and 10)"),
            "refusal must name the exact disagreement, got: {error}"
        );
    }

    /// Same wire, same window, two clients: a restated different limit is refused.
    ///
    /// The window identity is (quota group, model, wire). Two clients on that identity
    /// reserve against one `GovernorKey`, so one window cannot hold two limits.
    #[test]
    fn two_clients_on_one_wire_must_agree_on_the_window() {
        const SOURCE: &str = r#"
[clients.fast]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
requests_per_minute = 100
input_tokens_per_minute = 30000

[clients.slow]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
requests_per_minute = 3

[capabilities.a]
id = "gemini-embedding-2"
target = "fast"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192

[capabilities.b]
id = "gemini-embedding-2-other"
target = "slow"
contract = "google-embedding-space:gemini-embedding-2-v2"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment
            .validate()
            .expect("the two sections are individually valid");
        let state_dir = scratch_dir("window-conflict");
        let governor = Arc::new(QuotaGovernor::new());
        let error = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect_err("two ceilings over one window must be refused");
        assert!(
            error.contains("requests/minute 100 vs 3,"),
            "refusal must name the window disagreement, got: {error}"
        );
    }

    /// THE cross-feature daily-counter regression.
    ///
    /// The daily counter is one FILE per (quota group, physical model) - `allowance_path`
    /// takes no feature - while the rolling window is per (quota group, physical model, wire).
    /// Keying the daily declaration on the three-component identity (the shape this code had)
    /// let an embedding wire and a speech wire over one model declare 1,000 and 10 against
    /// the same counter file, and neither check would see it. They are different wires with
    /// different GovernorKeys, so the window check cannot catch it either.
    ///
    /// This test is the one that would have failed before the fix.
    #[test]
    fn two_wires_over_one_daily_counter_must_agree_on_the_daily_limit() {
        const SOURCE: &str = r#"
[clients.embedder]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 1000

[clients.speaker]
format = "google_speech"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 10

[capabilities.space]
id = "gemini-embedding-2"
target = "embedder"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192

[capabilities.voice]
id = "voice-on-one-model"
target = "speaker"
max_input_tokens = 4096
voice = "Kore"
audio_format = "wav"
audio_sample_rate = 24000
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment
            .validate()
            .expect("the two sections are individually valid");
        let state_dir = scratch_dir("cross-feature-daily");
        let governor = Arc::new(QuotaGovernor::new());
        let error = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect_err("two daily ceilings over one counter file must be refused");
        // The message must name BOTH wires and the counter identity, because the operator's
        // fix depends on knowing that these two unrelated-looking sections collide on a file.
        assert!(
            error.contains("daily 1000")
                || (error.contains("1000") && error.contains("10")),
            "refusal must name the daily disagreement, got: {error}"
        );
        assert!(
            error.contains("embed") && error.contains("speech"),
            "refusal must name both wires, got: {error}"
        );
        assert!(
            error.contains("gemini-embedding-2") && error.contains("google-ai-studio-free"),
            "refusal must name the counter identity, got: {error}"
        );
    }

    /// Two wires over one counter SHARE one handle when only one declares a daily limit.
    ///
    /// The other half of the same defect: a wire that omits `daily_request_limit` used to get
    /// `None` and dispatch unbounded while spending the other wire's counter file. Omitting
    /// joins the existing budget; it does not escape it.
    #[test]
    fn a_wire_omitting_the_daily_limit_draws_on_the_shared_counter() {
        const SOURCE: &str = r#"
[clients.embedder]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"
daily_request_limit = 1000

[clients.speaker]
format = "google_speech"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
quota_group = "google-ai-studio-free"

[capabilities.space]
id = "gemini-embedding-2"
target = "embedder"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192

[capabilities.voice]
id = "voice-on-one-model"
target = "speaker"
max_input_tokens = 4096
voice = "Kore"
audio_format = "wav"
audio_sample_rate = 24000
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let state_dir = scratch_dir("cross-feature-shared");
        let governor = Arc::new(QuotaGovernor::new());
        let resolved = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect("the deployment is legal: the second wire joins the first's budget");
        let embed = resolved["gemini-embedding-2"].targets[0]
            .budget
            .as_ref()
            .expect("embed budget");
        let speak = resolved["voice-on-one-model"].targets[0]
            .budget
            .as_ref()
            .expect("the speech wire must inherit the shared counter, not dispatch unbounded");
        let embed_allowance = embed.allowance.as_ref().expect("embed allowance");
        let speak_allowance = speak.allowance.as_ref().expect("speech allowance");
        assert!(
            Arc::ptr_eq(embed_allowance, speak_allowance),
            "one counter file, one handle"
        );
        // And a call through the speech wire really spends the embedding wire's budget.
        speak_allowance.try_reserve().expect("first call fits");
        assert_eq!(
            embed_allowance.remaining(),
            999,
            "the omitted declaration must not be an escape from the counter"
        );
    }

    /// A daily limit with no counter directory is refused, not silently uncounted.
    #[test]
    fn a_daily_limit_without_a_counter_directory_is_refused() {
        const SOURCE: &str = r#"
[clients.engine]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
daily_request_limit = 1000

[capabilities.space]
id = "gemini-embedding-2"
target = "engine"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let governor = Arc::new(QuotaGovernor::new());
        let error = resolve_with_budget(&deployment, Some(&governor), None)
            .expect_err("an uncounted daily limit must be refused");
        assert!(
            error.contains("daily_request_limit") && error.contains("state_dir"),
            "refusal must name the missing counter directory, got: {error}"
        );
    }

    /// A per-minute window with no governor is refused for the same reason.
    #[test]
    fn a_per_minute_window_without_a_governor_is_refused() {
        const SOURCE: &str = r#"
[clients.engine]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
requests_per_minute = 100

[capabilities.space]
id = "gemini-embedding-2"
target = "engine"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let error = resolve_with_budget(&deployment, None, None)
            .expect_err("a per-minute window with no governor must be refused");
        assert!(
            error.contains("governor"),
            "refusal must name the missing governor, got: {error}"
        );
    }

    /// The feature axis separates wires: one model's speech and embedding windows are two
    /// budgets, even on one project and one model id.
    ///
    /// A single `embed` literal for all eight formats would let a speech fan-out spend the
    /// embedding window, which the provider does not count together.
    #[test]
    fn the_wire_separates_one_models_budgets() {
        const SOURCE: &str = r#"
[clients.embed]
format = "google_embed_content"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-001"
quota_group = "google-ai-studio-free"
requests_per_minute = 100

[clients.speak]
format = "google_speech"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-001"
quota_group = "google-ai-studio-free"
requests_per_minute = 3

[capabilities.space]
id = "gemini-embedding"
target = "embed"
contract = "google-embedding-space:gemini-embedding-001-v1"
dimensions = 3072
max_input_tokens = 2048

[capabilities.voice]
id = "gemini-speech"
target = "speak"
max_input_tokens = 4096
voice = "Kore"
audio_format = "wav"
audio_sample_rate = 24000
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let state_dir = scratch_dir("feature-axis");
        let governor = Arc::new(QuotaGovernor::new());
        let resolved = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect("budgets bind");

        let embed = resolved["gemini-embedding"].targets[0]
            .budget
            .as_ref()
            .expect("embed budget")
            .pacing
            .as_ref()
            .expect("pacing");
        let speak = resolved["gemini-speech"].targets[0]
            .budget
            .as_ref()
            .expect("speech budget")
            .pacing
            .as_ref()
            .expect("pacing");
        assert_ne!(embed.key(), speak.key(), "one model, two wire budgets");
        assert_eq!(embed.key().feature(), "embed");
        assert_eq!(speak.key().feature(), "speech");
        assert_eq!(embed.limits().requests_per_minute, Some(100));
        assert_eq!(speak.limits().requests_per_minute, Some(3));
    }

    /// A capability reserves bytes and pads nothing.
    ///
    /// The estimate is a byte count, and a token's surface form is at least one byte, so the
    /// reservation is already an upper bound on tokens. A margin here would refuse traffic
    /// that provably fits. Recorded as an assertion because it is a decision, and a future
    /// "consistency" edit that applied a route-style pad would silently narrow every lane.
    #[test]
    fn a_capability_reserves_bytes_and_pads_nothing() {
        const SOURCE: &str = r#"
[clients.engine]
format = "google_embed_content_v2"
base_url = "https://generativelanguage.googleapis.com"
model = "gemini-embedding-2"
input_tokens_per_minute = 30000

[capabilities.space]
id = "gemini-embedding-2"
target = "engine"
contract = "google-embedding-space:gemini-embedding-2-v1"
dimensions = 3072
normalization = "L2"
max_input_tokens = 8192
"#;
        let deployment: CapabilityDeployment = toml::from_str(SOURCE).expect("fixture parses");
        deployment.validate().expect("fixture is valid");
        let state_dir = scratch_dir("margin");
        let governor = Arc::new(QuotaGovernor::new());
        let resolved = resolve_with_budget(&deployment, Some(&governor), Some(&state_dir))
            .expect("budgets bind");
        let pacing = resolved["gemini-embedding-2"].targets[0]
            .budget
            .as_ref()
            .expect("budget")
            .pacing
            .as_ref()
            .expect("pacing");
        assert_eq!(pacing.margin(), AdmissionMargin::NONE);
        assert_eq!(pacing.margin().apply(1_000), 1_000);
    }
}
