//! The audio wire contract these surfaces will and will not accept.
//!
//! Both audio surfaces deal in the same thing: linear PCM inside a container, described by a
//! MIME type the provider chooses. The rate, the channel count, the sample width and the
//! **byte order** all change how the bytes must be interpreted, so a payload is only accepted
//! when the MIME type agrees with what this deployment declares and with what the bytes are.
//!
//! This exists because accepting "base64 that decodes to an even number of bytes" does not
//! establish that the bytes are PCM at all. Even length is satisfied by any 16-bit-looking
//! buffer: a JPEG, a stereo stream wrongly labelled mono, or a 48 kHz stream declared at
//! 24 kHz. Each of those has an even byte count and each would have been labelled and
//! returned as audio that plays at the wrong speed or as noise.
//!
//! # Byte order is part of the contract, not a detail
//!
//! RIFF/WAVE linear PCM is **little endian**, and this module always writes a little-endian
//! container. A source in the opposite order must therefore be converted per sample before
//! it is written, or the result is byte-swapped audio: it plays as loud noise at the correct
//! duration, which is why no duration check can detect the defect.
//!
//! The trap is deciding what order a payload is *in*, and the type name does not settle it.
//! An earlier revision of this file took `audio/L16` to mean network byte order from
//! RFC 2586 and byte-swapped these lanes' audio accordingly. That was wrong here: RFC 2586
//! describes an RTP-era transport encoding, while Google documents the `audio/l16` its speech
//! lanes return as **16-bit signed little-endian PCM** at 24 kHz mono, and returns `audio/wav`
//! with a RIFF header for unary calls. Byte order is a property of the endpoint contract,
//! never of the MIME type name, so [`parse_pcm_mime`] applies the provider's documented order
//! and converts only when the caller states something the default does not.
//!
//! # What is authoritative, and what is our own convention
//!
//! For these lanes the provider's documented order is authoritative, so `audio/L16` with no
//! `codec=` is little-endian and is copied through unswapped. `audio/pcm` and `audio/x-pcm`
//! are unregistered and the provider documents no order for them, so accepting them without
//! an explicit `codec=` naming the sample format would mean guessing; they are accepted only
//! when the sample format is stated. A stated `codec=pcm_s16be` is still honoured and still
//! converted, because [`SampleOrder::BigEndian`] remains the correct description of a
//! genuinely big-endian source.
//!
//! The two forms measured on this deployment's speech lanes are
//! `audio/L16;codec=pcm;rate=24000` and `audio/l16; rate=24000; channels=1`. Parsing is
//! case-insensitive and tolerates the spacing variation those real forms show.

/// Which byte of a 16-bit sample comes first.
///
/// Carried explicitly because the same sample bytes are different audio in the two orders,
/// and because a container's order is fixed while a provider's wire order is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleOrder {
    /// Most significant byte first.
    ///
    /// Only correct when the caller says so (`codec=pcm_s16be`). It is *not* what these
    /// lanes send: `audio/L16` on this deployment's Google lanes is little-endian. Reading
    /// the RFC's transport order off the type name is what produced byte-swapped audio.
    BigEndian,
    /// Least significant byte first. What RIFF/WAVE linear PCM means.
    LittleEndian,
}

impl SampleOrder {
    /// The sample order a RIFF/WAVE container requires.
    pub const CONTAINER: Self = Self::LittleEndian;
}

/// How the incoming bytes are known to be laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PcmContract {
    /// Samples per second.
    pub sample_rate: u32,
    /// Interleaved channels. Only mono is accepted today.
    pub channels: u16,
    /// Which byte of each sample comes first.
    pub order: SampleOrder,
}

impl PcmContract {
    /// Bytes in one sample frame across all channels.
    pub fn frame_bytes(self) -> usize {
        usize::from(self.channels) * 2
    }

    /// Seconds of audio in a payload of `len` bytes.
    ///
    /// Computed from the contract rather than read from a header, because the rate is what
    /// the duration and therefore the token charge depend on. Duration is independent of
    /// byte order, which is exactly why order has to be tracked separately: this number
    /// looks right for byte-swapped audio.
    pub fn seconds(self, len: usize) -> f64 {
        let frames = len / self.frame_bytes();
        frames as f64 / f64::from(self.sample_rate)
    }

    /// The same payload with byte order converted for a container.
    ///
    /// Returns the payload unchanged when it is already in the container's order, so the
    /// common case does not copy samples needlessly. Reverses each 2-byte sample, not the
    /// buffer: reversing the buffer would reverse the sample sequence, which is a different
    /// and much more audible error.
    pub fn into_container_order(self, pcm: &[u8]) -> Vec<u8> {
        if self.order == SampleOrder::CONTAINER {
            return pcm.to_vec();
        }
        let mut out = pcm.to_vec();
        for sample in out.chunks_exact_mut(2) {
            sample.swap(0, 1);
        }
        out
    }

}

/// Splits `type; k=v; k=v` into a lowercase type and its parameters.
///
/// Returns an error for a repeated key. Taking the first value would make the meaning of a
/// contradicting header depend on parameter order, and the two readings describe different
/// audio.
fn split_mime(mime: &str) -> Result<(String, Vec<(String, String)>), String> {
    let mut parts = mime.split(';');
    let kind = parts.next().unwrap_or_default().trim().to_ascii_lowercase();
    let mut params: Vec<(String, String)> = Vec::new();
    for part in parts {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((key, value)) = part.split_once('=') {
            let key = key.trim().to_ascii_lowercase();
            let value = value.trim().trim_matches('"').to_ascii_lowercase();
            if params.iter().any(|(seen, _)| *seen == key) {
                return Err(format!(
                    "audio MIME type repeats the {key} parameter; taking either value would \
                     let a contradicting header choose how the bytes are read"
                ));
            }
            params.push((key, value));
        }
        // A bare token with no value is not a parameter this contract understands, and it is
        // not a contradiction either: `audio/L16;codec=pcm` is the shape that matters.
    }
    Ok((kind, params))
}

fn param<'a>(params: &'a [(String, String)], key: &str) -> Option<&'a str> {
    params
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// The byte order a `codec=` value implies, when it names a sample format.
fn order_from_codec(codec: &str) -> Option<SampleOrder> {
    match codec {
        // `pcm` alone states the encoding family, not a byte order.
        "pcm" | "l16" => None,
        "pcm_s16le" | "s16le" | "pcm16le" => Some(SampleOrder::LittleEndian),
        "pcm_s16be" | "s16be" | "pcm16be" => Some(SampleOrder::BigEndian),
        _ => None,
    }
}

/// Whether a `codec=` value names linear PCM at all.
fn is_pcm_codec(codec: &str) -> bool {
    matches!(
        codec,
        "pcm" | "l16" | "pcm_s16le" | "s16le" | "pcm16le" | "pcm_s16be" | "s16be" | "pcm16be"
    )
}

/// How the samples in a payload are laid out, as established by the wire that carried them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParsedPcm {
    /// Sample rate, channels and byte order of the samples as they arrived.
    pub contract: PcmContract,
    /// True when the payload is already a RIFF/WAVE container rather than raw samples, so a
    /// caller that wanted a container has nothing to write and a caller that wanted samples
    /// must not treat the header as audio.
    pub is_container: bool,
}

/// Establishes the PCM contract from a provider MIME type and this deployment's declaration.
///
/// Returns the concrete layout when the two agree, and a reason when they do not. Every
/// refusal here is about a *contradiction* or an *unrecognised encoding*, never about a
/// missing optional token.
///
/// The byte order comes from the endpoint contract, not from the type name. `audio/L16` has an
/// RFC order, but the Google lanes reuse that label for **little-endian** samples. Treating
/// the type name as the order is what would swap correct audio, so the order here is taken
/// from the endpoint contract.
pub(crate) fn parse_pcm_mime(
    mime: &str,
    declared_rate: Option<u32>,
) -> Result<ParsedPcm, String> {
    let (kind, params) = split_mime(mime)?;
    if kind.is_empty() {
        return Err(
            "no audio MIME type was reported, so the encoding cannot be established".to_string(),
        );
    }
    // A complete container carries its own description and is parsed, not relabelled.
    let is_container = matches!(kind.as_str(), "audio/wav" | "audio/x-wav" | "audio/wave");
    if is_container {
        if param(&params, "codec").is_some() {
            return Err(format!(
                "audio MIME type {kind:?} is a container that states its own sample format, so \
                 a codec parameter contradicts it; the header is the only description this \
                 surface can validate"
            ));
        }
        return Ok(ParsedPcm {
            contract: PcmContract {
                sample_rate: declared_rate.unwrap_or(24_000),
                channels: 1,
                order: SampleOrder::CONTAINER,
            },
            is_container: true,
        });
    }
    // Only linear PCM beyond this point. `audio/mpeg` and friends would be a container or a
    // different codec entirely, and relabelling either as PCM returns noise.
    let recognized = matches!(kind.as_str(), "audio/l16" | "audio/pcm" | "audio/x-pcm");
    if !recognized {
        return Err(format!(
            "audio MIME type {kind:?} is not a kind this surface can read as linear PCM; it \
             accepts audio/L16, audio/pcm or audio/wav, because an unrecognised encoding would \
             be relabelled as PCM and returned as noise"
        ));
    }
    // A declared codec must be PCM, and may name an order. An order named here beats the type
    // name, because it says something the name cannot.
    let codec_order = match param(&params, "codec") {
        None => None,
        Some(codec) if !is_pcm_codec(codec) => {
            return Err(format!(
                "audio codec {codec:?} is not PCM; this surface does not transcode"
            ));
        }
        Some(codec) => order_from_codec(codec),
    };
    let order = match (codec_order, kind.as_str()) {
        // A stated order always wins: it says something the type name cannot.
        (Some(order), _) => order,
        // `audio/l16` is the label Google's own speech lanes use, and Google documents those
        // samples as little-endian. No byte swapping is applied to them, which is the entire
        // point: reading the RFC's network order off the type name swapped correct audio into
        // noise that still had the right duration.
        (None, "audio/l16") => SampleOrder::LittleEndian,
        // `audio/pcm` and `audio/x-pcm` are unregistered and state no order. Guessing here is
        // how bytes get relabelled, so the order has to be named.
        (None, _) => {
            return Err(
                "audio MIME type is unregistered PCM but does not state its sample byte order; \
                 name it with codec=pcm_s16le or codec=pcm_s16be, because the same bytes are \
                 different audio in the two orders"
                    .to_string(),
            );
        }
    };
    // Channel interleaving changes where a sample frame ends. Only mono is declared by this
    // deployment, so a multichannel stream would be written into a mono WAV header and play at
    // the wrong rate for half its length.
    let channels = match param(&params, "channels") {
        None => 1u16,
        Some(value) => match value.parse::<u16>() {
            Ok(1) => 1,
            Ok(0) => {
                return Err("audio declares channels=0, which cannot describe a stream".to_string());
            }
            Ok(other) => {
                return Err(format!(
                    "audio declares {other} channels but this surface is mono only; interleaved \
                     frames would be written into a mono header and play at the wrong rate"
                ));
            }
            Err(_) => {
                return Err(format!(
                    "audio channel count {value:?} is not a number, so the sample layout is \
                     unknown"
                ));
            }
        },
    };
    // The rate is the stronger check: a payload at a rate other than the declared one has a
    // duration and a token charge that are simply wrong.
    let reported = match param(&params, "rate") {
        None => None,
        Some(value) => match value.parse::<u32>() {
            Ok(0) => {
                return Err("audio declares rate=0, which cannot describe a stream".to_string());
            }
            Ok(rate) => Some(rate),
            Err(_) => {
                return Err(format!(
                    "audio sample rate {value:?} is not a number, so the byte rate is unknown"
                ));
            }
        },
    };
    if let (Some(reported), Some(declared)) = (reported, declared_rate)
        && reported != declared
    {
        return Err(format!(
            "audio reports {reported} Hz but this capability declares {declared} Hz; a WAV \
             header written at the declared rate would play at the wrong speed"
        ));
    }
    Ok(ParsedPcm {
        contract: PcmContract {
            sample_rate: reported.or(declared_rate).unwrap_or(24_000),
            channels,
            order,
        },
        is_container: false,
    })
}

/// A RIFF/WAVE header around mono 16-bit PCM, converting sample order if needed.
///
/// RIFF linear PCM is little endian, so samples in any other order are reversed — per sample,
/// never per buffer. This is the only place a byte order is changed, and the header is written
/// to describe the bytes that follow it, never the bytes that arrived.
///
/// The common path on this deployment's Google lanes is the *no-conversion* path: those
/// samples arrive little-endian and are copied through untouched. The conversion exists for a
/// genuinely big-endian source, not as a routine transform.
pub(crate) fn wav_from_pcm(pcm: &[u8], contract: PcmContract) -> Vec<u8> {
    let channels: u16 = contract.channels;
    let bits: u16 = 16;
    let block_align = channels * bits / 8;
    let byte_rate = contract.sample_rate * u32::from(block_align);
    let samples = contract.into_container_order(pcm);
    let data_len = samples.len() as u32;
    let mut out = Vec::with_capacity(44 + samples.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&contract.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&samples);
    out
}

/// The `KSDATAFORMAT_SUBTYPE_PCM` GUID, which is what WAVE_FORMAT_EXTENSIBLE carries to say
/// that the extension still describes integer PCM.
///
/// Stored in the byte order a file writes it: the leading `0x0001` is the format tag in
/// little endian, then the fixed GUID tail.
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Reads a `u16` at `at`, or refuses rather than reading past the end.
fn u16_at(bytes: &[u8], at: usize, what: &str) -> Result<u16, String> {
    bytes
        .get(at..at + 2)
        .and_then(|slice| slice.try_into().ok())
        .map(u16::from_le_bytes)
        .ok_or_else(|| format!("audio is too short to read {what}"))
}

/// Reads a `u32` at `at`, or refuses rather than reading past the end.
fn u32_at(bytes: &[u8], at: usize, what: &str) -> Result<u32, String> {
    bytes
        .get(at..at + 4)
        .and_then(|slice| slice.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| format!("audio is too short to read {what}"))
}

/// The PCM payload of a mono 16-bit WAV, with the same contract checks as the wire path.
///
/// Transcription accepts a caller-supplied container, so the header is the only description
/// of the bytes available. A header claiming something this surface cannot interpret is
/// refused rather than parsed optimistically.
///
/// The returned contract always reports [`SampleOrder::LittleEndian`], because that is what
/// RIFF linear PCM is; the bytes are returned as they appear in the file, unmodified.
pub(crate) fn pcm_from_wav(wav: &[u8]) -> Result<(Vec<u8>, PcmContract), String> {
    if wav.len() < 12 {
        return Err("audio is shorter than a RIFF header".to_string());
    }
    if &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("audio is not a RIFF/WAVE container".to_string());
    }
    // The declared RIFF size is not trusted as a bound: a file may legitimately declare a
    // smaller size than it carries (extra appended data) or be truncated. Every chunk read
    // below is bounds-checked against the actual slice instead.
    let mut cursor = 12usize;
    let mut contract: Option<PcmContract> = None;
    while cursor + 8 <= wav.len() {
        let id = &wav[cursor..cursor + 4];
        let size = u32_at(wav, cursor + 4, "a chunk length")? as usize;
        let body = cursor + 8;
        let end = body
            .checked_add(size)
            .ok_or_else(|| "audio chunk length overflows".to_string())?;
        if end > wav.len() {
            return Err(format!(
                "audio chunk {:?} declares {size} bytes but only {} remain",
                String::from_utf8_lossy(id),
                wav.len() - body
            ));
        }
        if id == b"fmt " {
            contract = Some(read_fmt(wav, body, size)?);
        } else if id == b"data" {
            let Some(contract) = contract else {
                return Err("audio carries a data chunk before any fmt chunk".to_string());
            };
            if !size.is_multiple_of(contract.frame_bytes()) {
                return Err(format!(
                    "audio data is {size} bytes, not a whole number of {}-byte sample frames",
                    contract.frame_bytes()
                ));
            }
            return Ok((wav[body..end].to_vec(), contract));
        }
        // Chunks are word-aligned: an odd size is followed by one pad byte, and that pad has
        // to be present. Advancing past the end without noticing would hide a truncated file.
        let padded = end + (size & 1);
        if padded > wav.len() {
            return Err(format!(
                "audio chunk {:?} ends with an odd length but the padding byte is missing",
                String::from_utf8_lossy(id)
            ));
        }
        cursor = padded;
    }
    Err("audio carries no data chunk".to_string())
}

/// The bytes to return to the caller, and the metadata those bytes actually have.
///
/// Both output formats go through this one function so neither can be served without having
/// been parsed. The earlier shape decided the two formats in separate arms and both arms had a
/// hole: a WAV-for-WAV request forwarded the container unparsed, and a raw request unwrapped
/// the container but reported the *declared* rate even when the header disagreed.
///
/// The rules the review set out, and where each is enforced:
///
/// - **A container is always parsed**, including when the caller asked for a container. The
///   header is the only description of those bytes, and a passing-through surface validates
///   nothing: a truncated or contradictory file would be delivered as a 200.
/// - **A rate contradiction is refused, never warned.** A response whose container is at a
///   different rate than the caller is told serves audio at the wrong speed, and warning about
///   it while still emitting the declared value in `x-switchyard-audio-rate` is worse than not
///   reporting the header at all.
/// - **The reported metadata is the verified actual rate**, taken from what the bytes are, so
///   the header and the payload cannot disagree.
/// - **Empty audio is refused** in both shapes, because a 200 with no samples is not a result.
///
/// `declared_rate` is this capability's configured rate. It is an expectation to check against,
/// not a value to report.
pub(crate) fn verified_audio_output(
    pcm: &[u8],
    parsed: ParsedPcm,
    want_container: bool,
    declared_rate: Option<u32>,
) -> Result<(Vec<u8>, PcmContract, &'static str), String> {
    let ParsedPcm {
        contract,
        is_container,
    } = parsed;

    // Establish the samples and the contract that actually describes them. `audio_len` is the
    // size of the SAMPLE payload, not of the reply: a container reply carries 44 bytes of
    // header, so testing the reply's length would call an empty stream non-empty.
    let (samples, actual, output_mime, audio_len) = if is_container {
        // Parsing is what makes this a validation rather than a relay. It refuses a bad RIFF
        // signature, a missing or short `fmt `, a non-PCM subformat, a data chunk that is not a
        // whole number of frames, and an empty data chunk.
        let (samples, inner) = pcm_from_wav(pcm)?;
        // A container was asked for, so the reply has to BE a container. Returning the
        // parsed samples under an `audio/wav` label would serve headerless PCM that every
        // decoder reads as a broken file, and the label would be the only thing claiming
        // otherwise. Re-emit from the parsed samples so the header describes these bytes.
        let len = samples.len();
        let (bytes, mime) = if want_container {
            (wav_from_pcm(&samples, inner), "audio/wav")
        } else {
            (samples, "audio/pcm;codec=pcm_s16le")
        };
        (bytes, inner, mime, len)
    } else {
        if pcm.is_empty() {
            return Err("audio part carries no samples".to_string());
        }
        if !pcm.len().is_multiple_of(contract.frame_bytes()) {
            return Err(format!(
                "audio part is {} bytes, not a whole number of {}-byte sample frames",
                pcm.len(),
                contract.frame_bytes()
            ));
        }
        if want_container {
            let bytes = wav_from_pcm(pcm, contract);
            (bytes, contract, "audio/wav", pcm.len())
        } else {
            // Raw in, raw out: the samples are already what the caller asked for, but the
            // label still has to state their real order.
            let mime = match contract.order {
                // The bytes really are big-endian L16, so the L16 label is accurate here.
                SampleOrder::BigEndian => "audio/L16",
                SampleOrder::LittleEndian => "audio/pcm;codec=pcm_s16le",
            };
            (pcm.to_vec(), contract, mime, pcm.len())
        }
    };

    // One rate, checked once, whichever shape arrived and whichever was asked for.
    if let Some(declared) = declared_rate
        && declared != 0
        && actual.sample_rate != declared
    {
        return Err(format!(
            "audio is {} Hz but capability declares {declared} Hz; serving it would play at \
             the wrong speed and report a rate the payload does not have",
            actual.sample_rate
        ));
    }
    if audio_len == 0 {
        return Err("audio carries no samples".to_string());
    }
    if actual.channels != 1 {
        return Err(format!(
            "audio is {} channels but this surface is mono only",
            actual.channels
        ));
    }
    Ok((samples, actual, output_mime))
}

/// Reads and validates the `fmt ` chunk at `body`, returning the PCM contract it describes.
///
/// Handles both the plain 16-byte PCM layout and `WAVE_FORMAT_EXTENSIBLE`, which wraps the
/// real format in an extension. The extension is not a formality: the whole point of a
/// 0xFFFE tag is that the format tag alone is uninformative, so accepting it without reading
/// the subformat would accept any codec that chose to wrap itself the same way.
fn read_fmt(wav: &[u8], body: usize, size: usize) -> Result<PcmContract, String> {
    if size < 16 {
        return Err("audio fmt chunk is too short to describe PCM".to_string());
    }
    let chunk = &wav[body..body + size];
    let format = u16_at(chunk, 0, "the format tag")?;
    let channels = u16_at(chunk, 2, "the channel count")?;
    let rate = u32_at(chunk, 4, "the sample rate")?;
    let byte_rate = u32_at(chunk, 8, "the byte rate")?;
    let block_align = u16_at(chunk, 12, "the block alignment")?;
    let bits = u16_at(chunk, 14, "the sample width")?;

    match format {
        // 1 = PCM.
        1 => {}
        // 0xFFFE = WAVE_FORMAT_EXTENSIBLE: the real format is in the subformat GUID.
        0xFFFE => {
            let cb_size = u16_at(chunk, 16, "the extension size")?;
            if usize::from(cb_size) < 22 {
                return Err(format!(
                    "audio is WAVE_FORMAT_EXTENSIBLE but declares a {cb_size}-byte extension; \
                     the subformat that says whether it is PCM cannot be read"
                ));
            }
            // valid_bits is at 18, the channel mask at 20, the subformat GUID at 24.
            let valid_bits = u16_at(chunk, 18, "the valid-bit count")?;
            if valid_bits == 0 || valid_bits > bits {
                return Err(format!(
                    "audio declares {valid_bits} valid bits in a {bits}-bit sample, which \
                     cannot describe a stream"
                ));
            }
            let guid = chunk
                .get(24..40)
                .ok_or_else(|| "audio subformat GUID is truncated".to_string())?;
            if guid != KSDATAFORMAT_SUBTYPE_PCM {
                return Err(
                    "audio is WAVE_FORMAT_EXTENSIBLE but its subformat is not linear PCM; this \
                     surface does not transcode, and an unrecognised subformat must not be \
                     relabelled as PCM"
                        .to_string(),
                );
            }
        }
        // 3 = IEEE float, 6 = A-law, 7 = mu-law: different codecs, not variations.
        other => {
            return Err(format!(
                "audio format tag {other} is not linear PCM; this surface does not transcode"
            ));
        }
    }
    if bits != 16 {
        return Err(format!(
            "audio is {bits}-bit, not 16-bit; this surface does not convert sample width"
        ));
    }
    if channels != 1 {
        return Err(format!(
            "audio has {channels} channels; this surface accepts mono only"
        ));
    }
    if rate == 0 {
        return Err("audio declares a zero sample rate".to_string());
    }
    // The three derived fields are redundant descriptions of the same stream. A header that
    // contradicts itself cannot be trusted for the one number this surface charges on: the
    // duration comes from the data length and `rate`, while a consumer playing the file uses
    // `byte_rate` and `block_align`.
    // All three derived fields come from the file, so the multiplication is over untrusted
    // input: `channels * bits` and `rate * align` both need a checked form. In release a
    // wrapping multiply would compare against a truncated expectation and could *accept* a
    // header that disagrees with itself; in debug it would panic inside a request handler.
    let expected_align = u32::from(channels)
        .checked_mul(u32::from(bits))
        .map(|product| product / 8)
        .ok_or_else(|| {
            format!(
                "audio declares {channels} channel(s) of {bits}-bit samples, which overflows the \
                 frame size; the header cannot be describing a stream this surface can read"
            )
        })?;
    if u32::from(block_align) != expected_align {
        return Err(format!(
            "audio declares a block alignment of {block_align} bytes but {channels} channel(s) \
             of {bits}-bit samples are {expected_align}; the header contradicts itself"
        ));
    }
    let expected_rate = rate.checked_mul(expected_align).ok_or_else(|| {
        format!(
            "audio declares {rate} Hz of {expected_align}-byte frames, which overflows the byte \
             rate; the header cannot be describing a stream this surface can read"
        )
    })?;
    if byte_rate != expected_rate {
        return Err(format!(
            "audio declares a byte rate of {byte_rate} B/s but {rate} Hz of {expected_align}\
             -byte frames is {expected_rate} B/s; the header contradicts itself"
        ));
    }
    Ok(PcmContract {
        sample_rate: rate,
        channels,
        order: SampleOrder::CONTAINER,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a WAV whose `data` chunk declares `declared_len` bytes, followed by `data` and
    /// a pad byte when the declared length is odd.
    ///
    /// Exists so a test can construct a header that disagrees with the payload in a specific
    /// way. The previous partial-frame fixture did not do this: it declared an even 484 bytes
    /// with 481 present, so the parser refused it as a truncated chunk and anything asserting
    /// "sample frames" would have been asserting the wrong refusal.
    fn wav_with_declared_data(declared_len: u32, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + declared_len).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24_000u32.to_le_bytes());
        out.extend_from_slice(&48_000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&declared_len.to_le_bytes());
        out.extend_from_slice(data);
        if declared_len % 2 == 1 {
            out.push(0);
        }
        out
    }

    #[test]
    fn the_measured_wire_forms_are_accepted_as_little_endian() {
        // These are the forms actually measured on this deployment's speech lanes. Google
        // documents its `audio/l16` as little-endian PCM, so the contract must report
        // little-endian: reading the RFC's big-endian order off the type name here is exactly
        // the defect that byte-swapped correct audio.
        for mime in [
            "audio/L16;codec=pcm;rate=24000",
            "audio/l16; rate=24000; channels=1",
            "AUDIO/L16;RATE=24000",
            "audio/L16;rate=24000",
        ] {
            let parsed = parse_pcm_mime(mime, Some(24_000))
                .unwrap_or_else(|e| panic!("{mime} should be accepted, got: {e}"));
            assert_eq!(parsed.contract.sample_rate, 24_000);
            assert_eq!(parsed.contract.channels, 1);
            assert_eq!(
                parsed.contract.order,
                SampleOrder::LittleEndian,
                "{mime} is the Google JSON wire, whose samples are little-endian"
            );
            assert!(!parsed.is_container, "{mime} is raw samples, not a container");
        }
    }

    #[test]
    fn a_non_pcm_encoding_is_refused_rather_than_relabelled() {
        for mime in ["audio/mpeg", "audio/opus", "image/jpeg", ""] {
            assert!(
                parse_pcm_mime(mime, Some(24_000)).is_err(),
                "{mime:?} must be refused: an unrecognised encoding would be relabelled PCM"
            );
        }
    }

    #[test]
    fn a_contradictory_codec_is_refused() {
        let e = parse_pcm_mime("audio/L16;codec=opus;rate=24000", Some(24_000)).unwrap_err();
        assert!(e.contains("not PCM"), "{e}");
    }

    #[test]
    fn a_container_is_recognized_as_one_and_needs_no_codec() {
        // A unary Google request returns a complete RIFF/WAVE file. It is not raw samples, and
        // wrapping a second header around it would present a header as audio.
        let parsed = parse_pcm_mime("audio/wav", Some(24_000)).unwrap();
        assert!(parsed.is_container);
        // A codec parameter on a container contradicts the header that already states it.
        let e = parse_pcm_mime("audio/wav;codec=pcm_s16le", Some(24_000)).unwrap_err();
        assert!(e.contains("contradicts"), "{e}");
    }

    #[test]
    fn unregistered_pcm_must_state_its_byte_order() {
        // Guessing here is how bytes get relabelled, so an unregistered type has to name the
        // order. `audio/l16` is different: it is the label Google's own lanes use, and Google
        // documents those samples as little-endian, so its order is established by contract.
        let e = parse_pcm_mime("audio/pcm;rate=24000", Some(24_000)).unwrap_err();
        assert!(e.contains("byte order"), "{e}");
        let le = parse_pcm_mime("audio/pcm;codec=pcm_s16le;rate=24000", Some(24_000)).unwrap();
        assert_eq!(le.contract.order, SampleOrder::LittleEndian);
        let be = parse_pcm_mime("audio/x-pcm;codec=s16be;rate=24000", Some(24_000)).unwrap();
        assert_eq!(be.contract.order, SampleOrder::BigEndian);
    }

    #[test]
    fn an_explicit_codec_order_beats_the_type_name() {
        // A provider that states the order has said something the type name cannot, so the
        // stated order is honoured in both directions.
        let le = parse_pcm_mime("audio/pcm;codec=pcm_s16le;rate=24000", Some(24_000)).unwrap();
        assert_eq!(le.contract.order, SampleOrder::LittleEndian);
        let be = parse_pcm_mime("audio/x-pcm;codec=s16be;rate=24000", Some(24_000)).unwrap();
        assert_eq!(be.contract.order, SampleOrder::BigEndian);
        // The form Google actually sends must not be refused as a contradiction: it names the
        // little-endian order on an `audio/l16` type, which is what Google documents.
        let google = parse_pcm_mime("audio/l16;codec=pcm_s16le;rate=24000", Some(24_000)).unwrap();
        assert_eq!(google.contract.order, SampleOrder::LittleEndian);
    }

    #[test]
    fn a_repeated_parameter_is_refused_rather_than_first_value_wins() {
        let e = parse_pcm_mime("audio/L16;rate=24000;rate=48000", None).unwrap_err();
        assert!(e.contains("repeats the rate parameter"), "{e}");
    }

    #[test]
    fn a_rate_that_disagrees_with_the_declaration_is_refused() {
        let e = parse_pcm_mime("audio/L16;rate=48000", Some(24_000)).unwrap_err();
        assert!(e.contains("48000"), "{e}");
        assert!(e.contains("24000"), "{e}");
    }

    #[test]
    fn a_multichannel_stream_is_refused_because_the_writer_is_mono() {
        let e = parse_pcm_mime("audio/L16;channels=2;rate=24000", Some(24_000)).unwrap_err();
        assert!(e.contains("mono"), "{e}");
    }

    #[test]
    fn a_zero_or_unparseable_parameter_is_refused() {
        assert!(parse_pcm_mime("audio/L16;rate=0", None).is_err());
        assert!(parse_pcm_mime("audio/L16;rate=fast", None).is_err());
        assert!(parse_pcm_mime("audio/L16;channels=0", None).is_err());
    }

    #[test]
    fn a_google_l16_payload_reaches_the_container_byte_for_byte() {
        // The defect this pins: Google documents its `audio/l16` as little-endian, and the
        // previous contract read the RFC's big-endian order off the type name and swapped
        // every sample. The audio still had the right duration, so a length-derived check
        // passed while the bytes were noise. This asserts identity, which a swap cannot
        // satisfy.
        let wire = parse_pcm_mime("audio/L16;codec=pcm;rate=24000", Some(24_000)).unwrap();
        assert_eq!(wire.contract.order, SampleOrder::LittleEndian);
        // A recognisable asymmetric ramp, so a swap anywhere is visible.
        let samples: Vec<u8> = (0..240u16).map(|i| (i.wrapping_mul(37) & 0xFF) as u8).collect();
        let wav = wav_from_pcm(&samples, wire.contract);
        assert_eq!(
            &wav[44..],
            &samples[..],
            "Google's little-endian payload must be carried into the container unmodified"
        );
    }

    #[test]
    fn big_endian_samples_are_reversed_into_a_little_endian_container() {
        // Two samples: 0x1234 and 0xABCD in network order.
        let big = [0x12u8, 0x34, 0xAB, 0xCD];
        let contract = PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::BigEndian,
        };
        let wav = wav_from_pcm(&big, contract);
        // The payload carries each sample least-significant byte first, as RIFF requires.
        assert_eq!(&wav[44..], &[0x34, 0x12, 0xCD, 0xAB]);
        // The sample sequence is preserved: this is a per-sample reversal, not a buffer
        // reversal, which would have reordered the samples themselves.
        assert_eq!(&wav[44..46], &[0x34, 0x12]);
        assert_eq!(&wav[46..48], &[0xCD, 0xAB]);
    }

    #[test]
    fn little_endian_samples_are_copied_through_unchanged() {
        let little = [0x34u8, 0x12, 0xCD, 0xAB];
        let contract = PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::LittleEndian,
        };
        let wav = wav_from_pcm(&little, contract);
        assert_eq!(&wav[44..], &little, "already-container order must not be touched");
    }

    #[test]
    fn a_wav_header_describes_the_payload_it_carries() {
        let contract = PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::LittleEndian,
        };
        let pcm = vec![0u8; 480];
        let wav = wav_from_pcm(&pcm, contract);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        let riff = u32::from_le_bytes(wav[4..8].try_into().unwrap());
        assert_eq!(riff as usize, wav.len() - 8);
        let data = u32::from_le_bytes(wav[40..44].try_into().unwrap());
        assert_eq!(data as usize, pcm.len());
        let byte_rate = u32::from_le_bytes(wav[28..32].try_into().unwrap());
        assert_eq!(byte_rate, 48_000);
    }

    #[test]
    fn the_container_round_trips_through_the_parser() {
        let pcm: Vec<u8> = (0..960u16).map(|i| (i % 251) as u8).collect();
        let contract = PcmContract {
            sample_rate: 24_000,
            channels: 1,
            order: SampleOrder::LittleEndian,
        };
        let wav = wav_from_pcm(&pcm, contract);
        let (back, parsed) = pcm_from_wav(&wav).expect("own header must parse");
        assert_eq!(back, pcm, "payload must survive the round trip byte-for-byte");
        assert_eq!(parsed.sample_rate, 24_000);
        assert_eq!(parsed.channels, 1);
        assert_eq!(parsed.order, SampleOrder::LittleEndian);
        // 480 frames at 24 kHz = 20 ms.
        assert!((parsed.seconds(back.len()) - 0.020).abs() < 1e-9);
    }

    #[test]
    fn a_float_wav_is_refused_rather_than_read_as_pcm() {
        let mut wav = wav_with_declared_data(64, &[0u8; 64]);
        wav[20] = 3; // format tag 3 = IEEE float
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(e.contains("not linear PCM"), "{e}");
    }

    #[test]
    fn an_eight_bit_wav_is_refused_rather_than_upscaled() {
        let mut wav = wav_with_declared_data(64, &[0u8; 64]);
        wav[34..36].copy_from_slice(&8u16.to_le_bytes());
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(e.contains("16-bit"), "{e}");
    }

    #[test]
    fn an_extensible_wav_must_carry_the_pcm_subformat() {
        // A 40-byte fmt chunk describing WAVE_FORMAT_EXTENSIBLE around a non-PCM subformat.
        let mut wav = Vec::new();
        let data = [0u8; 64];
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(4 + 48 + 8 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(&0xFFFEu16.to_le_bytes()); // extensible
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        wav.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        wav.extend_from_slice(&4u32.to_le_bytes()); // channel mask
        // Subformat: IEEE float (03 00 00 00 ...) rather than PCM.
        wav.extend_from_slice(&[
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(e.contains("subformat is not linear PCM"), "{e}");
    }

    #[test]
    fn an_extensible_wav_with_the_pcm_subformat_is_accepted() {
        let mut wav = Vec::new();
        let data = [0u8; 64];
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(4 + 48 + 8 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(&0xFFFEu16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(&22u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&KSDATAFORMAT_SUBTYPE_PCM);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let (pcm, contract) = pcm_from_wav(&wav).expect("PCM subformat must be accepted");
        assert_eq!(pcm.len(), 64);
        assert_eq!(contract.sample_rate, 24_000);
        assert_eq!(contract.order, SampleOrder::LittleEndian);
    }

    #[test]
    fn an_extensible_extension_that_is_too_short_is_refused() {
        let mut wav = wav_with_declared_data(64, &[0u8; 64]);
        wav[20..22].copy_from_slice(&0xFFFEu16.to_le_bytes());
        // cbSize says 0, so there is no subformat to read.
        wav[36..38].copy_from_slice(&0u16.to_le_bytes());
        // Move the data chunk header out of the way is unnecessary: fmt is 16 bytes, so the
        // reader must reach the cbSize field of a *nonexistent* extension and refuse.
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(
            e.contains("extension") || e.contains("too short"),
            "unexpected refusal: {e}"
        );
    }

    #[test]
    fn a_header_that_contradicts_its_own_derived_fields_is_refused() {
        // byte_rate says 44_100 B/s while rate and block align imply 48_000 B/s.
        let mut wav = wav_with_declared_data(64, &[0u8; 64]);
        wav[28..32].copy_from_slice(&44_100u32.to_le_bytes());
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(e.contains("byte rate"), "{e}");

        // block_align says 4 while mono 16-bit is 2.
        let mut wav = wav_with_declared_data(64, &[0u8; 64]);
        wav[32..34].copy_from_slice(&4u16.to_le_bytes());
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(e.contains("block alignment"), "{e}");
    }

    #[test]
    fn a_truncated_wav_is_refused_rather_than_read_past_the_end() {
        let wav = wav_with_declared_data(480, &[7u8; 480]);
        for cut in [0, 4, 11, 20, 40, wav.len() - 1] {
            assert!(
                pcm_from_wav(&wav[..cut]).is_err(),
                "a {cut}-byte prefix must be refused"
            );
        }
    }

    #[test]
    fn a_partial_sample_frame_is_refused_on_its_own_terms() {
        // 481 bytes is odd AND fully present, so the file is not truncated: the only thing
        // wrong with it is that it does not end on a sample boundary. The earlier version of
        // this fixture declared 484 bytes with 481 present, which the parser refused as a
        // truncated chunk - a different refusal entirely.
        let wav = wav_with_declared_data(481, &[0u8; 481]);
        assert_eq!(
            wav.len(),
            44 + 481 + 1,
            "the payload is complete, plus its pad byte"
        );
        let e = pcm_from_wav(&wav).unwrap_err();
        assert!(
            e.contains("sample frames"),
            "must fail on sample frames, not truncation: {e}"
        );
    }

    #[test]
    fn an_odd_chunk_before_the_data_chunk_needs_its_pad_byte() {
        // A metadata chunk with an odd length sits between fmt and data. Its pad byte is
        // structural: without it the reader would start the next chunk one byte early and
        // read a header from the middle of the previous body.
        let mut wav = Vec::new();
        let data = [0u8; 64];
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(4 + 24 + 8 + 3 + 1 + 8 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"note");
        wav.extend_from_slice(&3u32.to_le_bytes());
        wav.extend_from_slice(b"abc");
        wav.push(0); // the pad byte that makes the chunk word-aligned
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let (pcm, _) = pcm_from_wav(&wav).expect("a padded odd chunk must be skipped cleanly");
        assert_eq!(pcm.len(), 64);

        // Remove only the pad byte: the data chunk is now misaligned and must not be found
        // by reading a header out of position.
        let mut broken = Vec::new();
        broken.extend_from_slice(&wav[..44 + 8 + 3]);
        broken.extend_from_slice(&wav[44 + 8 + 3 + 1..]);
        // The declared data length now runs past the end, so this is a truncation refusal.
        // What must NOT happen is a silent success with shifted bytes.
        assert!(
            pcm_from_wav(&broken).is_err(),
            "a missing pad byte must not produce a successful parse"
        );
    }

    // ---- verified_audio_output: the seam the review identified ----------------------------
    //
    // These are the regressions the review asked for. They target the two holes that the
    // four-arm match had: a requested container was relayed unparsed, and a rate disagreement
    // between the container and the declaration produced a warning rather than a refusal while
    // the response header still carried the declared rate.

    fn parsed_raw() -> ParsedPcm {
        parse_pcm_mime("audio/L16;rate=24000", Some(24_000)).expect("measured wire form")
    }

    /// A payload the wire declared as a container. The flag is what routes the bytes through
    /// the container parser, so a test that passes container bytes with a raw flag is testing
    /// the wrong branch entirely.
    fn parsed_container() -> ParsedPcm {
        parse_pcm_mime("audio/wav", Some(24_000)).expect("container MIME")
    }

    #[test]
    fn a_requested_container_is_parsed_not_relayed() {
        // WAV in, WAV out. The old arm returned the caller's bytes untouched, so a malformed
        // container was delivered as a 200. It must now be refused.
        let good = wav_from_pcm(&[0u8; 64], parsed_raw().contract);
        let (bytes, actual, mime) =
            verified_audio_output(&good, parsed_container(), true, Some(24_000))
                .expect("a well-formed container must be served");
        assert_eq!(mime, "audio/wav");
        assert_eq!(actual.sample_rate, 24_000);
        // A parsed container is re-emitted from the parsed samples, not copied blindly.
        let (back, _) = pcm_from_wav(&bytes).expect("output must itself be a valid container");
        assert_eq!(back.len(), 64);

        // Truncate the data chunk. Relaying would have succeeded; parsing cannot.
        let mut truncated = good.clone();
        truncated.truncate(good.len() - 8);
        assert!(
            verified_audio_output(&truncated, parsed_container(), true, Some(24_000)).is_err(),
            "a truncated container must be refused even when a container was requested"
        );
        // Not a RIFF file at all, but the MIME type claimed one.
        assert!(
            verified_audio_output(b"not a riff file", parsed_container(), true, Some(24_000)).is_err(),
            "bytes that do not parse as a container must be refused, not relabelled"
        );
    }

    #[test]
    fn an_empty_payload_is_refused_in_both_directions() {
        // Empty raw samples cannot be served as either shape.
        for want_container in [true, false] {
            assert!(
                verified_audio_output(&[], parsed_raw(), want_container, Some(24_000)).is_err(),
                "empty audio must be refused (want_container={want_container})"
            );
        }
        // An empty data chunk inside an otherwise valid header is equally not a result.
        let empty_container = wav_from_pcm(&[], parsed_raw().contract);
        assert!(
            verified_audio_output(&empty_container, parsed_container(), true, Some(24_000)).is_err(),
            "a container with no samples must be refused"
        );
    }

    #[test]
    fn a_rate_disagreement_is_refused_and_never_reported_as_the_declared_rate() {
        // The header says 48 kHz; the capability declares 24 kHz. The old code warned and then
        // emitted x-switchyard-audio-rate from the declared value, so the caller was told a rate
        // the payload did not have. It must now refuse, in BOTH output directions.
        let container = wav_from_pcm(
            &[0u8; 64],
            PcmContract { sample_rate: 48_000, channels: 1, order: SampleOrder::LittleEndian },
        );
        for want_container in [true, false] {
            let err = verified_audio_output(&container, parsed_container(), want_container, Some(24_000))
                .expect_err("a 48 kHz container under a 24 kHz declaration is a contradiction");
            assert!(
                err.contains("48000") && err.contains("24000"),
                "the refusal must name both rates it is comparing, got: {err}"
            );
        }
    }

    #[test]
    fn the_reported_rate_is_the_verified_actual_rate() {
        // A container at the declared rate reports that rate, and the value comes from the
        // parsed header rather than the caller's expectation.
        let container = wav_from_pcm(
            &[0u8; 64],
            PcmContract { sample_rate: 16_000, channels: 1, order: SampleOrder::LittleEndian },
        );
        let (_, actual, _) = verified_audio_output(&container, parsed_container(), false, Some(16_000))
            .expect("16 kHz declaration matching a 16 kHz container must be served");
        assert_eq!(actual.sample_rate, 16_000, "reported rate is the payload's, not the default");
    }

    #[test]
    fn raw_samples_are_labelled_with_the_order_they_actually_have() {
        // Little-endian samples must not carry the L16 label; big-endian ones must.
        let (bytes, actual, mime) =
            verified_audio_output(&[1, 2, 3, 4], parsed_raw(), false, Some(24_000))
                .expect("raw passthrough must be served");
        assert_eq!(mime, "audio/pcm;codec=pcm_s16le");
        assert_eq!(actual.order, SampleOrder::LittleEndian);
        assert_eq!(bytes, vec![1, 2, 3, 4], "raw samples are not rewritten");

        let big = ParsedPcm {
            contract: PcmContract {
                sample_rate: 24_000,
                channels: 1,
                order: SampleOrder::BigEndian,
            },
            is_container: false,
        };
        let (_, actual, mime) = verified_audio_output(&[1, 2, 3, 4], big, false, Some(24_000))
            .expect("a big-endian raw source is served");
        assert_eq!(mime, "audio/L16");
        assert_eq!(actual.order, SampleOrder::BigEndian);
    }

    #[test]
    fn a_partial_sample_frame_is_refused() {
        // Three bytes is one and a half 16-bit samples: not audio.
        assert!(
            verified_audio_output(&[0u8; 3], parsed_raw(), false, Some(24_000)).is_err(),
            "a partial frame must be refused rather than truncated to fit"
        );
        // An odd-length data chunk inside a container is refused by the container parser.
        let mut container = wav_from_pcm(&[0u8; 64], parsed_raw().contract);
        let n = container.len();
        container.truncate(n - 1);
        assert!(verified_audio_output(&container, parsed_container(), true, Some(24_000)).is_err());
    }
}
