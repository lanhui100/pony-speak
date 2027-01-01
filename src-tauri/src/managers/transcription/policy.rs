//! How audio is decoded: the one place the model's traits and the settings
//! choose between streaming, adaptive chunked preview, long-form chunking
//! and a single run.

use crate::engine_supervisor::LoadedInfo;

/// What a model can do that decides how its audio is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelTraits {
    /// Decodes audio incrementally as it is recorded.
    pub streaming: bool,
    /// Keeps its accuracy on audio longer than its native window in one run
    /// (whisper today).
    pub long_form: bool,
}

impl ModelTraits {
    /// The loaded model's own traits: the authority once a model is loaded.
    pub fn of(info: &LoadedInfo) -> Self {
        Self {
            streaming: info.capabilities.supports_streaming,
            long_form: info.supports_long_form,
        }
    }
}

/// How a recording is decoded while it is still going.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveDecode {
    /// The model decodes the audio as it arrives.
    Stream,
    /// Two-pass streaming: Pass 1 fast causal streaming draft drives the live
    /// overlay while Pass 2 runs the accurate offline model once on stop.
    TwoPass,
    /// Non-streaming model running app-layer adaptive chunked preview while
    /// recording (fast first preview, throttled refresh, micro-pause refresh).
    ChunkedPreview,
    /// Long audio is cut at pauses and each chunk decoded once its cut is
    /// certain.
    Chunked,
    /// Nothing until the recording stops; then it is decoded in batch.
    None,
}

/// How a whole clip is decoded: a recording without a live result, a
/// re-transcribed history entry, or a file from the CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchDecode {
    /// Cut at pauses into chunks of about 30 s, each decoded in turn; a clip
    /// of 40 s or less is one chunk.
    Chunked,
    /// One run.
    Whole,
}

/// Streaming wins: a streaming model handles long audio itself. Otherwise
/// long audio is chunked unless the model keeps its accuracy on it.
pub fn live_decode(model: ModelTraits, long_form_chunking: bool) -> LiveDecode {
    live_decode_with_preview(model, long_form_chunking, false)
}

/// Extended live decode selector that enables `LiveDecode::ChunkedPreview`
/// for non-streaming models when the live overlay preview is enabled.
pub fn live_decode_with_preview(
    model: ModelTraits,
    long_form_chunking: bool,
    live_preview_enabled: bool,
) -> LiveDecode {
    live_decode_with_policy(model, long_form_chunking, live_preview_enabled, false)
}

/// Full live decode selector taking external language detection into account.
///
/// Native streaming fixes the language before any audio arrives, so when an
/// external language detector (`VoxLingua107`) is required (`needs_external_language_detect`),
/// streaming is bypassed in favor of chunked preview / chunked / batch decode
/// where audio is available to detect the spoken language first.
pub fn live_decode_with_policy(
    model: ModelTraits,
    long_form_chunking: bool,
    live_preview_enabled: bool,
    needs_external_language_detect: bool,
) -> LiveDecode {
    live_decode_with_two_pass(
        model,
        long_form_chunking,
        live_preview_enabled,
        needs_external_language_detect,
        false,
    )
}

/// Full live decode selector supporting Two-Pass Streaming when a fast causal
/// draft engine is available alongside a non-streaming accurate model.
pub fn live_decode_with_two_pass(
    model: ModelTraits,
    long_form_chunking: bool,
    live_preview_enabled: bool,
    needs_external_language_detect: bool,
    has_fast_draft_engine: bool,
) -> LiveDecode {
    if model.streaming && !needs_external_language_detect {
        LiveDecode::Stream
    } else if live_preview_enabled && has_fast_draft_engine {
        LiveDecode::TwoPass
    } else if live_preview_enabled {
        LiveDecode::ChunkedPreview
    } else if long_form_chunking && !model.long_form {
        LiveDecode::Chunked
    } else {
        LiveDecode::None
    }
}

/// As live, except that a streaming model takes a whole clip in one run, as
/// it did before long-form chunking existed.
pub fn batch_decode(model: ModelTraits, long_form_chunking: bool) -> BatchDecode {
    if long_form_chunking && !model.long_form && !model.streaming {
        BatchDecode::Chunked
    } else {
        BatchDecode::Whole
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_model_streams_when_no_external_language_detect_needed() {
        let tinyasr = ModelTraits {
            streaming: true,
            long_form: true,
        };
        assert_eq!(
            live_decode_with_policy(tinyasr, true, true, false),
            LiveDecode::Stream
        );
        assert_eq!(
            live_decode_with_policy(tinyasr, false, false, false),
            LiveDecode::Stream
        );
    }

    #[test]
    fn streaming_model_bypasses_stream_when_external_language_detect_needed() {
        let tinyasr = ModelTraits {
            streaming: true,
            long_form: true,
        };
        assert_eq!(
            live_decode_with_policy(tinyasr, true, true, true),
            LiveDecode::ChunkedPreview
        );
        assert_eq!(
            live_decode_with_policy(tinyasr, true, false, true),
            LiveDecode::None
        );

        let short_window_streaming = ModelTraits {
            streaming: true,
            long_form: false,
        };
        assert_eq!(
            live_decode_with_policy(short_window_streaming, true, false, true),
            LiveDecode::Chunked
        );
    }

    #[test]
    fn non_streaming_model_selects_two_pass_when_fast_draft_engine_available() {
        let qwen = ModelTraits {
            streaming: false,
            long_form: false,
        };
        assert_eq!(
            live_decode_with_two_pass(qwen, true, true, false, true),
            LiveDecode::TwoPass
        );
        assert_eq!(
            live_decode_with_two_pass(qwen, true, true, false, false),
            LiveDecode::ChunkedPreview
        );
        // Native streaming still wins when external LID is not required.
        let streaming = ModelTraits {
            streaming: true,
            long_form: true,
        };
        assert_eq!(
            live_decode_with_two_pass(streaming, true, true, false, true),
            LiveDecode::Stream
        );
    }
}
