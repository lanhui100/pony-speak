//! Two-Pass Streaming Coordinator (Pass 1 fast causal draft + Pass 2 single-shot
//! accurate finalization).
//!
//! Decouples live overlay responsiveness from heavy non-streaming ASR decoders
//! (e.g. `Qwen3-ASR-0.6B`, `Fun-ASR-MLT-Nano-2512`, `whisper-large-v3-turbo`):
//! - **Pass 1**: Feeds incoming PCM chunks into a lightweight causal
//!   [`StreamingDraftProvider`] (O(N) incremental work, zero full-buffer
//!   re-decoding) to drive the live overlay and capture `interim_revisions`.
//! - **Pass 2**: Runs the accurate offline decoder **once** at utterance
//!   finalization over the accumulated PCM buffer, eliminating O(N²) preview
//!   re-decode storms while preserving full accuracy.

const SAMPLE_RATE: usize = 16_000;
/// Upper bound on in-memory audio buffered for a single Pass 2 decode (120 s).
/// Longer uninterrupted recordings fall back cleanly to chunked batch decode.
pub(crate) const MAX_TWO_PASS_BUFFER_SAMPLES: usize = SAMPLE_RATE * 120;
const MAX_INTERIM_REVISIONS: usize = 4;

/// Incremental live overlay text emitted by a Pass 1 streaming draft engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DraftUpdate {
    pub committed: String,
    pub tentative: String,
}

impl DraftUpdate {
    pub(crate) fn full_text(&self) -> String {
        if self.committed.is_empty() {
            self.tentative.clone()
        } else if self.tentative.is_empty() {
            self.committed.clone()
        } else {
            format!("{}{}", self.committed, self.tentative)
        }
    }
}

/// Pluggable Pass 1 fast causal streaming draft provider.
pub(crate) trait StreamingDraftProvider: Send {
    fn feed(&mut self, pcm: &[f32]) -> Option<DraftUpdate>;
    fn finish(&mut self) -> Option<DraftUpdate>;
    #[allow(dead_code)]
    fn reset(&mut self);
}

/// Outcome produced when Pass 1 stops and hands off to Pass 2.
#[derive(Debug, PartialEq)]
pub(crate) enum TwoPassFinalizePlan {
    /// Run the accurate Pass 2 decoder once on `audio`, with `interim_revisions`
    /// available for downstream LLM polish context.
    RunPass2 {
        audio: Vec<f32>,
        interim_revisions: Vec<String>,
    },
    /// Fall back to the caller's batch/chunked pipeline (e.g., sample count
    /// mismatch, empty audio, buffer cap exceeded, or cancellation).
    FallbackToBatch,
}

/// Coordinates Pass 1 draft streaming and Pass 2 single-shot audio buffering.
pub(crate) struct TwoPassCoordinator<P: StreamingDraftProvider> {
    draft: P,
    audio_buf: Vec<f32>,
    total_samples: usize,
    overflowed: bool,
    cancelled: bool,
    interim_revisions: Vec<String>,
}

impl<P: StreamingDraftProvider> TwoPassCoordinator<P> {
    pub(crate) fn new(draft: P) -> Self {
        Self {
            draft,
            audio_buf: Vec::with_capacity(SAMPLE_RATE * 10),
            total_samples: 0,
            overflowed: false,
            cancelled: false,
            interim_revisions: Vec::with_capacity(MAX_INTERIM_REVISIONS),
        }
    }

    fn record_revision(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.interim_revisions.last().is_some_and(|p| p == trimmed) {
            return;
        }
        if self.interim_revisions.len() >= MAX_INTERIM_REVISIONS {
            self.interim_revisions.remove(0);
        }
        self.interim_revisions.push(trimmed.to_string());
    }

    /// Feed a live PCM chunk: buffers samples for Pass 2 and runs Pass 1 draft
    /// inference without touching the Pass 2 decoder.
    pub(crate) fn feed(&mut self, pcm: &[f32]) -> Option<DraftUpdate> {
        if self.cancelled || pcm.is_empty() {
            return None;
        }
        self.total_samples = self.total_samples.saturating_add(pcm.len());
        if !self.overflowed {
            if self.audio_buf.len().saturating_add(pcm.len()) > MAX_TWO_PASS_BUFFER_SAMPLES {
                self.overflowed = true;
                self.audio_buf.clear();
            } else {
                self.audio_buf.extend_from_slice(pcm);
            }
        }
        let update = self.draft.feed(pcm);
        if let Some(ref u) = update {
            self.record_revision(&u.full_text());
        }
        update
    }

    /// Append trailing PCM right before finalization without running an extra
    /// Pass 1 preview tick.
    pub(crate) fn push_final_tail(&mut self, pcm: &[f32]) {
        if self.cancelled || pcm.is_empty() {
            return;
        }
        self.total_samples = self.total_samples.saturating_add(pcm.len());
        if !self.overflowed {
            if self.audio_buf.len().saturating_add(pcm.len()) > MAX_TWO_PASS_BUFFER_SAMPLES {
                self.overflowed = true;
                self.audio_buf.clear();
            } else {
                self.audio_buf.extend_from_slice(pcm);
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn cancel(&mut self) {
        self.cancelled = true;
        self.audio_buf.clear();
    }

    /// Finalize Pass 1 and produce the Pass 2 execution plan.
    pub(crate) fn finalize_audio(mut self, recorded_samples: usize) -> TwoPassFinalizePlan {
        if self.cancelled || self.overflowed || self.audio_buf.is_empty() {
            return TwoPassFinalizePlan::FallbackToBatch;
        }
        if self.total_samples != recorded_samples {
            return TwoPassFinalizePlan::FallbackToBatch;
        }
        if let Some(final_draft) = self.draft.finish() {
            self.record_revision(&final_draft.full_text());
        }
        TwoPassFinalizePlan::RunPass2 {
            audio: self.audio_buf,
            interim_revisions: self.interim_revisions,
        }
    }
}

impl StreamingDraftProvider for Box<dyn StreamingDraftProvider> {
    fn feed(&mut self, pcm: &[f32]) -> Option<DraftUpdate> {
        (**self).feed(pcm)
    }

    fn finish(&mut self) -> Option<DraftUpdate> {
        (**self).finish()
    }

    fn reset(&mut self) {
        (**self).reset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDraftProvider {
        chunks_seen: usize,
        outputs: Vec<DraftUpdate>,
    }

    impl MockDraftProvider {
        fn new(outputs: Vec<DraftUpdate>) -> Self {
            Self {
                chunks_seen: 0,
                outputs,
            }
        }
    }

    impl StreamingDraftProvider for MockDraftProvider {
        fn feed(&mut self, _pcm: &[f32]) -> Option<DraftUpdate> {
            let idx = self.chunks_seen;
            self.chunks_seen += 1;
            self.outputs.get(idx).cloned()
        }

        fn finish(&mut self) -> Option<DraftUpdate> {
            Some(DraftUpdate {
                committed: "微信输入法".to_string(),
                tentative: String::new(),
            })
        }

        fn reset(&mut self) {
            self.chunks_seen = 0;
        }
    }

    #[test]
    fn two_pass_streams_draft_updates_and_hands_exact_audio_to_pass2() {
        let provider = MockDraftProvider::new(vec![
            DraftUpdate {
                committed: String::new(),
                tentative: "微心".to_string(),
            },
            DraftUpdate {
                committed: "微信".to_string(),
                tentative: "输入".to_string(),
            },
        ]);
        let mut coord = TwoPassCoordinator::new(provider);

        let u1 = coord.feed(&[0.1; 1600]).expect("first draft");
        assert_eq!(u1.full_text(), "微心");
        let u2 = coord.feed(&[0.2; 1600]).expect("second draft");
        assert_eq!(u2.full_text(), "微信输入");
        coord.push_final_tail(&[0.3; 800]);

        match coord.finalize_audio(4000) {
            TwoPassFinalizePlan::RunPass2 {
                audio,
                interim_revisions,
            } => {
                assert_eq!(audio.len(), 4000);
                assert_eq!(interim_revisions, vec!["微心", "微信输入", "微信输入法"]);
            }
            TwoPassFinalizePlan::FallbackToBatch => panic!("expected RunPass2"),
        }
    }

    #[test]
    fn two_pass_falls_back_on_sample_mismatch_cancel_or_buffer_overflow() {
        let mut coord = TwoPassCoordinator::new(MockDraftProvider::new(vec![]));
        coord.feed(&[0.1; 1600]);
        assert_eq!(
            coord.finalize_audio(3200),
            TwoPassFinalizePlan::FallbackToBatch
        );

        let mut cancelled = TwoPassCoordinator::new(MockDraftProvider::new(vec![]));
        cancelled.feed(&[0.1; 1600]);
        cancelled.cancel();
        assert_eq!(
            cancelled.finalize_audio(1600),
            TwoPassFinalizePlan::FallbackToBatch
        );

        let mut overflow = TwoPassCoordinator::new(MockDraftProvider::new(vec![]));
        let huge = vec![0.0_f32; MAX_TWO_PASS_BUFFER_SAMPLES + 1];
        overflow.feed(&huge);
        assert_eq!(
            overflow.finalize_audio(huge.len()),
            TwoPassFinalizePlan::FallbackToBatch
        );
    }
}
