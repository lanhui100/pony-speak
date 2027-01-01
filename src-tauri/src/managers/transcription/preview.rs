//! Adaptive chunked preview decoding for non-streaming fast models
//! (e.g., Qwen3-ASR 0.6B, Fun-ASR-MLT-Nano, SenseVoiceSmall).
//!
//! Instead of naively re-decoding every 1s forever, this scheduler uses:
//! 1. Fast first preview (~1.0s of active speech) for immediate UX feedback.
//! 2. Throttled continuous refresh (~1.6s) while the user keeps speaking.
//! 3. Immediate refresh on micro-pauses (~350ms silence or VAD frame pause).
//! 4. Zero-compute skip when no new speech arrived since the last preview.
//! 5. Stable-prefix rollback (holding back a short tentative tail) to minimize
//!    visual flicker, plus explicit OTel `Context` propagation for Langfuse.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use log::{debug, info};
use opentelemetry::trace::TraceContextExt;
use opentelemetry::{Context, KeyValue};

use super::chunked::{ChunkSetup, PendingSetup};
use super::{emit_stream_text, join_chunks, PreviewScript, RunOutcome, TranscriptionManager};
use crate::audio_toolkit::chunking::join_transcripts;
use crate::engine_supervisor::{CancelMark, EngineError};
use crate::observability::span::{
    ATTR_DICTATION_IDLE_WAIT_MS, ATTR_DICTATION_TTFP_MS, ATTR_DICTATION_UTTERANCE_COUNT,
};
use crate::observability::{PreviewMetrics, PreviewSpan};
use crate::settings::{get_settings, AppSettings};
use crate::turn_detection::{should_insert_paragraph_break, TurnHysteresis};
use transcribe_cpp::Transcript;

const SAMPLE_RATE: usize = 16_000;
/// Fast first preview threshold (~1.0s of audio).
const FIRST_PREVIEW_SAMPLES: usize = SAMPLE_RATE;
/// Minimum speech audio before a micro-pause can trigger a refresh (~0.6s).
const MIN_MICRO_PAUSE_AUDIO_SAMPLES: usize = (SAMPLE_RATE * 6) / 10;
/// Continuous-speech preview interval (saves ~50% compute vs 1s fixed polling).
const CONTINUOUS_INTERVAL: Duration = Duration::from_millis(1600);
/// Upper bound for adaptive preview cooldown on slow CPUs so previews stay
/// responsive without entering a back-to-back re-decode storm.
const MAX_CONTINUOUS_INTERVAL: Duration = Duration::from_millis(6000);
/// Inference duration above which the active model is treated as slow enough
/// to need micro-pause cooldown, shorter pause-commit thresholds, and
/// suppression of long-buffer mid-sentence interval re-decodes.
const SLOW_MODEL_INFER_THRESHOLD: Duration = Duration::from_millis(1000);
/// Observed RTF (`infer_secs / audio_secs`) above which the active model is
/// treated as slow (e.g. Qwen3-ASR 1.7B Q8_0 on laptop CPU/iGPU runs at
/// 0.5-1.5, whereas fast models run below 0.3).
const SLOW_MODEL_RTF_THRESHOLD: f32 = 0.45;
/// Cap for adaptive micro-pause cooldown on slow models so pauses still refresh
/// promptly without chaining back-to-back full-buffer decodes 350ms apart.
const MAX_MICRO_PAUSE_COOLDOWN: Duration = Duration::from_millis(2500);
/// On slow models, skip mid-sentence `Interval` full-buffer previews once the
/// active segment reaches 6s; wait for a pause-commit, soft-cap, or finalize
/// instead of blocking the single worker for 6-13s on a doomed hypothesis.
const SLOW_MODEL_MAX_INTERVAL_PREVIEW_SAMPLES: usize = SAMPLE_RATE * 6;
/// Minimum new voiced audio (~0.5s) before a slow model re-triggers a
/// `MicroPause` preview, unless silence lasts at least `EXTENDED_PAUSE_DURATION`.
const MIN_SLOW_PAUSE_NEW_VOICED_SAMPLES: usize = SAMPLE_RATE / 2;
/// Longer silence (~750ms) that still permits a slow-model pause preview even
/// when the trailing spoken fragment was shorter than 0.5s.
const EXTENDED_PAUSE_DURATION: Duration = Duration::from_millis(750);
/// Minimum active segment length before locking an already-decoded pause
/// preview into `committed_transcripts` (resets `active_audio` so subsequent
/// clauses stay O(1) instead of O(N^2) re-decoding from t=0).
const SLOW_MODEL_PAUSE_COMMIT_MIN_SAMPLES: usize = SAMPLE_RATE * 4;
const FAST_MODEL_PAUSE_COMMIT_MIN_SAMPLES: usize = SAMPLE_RATE * 8;
/// Micro-pause duration (~350ms) that triggers an immediate phrase-boundary refresh.
const MICRO_PAUSE_DURATION: Duration = Duration::from_millis(350);
/// Simple RMS energy floor to distinguish active speech frames from silence.
const SPEECH_RMS_THRESHOLD: f32 = 0.012;
/// 32 ms analysis window at 16 kHz used when inspecting coalesced PCM buffers.
const SPEECH_WINDOW_SAMPLES: usize = 512;
/// Trailing non-silent tail tolerance (10 ms = 160 samples at 16 kHz, matching
/// RNNoise's single 10 ms flush frame) within which `finish()` may reuse
/// `last_preview_cache` without dropping short final spoken words (~120 ms+).
const MAX_CACHE_REUSE_TAIL_SAMPLES: usize = 160;
/// Trailing characters held back as tentative so unstable tail words don't flicker.
const UNFIXED_TAIL_CHARS: usize = 4;
/// Begin looking for a low-energy pause boundary after 17s so monologues don't
/// cut mid-word when approaching the 20s hard cap.
const SOFT_CAP_SEARCH_SAMPLES: usize = SAMPLE_RATE * 17;
/// Hard cap on a single active preview buffer (20s) before auto-committing a segment
/// so long monologues without pauses never grow O(N^2) on 16GB laptops.
const MAX_ACTIVE_SEGMENT_SAMPLES: usize = SAMPLE_RATE * 20;
/// Tighter segment caps on slow models (12s soft / 16s hard) so a single
/// non-preemptible commit cannot block finalization for 20-40s.
const SLOW_MODEL_SOFT_CAP_SEARCH_SAMPLES: usize = SAMPLE_RATE * 12;
const SLOW_MODEL_MAX_ACTIVE_SEGMENT_SAMPLES: usize = SAMPLE_RATE * 16;
/// Minimum speech audio (~0.8s) before invoking `smart-turn-v3.2` on a micro-pause.
const MIN_TURN_CHECK_SAMPLES: usize = (SAMPLE_RATE * 8) / 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewTrigger {
    First,
    FirstFromPause,
    Interval,
    MicroPause,
}

impl PreviewTrigger {
    const fn as_str(self) -> &'static str {
        match self {
            Self::First | Self::FirstFromPause => "first",
            Self::Interval => "interval",
            Self::MicroPause => "micro_pause",
        }
    }

    const fn is_pause(self) -> bool {
        matches!(self, Self::MicroPause | Self::FirstFromPause)
    }
}

/// Pure decision state machine for adaptive preview refreshes (unit-testable
/// without requiring a loaded ASR engine).
#[derive(Debug)]
struct AdaptivePreviewScheduler {
    /// Worker-anchored start instant (measures idle wait before speech onset).
    session_started: Instant,
    /// First instant voiced speech was observed in this session (anchors TTFP).
    first_speech_at: Option<Instant>,
    last_refresh_at: Option<Instant>,
    last_infer_duration: Duration,
    /// Exponentially smoothed observed RTF (`infer_secs / audio_secs`) across
    /// previews of >= 0.8s audio; persists across segment resets.
    observed_rtf: f32,
    last_speech_at: Option<Instant>,
    has_emitted_first: bool,
    new_speech_since_refresh: bool,
    voiced_since_refresh_samples: usize,
    has_speech_in_segment: bool,
    silence_started_at: Option<Instant>,
}

impl AdaptivePreviewScheduler {
    fn new(now: Instant) -> Self {
        Self {
            session_started: now,
            first_speech_at: None,
            last_refresh_at: None,
            last_infer_duration: Duration::ZERO,
            observed_rtf: 0.0,
            last_speech_at: None,
            has_emitted_first: false,
            new_speech_since_refresh: false,
            voiced_since_refresh_samples: 0,
            has_speech_in_segment: false,
            silence_started_at: None,
        }
    }

    fn is_slow_model(&self) -> bool {
        self.last_infer_duration >= SLOW_MODEL_INFER_THRESHOLD
            || self.observed_rtf >= SLOW_MODEL_RTF_THRESHOLD
    }

    fn effective_continuous_interval(&self) -> Duration {
        CONTINUOUS_INTERVAL
            .max(self.last_infer_duration.mul_f32(1.5))
            .min(MAX_CONTINUOUS_INTERVAL)
    }

    fn effective_micro_pause_cooldown(&self) -> Duration {
        if !self.is_slow_model() {
            Duration::ZERO
        } else {
            self.last_infer_duration
                .mul_f32(0.75)
                .min(MAX_MICRO_PAUSE_COOLDOWN)
        }
    }

    fn pause_commit_min_samples(&self) -> usize {
        if self.is_slow_model() {
            SLOW_MODEL_PAUSE_COMMIT_MIN_SAMPLES
        } else {
            FAST_MODEL_PAUSE_COMMIT_MIN_SAMPLES
        }
    }

    fn segment_caps(&self) -> (usize, usize) {
        if self.is_slow_model() {
            (
                SLOW_MODEL_SOFT_CAP_SEARCH_SAMPLES,
                SLOW_MODEL_MAX_ACTIVE_SEGMENT_SAMPLES,
            )
        } else {
            (SOFT_CAP_SEARCH_SAMPLES, MAX_ACTIVE_SEGMENT_SAMPLES)
        }
    }

    fn micro_pause_allowed(&self, now: Instant, silence_elapsed: Duration) -> bool {
        let cooldown = self.effective_micro_pause_cooldown();
        if !cooldown.is_zero() {
            if let Some(last) = self.last_refresh_at {
                if now.saturating_duration_since(last) < cooldown {
                    return false;
                }
            }
            if self.voiced_since_refresh_samples < MIN_SLOW_PAUSE_NEW_VOICED_SAMPLES
                && silence_elapsed < EXTENDED_PAUSE_DURATION
            {
                return false;
            }
        }
        true
    }

    /// Record whether trailing audio appended directly before `finish()` contains
    /// active speech without triggering a preview refresh.
    fn observe_tail_only(&mut self, pcm: &[f32]) {
        let voiced = voiced_samples_in_chunk(pcm);
        if voiced > 0 {
            self.has_speech_in_segment = true;
            self.new_speech_since_refresh = true;
            self.voiced_since_refresh_samples =
                self.voiced_since_refresh_samples.saturating_add(voiced);
        }
    }

    /// Time from first voiced speech (falling back to session start) to `now`.
    fn speech_ttfp_ms(&self, now: Instant) -> i64 {
        let anchor = self.first_speech_at.unwrap_or(self.session_started);
        i64::try_from(now.saturating_duration_since(anchor).as_millis()).unwrap_or(i64::MAX)
    }

    /// Silence duration between session start and first voiced speech, if observed.
    fn idle_wait_ms(&self) -> Option<i64> {
        self.first_speech_at.map(|onset| {
            i64::try_from(
                onset
                    .saturating_duration_since(self.session_started)
                    .as_millis(),
            )
            .unwrap_or(i64::MAX)
        })
    }

    fn has_speech_in_segment(&self) -> bool {
        self.has_speech_in_segment
    }

    /// Reset per-segment counters after a committed utterance/segment boundary
    /// while preserving `session_started`, `has_emitted_first`, and measured
    /// model speed (`last_infer_duration`, `observed_rtf`).
    fn reset_segment(&mut self) {
        self.new_speech_since_refresh = false;
        self.voiced_since_refresh_samples = 0;
        self.has_speech_in_segment = false;
        self.silence_started_at = None;
        self.last_speech_at = None;
        self.last_refresh_at = None;
    }

    /// Observe an incoming PCM chunk and decide whether a preview refresh
    /// should run right now.
    fn observe_frame(
        &mut self,
        pcm: &[f32],
        segment_samples: usize,
        now: Instant,
    ) -> Option<PreviewTrigger> {
        let voiced = voiced_samples_in_chunk(pcm);
        let chunk_has_speech = voiced > 0;
        let tail_has_speech = tail_is_speech(pcm);
        if chunk_has_speech {
            self.first_speech_at.get_or_insert(now);
            self.new_speech_since_refresh = true;
            self.voiced_since_refresh_samples =
                self.voiced_since_refresh_samples.saturating_add(voiced);
            self.has_speech_in_segment = true;
            self.last_speech_at = Some(now);
        }
        if tail_has_speech {
            self.silence_started_at = None;
        } else if self.new_speech_since_refresh && self.silence_started_at.is_none() {
            self.silence_started_at = Some(now);
        }

        if !self.new_speech_since_refresh {
            return None;
        }

        // 1. Fast first preview
        if !self.has_emitted_first {
            if segment_samples >= FIRST_PREVIEW_SAMPLES {
                return Some(PreviewTrigger::First);
            }
            if let Some(silence_since) = self.silence_started_at {
                if segment_samples >= MIN_MICRO_PAUSE_AUDIO_SAMPLES
                    && now.saturating_duration_since(silence_since) >= MICRO_PAUSE_DURATION
                {
                    return Some(PreviewTrigger::FirstFromPause);
                }
            }
            return None;
        }

        // 2. Micro-pause phrase-boundary refresh (respecting slow-model cooldown
        // so slow non-preemptible models never chain back-to-back full re-decodes).
        if let Some(silence_since) = self.silence_started_at {
            let silence_elapsed = now.saturating_duration_since(silence_since);
            if segment_samples >= MIN_MICRO_PAUSE_AUDIO_SAMPLES
                && silence_elapsed >= MICRO_PAUSE_DURATION
                && self.micro_pause_allowed(now, silence_elapsed)
            {
                return Some(PreviewTrigger::MicroPause);
            }
        }

        // 3. Throttled continuous-speech interval refresh (with adaptive backoff
        // and slow-model buffer cap so long active segments wait for a natural
        // pause-commit or finalize rather than locking up the worker mid-sentence).
        if self.is_slow_model() && segment_samples >= SLOW_MODEL_MAX_INTERVAL_PREVIEW_SAMPLES {
            return None;
        }
        let interval = self.effective_continuous_interval();
        let elapsed_since_last = self
            .last_refresh_at
            .map(|t| now.saturating_duration_since(t))
            .unwrap_or(interval);
        if elapsed_since_last >= interval {
            return Some(PreviewTrigger::Interval);
        }

        None
    }

    /// Called when the worker channel times out without receiving new frames
    /// (for example, when upstream VAD suppresses silence frames after hangover).
    fn observe_idle_tick(
        &mut self,
        segment_samples: usize,
        now: Instant,
    ) -> Option<PreviewTrigger> {
        if !self.new_speech_since_refresh || segment_samples < MIN_MICRO_PAUSE_AUDIO_SAMPLES {
            return None;
        }
        let silence_anchor = self.silence_started_at.or(self.last_speech_at)?;
        let silence_elapsed = now.saturating_duration_since(silence_anchor);
        if silence_elapsed >= MICRO_PAUSE_DURATION {
            if !self.has_emitted_first {
                return Some(PreviewTrigger::FirstFromPause);
            }
            if self.micro_pause_allowed(now, silence_elapsed) {
                return Some(PreviewTrigger::MicroPause);
            }
        }
        None
    }

    fn mark_refreshed(
        &mut self,
        completed_at: Instant,
        infer_duration: Duration,
        audio_secs: f64,
        produced_text: bool,
    ) {
        self.last_refresh_at = Some(completed_at);
        self.last_infer_duration = infer_duration;
        if audio_secs >= 0.8 {
            let sample_rtf = (infer_duration.as_secs_f64() / audio_secs) as f32;
            self.observed_rtf = if self.observed_rtf == 0.0 {
                sample_rtf
            } else {
                self.observed_rtf * 0.4 + sample_rtf * 0.6
            };
        }
        self.new_speech_since_refresh = false;
        self.voiced_since_refresh_samples = 0;
        self.silence_started_at = None;
        self.last_speech_at = None;
        if produced_text {
            self.has_emitted_first = true;
        }
    }

    fn current_silence_ms(&self, now: Instant) -> i64 {
        let elapsed = self
            .silence_started_at
            .or(self.last_speech_at)
            .map(|anchor| now.saturating_duration_since(anchor))
            .unwrap_or(MICRO_PAUSE_DURATION);
        elapsed.max(MICRO_PAUSE_DURATION).as_millis() as i64
    }

    #[cfg(test)]
    fn has_emitted_first(&self) -> bool {
        self.has_emitted_first
    }
}

fn frame_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = pcm.iter().map(|&s| s * s).sum();
    (sum_sq / pcm.len() as f32).sqrt()
}

/// Count samples belonging to 32 ms windows whose RMS meets `SPEECH_RMS_THRESHOLD`.
/// Works accurately for both single 32 ms frames and multi-second coalesced buffers.
fn voiced_samples_in_chunk(pcm: &[f32]) -> usize {
    if pcm.is_empty() {
        return 0;
    }
    pcm.chunks(SPEECH_WINDOW_SAMPLES)
        .filter(|w| frame_rms(w) >= SPEECH_RMS_THRESHOLD)
        .map(|w| w.len())
        .sum()
}

/// Check whether the trailing 32 ms window of `pcm` still contains active speech.
fn tail_is_speech(pcm: &[f32]) -> bool {
    if pcm.is_empty() {
        return false;
    }
    let start = pcm.len().saturating_sub(SPEECH_WINDOW_SAMPLES);
    frame_rms(&pcm[start..]) >= SPEECH_RMS_THRESHOLD
}

/// Find a low-energy split index inside `[soft_cap..=hard_cap]` so oversized
/// coalesced buffers or final tails split on a quiet boundary instead of mid-word.
fn find_low_energy_split_point(audio: &[f32], soft_cap: usize, hard_cap: usize) -> usize {
    let limit = audio.len().min(hard_cap);
    let search_start = soft_cap.min(limit);
    if search_start + SPEECH_WINDOW_SAMPLES >= limit {
        return limit;
    }
    let mut best_pos = limit;
    let mut best_rms = f32::INFINITY;
    let mut offset = search_start;
    while offset + SPEECH_WINDOW_SAMPLES <= limit {
        let rms = frame_rms(&audio[offset..offset + SPEECH_WINDOW_SAMPLES]);
        if rms < best_rms {
            best_rms = rms;
            best_pos = offset + SPEECH_WINDOW_SAMPLES;
        }
        offset += SPEECH_WINDOW_SAMPLES;
    }
    best_pos
}

/// Decide whether `last_preview_cache` (covering `cached_len` samples) can be
/// reused for `active_len` without running a duplicate full `run_batch` on stop.
/// Maximum trailing tail (300 ms = 4,800 samples) within which a single
/// sub-syllable transient window (<= 32 ms = `SPEECH_WINDOW_SAMPLES`) is
/// treated as non-speech hangover/breath so `finish()` can reuse the cached
/// preview instead of re-decoding the entire utterance.
const MAX_TRANSIENT_TAIL_SAMPLES: usize = (SAMPLE_RATE * 3) / 10;

fn can_reuse_preview_cache(
    cached_len: usize,
    active_len: usize,
    speech_since_cache_samples: usize,
) -> bool {
    if cached_len > active_len {
        return false;
    }
    let added = active_len - cached_len;
    speech_since_cache_samples == 0
        || added <= MAX_CACHE_REUSE_TAIL_SAMPLES
        || (added <= MAX_TRANSIENT_TAIL_SAMPLES
            && speech_since_cache_samples <= SPEECH_WINDOW_SAMPLES)
}

/// Split `current` into `(stable_committed, tentative_tail)` relative to `previous`
/// and return `(committed, tentative, rollback_chars)`.
fn split_stable_preview(previous: &str, current: &str) -> (String, String, usize) {
    let prev_chars: Vec<char> = previous.chars().collect();
    let curr_chars: Vec<char> = current.chars().collect();

    let lcp = prev_chars
        .iter()
        .zip(curr_chars.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let rollback_chars = prev_chars.len().saturating_sub(lcp);

    let holdback_boundary = curr_chars.len().saturating_sub(UNFIXED_TAIL_CHARS);
    let commit_len = lcp.min(holdback_boundary);

    let committed: String = curr_chars[..commit_len].iter().collect();
    let tentative: String = curr_chars[commit_len..].iter().collect();
    (committed, tentative, rollback_chars)
}

/// Join two preview text fragments using the same CJK-aware spacing rules as
/// final chunk stitching so Chinese/Japanese segments never show stray spaces.
fn join_preview_parts(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        return suffix.to_string();
    }
    if suffix.is_empty() {
        return prefix.to_string();
    }
    if prefix.ends_with('\n') {
        return format!("{prefix}{suffix}");
    }
    join_transcripts(&[prefix, suffix])
}

/// Live adaptive preview decoder for non-streaming models.
/// Accumulates finalized segments in a draft buffer while emitting live
/// `(committed, tentative)` previews to the overlay.
pub(super) struct ChunkedPreviewDecode<'a> {
    tm: &'a TranscriptionManager,
    mark: CancelMark,
    setup: ChunkSetup,
    model_id: String,
    settings: AppSettings,
    parent_cx: Option<Context>,
    scheduler: AdaptivePreviewScheduler,
    turn_hysteresis: TurnHysteresis,
    /// Audio belonging to the currently active (uncommitted) segment.
    active_audio: Vec<f32>,
    /// Total samples received across the whole recording.
    total_samples: usize,
    /// Finalized transcripts for already-committed segments (e.g., soft cap / turn cuts).
    committed_transcripts: Vec<Transcript>,
    /// Text of committed segments joined for overlay display prefix.
    committed_draft_prefix: String,
    /// Character count accumulated since the last paragraph break in the overlay
    /// full-text draft (drives 500–800 char soft paragraph segmentation).
    chars_since_paragraph_break: usize,
    /// Last raw preview hypothesis for the active segment (used for LCP & churn).
    last_active_hypothesis: String,
    /// Cached `(active_audio_len, transcript)` from the latest preview tick so
    /// `finish()` avoids re-running inference on an unchanged or silence-padded buffer.
    last_preview_cache: Option<(usize, Transcript)>,
    /// Count of voiced samples received since `last_preview_cache` was populated.
    speech_since_last_preview_samples: usize,
    /// Whether TTFP has already been recorded on the root `DictationTrace`.
    ttfp_recorded: bool,
    /// True once at least one active segment was decoded cleanly (even if the
    /// transcript was empty), so `finish()` returns an authoritative empty live
    /// result instead of falling back to a duplicate full-buffer batch decode.
    decoded_any_segment: bool,
    /// Fatal cancellation error (stops recording without batch fallback).
    cancelled: Option<EngineError>,
    /// Non-cancel error during a segment commit: fall back cleanly to batch on finish.
    fallback_to_batch: bool,
}

impl<'a> ChunkedPreviewDecode<'a> {
    pub(super) fn new(
        tm: &'a TranscriptionManager,
        mark: CancelMark,
        pending: PendingSetup,
        model_id: &str,
        parent_cx: Option<Context>,
    ) -> Self {
        let settings = pending.settings.clone();
        tm.stream_active.store(true, Ordering::Release);
        crate::actions::clear_interim_preview_history();
        info!("Adaptive chunked preview started (model '{}')", model_id);
        Self {
            tm,
            mark,
            setup: ChunkSetup::Pending(Box::new(pending)),
            model_id: model_id.to_string(),
            settings,
            parent_cx,
            scheduler: AdaptivePreviewScheduler::new(Instant::now()),
            turn_hysteresis: TurnHysteresis::default(),
            active_audio: Vec::new(),
            total_samples: 0,
            committed_transcripts: Vec::new(),
            committed_draft_prefix: String::new(),
            chars_since_paragraph_break: 0,
            last_active_hypothesis: String::new(),
            last_preview_cache: None,
            speech_since_last_preview_samples: 0,
            ttfp_recorded: false,
            decoded_any_segment: false,
            cancelled: None,
            fallback_to_batch: false,
        }
    }

    pub(super) fn feed(&mut self, pcm: Vec<f32>) {
        if self.cancelled.is_some() || self.fallback_to_batch || pcm.is_empty() {
            return;
        }
        let now = Instant::now();
        let voiced = voiced_samples_in_chunk(&pcm);
        self.total_samples += pcm.len();
        self.active_audio.extend_from_slice(&pcm);
        self.speech_since_last_preview_samples = self
            .speech_since_last_preview_samples
            .saturating_add(voiced);

        // Slice any oversized coalesced backlog into bounded segments at
        // low-energy pauses so slow models never decode 25-40s in one shot.
        loop {
            let (soft_cap, hard_cap) = self.scheduler.segment_caps();
            if self.active_audio.len() >= hard_cap {
                let split_at = find_low_energy_split_point(&self.active_audio, soft_cap, hard_cap);
                let remainder = self.active_audio.split_off(split_at);
                if voiced_samples_in_chunk(&self.active_audio) > 0
                    || self.scheduler.has_speech_in_segment()
                {
                    self.commit_active_segment(false, true);
                } else {
                    self.active_audio.clear();
                    self.last_preview_cache = None;
                    self.speech_since_last_preview_samples = 0;
                    self.scheduler.reset_segment();
                }
                if self.cancelled.is_some() || self.fallback_to_batch {
                    return;
                }
                self.active_audio = remainder;
                let rem_voiced = voiced_samples_in_chunk(&self.active_audio);
                self.speech_since_last_preview_samples = rem_voiced;
                if rem_voiced > 0 {
                    self.scheduler.observe_tail_only(&self.active_audio);
                }
                continue;
            }
            if self.active_audio.len() >= soft_cap && !tail_is_speech(&self.active_audio) {
                if self.scheduler.has_speech_in_segment() || voiced > 0 {
                    self.commit_active_segment(false, true);
                } else {
                    self.active_audio.clear();
                    self.last_preview_cache = None;
                    self.speech_since_last_preview_samples = 0;
                    self.scheduler.reset_segment();
                }
                return;
            }
            break;
        }

        if self.active_audio.is_empty() {
            return;
        }
        if let Some(trigger) = self
            .scheduler
            .observe_frame(&pcm, self.active_audio.len(), now)
        {
            self.run_preview(trigger);
        }
    }

    /// Append trailing audio right before `finish()` when `Finalize` is already
    /// queued: preserves cache when the tail is silence/short and never triggers
    /// an extra preview or `smart-turn` check.
    pub(super) fn push_final_tail(&mut self, pcm: Vec<f32>) {
        if self.cancelled.is_some() || self.fallback_to_batch || pcm.is_empty() {
            return;
        }
        let voiced = voiced_samples_in_chunk(&pcm);
        self.total_samples += pcm.len();
        self.active_audio.extend_from_slice(&pcm);
        self.speech_since_last_preview_samples = self
            .speech_since_last_preview_samples
            .saturating_add(voiced);
        self.scheduler.observe_tail_only(&pcm);
    }

    /// Invoked on worker channel idle timeout so micro-pause previews still fire
    /// when upstream VAD stops emitting frames during silence.
    pub(super) fn on_idle_tick(&mut self) {
        if self.cancelled.is_some() || self.fallback_to_batch || self.active_audio.is_empty() {
            return;
        }
        let now = Instant::now();
        if let Some(trigger) = self
            .scheduler
            .observe_idle_tick(self.active_audio.len(), now)
        {
            self.run_preview(trigger);
        }
    }

    /// Lock the current active audio segment into `committed_transcripts` and
    /// clear `active_audio` (used by soft cap, pause-boundary incremental commit,
    /// `smart-turn-v3.2` semantic turn boundaries, and final flush). Does not
    /// paste or invoke the LLM.
    ///
    /// When `record_span` is true and a cache miss runs `run_batch` mid-recording,
    /// emit a `transcription.preview` (`segment_commit`) span so long-speech
    /// commits remain visible in Langfuse instead of looking like an unexplained gap.
    pub(super) fn commit_active_segment(&mut self, semantic_turn_ended: bool, record_span: bool) {
        if self.active_audio.is_empty() || self.cancelled.is_some() || self.fallback_to_batch {
            return;
        }
        let active_len = self.active_audio.len();
        let speech_since_cache = self.speech_since_last_preview_samples;
        self.speech_since_last_preview_samples = 0;
        let cached = self
            .last_preview_cache
            .take()
            .filter(|(len, _)| can_reuse_preview_cache(*len, active_len, speech_since_cache))
            .map(|(_, t)| t);
        if cached.is_some() {
            debug!(
                "Adaptive preview cache hit on commit (active_samples={}, voiced_tail={})",
                active_len, speech_since_cache
            );
        }

        let segment = std::mem::take(&mut self.active_audio);
        let audio_ms = (segment.len() as i64 * 1000) / SAMPLE_RATE as i64;
        let audio_secs = segment.len() as f64 / SAMPLE_RATE as f64;
        let result = match cached {
            Some(transcript) => Ok(transcript),
            None => {
                let run_options = self.setup.resolve(self.tm, &segment).run_options.clone();
                let started = Instant::now();
                let mut span = record_span.then(|| PreviewSpan::start(self.parent_cx.as_ref()));
                let res = self
                    .tm
                    .run_batch(self.mark, segment, &run_options, &self.model_id);
                let infer_duration = started.elapsed();
                match (&res, span.as_mut()) {
                    (Ok(transcript), Some(s)) => {
                        let rtf = if audio_secs > 0.0 {
                            infer_duration.as_secs_f64().max(1e-6) / audio_secs
                        } else {
                            0.0
                        };
                        s.record(&PreviewMetrics {
                            trigger: "segment_commit",
                            audio_ms,
                            rtf,
                            rollback_chars: 0,
                            total_chars: transcript.text.trim().chars().count() as i64,
                        });
                    }
                    (Err(EngineError::Cancelled), Some(s)) => {
                        s.record_error("segment commit cancelled");
                    }
                    (Err(_), Some(s)) => {
                        s.record_error("segment commit failed");
                    }
                    _ => {}
                }
                if res.is_ok() {
                    self.scheduler.mark_refreshed(
                        Instant::now(),
                        infer_duration,
                        audio_secs,
                        false,
                    );
                }
                res
            }
        };

        match result {
            Ok(transcript) => {
                self.decoded_any_segment = true;
                let text = transcript.text.trim().to_string();
                if !text.is_empty() {
                    let insert_break = should_insert_paragraph_break(
                        self.chars_since_paragraph_break,
                        semantic_turn_ended,
                    );
                    if insert_break && !self.committed_draft_prefix.is_empty() {
                        self.committed_draft_prefix.push('\n');
                        self.committed_draft_prefix.push_str(&text);
                        self.chars_since_paragraph_break = text.chars().count();
                    } else {
                        self.committed_draft_prefix =
                            join_preview_parts(&self.committed_draft_prefix, &text);
                        self.chars_since_paragraph_break += text.chars().count();
                    }
                    self.committed_transcripts.push(transcript);
                    self.record_utterance_count();
                }
                self.last_active_hypothesis.clear();
                self.scheduler.reset_segment();
                self.turn_hysteresis.reset_segment();
                self.emit_overlay(&self.committed_draft_prefix, "");
            }
            Err(EngineError::Cancelled) => {
                debug!("Adaptive preview segment commit cancelled");
                self.cancelled = Some(EngineError::Cancelled);
            }
            Err(e) => {
                debug!(
                    "Adaptive preview segment commit failed ({}); will fall back to batch",
                    e
                );
                self.fallback_to_batch = true;
            }
        }
    }

    fn record_utterance_count(&self) {
        if let Some(cx) = &self.parent_cx {
            cx.span().set_attribute(KeyValue::new(
                ATTR_DICTATION_UTTERANCE_COUNT,
                self.committed_transcripts.len() as i64,
            ));
        }
    }

    /// On a micro-pause (~350ms silence), optionally run `smart-turn-v3.2` on
    /// the active audio window. If the speaker finished a semantic turn, OR if
    /// the already-decoded active segment has grown past the incremental
    /// pause-commit threshold, lock it into `committed_transcripts` (zero extra
    /// inference via cache hit) and reset `active_audio` so subsequent speech
    /// decodes in a fresh bounded window.
    fn maybe_commit_semantic_turn(&mut self, silence_ms: i64) {
        if self.cancelled.is_some()
            || self.fallback_to_batch
            || self.active_audio.len() < MIN_TURN_CHECK_SAMPLES
        {
            return;
        }
        let mut turn_ended = false;
        if let Some(turn_path) = self.tm.model_manager.turn_detector_path() {
            match self.tm.turn_detector.detect(
                &turn_path,
                &self.active_audio,
                silence_ms,
                self.parent_cx.as_ref(),
            ) {
                Ok(decision) => {
                    debug!(
                        "smart-turn check: ended={} prob={:.3} elapsed={}ms",
                        decision.ended,
                        decision.prob,
                        decision.elapsed.as_millis()
                    );
                    turn_ended = self.turn_hysteresis.accept(
                        decision,
                        silence_ms,
                        &self.last_active_hypothesis,
                    );
                    if turn_ended {
                        crate::hands_free::mark_semantic_turn_ended();
                    }
                }
                Err(e) => {
                    debug!("smart-turn check failed (continuing without cut): {}", e);
                }
            }
        }

        // Visual paragraph breaks in `committed_draft_prefix` keep long
        // monologues readable in the overlay (while `finish()` returns the
        // complete utterance stream to full-context LLM polish). Crossing 800
        // chars commits the current paragraph so the following utterance begins
        // on a new line.
        let current_chars =
            self.chars_since_paragraph_break + self.last_active_hypothesis.chars().count();
        let pause_window_ready =
            self.active_audio.len() >= self.scheduler.pause_commit_min_samples();
        if turn_ended || pause_window_ready || should_insert_paragraph_break(current_chars, false) {
            self.commit_active_segment(turn_ended, false);
        }
    }

    fn run_preview(&mut self, trigger: PreviewTrigger) {
        let audio = self.active_audio.clone();
        let audio_len = audio.len();
        let audio_ms = (audio_len as i64 * 1000) / SAMPLE_RATE as i64;
        let audio_secs = audio_len as f64 / SAMPLE_RATE as f64;
        let run_options = self.setup.resolve(self.tm, &audio).run_options.clone();

        let started = Instant::now();
        // Capture real pause silence duration at trigger time (BEFORE
        // `run_batch` and `mark_refreshed`) so slow-model inference latency
        // never inflates the silence duration passed to turn hysteresis.
        let pause_silence_ms = self.scheduler.current_silence_ms(started);
        let mut span = PreviewSpan::start(self.parent_cx.as_ref());
        match self
            .tm
            .run_batch(self.mark, audio, &run_options, &self.model_id)
        {
            Ok(transcript) => {
                let infer_duration = started.elapsed();
                let completed_at = Instant::now();
                let elapsed_secs = infer_duration.as_secs_f64().max(1e-6);
                let rtf = if audio_secs > 0.0 {
                    elapsed_secs / audio_secs
                } else {
                    0.0
                };
                let hypothesis = transcript.text.trim().to_string();
                let (seg_committed, seg_tentative, rollback_chars) =
                    split_stable_preview(&self.last_active_hypothesis, &hypothesis);
                let total_chars = hypothesis.chars().count() as i64;
                span.record(&PreviewMetrics {
                    trigger: trigger.as_str(),
                    audio_ms,
                    rtf,
                    rollback_chars: rollback_chars as i64,
                    total_chars,
                });

                let produced_text = !hypothesis.is_empty();
                if produced_text && !self.ttfp_recorded {
                    self.ttfp_recorded = true;
                    let ttfp_ms = self.scheduler.speech_ttfp_ms(completed_at);
                    if let Some(cx) = &self.parent_cx {
                        let span = cx.span();
                        span.set_attribute(KeyValue::new(ATTR_DICTATION_TTFP_MS, ttfp_ms));
                        if let Some(idle_ms) = self.scheduler.idle_wait_ms() {
                            span.set_attribute(KeyValue::new(ATTR_DICTATION_IDLE_WAIT_MS, idle_ms));
                        }
                    }
                }

                self.last_preview_cache = Some((audio_len, transcript));
                self.speech_since_last_preview_samples = 0;
                self.scheduler.mark_refreshed(
                    completed_at,
                    infer_duration,
                    audio_secs,
                    produced_text,
                );

                // Preserve `last_active_hypothesis` when a transient preview returns
                // empty so the next non-empty tick doesn't reset LCP to 0 and flicker.
                if produced_text {
                    crate::actions::record_interim_preview_hypothesis(&hypothesis);
                    self.last_active_hypothesis = hypothesis;
                    let full_committed =
                        join_preview_parts(&self.committed_draft_prefix, &seg_committed);
                    self.emit_overlay(&full_committed, &seg_tentative);
                    if trigger.is_pause() {
                        self.maybe_commit_semantic_turn(pause_silence_ms);
                    }
                }
            }
            Err(EngineError::Cancelled) => {
                span.record_error("preview cancelled");
                self.cancelled = Some(EngineError::Cancelled);
            }
            Err(e) => {
                // Non-cancel preview error: record and skip this preview tick
                // rather than aborting the whole recording.
                let infer_duration = started.elapsed();
                span.record_error("preview inference failed");
                debug!("Adaptive preview tick failed (non-fatal): {}", e);
                self.scheduler
                    .mark_refreshed(Instant::now(), infer_duration, audio_secs, false);
            }
        }
    }

    fn emit_overlay(&self, committed: &str, tentative: &str) {
        let lang_evidence = match &self.setup {
            ChunkSetup::Ready(setup) => setup.output_language(&self.settings, None),
            ChunkSetup::Pending(_) => crate::audio_toolkit::OutputLanguageEvidence::Unknown,
        };
        let settings = get_settings(&self.tm.app_handle);
        let script = PreviewScript::new(settings.chinese_script, &lang_evidence);
        let (c, t) = script.convert(committed, tentative);
        emit_stream_text(&self.tm.app_handle, &c, &t);
    }

    pub(super) fn finish(
        mut self,
        recorded_samples: usize,
    ) -> Result<Option<RunOutcome>, EngineError> {
        if let Some(cancelled) = self.cancelled {
            return Err(cancelled);
        }
        if self.fallback_to_batch {
            return Ok(None);
        }
        // If the live path missed audio (e.g. model finished loading mid-recording),
        // let the caller run a clean batch transcription over the full buffer.
        if self.total_samples != recorded_samples {
            debug!(
                "Adaptive preview saw {} of {} samples; falling back to batch",
                self.total_samples, recorded_samples
            );
            return Ok(None);
        }
        // Only decode the trailing active buffer if it actually contains speech
        // (avoids hallucinating on trailing silence after a prior segment commit).
        // If a large backlog arrived via `push_final_tail`, split it on low-energy
        // boundaries so no single final chunk exceeds the hard segment cap.
        if !self.active_audio.is_empty() && self.scheduler.has_speech_in_segment() {
            let (soft_cap, hard_cap) = self.scheduler.segment_caps();
            while self.active_audio.len() > hard_cap {
                let split_at = find_low_energy_split_point(&self.active_audio, soft_cap, hard_cap);
                let remainder = self.active_audio.split_off(split_at);
                self.last_preview_cache = None;
                self.commit_active_segment(false, false);
                if self.cancelled.is_some() || self.fallback_to_batch {
                    break;
                }
                self.active_audio = remainder;
                self.speech_since_last_preview_samples =
                    voiced_samples_in_chunk(&self.active_audio);
            }
            if !self.active_audio.is_empty()
                && self.cancelled.is_none()
                && !self.fallback_to_batch
                && (voiced_samples_in_chunk(&self.active_audio) > 0
                    || self.last_preview_cache.is_some())
            {
                self.commit_active_segment(true, false);
            }
        }
        if let Some(cancelled) = self.cancelled {
            return Err(cancelled);
        }
        if self.fallback_to_batch
            || (self.committed_transcripts.is_empty() && !self.decoded_any_segment)
        {
            return Ok(None);
        }
        self.setup.resolve(self.tm, &[]);
        let ChunkSetup::Ready(setup) = self.setup else {
            unreachable!("resolved above")
        };
        let chunk_count = self.committed_transcripts.len().max(1);
        let (text, model_detected_language, mean_token_confidence) =
            join_chunks(self.committed_transcripts);
        Ok(Some(RunOutcome {
            setup: *setup,
            text,
            model_detected_language,
            chunk_count: Some(chunk_count),
            mean_token_confidence,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_stable_preview_holds_back_tail_and_counts_rollback() {
        let (c1, t1, r1) = split_stable_preview("", "今天天气很好");
        assert_eq!(c1, "");
        assert_eq!(t1, "今天天气很好");
        assert_eq!(r1, 0);

        let (c2, t2, r2) = split_stable_preview("今天天气很好", "今天天气很好我们去公园");
        assert_eq!(c2, "今天天气很好");
        assert_eq!(t2, "我们去公园");
        assert_eq!(r2, 0);

        // Tail revision counts rollback accurately
        let (c3, t3, r3) = split_stable_preview("明天三点开会", "明天四点开会吧");
        assert_eq!(c3, "明天");
        assert_eq!(t3, "四点开会吧");
        assert_eq!(r3, 4);
    }

    #[test]
    fn join_preview_parts_omits_space_between_cjk_and_keeps_space_for_latin() {
        assert_eq!(
            join_preview_parts("今天天气很好", "我们去公园"),
            "今天天气很好我们去公园"
        );
        assert_eq!(join_preview_parts("Hello", "world"), "Hello world");
        assert_eq!(join_preview_parts("", "测试"), "测试");
        assert_eq!(join_preview_parts("第一段\n", "第二段"), "第一段\n第二段");
    }

    #[test]
    fn adaptive_scheduler_skips_silence_and_triggers_micro_pause() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let silence = vec![0.0_f32; 1600];
        let speech = vec![0.05_f32; 8000];

        // Pure silence never triggers
        assert_eq!(sched.observe_frame(&silence, 16_000, t0), None);
        assert!(!sched.has_speech_in_segment());

        // 1.0s of speech triggers First preview
        let t1 = t0 + Duration::from_millis(500);
        assert_eq!(
            sched.observe_frame(&speech, 16_000, t1),
            Some(PreviewTrigger::First)
        );
        assert!(sched.has_speech_in_segment());
        sched.mark_refreshed(t1, Duration::from_millis(200), 1.0, true);
        assert!(sched.has_emitted_first());

        // No new speech -> skipped even after interval
        let t2 = t1 + Duration::from_millis(2000);
        assert_eq!(sched.observe_frame(&silence, 24_000, t2), None);

        // New speech after >1.6s idle triggers Interval immediately
        let t3 = t2 + Duration::from_millis(200);
        assert_eq!(
            sched.observe_frame(&speech, 32_000, t3),
            Some(PreviewTrigger::Interval)
        );
        sched.mark_refreshed(t3, Duration::from_millis(200), 2.0, true);

        // Fresh speech within interval, followed by >350ms silence -> MicroPause
        let t3b = t3 + Duration::from_millis(200);
        assert_eq!(sched.observe_frame(&speech, 40_000, t3b), None);
        let t4 = t3b + Duration::from_millis(100);
        assert_eq!(sched.observe_frame(&silence, 41_600, t4), None);
        let t5 = t4 + Duration::from_millis(360);
        assert_eq!(
            sched.observe_frame(&silence, 43_200, t5),
            Some(PreviewTrigger::MicroPause)
        );
    }

    #[test]
    fn adaptive_scheduler_triggers_micro_pause_on_idle_tick_without_silence_frames() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let speech = vec![0.05_f32; 12_000];

        // 0.75s speech without hitting 1.0s threshold
        assert_eq!(sched.observe_frame(&speech, 12_000, t0), None);

        // Upstream VAD stops emitting frames; 360ms later idle tick triggers First
        let t1 = t0 + Duration::from_millis(360);
        assert_eq!(
            sched.observe_idle_tick(12_000, t1),
            Some(PreviewTrigger::FirstFromPause)
        );
        sched.mark_refreshed(t1, Duration::from_millis(200), 0.75, true);

        // Idle tick with no new speech is a no-op
        assert_eq!(
            sched.observe_idle_tick(12_000, t1 + Duration::from_millis(500)),
            None
        );
    }

    #[test]
    fn adaptive_scheduler_backs_off_after_slow_inference_to_prevent_redecode_storm() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let speech = vec![0.05_f32; 512];

        let t1 = t0 + Duration::from_secs(1);
        assert_eq!(
            sched.observe_frame(&speech, 16_000, t1),
            Some(PreviewTrigger::First)
        );
        // Simulate a slow 2.4s CPU decode finishing at t1 + 2.4s.
        let infer = Duration::from_millis(2400);
        let completed = t1 + infer;
        sched.mark_refreshed(completed, infer, 1.0, true);

        // Next coalesced frame arriving 50ms after completion must NOT re-trigger
        // immediately (dynamic cooldown = 2.4s * 1.5 = 3.6s).
        assert_eq!(
            sched.observe_frame(&speech, 32_000, completed + Duration::from_millis(50)),
            None
        );
        assert_eq!(
            sched.observe_frame(&speech, 40_000, completed + Duration::from_millis(3500)),
            None
        );
        assert_eq!(
            sched.observe_frame(&speech, 48_000, completed + Duration::from_millis(3650)),
            Some(PreviewTrigger::Interval)
        );
    }

    #[test]
    fn slow_model_applies_micro_pause_cooldown_and_suppresses_long_interval_redecodes() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let speech_short = vec![0.05_f32; 1600]; // 100ms
        let speech_long = vec![0.05_f32; 16_000]; // 1.0s
        let silence = vec![0.0_f32; 1600];

        // First preview runs slowly (2.4s for 1.0s audio -> RTF 2.4, slow model)
        let t1 = t0 + Duration::from_secs(1);
        assert_eq!(
            sched.observe_frame(&speech_long, 16_000, t1),
            Some(PreviewTrigger::First)
        );
        let completed = t1 + Duration::from_millis(2400);
        sched.mark_refreshed(completed, Duration::from_millis(2400), 1.0, true);
        assert!(sched.is_slow_model());
        assert_eq!(
            sched.pause_commit_min_samples(),
            SLOW_MODEL_PAUSE_COMMIT_MIN_SAMPLES
        );
        assert_eq!(
            sched.segment_caps(),
            (
                SLOW_MODEL_SOFT_CAP_SEARCH_SAMPLES,
                SLOW_MODEL_MAX_ACTIVE_SEGMENT_SAMPLES
            )
        );

        // A micro-pause 360ms after slow completion MUST be suppressed by cooldown
        // (0.75 * 2.4s = 1.8s) instead of chaining back-to-back full re-decodes.
        let t_sp = completed + Duration::from_millis(50);
        assert_eq!(sched.observe_frame(&speech_long, 48_000, t_sp), None);
        let t_sil = t_sp + Duration::from_millis(50);
        assert_eq!(sched.observe_frame(&silence, 49_600, t_sil), None);
        assert_eq!(
            sched.observe_idle_tick(49_600, t_sil + Duration::from_millis(400)),
            None
        );

        // Once cooldown elapses (1.8s after completed) with >= 0.5s new voiced audio,
        // MicroPause fires cleanly.
        assert_eq!(
            sched.observe_idle_tick(49_600, completed + Duration::from_millis(1850)),
            Some(PreviewTrigger::MicroPause)
        );
        let completed2 = completed + Duration::from_millis(4000);
        sched.mark_refreshed(completed2, Duration::from_millis(2000), 3.1, true);

        // Tiny 100ms speech blip after cooldown waits for EXTENDED_PAUSE_DURATION (750ms)
        let t_blip = completed2 + Duration::from_millis(1600);
        assert_eq!(sched.observe_frame(&speech_short, 64_000, t_blip), None);
        assert_eq!(
            sched.observe_idle_tick(64_000, t_blip + Duration::from_millis(400)),
            None
        );
        assert_eq!(
            sched.observe_idle_tick(64_000, t_blip + Duration::from_millis(800)),
            Some(PreviewTrigger::MicroPause)
        );

        // Once active segment >= 6s on a slow model, continuous Interval previews
        // are suppressed so we wait for a pause-commit or finalize.
        let completed3 = t_blip + Duration::from_millis(3000);
        sched.mark_refreshed(completed3, Duration::from_millis(2200), 4.0, true);
        assert_eq!(
            sched.observe_frame(
                &speech_long,
                SLOW_MODEL_MAX_INTERVAL_PREVIEW_SAMPLES,
                completed3 + Duration::from_secs(10)
            ),
            None
        );
    }

    #[test]
    fn low_energy_split_point_prefers_quiet_pause_inside_search_window() {
        let mut audio = vec![0.1_f32; SAMPLE_RATE * 16];
        // Insert a 128ms quiet pause starting at 13.0s
        let quiet_start = SAMPLE_RATE * 13;
        let quiet_end = quiet_start + SPEECH_WINDOW_SAMPLES * 4;
        for s in &mut audio[quiet_start..quiet_end] {
            *s = 0.001;
        }
        let split = find_low_energy_split_point(
            &audio,
            SLOW_MODEL_SOFT_CAP_SEARCH_SAMPLES,
            SLOW_MODEL_MAX_ACTIVE_SEGMENT_SAMPLES,
        );
        assert!(
            (quiet_start..=quiet_end).contains(&split),
            "expected split inside quiet pause [{quiet_start}..={quiet_end}], got {split}"
        );
    }

    #[test]
    fn coalesced_chunk_with_speech_then_silence_starts_silence_timer() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let mut coalesced = vec![0.05_f32; 8000];
        coalesced.resize(16_000, 0.0_f32);

        // First preview fires at 1.0s
        assert_eq!(
            sched.observe_frame(&coalesced, 16_000, t0),
            Some(PreviewTrigger::First)
        );
        sched.mark_refreshed(t0, Duration::from_millis(100), 1.0, true);

        // Coalesced buffer with speech followed by silence marks speech AND starts silence timer
        let t1 = t0 + Duration::from_millis(200);
        assert_eq!(sched.observe_frame(&coalesced, 32_000, t1), None);
        assert_eq!(
            sched.observe_idle_tick(32_000, t1 + Duration::from_millis(360)),
            Some(PreviewTrigger::MicroPause)
        );
    }

    #[test]
    fn cache_reuse_allows_trailing_silence_and_tiny_tail_but_rejects_new_speech() {
        // Pure trailing silence (e.g. 900ms after MicroPause before auto-send) reuses cache
        assert!(can_reuse_preview_cache(32_000, 46_400, 0));
        // Tiny RNNoise <10ms flush tail with voiced samples still reuses cache
        assert!(can_reuse_preview_cache(32_000, 32_160, 160));
        // Short final spoken word (~120ms = 1920 samples) must NOT reuse stale cache
        assert!(!can_reuse_preview_cache(32_000, 33_920, 1_920));
        // Meaningful new voiced audio (500ms) invalidates cache
        assert!(!can_reuse_preview_cache(32_000, 40_000, 4_000));
        // Sanity check: cached_len > active_len never reuses
        assert!(!can_reuse_preview_cache(40_000, 32_000, 0));
        // Single 32ms transient frame within 300ms tail is reused (not a spoken word)
        assert!(can_reuse_preview_cache(32_000, 35_200, 512));
        // Longer than 300ms tail or multiple voiced frames must re-decode
        assert!(!can_reuse_preview_cache(32_000, 38_000, 512));
        assert!(!can_reuse_preview_cache(32_000, 35_200, 1_024));
    }

    #[test]
    fn speech_ttfp_excludes_leading_idle_silence_and_reports_idle_wait() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let silence = vec![0.0_f32; 4000];
        let speech = vec![0.05_f32; 16_000];

        // 45 seconds of idle silence (e.g. Hands-Free armed between utterances)
        assert_eq!(
            sched.observe_frame(&silence, 4000, t0 + Duration::from_secs(45)),
            None
        );
        assert_eq!(sched.idle_wait_ms(), None);

        // User begins speaking at t0 + 60s
        let speech_onset = t0 + Duration::from_secs(60);
        assert_eq!(
            sched.observe_frame(&speech, 16_000, speech_onset),
            Some(PreviewTrigger::First)
        );
        let completed = speech_onset + Duration::from_millis(850);
        assert_eq!(sched.idle_wait_ms(), Some(60_000));
        assert_eq!(sched.speech_ttfp_ms(completed), 850);
    }

    #[test]
    fn current_silence_ms_excludes_inference_latency_and_measures_real_silence() {
        let t0 = Instant::now();
        let mut sched = AdaptivePreviewScheduler::new(t0);
        let speech = vec![0.1_f32; 1_600];
        let silence = vec![0.0_f32; 1_600];
        let seg_samples = SAMPLE_RATE;

        // Prime initial preview so subsequent silence triggers MicroPause.
        assert_eq!(
            sched.observe_frame(&speech, seg_samples, t0 + Duration::from_millis(600)),
            Some(PreviewTrigger::First)
        );
        sched.mark_refreshed(
            t0 + Duration::from_millis(700),
            Duration::from_millis(100),
            1.0,
            true,
        );

        // Speak again, then enter a short 360ms micro-pause.
        let t_speech = t0 + Duration::from_millis(1200);
        sched.observe_frame(&speech, seg_samples, t_speech);
        let t_silence_start = t_speech + Duration::from_millis(100);
        sched.observe_frame(&silence, seg_samples, t_silence_start);

        let t_trigger_started = t_silence_start + Duration::from_millis(360);
        let trigger = sched.observe_frame(&silence, seg_samples, t_trigger_started);
        assert_eq!(trigger, Some(PreviewTrigger::MicroPause));
        // Sampling at `started` (before inference) stays < 900ms even if a slow
        // model takes 1200ms to finish `run_batch`.
        let silence_at_start = sched.current_silence_ms(t_trigger_started);
        assert_eq!(silence_at_start, 360);
        assert!(silence_at_start < 900);
        let completed_at = t_trigger_started + Duration::from_millis(1200);
        assert!(sched.current_silence_ms(completed_at) >= 900);

        // If real silence genuinely lasts >= 1000ms before trigger time,
        // `current_silence_ms` reports >= 900ms.
        let t_long_pause = t_silence_start + Duration::from_millis(1000);
        assert!(sched.current_silence_ms(t_long_pause) >= 900);
    }
}
