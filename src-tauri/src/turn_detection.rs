//! Semantic end-of-turn detection (`smart-turn-v3.2`) loaded lazily in-process on
//! CPU (same lifecycle pattern as `LanguageDetector` and `SileroVad`).
//!
//! Invoked strictly on VAD micro-pauses (~350ms silence) so it adds zero
//! continuous CPU overhead while the user is actively speaking. When a turn is
//! judged complete, the caller commits the finished utterance into the overlay's
//! full-text draft buffer and resets the active ASR audio window — without
//! pasting or invoking the LLM yet.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use anyhow::Result;
use log::{debug, info};
use opentelemetry::Context;
use transcribe_cpp::{Backend, Model, ModelOptions, TurnOptions, TurnSession, TurnSessionOptions};

use crate::audio_toolkit::cpu_engine::init_cpu_backends;
use crate::observability::{TurnDetectMetrics, TurnDetectSpan};

const SAMPLE_RATE: usize = 16_000;
/// Preferred soft paragraph break threshold for long monologues when a semantic
/// turn boundary is detected (500 chars).
pub(crate) const SOFT_SEGMENT_MIN_CHARS: usize = 500;
/// Upper bound where a micro-pause inserts a visual paragraph break even without
/// a turn model or strong end-of-turn signal (800 chars).
pub(crate) const SOFT_SEGMENT_HARD_CHARS: usize = 800;

/// Outcome of a single semantic end-of-turn check.
#[derive(Debug, Clone, Copy)]
pub struct TurnDecision {
    pub ended: bool,
    pub prob: f32,
    pub elapsed: Duration,
}

/// Decide whether the overlay full-text draft should insert a visual paragraph
/// break before appending the next committed utterance during a long monologue.
pub(crate) fn should_insert_paragraph_break(chars_since_break: usize, turn_ended: bool) -> bool {
    (turn_ended && chars_since_break >= SOFT_SEGMENT_MIN_CHARS)
        || chars_since_break >= SOFT_SEGMENT_HARD_CHARS
}

/// Multi-pause hysteresis for `smart-turn-v3.2`.
///
/// `smart-turn-v3.2` has a ~4.7–8.9% per-pause false-complete rate. Across
/// multiple short Mandarin thinking pauses in the same sentence, compounding
/// raw `decision.ended` triggers premature mid-sentence cuts. This tracker
/// progressively raises the required probability across repeated micro-pauses
/// in the same active segment and applies a continuation penalty when the
/// trailing hypothesis ends on an unfinished clause marker.
#[derive(Debug, Default, Clone)]
pub(crate) struct TurnHysteresis {
    pause_checks_in_segment: u32,
}

/// Trailing Chinese/English clause continuation markers that strongly suggest
/// the speaker is pausing mid-thought rather than finishing a turn.
/// Deliberately excludes sentence-final particles (`的`, `了`) that frequently
/// end completed Mandarin utterances (e.g. `已经完成了`, `我同意的`).
const CONTINUATION_SUFFIXES: &[&str] = &[
    "，", ",", "、", "：", ":", "和", "与", "或", "但是", "因为", "所以", "如果", "然后", "就是",
    "而且", "或者", "以及", "并且", "不过", "虽然",
];

const CONTINUATION_LATIN_WORDS: &[&str] = &[
    "and", "or", "but", "because", "so", "that", "which", "if", "when", "while",
];

fn ends_with_continuation_marker(hypothesis: &str) -> bool {
    let trimmed = hypothesis.trim();
    if trimmed.is_empty() {
        return false;
    }
    if matches!(
        trimmed.chars().last(),
        Some('.' | '!' | '?' | '。' | '！' | '？')
    ) {
        return false;
    }
    if CONTINUATION_SUFFIXES.iter().any(|s| trimmed.ends_with(s)) {
        return true;
    }
    trimmed
        .split_whitespace()
        .last()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphabetic())
                .to_ascii_lowercase()
        })
        .is_some_and(|w| CONTINUATION_LATIN_WORDS.contains(&w.as_str()))
}

impl TurnHysteresis {
    pub(crate) fn reset_segment(&mut self) {
        self.pause_checks_in_segment = 0;
    }

    /// Evaluate a `smart-turn-v3.2` decision with multi-pause hysteresis and
    /// trailing continuation-marker awareness.
    pub(crate) fn accept(
        &mut self,
        decision: TurnDecision,
        silence_ms: i64,
        trailing_hypothesis: &str,
    ) -> bool {
        if !decision.ended {
            return false;
        }

        let checks = self.pause_checks_in_segment;
        self.pause_checks_in_segment = self.pause_checks_in_segment.saturating_add(1);

        // A genuinely long silence (>= 900ms) bypasses multi-pause escalation.
        let base_threshold = if silence_ms >= 900 {
            0.55
        } else {
            0.60 + 0.08 * (checks.min(3) as f32)
        };

        let continuation_penalty = if ends_with_continuation_marker(trailing_hypothesis) {
            0.15
        } else {
            0.0
        };

        let required_prob = (base_threshold + continuation_penalty).min(0.95);
        decision.prob >= required_prob
    }
}

#[derive(Default)]
pub struct TurnDetector {
    // `TurnSession` is Send but not Sync.
    loaded: Mutex<Option<LoadedTurn>>,
    /// An unload is pending: it found a run holding the model, so that run
    /// drops it once it lets go of the lock.
    unload_requested: AtomicBool,
}

struct LoadedTurn {
    path: PathBuf,
    session: TurnSession,
}

impl LoadedTurn {
    fn open(path: &Path) -> Result<Self> {
        init_cpu_backends()?;
        let started = Instant::now();
        let model = Model::load_with(
            path,
            &ModelOptions {
                backend: Backend::Cpu,
                device: None,
                ..Default::default()
            },
        )
        .map_err(|e| anyhow::anyhow!("Failed to load smart-turn model: {e}"))?;
        let session = model
            .turn_session_with(&TurnSessionOptions { n_threads: 2 })
            .map_err(|e| anyhow::anyhow!("Model is not an end-of-turn detector: {e}"))?;
        info!(
            "Loaded smart-turn detector {} in {} ms",
            path.file_name().unwrap_or_default().to_string_lossy(),
            started.elapsed().as_millis()
        );
        Ok(Self {
            path: path.to_path_buf(),
            session,
        })
    }
}

impl TurnDetector {
    /// Score whether the speaker finished a semantic turn at the end of `audio`
    /// (16 kHz mono float32 PCM). `TurnSession::run` automatically scores the
    /// trailing `max_audio_ms` (8 s for `smart-turn-v3.2`) when `audio` is longer.
    pub fn detect(
        &self,
        path: &Path,
        audio: &[f32],
        silence_ms: i64,
        parent_cx: Option<&Context>,
    ) -> Result<TurnDecision> {
        let mut span = TurnDetectSpan::start(parent_cx);
        let window_ms = (audio.len() as i64 * 1000) / SAMPLE_RATE as i64;
        let result = self.run(path, audio);
        if self.unload_requested.load(Ordering::SeqCst) {
            self.unload();
        }
        match &result {
            Ok(decision) => {
                span.record(&TurnDetectMetrics {
                    silence_ms,
                    window_ms,
                    complete_prob: decision.prob as f64,
                    complete: decision.ended,
                });
            }
            Err(_) => {
                span.record_error("turn detection failed");
            }
        }
        result
    }

    fn run(&self, path: &Path, audio: &[f32]) -> Result<TurnDecision> {
        let mut guard = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.as_ref().is_some_and(|l| l.path != path) {
            *guard = None;
        }
        let loaded = match &mut *guard {
            Some(loaded) => loaded,
            slot @ None => slot.insert(LoadedTurn::open(path)?),
        };
        let started = Instant::now();
        let res = loaded.session.run(audio, &TurnOptions::default())?;
        Ok(TurnDecision {
            ended: res.ended,
            prob: res.p,
            elapsed: started.elapsed(),
        })
    }

    /// Never blocks callers: if an inference is in flight, marks an unload to
    /// run immediately when the lock is released.
    pub fn unload(&self) {
        self.unload_requested.store(true, Ordering::SeqCst);
        let mut guard = match self.loaded.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if guard.take().is_some() {
            debug!("Unloaded smart-turn detector");
        }
        self.unload_requested.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_paragraph_break_respects_500_to_800_char_window() {
        assert!(!should_insert_paragraph_break(100, true));
        assert!(!should_insert_paragraph_break(499, true));
        assert!(should_insert_paragraph_break(500, true));
        assert!(!should_insert_paragraph_break(500, false));
        assert!(!should_insert_paragraph_break(799, false));
        assert!(should_insert_paragraph_break(800, false));
    }

    #[test]
    fn turn_hysteresis_escalates_threshold_across_repeated_micro_pauses() {
        let mut h = TurnHysteresis::default();
        let make = |ended: bool, prob: f32| TurnDecision {
            ended,
            prob,
            elapsed: Duration::from_millis(35),
        };

        // Non-ending checks must not inflate the pause escalation counter.
        assert!(!h.accept(make(false, 0.20), 250, "今天"));
        assert!(!h.accept(make(false, 0.30), 250, "今天开会"));
        assert!(!h.accept(make(false, 0.40), 250, "今天开会"));
        // 1st ended check still uses base threshold 0.60.
        assert!(!h.accept(make(true, 0.55), 350, "今天开会"));
        // 2nd micro-pause (checks == 1 -> requires >= 0.68): 0.65 rejected!
        assert!(!h.accept(make(true, 0.65), 350, "今天开会"));
        // 3rd micro-pause (checks == 2 -> requires >= 0.76): 0.78 accepted!
        assert!(h.accept(make(true, 0.78), 350, "今天开会。"));

        // Reset restores 1st-pause threshold (0.60), and terminal punctuation
        // prevents false continuation penalties on Latin words like "so.".
        h.reset_segment();
        assert!(h.accept(make(true, 0.62), 350, "I think so."));
    }

    #[test]
    fn turn_hysteresis_penalizes_mid_clause_continuation_markers() {
        let mut h = TurnHysteresis::default();
        let d = TurnDecision {
            ended: true,
            prob: 0.70,
            elapsed: Duration::from_millis(35),
        };
        // Trailing "因为" adds +0.15 -> requires 0.75, so 0.70 does not cut mid-sentence.
        assert!(!h.accept(d, 350, "我觉得这个方案因为"));
        h.reset_segment();
        // Sentence-final Mandarin particles ("了", "的") are NOT penalized.
        assert!(h.accept(d, 350, "已经完成了"));
        h.reset_segment();
        assert!(h.accept(d, 350, "我同意的"));
        h.reset_segment();
        // Long silence (>= 900ms) with clean ending commits easily.
        assert!(h.accept(d, 950, "我觉得这个方案可行。"));
    }
}
