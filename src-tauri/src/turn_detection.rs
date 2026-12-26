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
}
