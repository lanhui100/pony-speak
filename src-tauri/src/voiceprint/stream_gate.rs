//! Two-stage progressive pre-stream voiceprint preview gate.
//!
//! Runs in parallel with speculative streaming ASR:
//! - While `Pending`, ASR decodes in the background for zero added latency on
//!   valid user speech, but overlay preview text is held back (`pending_text`).
//! - Stage 1 (~0.7 s of active speech, staggered ahead of 1.0 s first preview):
//!   - In Hands-Free (`Balanced`/`Strict`): `score >= high_threshold` -> `Open`
//!     immediately; `score < gray_floor` (`(low - 0.15).max(0.25)`) -> `Rejected`
//!     immediately; gray zone (`gray_floor <= score < high`) -> `ContinueToStage2`.
//!   - In PTT or `Relaxed`: `score >= low_threshold` -> `Open` immediately;
//!     `score < gray_floor` -> `Rejected`; gray zone -> `ContinueToStage2`.
//! - Stage 2 (~2.0 s of active speech):
//!   - In Hands-Free (`Balanced`/`Strict`): `score >= (high - 0.05).max(low)` -> `Open`,
//!     else `Rejected`.
//!   - In PTT or `Relaxed`: `score >= low_threshold` -> `Open`, else `Rejected`.

use super::gate::VoiceprintSensitivity;

const SAMPLE_RATE: usize = 16_000;
/// Stage 1 trigger length: 0.7 s of 16 kHz speech (~92 ms WeSpeaker inference).
/// Staggered ahead of `FIRST_PREVIEW_SAMPLES` (1.0 s) so WeSpeaker ONNX inference
/// finishes before first ASR preview decode begins, avoiding CPU contention on TTFP.
pub const PRE_STREAM_STAGE1_SAMPLES: usize = (SAMPLE_RATE * 7) / 10;
/// Stage 2 trigger length: 2.0 s of 16 kHz speech for gray-zone confirmation.
pub const PRE_STREAM_STAGE2_SAMPLES: usize = SAMPLE_RATE * 2;
/// Margin below `low_threshold` defining the Stage 1 gray zone (widened for 0.7s Stage 1
/// so borderline short clips defer to 2.0s Stage 2 rather than falsely rejecting).
const STAGE1_GRAY_MARGIN: f32 = 0.15;
const STAGE1_MIN_GRAY_FLOOR: f32 = 0.25;
/// Small tolerance below `high_threshold` at Stage 2 (2.0s vs 3.0s post-stop).
const STAGE2_HANDS_FREE_MARGIN: f32 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewGateState {
    /// Preview text is emitted immediately.
    Open,
    /// Speculative ASR is running, but preview text is held until verified.
    Pending,
    /// Speaker verification rejected this stream; suppress all preview text.
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreStreamStage {
    WaitingStage1,
    CheckingStage1,
    WaitingStage2,
    CheckingStage2,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreStreamCheckStage {
    Stage1,
    Stage2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageDecision {
    Approve,
    ContinueToStage2,
    Reject,
}

/// Evaluate a pre-stream similarity score using two-stage progressive thresholds
/// aligned with the post-stop Hands-Free / PTT gating rules.
pub fn decide_stage(
    stage: PreStreamCheckStage,
    score: f32,
    sensitivity: VoiceprintSensitivity,
    is_hands_free: bool,
) -> StageDecision {
    if !score.is_finite() {
        return StageDecision::Approve;
    }
    let (high, low) = sensitivity.thresholds();
    let strict_hf = is_hands_free && sensitivity != VoiceprintSensitivity::Relaxed;
    match stage {
        PreStreamCheckStage::Stage1 => {
            let approve_threshold = if strict_hf { high } else { low };
            let gray_floor = (low - STAGE1_GRAY_MARGIN).max(STAGE1_MIN_GRAY_FLOOR);
            if score >= approve_threshold {
                StageDecision::Approve
            } else if score < gray_floor {
                StageDecision::Reject
            } else {
                StageDecision::ContinueToStage2
            }
        }
        PreStreamCheckStage::Stage2 => {
            let approve_threshold = if strict_hf {
                (high - STAGE2_HANDS_FREE_MARGIN).max(low)
            } else {
                low
            };
            if score >= approve_threshold {
                StageDecision::Approve
            } else {
                StageDecision::Reject
            }
        }
    }
}

/// Action returned by `StreamGateSession::push_audio`.
#[derive(Debug)]
pub struct PreStreamCheckJob {
    pub session_id: u64,
    pub worker_id: u64,
    pub stage: PreStreamCheckStage,
    pub sensitivity: VoiceprintSensitivity,
    pub is_hands_free: bool,
    pub pcm: Vec<f32>,
}

/// Action returned by `StreamGateSession::apply_score`.
#[derive(Debug)]
pub enum ApplyScoreAction {
    /// Stale session or already resolved; ignore.
    Ignore,
    /// Approved: flush the latest held `(committed, tentative)` preview if any.
    Approved(Option<(String, String)>),
    /// Gray zone at Stage 1, and Stage 2 buffer is already full — run Stage 2 now.
    RunStage2Now(PreStreamCheckJob),
    /// Gray zone at Stage 1 — wait for more audio to reach Stage 2.
    WaitForStage2,
    /// Rejected: caller should cancel background streaming ASR for `worker_id`.
    Rejected { worker_id: u64 },
}

#[derive(Debug)]
pub struct StreamGateSession {
    pub session_id: u64,
    pub worker_id: u64,
    pub state: PreviewGateState,
    pub stage: PreStreamStage,
    pub sensitivity: VoiceprintSensitivity,
    pub is_hands_free: bool,
    pcm_buf: Vec<f32>,
    pending_text: Option<(String, String)>,
}

impl Default for StreamGateSession {
    fn default() -> Self {
        Self {
            session_id: 0,
            worker_id: 0,
            state: PreviewGateState::Open,
            stage: PreStreamStage::Done,
            sensitivity: VoiceprintSensitivity::Balanced,
            is_hands_free: false,
            pcm_buf: Vec::new(),
            pending_text: None,
        }
    }
}

impl StreamGateSession {
    /// Start a new streaming session. When `gate_active` is false, previews are
    /// immediately `Open` with zero buffering.
    pub fn begin(
        &mut self,
        gate_active: bool,
        worker_id: u64,
        sensitivity: VoiceprintSensitivity,
        is_hands_free: bool,
    ) {
        self.session_id = self.session_id.wrapping_add(1);
        self.worker_id = worker_id;
        self.sensitivity = sensitivity;
        self.is_hands_free = is_hands_free;
        self.pcm_buf.clear();
        self.pending_text = None;
        if gate_active {
            // Pre-allocate off the real-time audio capture thread.
            if self.pcm_buf.capacity() < PRE_STREAM_STAGE2_SAMPLES {
                self.pcm_buf
                    .reserve(PRE_STREAM_STAGE2_SAMPLES - self.pcm_buf.capacity());
            }
            self.state = PreviewGateState::Pending;
            self.stage = PreStreamStage::WaitingStage1;
        } else {
            self.state = PreviewGateState::Open;
            self.stage = PreStreamStage::Done;
        }
    }

    /// Close the gate as `Rejected` (sticky until the next `begin` or `reset`)
    /// so any trailing decode from a dying worker cannot flash preview text.
    pub fn cancel(&mut self) {
        self.session_id = self.session_id.wrapping_add(1);
        self.state = PreviewGateState::Rejected;
        self.stage = PreStreamStage::Done;
        self.pcm_buf.clear();
        self.pending_text = None;
    }

    /// Reset to `Open` (used on `finalize_live` after recording stops).
    pub fn reset_open(&mut self) {
        self.session_id = self.session_id.wrapping_add(1);
        self.state = PreviewGateState::Open;
        self.stage = PreStreamStage::Done;
        self.pcm_buf.clear();
        self.pending_text = None;
    }

    /// Intercept a preview text update. Returns `true` if the caller should
    /// emit immediately; returns `false` if held (`Pending`) or suppressed (`Rejected`).
    pub fn intercept_preview(&mut self, committed: &str, tentative: &str) -> bool {
        match self.state {
            PreviewGateState::Open => true,
            PreviewGateState::Pending => {
                self.pending_text = Some((committed.to_string(), tentative.to_string()));
                false
            }
            PreviewGateState::Rejected => false,
        }
    }

    /// Append live 16 kHz speech samples and return a check job when Stage 1 or
    /// Stage 2 threshold is reached. Leading near-silence frames are skipped so
    /// Stage 1 always scores actual active audio even when VAD is disabled.
    pub fn push_audio(&mut self, frame: &[f32]) -> Option<PreStreamCheckJob> {
        if self.state != PreviewGateState::Pending || frame.is_empty() {
            return None;
        }
        if self.pcm_buf.is_empty() {
            let sum_sq: f64 = frame
                .iter()
                .map(|&raw| {
                    let s = if raw.is_finite() { raw as f64 } else { 0.0 };
                    s * s
                })
                .sum();
            let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
            if rms < 0.005 {
                return None;
            }
        }
        if self.pcm_buf.len() < PRE_STREAM_STAGE2_SAMPLES {
            let remaining = PRE_STREAM_STAGE2_SAMPLES - self.pcm_buf.len();
            let take = frame.len().min(remaining);
            self.pcm_buf.extend_from_slice(&frame[..take]);
        }

        match self.stage {
            PreStreamStage::WaitingStage1 if self.pcm_buf.len() >= PRE_STREAM_STAGE1_SAMPLES => {
                self.stage = PreStreamStage::CheckingStage1;
                Some(PreStreamCheckJob {
                    session_id: self.session_id,
                    worker_id: self.worker_id,
                    stage: PreStreamCheckStage::Stage1,
                    sensitivity: self.sensitivity,
                    is_hands_free: self.is_hands_free,
                    pcm: self.pcm_buf.clone(),
                })
            }
            PreStreamStage::WaitingStage2 if self.pcm_buf.len() >= PRE_STREAM_STAGE2_SAMPLES => {
                self.stage = PreStreamStage::CheckingStage2;
                Some(PreStreamCheckJob {
                    session_id: self.session_id,
                    worker_id: self.worker_id,
                    stage: PreStreamCheckStage::Stage2,
                    sensitivity: self.sensitivity,
                    is_hands_free: self.is_hands_free,
                    pcm: self.pcm_buf.clone(),
                })
            }
            _ => None,
        }
    }

    /// Apply a completed background verification score for `session_id`.
    pub fn apply_score(
        &mut self,
        session_id: u64,
        stage: PreStreamCheckStage,
        score: f32,
    ) -> ApplyScoreAction {
        if self.session_id != session_id || self.state != PreviewGateState::Pending {
            return ApplyScoreAction::Ignore;
        }
        match decide_stage(stage, score, self.sensitivity, self.is_hands_free) {
            StageDecision::Approve => {
                self.state = PreviewGateState::Open;
                self.stage = PreStreamStage::Done;
                self.pcm_buf.clear();
                ApplyScoreAction::Approved(self.pending_text.take())
            }
            StageDecision::ContinueToStage2 => {
                if self.pcm_buf.len() >= PRE_STREAM_STAGE2_SAMPLES {
                    self.stage = PreStreamStage::CheckingStage2;
                    ApplyScoreAction::RunStage2Now(PreStreamCheckJob {
                        session_id: self.session_id,
                        worker_id: self.worker_id,
                        stage: PreStreamCheckStage::Stage2,
                        sensitivity: self.sensitivity,
                        is_hands_free: self.is_hands_free,
                        pcm: self.pcm_buf.clone(),
                    })
                } else {
                    self.stage = PreStreamStage::WaitingStage2;
                    ApplyScoreAction::WaitForStage2
                }
            }
            StageDecision::Reject => {
                let worker_id = self.worker_id;
                self.session_id = self.session_id.wrapping_add(1);
                self.state = PreviewGateState::Rejected;
                self.stage = PreStreamStage::Done;
                self.pcm_buf.clear();
                self.pending_text = None;
                ApplyScoreAction::Rejected { worker_id }
            }
        }
    }

    /// Fail open on transient model/inference errors so dictation is never blocked.
    pub fn fail_open(&mut self, session_id: u64) -> Option<Option<(String, String)>> {
        if self.session_id != session_id || self.state != PreviewGateState::Pending {
            return None;
        }
        self.state = PreviewGateState::Open;
        self.stage = PreStreamStage::Done;
        self.pcm_buf.clear();
        Some(self.pending_text.take())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage1_approves_flushes_pending_preview() {
        let mut gate = StreamGateSession::default();
        gate.begin(true, 42, VoiceprintSensitivity::Balanced, true);
        assert!(!gate.intercept_preview("hello", "world"));

        let half = vec![0.1_f32; PRE_STREAM_STAGE1_SAMPLES / 2];
        assert!(gate.push_audio(&half).is_none());
        let job = gate.push_audio(&half).expect("Stage 1 should fire at 0.7s");
        assert_eq!(job.stage, PreStreamCheckStage::Stage1);
        assert_eq!(job.worker_id, 42);

        match gate.apply_score(job.session_id, job.stage, 0.70) {
            ApplyScoreAction::Approved(Some((c, t))) => {
                assert_eq!(c, "hello");
                assert_eq!(t, "world");
            }
            other => panic!("expected Approved with pending text, got {other:?}"),
        }
        assert!(gate.intercept_preview("next", ""));
    }

    #[test]
    fn stage1_clear_reject_suppresses_preview_and_returns_worker_id() {
        let mut gate = StreamGateSession::default();
        gate.begin(true, 7, VoiceprintSensitivity::Balanced, true);
        assert!(!gate.intercept_preview("noise", ""));

        let clip = vec![0.1_f32; PRE_STREAM_STAGE1_SAMPLES];
        let job = gate.push_audio(&clip).unwrap();
        assert!(matches!(
            gate.apply_score(job.session_id, job.stage, 0.20),
            ApplyScoreAction::Rejected { worker_id: 7 }
        ));
        assert_eq!(gate.state, PreviewGateState::Rejected);
        assert!(!gate.intercept_preview("late trailing text", ""));
    }

    #[test]
    fn hands_free_borderline_score_waits_for_stage2_instead_of_flashing() {
        let mut gate = StreamGateSession::default();
        // Balanced Hands-Free: high=0.65, low=0.48, gray_floor=0.33, stage2_approve=0.60
        gate.begin(true, 9, VoiceprintSensitivity::Balanced, true);
        let one_sec = vec![0.1_f32; PRE_STREAM_STAGE1_SAMPLES];
        let job1 = gate.push_audio(&one_sec).unwrap();
        // 0.52 is >= low (0.48) but < high (0.65): must wait for Stage 2 in Hands-Free!
        assert!(matches!(
            gate.apply_score(job1.session_id, job1.stage, 0.52),
            ApplyScoreAction::WaitForStage2
        ));
        assert_eq!(gate.state, PreviewGateState::Pending);

        let stage2_remainder = vec![0.1_f32; PRE_STREAM_STAGE2_SAMPLES - PRE_STREAM_STAGE1_SAMPLES];
        let job2 = gate.push_audio(&stage2_remainder).unwrap();
        assert_eq!(job2.stage, PreStreamCheckStage::Stage2);
        // 0.55 < 0.60 at Stage 2 -> Rejected cleanly without ever flashing preview!
        assert!(matches!(
            gate.apply_score(job2.session_id, job2.stage, 0.55),
            ApplyScoreAction::Rejected { worker_id: 9 }
        ));
    }

    #[test]
    fn stage1_gray_zone_runs_stage2_immediately_if_buffer_already_full() {
        let mut gate = StreamGateSession::default();
        gate.begin(true, 11, VoiceprintSensitivity::Balanced, false);
        let one_sec = vec![0.1_f32; PRE_STREAM_STAGE1_SAMPLES];
        let job1 = gate.push_audio(&one_sec).unwrap();
        // While Stage 1 is in flight, enough audio arrives to reach Stage 2.
        let stage2_remainder = vec![0.1_f32; PRE_STREAM_STAGE2_SAMPLES - PRE_STREAM_STAGE1_SAMPLES];
        assert!(gate.push_audio(&stage2_remainder).is_none());

        match gate.apply_score(job1.session_id, job1.stage, 0.42) {
            ApplyScoreAction::RunStage2Now(job2) => {
                assert_eq!(job2.stage, PreStreamCheckStage::Stage2);
                assert_eq!(job2.pcm.len(), PRE_STREAM_STAGE2_SAMPLES);
            }
            other => panic!("expected RunStage2Now, got {other:?}"),
        }
    }

    #[test]
    fn stale_session_score_and_nan_are_handled_safely() {
        let mut gate = StreamGateSession::default();
        gate.begin(true, 1, VoiceprintSensitivity::Balanced, true);
        let one_sec = vec![0.1_f32; PRE_STREAM_STAGE1_SAMPLES];
        let job1 = gate.push_audio(&one_sec).unwrap();

        // New utterance starts before old check returns.
        gate.begin(true, 2, VoiceprintSensitivity::Balanced, true);
        assert!(matches!(
            gate.apply_score(job1.session_id, job1.stage, 0.10),
            ApplyScoreAction::Ignore
        ));
        assert_eq!(gate.state, PreviewGateState::Pending);

        // NaN fails open instead of rejecting.
        assert_eq!(
            decide_stage(
                PreStreamCheckStage::Stage1,
                f32::NAN,
                VoiceprintSensitivity::Strict,
                true
            ),
            StageDecision::Approve
        );
    }
}
