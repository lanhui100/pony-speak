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
/// Upper bound on leading near-silence stripped before Stage 1 scoring. Covers
/// `SmoothedVad`'s 450 ms prefill while ensuring a quiet / low-gain microphone
/// still fills `pcm_buf` and reaches Stage 1 instead of holding previews forever.
const MAX_LEAD_STRIP_SAMPLES: usize = (SAMPLE_RATE * 6) / 10;
/// Margin below `low_threshold` defining the Stage 1 gray zone (widened for 0.7s Stage 1
/// so borderline short clips defer to 2.0s Stage 2 rather than falsely rejecting).
const STAGE1_GRAY_MARGIN: f32 = 0.15;
const STAGE1_MIN_GRAY_FLOOR: f32 = 0.25;
/// Small tolerance below `high_threshold` at Stage 2 (2.0s vs 3.0s post-stop).
const STAGE2_HANDS_FREE_MARGIN: f32 = 0.05;
/// Far-field energy attenuation threshold (dB below personal baseline) at which a
/// Stage 1 gray-zone voiceprint score (`< low_threshold`) is fast-rejected instead
/// of burning 2.0 s of speculative streaming ASR on distant background chatter.
pub const STAGE1_FAR_FIELD_FAST_REJECT_DB: f32 = -10.0;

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
    decide_stage_with_energy(stage, score, sensitivity, is_hands_free, None)
}

/// Stage 3 (L3) energy-fused pre-stream decision.
///
/// When `energy_ratio_db` is available (dB relative to the speaker's personal
/// near-field baseline), a Stage 1 gray-zone score below `low_threshold` that is
/// simultaneously far-field attenuated (`<= STAGE1_FAR_FIELD_FAST_REJECT_DB`)
/// fast-rejects at 0.7 s instead of holding speculative ASR open until 2.0 s.
/// Scores at or above `low_threshold` are never fast-rejected by energy alone.
pub fn decide_stage_with_energy(
    stage: PreStreamCheckStage,
    score: f32,
    sensitivity: VoiceprintSensitivity,
    is_hands_free: bool,
    energy_ratio_db: Option<f32>,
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
            } else if strict_hf
                && score < low
                && energy_ratio_db
                    .filter(|db| db.is_finite())
                    .is_some_and(|db| db <= STAGE1_FAR_FIELD_FAST_REJECT_DB)
            {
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
    pub near_field_baseline_rms: Option<f32>,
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
    pub near_field_baseline_rms: Option<f32>,
    /// Leading-silence samples stripped from this session so far, bounded by
    /// [`MAX_LEAD_STRIP_SAMPLES`] so a low-gain microphone still reaches Stage 1.
    lead_stripped_samples: usize,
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
            near_field_baseline_rms: None,
            lead_stripped_samples: 0,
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
        self.begin_with_baseline(gate_active, worker_id, sensitivity, is_hands_free, None);
    }

    pub fn begin_with_baseline(
        &mut self,
        gate_active: bool,
        worker_id: u64,
        sensitivity: VoiceprintSensitivity,
        is_hands_free: bool,
        near_field_baseline_rms: Option<f32>,
    ) {
        self.session_id = self.session_id.wrapping_add(1);
        self.worker_id = worker_id;
        self.sensitivity = sensitivity;
        self.is_hands_free = is_hands_free;
        self.near_field_baseline_rms =
            near_field_baseline_rms.filter(|v| v.is_finite() && *v > 0.0);
        self.lead_stripped_samples = 0;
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
        self.lead_stripped_samples = 0;
        self.pcm_buf.clear();
        self.pending_text = None;
    }

    /// Reset to `Open` (used on `finalize_live` after recording stops).
    pub fn reset_open(&mut self) {
        self.session_id = self.session_id.wrapping_add(1);
        self.state = PreviewGateState::Open;
        self.stage = PreStreamStage::Done;
        self.lead_stripped_samples = 0;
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
    /// Stage 2 threshold is reached. Leading near-silence sub-frames (including
    /// `SmoothedVad` 450 ms prefill silence inside the onset burst) are stripped
    /// so Stage 1 scores actual active speech and computes accurate energy stats.
    pub fn push_audio(&mut self, frame: &[f32]) -> Option<PreStreamCheckJob> {
        if self.state != PreviewGateState::Pending || frame.is_empty() {
            return None;
        }
        let mut active_slice = frame;
        if self.pcm_buf.is_empty() && self.lead_stripped_samples < MAX_LEAD_STRIP_SAMPLES {
            const LEAD_SCAN_CHUNK: usize = 512;
            const LEAD_ACTIVE_RMS: f32 = 0.005;
            let mut offset = 0usize;
            while offset < frame.len() {
                let end = (offset + LEAD_SCAN_CHUNK).min(frame.len());
                let sub = &frame[offset..end];
                let sum_sq: f64 = sub
                    .iter()
                    .map(|&raw| {
                        let s = if raw.is_finite() { raw as f64 } else { 0.0 };
                        s * s
                    })
                    .sum();
                let rms = (sum_sq / sub.len() as f64).sqrt() as f32;
                if rms >= LEAD_ACTIVE_RMS {
                    break;
                }
                offset = end;
            }
            if offset >= frame.len() {
                // Whole frame was below the activity floor: spend it from the
                // bounded lead budget instead of dropping it forever, so a quiet
                // microphone eventually fills `pcm_buf` and reaches Stage 1.
                self.lead_stripped_samples = self.lead_stripped_samples.saturating_add(frame.len());
                return None;
            }
            self.lead_stripped_samples = self.lead_stripped_samples.saturating_add(offset);
            active_slice = &frame[offset..];
        }
        if self.pcm_buf.len() < PRE_STREAM_STAGE2_SAMPLES {
            let remaining = PRE_STREAM_STAGE2_SAMPLES - self.pcm_buf.len();
            let take = active_slice.len().min(remaining);
            self.pcm_buf.extend_from_slice(&active_slice[..take]);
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
                    near_field_baseline_rms: self.near_field_baseline_rms,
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
                    near_field_baseline_rms: self.near_field_baseline_rms,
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
        self.apply_score_with_energy(session_id, stage, score, None)
    }

    /// Apply a completed background verification score together with an optional
    /// near-field energy ratio (in dB vs personal baseline) for L3 fusion.
    pub fn apply_score_with_energy(
        &mut self,
        session_id: u64,
        stage: PreStreamCheckStage,
        score: f32,
        energy_ratio_db: Option<f32>,
    ) -> ApplyScoreAction {
        let expected_stage = match stage {
            PreStreamCheckStage::Stage1 => PreStreamStage::CheckingStage1,
            PreStreamCheckStage::Stage2 => PreStreamStage::CheckingStage2,
        };
        if self.session_id != session_id
            || self.state != PreviewGateState::Pending
            || self.stage != expected_stage
        {
            return ApplyScoreAction::Ignore;
        }
        match decide_stage_with_energy(
            stage,
            score,
            self.sensitivity,
            self.is_hands_free,
            energy_ratio_db,
        ) {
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
                        near_field_baseline_rms: self.near_field_baseline_rms,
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

    #[test]
    fn stage1_gray_zone_fast_rejects_when_strongly_far_field_attenuated() {
        // Balanced: low = 0.48, gray_floor = 0.33.
        // Score 0.40 is in the gray zone below low_threshold:
        // - Without energy cue -> ContinueToStage2
        // - With -11 dB far-field energy -> fast Reject at Stage 1
        // - Score 0.50 (>= low_threshold) with -12 dB -> still ContinueToStage2 (protects soft near-field user)
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.40,
                VoiceprintSensitivity::Balanced,
                true,
                None
            ),
            StageDecision::ContinueToStage2
        );
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.40,
                VoiceprintSensitivity::Balanced,
                true,
                Some(-11.0)
            ),
            StageDecision::Reject
        );
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.50,
                VoiceprintSensitivity::Balanced,
                true,
                Some(-12.0)
            ),
            StageDecision::ContinueToStage2
        );
    }

    #[test]
    fn stage1_energy_fusion_respects_ptt_relaxed_stage2_and_non_finite_values() {
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.40,
                VoiceprintSensitivity::Balanced,
                false,
                Some(-12.0)
            ),
            StageDecision::ContinueToStage2
        );
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.35,
                VoiceprintSensitivity::Relaxed,
                true,
                Some(-12.0)
            ),
            StageDecision::ContinueToStage2
        );
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            assert_eq!(
                decide_stage_with_energy(
                    PreStreamCheckStage::Stage1,
                    0.40,
                    VoiceprintSensitivity::Balanced,
                    true,
                    Some(bad)
                ),
                StageDecision::ContinueToStage2
            );
        }
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage1,
                0.40,
                VoiceprintSensitivity::Balanced,
                true,
                Some(STAGE1_FAR_FIELD_FAST_REJECT_DB)
            ),
            StageDecision::Reject
        );
        // Stage 2 never applies Stage 1 energy fast-reject (score 0.40 < low 0.48 rejects via Stage 2 rules,
        // while score 0.55 in Relaxed/PTT still approves even with negative energy_ratio_db).
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage2,
                0.55,
                VoiceprintSensitivity::Relaxed,
                true,
                Some(-14.0)
            ),
            StageDecision::Approve
        );
        assert_eq!(
            decide_stage_with_energy(
                PreStreamCheckStage::Stage2,
                0.55,
                VoiceprintSensitivity::Balanced,
                false,
                Some(-14.0)
            ),
            StageDecision::Approve
        );

        // Realistic SmoothedVad onset burst: 14 silent prefill frames (7,168 samples) +
        // 2 far-field speech frames (1,024 samples, RMS 0.018), followed by more far-field
        // speech frames. Leading prefill silence must be stripped so Stage 1 computes
        // accurate near-field energy ratio (~-13 dB vs 0.08 baseline) and fast-rejects.
        let mut session = StreamGateSession::default();
        session.begin_with_baseline(true, 99, VoiceprintSensitivity::Balanced, true, Some(0.08));
        let mut onset_burst = vec![0.0_f32; 14 * 512];
        for i in 0..(2 * 512) {
            let t = i as f32 / 16_000.0;
            onset_burst.push(0.018 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        assert!(session.push_audio(&onset_burst).is_none());
        let mut job = None;
        for chunk_idx in 0..25 {
            let mut frame = Vec::with_capacity(512);
            for i in 0..512 {
                let t = (chunk_idx * 512 + i) as f32 / 16_000.0;
                frame.push(0.018 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
            }
            if let Some(j) = session.push_audio(&frame) {
                job = Some(j);
                break;
            }
        }
        let job = job.expect("Stage 1 job should fire after enough active speech");
        assert_eq!(job.near_field_baseline_rms, Some(0.08));
        let ratio_db = crate::audio_toolkit::CaptureRmsStats::stage1_energy_ratio_db(
            &job.pcm,
            512,
            job.near_field_baseline_rms.unwrap(),
        )
        .expect("Stage 1 energy ratio must be computed even after SmoothedVad prefill");
        assert!(
            ratio_db <= STAGE1_FAR_FIELD_FAST_REJECT_DB,
            "expected far-field ratio <= -10 dB, got {ratio_db:.2} dB"
        );
        assert!(matches!(
            session.apply_score_with_energy(job.session_id, job.stage, 0.40, Some(ratio_db)),
            ApplyScoreAction::Rejected { worker_id: 99 }
        ));
        assert_eq!(session.state, PreviewGateState::Rejected);

        // Weak far-field speech in (0.005, 0.008) RMS still produces a valid Stage 1 energy ratio.
        let weak_far_field: Vec<f32> = (0..PRE_STREAM_STAGE1_SAMPLES)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.007 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect();
        let weak_db = crate::audio_toolkit::CaptureRmsStats::stage1_energy_ratio_db(
            &weak_far_field,
            512,
            0.055,
        )
        .expect("weak far-field speech (0.007 RMS) should yield valid Stage 1 energy ratio");
        assert!(weak_db < -15.0, "expected < -15 dB, got {weak_db:.2} dB");
    }

    #[test]
    fn low_gain_audio_still_reaches_stage1_after_bounded_lead_strip() {
        let mut gate = StreamGateSession::default();
        gate.begin(true, 12, VoiceprintSensitivity::Balanced, false);
        // Sub-threshold frame (RMS 0.001 < 0.005): only the bounded lead budget
        // may be stripped; afterwards the buffer must fill and fire Stage 1.
        let quiet = vec![0.001_f32; 512];
        let mut job = None;
        for _ in 0..200 {
            if let Some(found) = gate.push_audio(&quiet) {
                job = Some(found);
                break;
            }
        }
        let job = job.expect("quiet low-gain audio must still reach Stage 1");
        assert_eq!(job.stage, PreStreamCheckStage::Stage1);
    }
}
