//! Dual-threshold voiceprint gating, speaker-lock hysteresis window,
//! O(1) energy-focused cropping, and long-utterance segment filtering.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use specta::Type;

use super::embedder::SpeakerEmbedder;
use super::profile::VoiceprintProfile;

const SAMPLE_RATE: usize = 16_000;
/// Maximum audio window (3.0 s) fed to single-utterance embedding extraction so
/// verification latency stays strictly O(1) even on long monologues.
pub const MAX_SINGLE_VERIFY_SAMPLES: usize = SAMPLE_RATE * 3;
/// Minimum utterance length (0.9 s) for full standalone voiceprint verification.
pub const MIN_FULL_VERIFY_SAMPLES: usize = (SAMPLE_RATE * 9) / 10;
/// Absolute minimum length (0.5 s) where an embedding can still be extracted.
pub const MIN_SCOREABLE_SAMPLES: usize = SAMPLE_RATE / 2;
/// Speaker-lock window after a confirmed target-speaker utterance. Short
/// follow-ups (e.g. "OK", "是的") inside this window inherit confirmation.
pub const SPEAKER_LOCK_DURATION: Duration = Duration::from_millis(4_500);

/// Minimum utterance length (4.5 s) before sliding-window segment filtering activates.
pub const SEGMENT_FILTER_MIN_SAMPLES: usize = (SAMPLE_RATE * 9) / 2;
/// Sliding window length (2.0 s) for multi-speaker segment filtering.
const SEGMENT_WINDOW_SAMPLES: usize = SAMPLE_RATE * 2;
/// Sliding window hop (1.0 s).
const SEGMENT_HOP_SAMPLES: usize = SAMPLE_RATE;
/// Minimum RMS energy for a segment window to be considered active speech.
const SEGMENT_ACTIVE_RMS: f32 = 0.005;
/// Minimum utterance length (2.0 s) where energy-valley bimodal splitting can
/// isolate concatenated far-field + near-field speech shorter than 4.5 s.
pub const BIMODAL_SPLIT_MIN_SAMPLES: usize = SAMPLE_RATE * 2;
/// Minimum length (0.75 s) of each half produced by an energy-valley split so
/// both halves remain reliably scoreable by the speaker embedder.
const MIN_BIMODAL_SEGMENT_SAMPLES: usize = (SAMPLE_RATE * 3) / 4;
/// Minimum linear RMS contrast (2.5x ~= 8.0 dB) between the louder and quieter
/// halves required to trigger bimodal energy-valley splitting.
const BIMODAL_ENERGY_CONTRAST_RATIO: f32 = 2.5;

/// Where voiceprint gating applies.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceprintScope {
    /// Only gate Hands-Free dictation sessions (default; avoids PTT friction).
    #[default]
    HandsFreeOnly,
    /// Gate both Hands-Free and Push-to-Talk / Toggle sessions.
    Always,
}

/// Sensitivity preset mapping directly to `(high_threshold, low_threshold)`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceprintSensitivity {
    Relaxed,
    #[default]
    Balanced,
    Strict,
}

impl VoiceprintSensitivity {
    /// Returns `(high_threshold, low_threshold)` for dual-threshold gating.
    pub fn thresholds(self) -> (f32, f32) {
        match self {
            Self::Relaxed => (0.55, 0.38),
            Self::Balanced => (0.65, 0.48),
            Self::Strict => (0.74, 0.58),
        }
    }
}

/// Decision label for telemetry and UI test feedback.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceprintDecisionKind {
    Accept,
    AcceptLockedShort,
    AcceptBorderlinePtt,
    AcceptFiltered,
    Reject,
    Skipped,
}

/// Full outcome of running the voiceprint gate on one dictation recording.
#[derive(Debug, Clone)]
pub struct VoiceprintOutcome {
    pub decision: VoiceprintDecisionKind,
    pub score: f32,
    pub high_threshold: f32,
    pub low_threshold: f32,
    pub audio_ms: u32,
    pub infer_ms: u32,
    pub locked_window_used: bool,
    pub segments_kept: u32,
    pub segments_dropped: u32,
    /// Populated only when `decision == VoiceprintDecisionKind::AcceptFiltered`.
    pub filtered_pcm: Option<Vec<f32>>,
}

impl VoiceprintOutcome {
    pub fn is_accepted(&self) -> bool {
        !matches!(self.decision, VoiceprintDecisionKind::Reject)
    }

    pub fn skipped(audio_len: usize) -> Self {
        Self {
            decision: VoiceprintDecisionKind::Skipped,
            score: 0.0,
            high_threshold: 0.0,
            low_threshold: 0.0,
            audio_ms: ((audio_len as u64 * 1000) / SAMPLE_RATE as u64) as u32,
            infer_ms: 0,
            locked_window_used: false,
            segments_kept: 0,
            segments_dropped: 0,
            filtered_pcm: None,
        }
    }
}

/// Tracks the recent target-speaker confirmation timestamp for hysteresis.
#[derive(Default, Debug)]
pub struct SpeakerLockState {
    last_confirmed_at: Option<Instant>,
}

impl SpeakerLockState {
    pub fn is_locked(&self, now: Instant) -> bool {
        self.last_confirmed_at
            .map(|ts| now.saturating_duration_since(ts) <= SPEAKER_LOCK_DURATION)
            .unwrap_or(false)
    }

    pub fn mark_confirmed(&mut self, now: Instant) {
        self.last_confirmed_at = Some(now);
    }

    pub fn clear(&mut self) {
        self.last_confirmed_at = None;
    }
}

/// Select the highest-energy contiguous window of at most `max_len` samples.
/// Uses a prefix-sum of squared samples for exact O(N) selection.
pub fn select_highest_energy_window(pcm: &[f32], max_len: usize) -> &[f32] {
    if pcm.len() <= max_len || max_len == 0 {
        return pcm;
    }
    let step = SAMPLE_RATE / 10; // 100 ms stride
    let mut prefix = Vec::with_capacity(pcm.len() + 1);
    prefix.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &raw in pcm {
        let s = if raw.is_finite() { raw as f64 } else { 0.0 };
        acc += s * s;
        prefix.push(acc);
    }

    let mut best_start = 0usize;
    let mut best_energy = -1.0_f64;
    let last_start = pcm.len() - max_len;
    let mut start = 0usize;
    loop {
        let energy = prefix[start + max_len] - prefix[start];
        if energy > best_energy {
            best_energy = energy;
            best_start = start;
        }
        if start >= last_start {
            break;
        }
        start = (start + step).min(last_start);
    }
    &pcm[best_start..best_start + max_len]
}

fn slice_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm
        .iter()
        .map(|&raw| {
            let s = if raw.is_finite() { raw as f64 } else { 0.0 };
            s * s
        })
        .sum();
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

/// Detect whether a 2.0–4.5 s utterance exhibits a clear bimodal energy split
/// (e.g. distant colleague speaking followed by or preceded by the near-field
/// user) and return the sample index of the optimal energy boundary together
/// with whether a genuine pause valley sits there. Callers must require the
/// valley before truncating: one speaker getting louder without a pause has
/// energy contrast but must never lose half an utterance.
///
/// Returns `None` for uniform-energy monologues so single-speaker utterances
/// incur zero extra embedding inference.
pub fn find_bimodal_energy_split(pcm_16k: &[f32]) -> Option<(usize, bool)> {
    if pcm_16k.len() < BIMODAL_SPLIT_MIN_SAMPLES || pcm_16k.len() >= SEGMENT_FILTER_MIN_SAMPLES {
        return None;
    }

    let step = SAMPLE_RATE / 10; // 100 ms frames
    let min_frames = MIN_BIMODAL_SEGMENT_SAMPLES.div_ceil(step); // 8 frames (12,800 >= 12,000 samples)
    let frame_count = pcm_16k.len() / step;
    let max_split = pcm_16k.len().saturating_sub(MIN_BIMODAL_SEGMENT_SAMPLES) / step;
    if frame_count < min_frames * 2 || min_frames > max_split {
        return None;
    }

    // Compute 85 Hz HPF-filtered 100 ms frame RMS profile.
    let mut hpf = crate::audio_toolkit::audio::HighPassFilter2ndOrder::speech_default();
    let mut frame_rms = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let start = i * step;
        let end = (start + step).min(pcm_16k.len());
        frame_rms.push(hpf.frame_rms(&pcm_16k[start..end]));
    }

    // Prefix sums of active frame RMS and active frame count so each candidate
    // split evaluates in O(1).
    let mut active_sum = Vec::with_capacity(frame_count + 1);
    let mut active_cnt = Vec::with_capacity(frame_count + 1);
    active_sum.push(0.0_f64);
    active_cnt.push(0_usize);
    for &r in &frame_rms {
        let is_active = r >= SEGMENT_ACTIVE_RMS;
        active_sum.push(
            active_sum.last().copied().unwrap_or(0.0) + if is_active { r as f64 } else { 0.0 },
        );
        active_cnt.push(active_cnt.last().copied().unwrap_or(0) + usize::from(is_active));
    }

    let mut best_split_frame: Option<usize> = None;
    let mut best_ratio = 0.0_f32;
    let mut best_lo_mean = 0.0_f32;
    // Match `MIN_SCOREABLE_SAMPLES` (500 ms) so neither half is scored on an
    // unreliable sub-500 ms syllable surrounded by silence.
    let min_active_per_side = 5usize; // >= 500 ms of active speech on each side

    for split in min_frames..=max_split {
        let left_cnt = active_cnt[split];
        let right_cnt = active_cnt[frame_count] - left_cnt;
        if left_cnt < min_active_per_side || right_cnt < min_active_per_side {
            continue;
        }
        let left_mean = (active_sum[split] / left_cnt as f64) as f32;
        let right_mean = ((active_sum[frame_count] - active_sum[split]) / right_cnt as f64) as f32;
        let (hi, lo) = if left_mean >= right_mean {
            (left_mean, right_mean)
        } else {
            (right_mean, left_mean)
        };
        if lo <= 1e-6 {
            continue;
        }
        let ratio = hi / lo;
        if ratio >= BIMODAL_ENERGY_CONTRAST_RATIO && ratio > best_ratio {
            best_ratio = ratio;
            best_lo_mean = lo;
            best_split_frame = Some(split);
        }
    }

    let raw_split = best_split_frame?;
    // Nudge the split into a genuine inter-speaker pause valley (< 60% of the
    // weaker side's mean RMS) within ±200 ms (2 frames), preserving the minimum
    // segment length on both sides. When no such valley exists the strongest
    // frame in that window is still used as the cut point, but `valley_found`
    // stays false so callers fall back to whole-utterance verification instead of
    // truncating continuous (single-speaker) speech.
    let lo_bound = raw_split.saturating_sub(2).max(min_frames);
    let hi_bound = (raw_split + 2).min(max_split);
    let valley_threshold = best_lo_mean * 0.6;
    let mut valley_frame = raw_split;
    let mut valley_rms = f32::INFINITY;
    for f in lo_bound..=hi_bound {
        let r = frame_rms[f.min(frame_count - 1)];
        if r < valley_rms {
            valley_rms = r;
            valley_frame = f;
        }
    }
    let valley_found = valley_rms < valley_threshold;

    let sample_idx = valley_frame * step;
    if sample_idx >= MIN_BIMODAL_SEGMENT_SAMPLES
        && pcm_16k.len().saturating_sub(sample_idx) >= MIN_BIMODAL_SEGMENT_SAMPLES
    {
        Some((sample_idx, valley_found))
    } else {
        None
    }
}

/// Evaluate an utterance against the enrolled profile with dual-threshold gating,
/// speaker-lock hysteresis, and optional long-recording segment filtering.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_utterance(
    embedder: &mut dyn SpeakerEmbedder,
    profile: &VoiceprintProfile,
    lock_state: &mut SpeakerLockState,
    pcm_16k: &[f32],
    sensitivity: VoiceprintSensitivity,
    is_hands_free: bool,
    segment_filter_enabled: bool,
    now: Instant,
) -> anyhow::Result<VoiceprintOutcome> {
    let audio_ms = ((pcm_16k.len() as u64 * 1000) / SAMPLE_RATE as u64) as u32;
    let (high_threshold, low_threshold) = sensitivity.thresholds();
    let locked = lock_state.is_locked(now);

    // 1. Short-utterance handling (< 900 ms).
    if pcm_16k.len() < MIN_FULL_VERIFY_SAMPLES {
        if locked {
            return Ok(VoiceprintOutcome {
                decision: VoiceprintDecisionKind::AcceptLockedShort,
                score: 1.0,
                high_threshold,
                low_threshold,
                audio_ms,
                infer_ms: 0,
                locked_window_used: true,
                segments_kept: 0,
                segments_dropped: 0,
                filtered_pcm: None,
            });
        }
        if pcm_16k.len() < MIN_SCOREABLE_SAMPLES {
            // Too short for reliable speaker verification; allow in PTT or Relaxed
            // Hands-Free, reject in Strict Hands-Free.
            let decision = if !is_hands_free || sensitivity == VoiceprintSensitivity::Relaxed {
                VoiceprintDecisionKind::AcceptBorderlinePtt
            } else {
                VoiceprintDecisionKind::Reject
            };
            return Ok(VoiceprintOutcome {
                decision,
                score: 0.0,
                high_threshold,
                low_threshold,
                audio_ms,
                infer_ms: 0,
                locked_window_used: false,
                segments_kept: 0,
                segments_dropped: 0,
                filtered_pcm: None,
            });
        }
    }

    let started = Instant::now();

    // 2. Long recording segment-level filtering (>= 4.5 s when enabled).
    if segment_filter_enabled && pcm_16k.len() >= SEGMENT_FILTER_MIN_SAMPLES {
        let mut kept_mask = vec![false; pcm_16k.len()];
        let mut kept_windows = 0_u32;
        let mut dropped_windows = 0_u32;
        let mut max_score = -1.0_f32;
        let mut pos = 0usize;

        while pos < pcm_16k.len() {
            let end = (pos + SEGMENT_WINDOW_SAMPLES).min(pcm_16k.len());
            let win = &pcm_16k[pos..end];
            if win.len() >= MIN_SCOREABLE_SAMPLES && slice_rms(win) >= SEGMENT_ACTIVE_RMS {
                let emb = embedder.embed(win)?;
                let score = profile.score_embedding(&emb);
                if score > max_score {
                    max_score = score;
                }
                let threshold = if is_hands_free {
                    low_threshold
                } else {
                    (low_threshold - 0.05).max(0.25)
                };
                if score >= threshold {
                    kept_windows += 1;
                    for slot in &mut kept_mask[pos..end] {
                        *slot = true;
                    }
                } else {
                    dropped_windows += 1;
                }
            }
            if end >= pcm_16k.len() {
                break;
            }
            pos += SEGMENT_HOP_SAMPLES;
        }

        let infer_ms = started.elapsed().as_millis() as u32;
        if kept_windows == 0 && dropped_windows == 0 {
            let decision = if is_hands_free {
                VoiceprintDecisionKind::Reject
            } else {
                VoiceprintDecisionKind::Skipped
            };
            return Ok(VoiceprintOutcome {
                decision,
                score: 0.0,
                high_threshold,
                low_threshold,
                audio_ms,
                infer_ms,
                locked_window_used: false,
                segments_kept: 0,
                segments_dropped: 0,
                filtered_pcm: None,
            });
        }
        if kept_windows == 0 && dropped_windows > 0 {
            return Ok(VoiceprintOutcome {
                decision: VoiceprintDecisionKind::Reject,
                score: max_score.max(0.0),
                high_threshold,
                low_threshold,
                audio_ms,
                infer_ms,
                locked_window_used: false,
                segments_kept: 0,
                segments_dropped: dropped_windows,
                filtered_pcm: None,
            });
        }

        if kept_windows > 0 {
            if max_score >= high_threshold {
                lock_state.mark_confirmed(now);
            }
            if dropped_windows > 0 {
                let filtered: Vec<f32> = pcm_16k
                    .iter()
                    .zip(kept_mask.iter())
                    .filter_map(|(&s, &keep)| keep.then_some(s))
                    .collect();
                return Ok(VoiceprintOutcome {
                    decision: VoiceprintDecisionKind::AcceptFiltered,
                    score: max_score.max(0.0),
                    high_threshold,
                    low_threshold,
                    audio_ms,
                    infer_ms,
                    locked_window_used: false,
                    segments_kept: kept_windows,
                    segments_dropped: dropped_windows,
                    filtered_pcm: Some(filtered),
                });
            }
            return Ok(VoiceprintOutcome {
                decision: VoiceprintDecisionKind::Accept,
                score: max_score.max(0.0),
                high_threshold,
                low_threshold,
                audio_ms,
                infer_ms,
                locked_window_used: false,
                segments_kept: kept_windows,
                segments_dropped: 0,
                filtered_pcm: None,
            });
        }
    }

    // 2b. Energy-valley bimodal splitting for 2.0–4.5 s recordings containing
    //     concatenated far-field + near-field speech (e.g. colleague + user).
    if segment_filter_enabled {
        if let Some((split_idx, valley_found)) = find_bimodal_energy_split(pcm_16k) {
            let left = &pcm_16k[..split_idx];
            let right = &pcm_16k[split_idx..];
            let left_emb = embedder.embed(left)?;
            let right_emb = embedder.embed(right)?;
            let left_score = profile.score_embedding(&left_emb);
            let right_score = profile.score_embedding(&right_emb);
            let strict_hf =
                is_hands_free && !locked && sensitivity != VoiceprintSensitivity::Relaxed;
            let keep_threshold = if strict_hf {
                (high_threshold - 0.05).max(low_threshold)
            } else if is_hands_free {
                low_threshold
            } else {
                (low_threshold - 0.05).max(0.25)
            };
            let left_keep = left_score >= keep_threshold;
            let right_keep = right_score >= keep_threshold;
            let max_score = left_score.max(right_score);
            let min_score = left_score.min(right_score);
            let infer_ms = started.elapsed().as_millis() as u32;

            // Half-utterance decisions require a genuine pause valley. Without
            // one this is a single speaker changing volume, so Step 3 must score
            // the whole utterance rather than truncating or rejecting a half.
            if valley_found {
                // Only drop the weaker half when there is a decisive speaker gap
                // (>= 0.15) so a quiet same-speaker clause is never truncated.
                if left_keep != right_keep && (max_score - min_score) >= 0.15 {
                    let kept_slice = if left_keep { left } else { right };
                    if max_score >= high_threshold {
                        lock_state.mark_confirmed(now);
                    }
                    return Ok(VoiceprintOutcome {
                        decision: VoiceprintDecisionKind::AcceptFiltered,
                        score: max_score.max(0.0),
                        high_threshold,
                        low_threshold,
                        audio_ms,
                        infer_ms,
                        locked_window_used: false,
                        segments_kept: 1,
                        segments_dropped: 1,
                        filtered_pcm: Some(kept_slice.to_vec()),
                    });
                }
                if !left_keep && !right_keep && max_score < low_threshold {
                    return Ok(VoiceprintOutcome {
                        decision: VoiceprintDecisionKind::Reject,
                        score: max_score.max(0.0),
                        high_threshold,
                        low_threshold,
                        audio_ms,
                        infer_ms,
                        locked_window_used: false,
                        segments_kept: 0,
                        segments_dropped: 2,
                        filtered_pcm: None,
                    });
                }
            }
            // Both halves matched, score gap was small, no real pause split the
            // utterance, or short-slice scores stayed above `low_threshold`
            // (e.g., same speaker with dynamic volume): fall through to Step 3
            // so the full utterance is verified.
        }
    }

    // 3. Standard O(1) single-utterance verification on highest-energy <= 3.0 s window.
    let window = select_highest_energy_window(pcm_16k, MAX_SINGLE_VERIFY_SAMPLES);
    let emb = embedder.embed(window)?;
    let score = profile.score_embedding(&emb);
    let infer_ms = started.elapsed().as_millis() as u32;

    let decision = if score >= high_threshold {
        lock_state.mark_confirmed(now);
        VoiceprintDecisionKind::Accept
    } else if score >= low_threshold {
        if !is_hands_free || locked {
            if locked {
                lock_state.mark_confirmed(now);
            }
            VoiceprintDecisionKind::AcceptBorderlinePtt
        } else if sensitivity == VoiceprintSensitivity::Relaxed {
            VoiceprintDecisionKind::Accept
        } else {
            VoiceprintDecisionKind::Reject
        }
    } else {
        VoiceprintDecisionKind::Reject
    };

    Ok(VoiceprintOutcome {
        decision,
        score,
        high_threshold,
        low_threshold,
        audio_ms,
        infer_ms,
        locked_window_used: locked && decision != VoiceprintDecisionKind::Reject,
        segments_kept: if decision != VoiceprintDecisionKind::Reject {
            1
        } else {
            0
        },
        segments_dropped: if decision == VoiceprintDecisionKind::Reject {
            1
        } else {
            0
        },
        filtered_pcm: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voiceprint::embedder::l2_normalize_in_place;
    use crate::voiceprint::profile::EnrollmentQuality;

    /// Deterministic fake embedder: positive mean PCM -> [1, 0, 0], negative -> [0, 1, 0].
    struct MockEmbedder;
    impl SpeakerEmbedder for MockEmbedder {
        fn embed(&mut self, pcm_16k: &[f32]) -> anyhow::Result<Vec<f32>> {
            let mean: f32 = pcm_16k.iter().sum::<f32>() / pcm_16k.len().max(1) as f32;
            let mut v = if mean >= 0.0 {
                vec![1.0, 0.0, 0.0]
            } else {
                vec![0.0, 1.0, 0.0]
            };
            l2_normalize_in_place(&mut v)?;
            Ok(v)
        }
        fn dim(&self) -> usize {
            3
        }
    }

    fn make_profile() -> VoiceprintProfile {
        let q = EnrollmentQuality {
            duration_ms: 2000,
            rms: 0.1,
            clipping_ratio: 0.0,
        };
        VoiceprintProfile::from_first_sample(vec![1.0, 0.0, 0.0], &q).unwrap()
    }

    #[test]
    fn accepts_target_speaker_and_rejects_impostor() {
        let mut embedder = MockEmbedder;
        let profile = make_profile();
        let mut lock = SpeakerLockState::default();
        let now = Instant::now();

        let target_pcm = vec![0.1_f32; SAMPLE_RATE * 2];
        let out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &target_pcm,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            now,
        )
        .unwrap();
        assert_eq!(out.decision, VoiceprintDecisionKind::Accept);
        assert!(lock.is_locked(now));

        let impostor_pcm = vec![-0.1_f32; SAMPLE_RATE * 2];
        let out2 = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &impostor_pcm,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            now,
        )
        .unwrap();
        assert_eq!(out2.decision, VoiceprintDecisionKind::Reject);
    }

    #[test]
    fn short_followup_inherits_speaker_lock_window() {
        let mut embedder = MockEmbedder;
        let profile = make_profile();
        let mut lock = SpeakerLockState::default();
        let t0 = Instant::now();
        lock.mark_confirmed(t0);

        let short_pcm = vec![0.1_f32; SAMPLE_RATE / 2]; // 500 ms
        let out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &short_pcm,
            VoiceprintSensitivity::Strict,
            true,
            true,
            t0 + Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(out.decision, VoiceprintDecisionKind::AcceptLockedShort);
        assert!(out.locked_window_used);
    }

    #[test]
    fn segment_filter_drops_impostor_portion_from_long_recording() {
        let mut embedder = MockEmbedder;
        let profile = make_profile();
        let mut lock = SpeakerLockState::default();
        let now = Instant::now();

        // 3 s of impostor (-0.1) followed by 3 s of target (+0.1).
        let mut mixed = vec![-0.1_f32; SAMPLE_RATE * 3];
        mixed.extend(vec![0.1_f32; SAMPLE_RATE * 3]);

        let out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &mixed,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            now,
        )
        .unwrap();
        assert_eq!(out.decision, VoiceprintDecisionKind::AcceptFiltered);
        assert!(out.segments_kept > 0);
        assert!(out.segments_dropped > 0);
        let filtered = out.filtered_pcm.unwrap();
        assert!(filtered.len() < mixed.len());
        assert!(filtered.len() >= SAMPLE_RATE * 2);
    }

    #[test]
    fn energy_crop_selects_loud_region() {
        let mut pcm = vec![0.0_f32; SAMPLE_RATE * 6];
        for s in &mut pcm[SAMPLE_RATE * 3..SAMPLE_RATE * 5] {
            *s = 0.5;
        }
        let crop = select_highest_energy_window(&pcm, SAMPLE_RATE * 2);
        assert_eq!(crop.len(), SAMPLE_RATE * 2);
        assert!(slice_rms(crop) > 0.45);
    }

    #[test]
    fn speaker_lock_expires_and_clears() {
        let mut lock = SpeakerLockState::default();
        let t0 = Instant::now();
        assert!(!lock.is_locked(t0));
        lock.mark_confirmed(t0);
        assert!(lock.is_locked(t0 + Duration::from_secs(2)));
        assert!(!lock.is_locked(t0 + SPEAKER_LOCK_DURATION + Duration::from_millis(1)));
        lock.clear();
        assert!(!lock.is_locked(t0));
    }

    #[test]
    fn segment_filter_all_silence_does_not_score_silence() {
        let mut embedder = MockEmbedder;
        let profile = make_profile();
        let mut lock = SpeakerLockState::default();
        let now = Instant::now();
        let silent = vec![0.0_f32; SAMPLE_RATE * 5];

        let hf_out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &silent,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            now,
        )
        .unwrap();
        assert_eq!(hf_out.decision, VoiceprintDecisionKind::Reject);

        let ptt_out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &silent,
            VoiceprintSensitivity::Balanced,
            false,
            true,
            now,
        )
        .unwrap();
        assert_eq!(ptt_out.decision, VoiceprintDecisionKind::Skipped);
    }

    #[test]
    fn bimodal_energy_split_isolates_near_field_user_from_far_field_colleague_under_4_5s() {
        // 3.2 s recording with a 0.2 s inter-speaker pause: first 1.5 s far-field
        // impostor (0.015 RMS, 300 Hz), 0.2 s silence, then 1.5 s near-field
        // target speaker (0.08 RMS, 300 Hz).
        let mut pcm = Vec::with_capacity((SAMPLE_RATE * 32) / 10);
        for i in 0..(SAMPLE_RATE * 3 / 2) {
            let t = i as f32 / SAMPLE_RATE as f32;
            pcm.push(0.015 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 2) / 10]);
        for i in 0..(SAMPLE_RATE * 3 / 2) {
            let t = i as f32 / SAMPLE_RATE as f32;
            pcm.push(0.08 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }

        let (split, valley_found) =
            find_bimodal_energy_split(&pcm).expect("should detect 8+ dB bimodal split");
        assert!(
            valley_found,
            "pause valley between speakers must be detected"
        );
        assert!(
            (split as isize - (SAMPLE_RATE * 3 / 2) as isize).abs() <= (SAMPLE_RATE / 10) as isize,
            "split should be within 100ms of 1.5s boundary, got sample {}",
            split
        );

        struct RmsEmbedder;
        impl SpeakerEmbedder for RmsEmbedder {
            fn embed(&mut self, pcm_16k: &[f32]) -> anyhow::Result<Vec<f32>> {
                let mut v = if slice_rms(pcm_16k) >= 0.04 {
                    vec![1.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0]
                };
                l2_normalize_in_place(&mut v)?;
                Ok(v)
            }
            fn dim(&self) -> usize {
                3
            }
        }
        let profile = make_profile();
        let mut embedder = RmsEmbedder;
        let mut lock = SpeakerLockState::default();
        let out = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock,
            &pcm,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(out.decision, VoiceprintDecisionKind::AcceptFiltered);
        assert_eq!(out.segments_kept, 1);
        assert_eq!(out.segments_dropped, 1);
        let filtered = out.filtered_pcm.expect("filtered pcm should be returned");
        assert!(filtered.len() < pcm.len());
        assert!(
            slice_rms(&filtered) > 0.06,
            "filtered slice must keep the near-field half, got rms {:.4}",
            slice_rms(&filtered)
        );

        // Near-field first, far-field second should keep the leading near-field half.
        let mut near_then_far = Vec::with_capacity((SAMPLE_RATE * 32) / 10);
        for i in 0..(SAMPLE_RATE * 3 / 2) {
            let t = i as f32 / SAMPLE_RATE as f32;
            near_then_far.push(0.08 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        near_then_far.extend(vec![0.0_f32; (SAMPLE_RATE * 2) / 10]);
        for i in 0..(SAMPLE_RATE * 3 / 2) {
            let t = i as f32 / SAMPLE_RATE as f32;
            near_then_far.push(0.015 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        let mut lock2 = SpeakerLockState::default();
        let out2 = evaluate_utterance(
            &mut embedder,
            &profile,
            &mut lock2,
            &near_then_far,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(out2.decision, VoiceprintDecisionKind::AcceptFiltered);
        let kept2 = out2.filtered_pcm.expect("kept leading near-field half");
        assert!(slice_rms(&kept2) > 0.06);
    }

    #[test]
    fn bimodal_dynamic_volume_same_speaker_falls_back_to_step3_and_dual_impostor_rejects() {
        // 2.4 s dynamic-volume utterance: 1.0 s softer (0.025 RMS) + 1.4 s louder (0.075 RMS).
        let mut pcm = Vec::with_capacity((SAMPLE_RATE * 24) / 10);
        for i in 0..SAMPLE_RATE {
            let t = i as f32 / SAMPLE_RATE as f32;
            pcm.push(0.025 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        for i in 0..((SAMPLE_RATE * 14) / 10) {
            let t = i as f32 / SAMPLE_RATE as f32;
            pcm.push(0.075 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }

        // Short slices score in [low_threshold=0.48, keep_threshold=0.60) (0.54 / 0.59),
        // while the full 2.4 s utterance scores 0.78 >= high_threshold (0.65).
        struct DynamicSameSpeakerEmbedder;
        impl SpeakerEmbedder for DynamicSameSpeakerEmbedder {
            fn embed(&mut self, pcm_16k: &[f32]) -> anyhow::Result<Vec<f32>> {
                let cos_target = if pcm_16k.len() >= SAMPLE_RATE * 2 {
                    0.78_f32
                } else if slice_rms(pcm_16k) >= 0.05 {
                    0.59_f32
                } else {
                    0.54_f32
                };
                let sin_other = (1.0 - cos_target * cos_target).max(0.0).sqrt();
                Ok(vec![cos_target, sin_other, 0.0])
            }
            fn dim(&self) -> usize {
                3
            }
        }

        let profile = make_profile();
        let mut same_embedder = DynamicSameSpeakerEmbedder;
        let mut lock = SpeakerLockState::default();
        let out = evaluate_utterance(
            &mut same_embedder,
            &profile,
            &mut lock,
            &pcm,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(
            out.decision,
            VoiceprintDecisionKind::Accept,
            "same-speaker dynamic-volume utterance should fall back to Step 3 and accept"
        );

        // Both halves clearly below low_threshold (< 0.48) -> reject immediately in
        // Step 2b. Bimodal splitting only applies when a real pause separates the
        // halves, so this fixture carries a 0.2 s inter-speaker silence.
        let mut paused_pcm = Vec::with_capacity((SAMPLE_RATE * 26) / 10);
        for i in 0..SAMPLE_RATE {
            let t = i as f32 / SAMPLE_RATE as f32;
            paused_pcm.push(0.025 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        paused_pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 2) / 10]);
        for i in 0..((SAMPLE_RATE * 14) / 10) {
            let t = i as f32 / SAMPLE_RATE as f32;
            paused_pcm.push(0.075 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        struct DualImpostorEmbedder;
        impl SpeakerEmbedder for DualImpostorEmbedder {
            fn embed(&mut self, _pcm_16k: &[f32]) -> anyhow::Result<Vec<f32>> {
                Ok(vec![0.20, (1.0_f32 - 0.04).sqrt(), 0.0])
            }
            fn dim(&self) -> usize {
                3
            }
        }
        let mut imp_embedder = DualImpostorEmbedder;
        let mut lock2 = SpeakerLockState::default();
        let imp_out = evaluate_utterance(
            &mut imp_embedder,
            &profile,
            &mut lock2,
            &paused_pcm,
            VoiceprintSensitivity::Balanced,
            true,
            true,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(imp_out.decision, VoiceprintDecisionKind::Reject);
        assert_eq!(imp_out.segments_dropped, 2);
    }

    #[test]
    fn uniform_energy_monologue_does_not_trigger_bimodal_split() {
        let pcm: Vec<f32> = (0..(SAMPLE_RATE * 3))
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                0.06 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect();
        assert!(find_bimodal_energy_split(&pcm).is_none());
    }

    #[test]
    fn bimodal_energy_split_handles_boundaries_zeros_nans_and_dc() {
        assert!(find_bimodal_energy_split(&vec![0.05; BIMODAL_SPLIT_MIN_SAMPLES - 1]).is_none());
        assert!(find_bimodal_energy_split(&vec![0.05; SEGMENT_FILTER_MIN_SAMPLES]).is_none());
        assert!(find_bimodal_energy_split(&vec![0.0; SAMPLE_RATE * 3]).is_none());
        let mut dc = vec![0.02_f32; SAMPLE_RATE * 3 / 2];
        dc.extend(vec![0.40_f32; SAMPLE_RATE * 3 / 2]);
        assert!(find_bimodal_energy_split(&dc).is_none());
        let mut dirty = vec![f32::NAN; SAMPLE_RATE];
        dirty.extend(vec![f32::INFINITY; SAMPLE_RATE * 2]);
        assert!(find_bimodal_energy_split(&dirty).is_none());

        let mut exact_2s = Vec::with_capacity(SAMPLE_RATE * 2);
        for i in 0..SAMPLE_RATE {
            let t = i as f32 / SAMPLE_RATE as f32;
            exact_2s.push(0.012 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        for i in 0..SAMPLE_RATE {
            let t = i as f32 / SAMPLE_RATE as f32;
            exact_2s.push(0.08 * 1.414 * (2.0 * std::f32::consts::PI * 300.0 * t).sin());
        }
        let (split, valley_found) =
            find_bimodal_energy_split(&exact_2s).expect("2.0s bimodal should split");
        assert!(split >= MIN_BIMODAL_SEGMENT_SAMPLES);
        assert!(exact_2s.len() - split >= MIN_BIMODAL_SEGMENT_SAMPLES);
        assert!(
            !valley_found,
            "continuous amplitude step without a pause must not report a valley"
        );
    }
}
