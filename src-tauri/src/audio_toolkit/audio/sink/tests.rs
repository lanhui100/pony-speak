use super::{AudioFrameCallback, CaptureSink, CaptureVad, LevelCallback, VadPolicy};
use crate::audio_toolkit::vad::{VadFrame, VoiceActivityDetector};
use handy_recorder::{AudioChunk, Sink};
use std::sync::{mpsc, Arc, Mutex};

/// Keeps frames whose first sample is non-zero, and records how the sink
/// configured it.
#[derive(Default)]
struct ScriptedVad {
    frame_samples: usize,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

impl VoiceActivityDetector for ScriptedVad {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
        Ok(if frame[0] != 0.0 {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn set_hangover_frames(&mut self, frames: usize) {
        *self.hangover.lock().unwrap() = Some(frames);
    }

    fn reset(&mut self) {
        *self.resets.lock().unwrap() += 1;
    }
}

const FRAME: usize = 4;

struct Harness {
    sink: CaptureSink,
    ready: mpsc::Receiver<()>,
    fed: Arc<Mutex<Vec<f32>>>,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

fn harness(policy: VadPolicy) -> Harness {
    let vad = ScriptedVad {
        frame_samples: FRAME,
        ..Default::default()
    };
    let hangover = Arc::clone(&vad.hangover);
    let resets = Arc::clone(&vad.resets);
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |frame: &[f32]| fed.lock().unwrap().extend_from_slice(frame))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, ready) = mpsc::channel();
    let sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 10, 20),
        policy,
        false,
        None,
        None,
        on_levels,
        on_audio,
        ready_tx,
    );
    Harness {
        sink,
        ready,
        fed,
        hangover,
        resets,
    }
}

fn chunk(samples: &[f32], valid_frames: usize) -> AudioChunk<'_> {
    AudioChunk {
        samples,
        sample_rate: 16_000,
        channels: 1,
        valid_frames,
    }
}

#[test]
fn readiness_fires_once_on_the_first_chunk() {
    let mut h = harness(VadPolicy::Disabled);
    assert!(h.ready.try_recv().is_err());

    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));

    assert!(h.ready.try_recv().is_ok());
    // The sender is gone after the first chunk, so a second signal can't come.
    assert_eq!(h.ready.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn readiness_waiter_wakes_when_a_recording_ends_without_audio() {
    let h = harness(VadPolicy::Offline);
    let _ = h.sink.finish();
    assert!(h.ready.recv().is_err());
}

#[test]
fn disabled_vad_keeps_every_real_sample_and_drops_padding() {
    let mut h = harness(VadPolicy::Disabled);
    h.sink.process_chunk(chunk(&[1.0, 0.0, 2.0, 0.0], FRAME));
    // Final chunk: one real frame, three of zero padding.
    h.sink.process_chunk(chunk(&[3.0, 0.0, 0.0, 0.0], 1));

    let expected = vec![1.0, 0.0, 2.0, 0.0, 3.0];
    assert_eq!(*h.fed.lock().unwrap(), expected);
    assert_eq!(h.sink.finish().samples, expected);
    assert_eq!(
        *h.resets.lock().unwrap(),
        0,
        "a disabled policy leaves VAD alone"
    );
}

#[test]
fn a_recording_of_only_zeros_is_silent_input() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    assert!(h.sink.finish().input_silent);
}

#[test]
fn a_recording_stopped_before_any_audio_is_not_silent_input() {
    // A quick tap that ends before the device delivers its first chunk says
    // nothing about the microphone.
    let h = harness(VadPolicy::Offline);
    assert!(!h.sink.finish().input_silent);
}

#[test]
fn sound_counts_even_when_vad_drops_it() {
    let mut h = harness(VadPolicy::Offline);
    // Noise to the detector (its first sample is zero), but not silence.
    h.sink.process_chunk(chunk(&[0.0, 0.01, 0.0, 0.0], FRAME));
    let captured = h.sink.finish();
    assert!(captured.samples.is_empty());
    assert!(!captured.input_silent);
}

#[test]
fn vad_keeps_speech_frames_only() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[1.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[2.0; FRAME], FRAME));

    let expected = [[1.0; FRAME], [2.0; FRAME]].concat();
    assert_eq!(*h.fed.lock().unwrap(), expected);
    assert_eq!(h.sink.finish().samples, expected);
}

#[test]
fn each_recording_resets_the_detector_with_its_policys_hangover() {
    let offline = harness(VadPolicy::Offline);
    assert_eq!(*offline.hangover.lock().unwrap(), Some(10));
    assert_eq!(*offline.resets.lock().unwrap(), 1);

    let streaming = harness(VadPolicy::Streaming);
    assert_eq!(*streaming.hangover.lock().unwrap(), Some(20));
    assert_eq!(*streaming.resets.lock().unwrap(), 1);
}

#[test]
fn finish_returns_the_detector_for_the_next_recording() {
    let h = harness(VadPolicy::Offline);
    let captured = h.sink.finish();
    assert_eq!(captured.vad.frame_samples(), FRAME);
    assert_eq!(captured.vad.hangover_for(VadPolicy::Streaming), 20);
}

#[test]
fn noise_suppression_flushes_aligned_frames_and_preserves_sample_count() {
    let vad = ScriptedVad {
        frame_samples: 512,
        ..Default::default()
    };
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |frame: &[f32]| fed.lock().unwrap().extend_from_slice(frame))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, _ready) = mpsc::channel();
    let mut sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 10, 20),
        VadPolicy::Disabled,
        true,
        None,
        None,
        on_levels,
        on_audio,
        ready_tx,
    );

    let signal: Vec<f32> = (0..1024)
        .map(|i| ((i as f32) * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
        .collect();
    sink.process_chunk(chunk(&signal[..512], 512));
    sink.process_chunk(chunk(&signal[512..], 512));

    let captured = sink.finish();
    assert_eq!(captured.samples.len(), 1024);
    assert_eq!(fed.lock().unwrap().len(), 1024);
    assert!(!captured.input_silent);
}

#[test]
fn auto_send_tracker_respects_semantic_and_fallback_windows() {
    use super::AutoSendTracker;
    use std::time::{Duration, Instant};

    let t0 = Instant::now();
    let mut tracker = AutoSendTracker::new();

    // Below minimum speech (300ms = 4800 samples): silence never fires
    assert_eq!(tracker.observe(true, 1600, t0, false), (false, true));
    assert_eq!(
        tracker.observe(false, 512, t0 + Duration::from_secs(3), true),
        (false, false)
    );

    // Accumulate >= 4800 samples of active speech
    let t1 = t0 + Duration::from_secs(4);
    assert_eq!(tracker.observe(true, 4000, t1, false), (false, true));

    // Default Natural pace: 1200ms semantic / 3000ms fallback
    assert_eq!(
        tracker.observe(false, 512, t1 + Duration::from_millis(1150), true),
        (false, false)
    );
    assert_eq!(
        tracker.observe(false, 512, t1 + Duration::from_millis(1250), false),
        (false, false)
    );
    assert_eq!(
        tracker.observe(false, 512, t1 + Duration::from_millis(1250), true),
        (true, false)
    );
    // Fires at most once per session
    assert_eq!(
        tracker.observe(false, 512, t1 + Duration::from_secs(5), true),
        (false, false)
    );

    // Default Natural fallback without semantic turn fires at >= 3000ms
    let mut fallback = AutoSendTracker::new();
    assert_eq!(fallback.observe(true, 6000, t0, false), (false, true));
    assert_eq!(
        fallback.observe(false, 512, t0 + Duration::from_millis(2900), false),
        (false, false)
    );
    assert_eq!(
        fallback.observe(false, 512, t0 + Duration::from_millis(3050), false),
        (true, false)
    );

    // Custom Compact (900/2000) and Relaxed (1800/4000) windows
    let (compact_sem, compact_fb) = crate::settings::AutoSendPace::Compact.silence_windows();
    let mut compact = AutoSendTracker::with_windows(compact_sem, compact_fb);
    assert_eq!(compact.observe(true, 6000, t0, false), (false, true));
    assert_eq!(
        compact.observe(false, 512, t0 + Duration::from_millis(950), true),
        (true, false)
    );

    let (relaxed_sem, relaxed_fb) = crate::settings::AutoSendPace::Relaxed.silence_windows();
    let mut relaxed = AutoSendTracker::with_windows(relaxed_sem, relaxed_fb);
    assert_eq!(relaxed.observe(true, 6000, t0, false), (false, true));
    assert_eq!(
        relaxed.observe(false, 512, t0 + Duration::from_millis(3900), false),
        (false, false)
    );
    assert_eq!(
        relaxed.observe(false, 512, t0 + Duration::from_millis(4050), false),
        (true, false)
    );
}

#[test]
fn near_field_gate_in_sink_blocks_distant_and_records_near_rms_stats() {
    use crate::audio_toolkit::audio::{NearFieldGateConfig, NearFieldSensitivity};
    use crate::audio_toolkit::vad::SmoothedVad;

    let inner = ScriptedVad {
        frame_samples: FRAME,
        ..Default::default()
    };
    // prefill=2, hangover=2, onset=2
    let smoothed = SmoothedVad::new(Box::new(inner), 2, 2, 2);
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |frame: &[f32]| fed.lock().unwrap().extend_from_slice(frame))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, _ready) = mpsc::channel();
    let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, FRAME);

    let mut sink = CaptureSink::new(
        CaptureVad::new(Box::new(smoothed), 2, 4),
        VadPolicy::Offline,
        false,
        Some(cfg),
        None,
        on_levels,
        on_audio,
        ready_tx,
    );

    // Distant speech (RMS = 0.006, inner VAD marks as voice since sample[0] != 0)
    for _ in 0..4 {
        sink.process_chunk(chunk(&[0.006, -0.006, 0.006, -0.006], FRAME));
    }
    assert!(fed.lock().unwrap().is_empty());

    // Near-field speech (RMS = 0.08) — enough frames for p75 stats
    for _ in 0..16 {
        sink.process_chunk(chunk(&[0.08, -0.08, 0.08, -0.08], FRAME));
    }
    let captured = sink.finish();
    assert!(!captured.samples.is_empty());
    assert!(captured.rms_stats.active_speech_frames > 0);
    assert!(captured.rms_stats.speech_p75_rms.unwrap() > 0.05);
}

#[test]
fn disabled_vad_hpf_rejects_dc_from_rms_stats_and_records_speech_tone() {
    let vad = ScriptedVad {
        frame_samples: 512,
        ..Default::default()
    };
    let on_audio: AudioFrameCallback = Arc::new(|_: &[f32]| {});
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, _ready) = mpsc::channel();
    let mut sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 2, 4),
        VadPolicy::Disabled,
        false,
        None,
        None,
        on_levels,
        on_audio,
        ready_tx,
    );

    // Pure DC offset of 0.30 must not register as active speech in rms_stats.
    let dc = vec![0.30f32; 512];
    for _ in 0..16 {
        sink.process_chunk(chunk(&dc, 512));
    }
    let captured_dc = sink.finish();
    assert_eq!(captured_dc.rms_stats.active_speech_frames, 0);
    assert!(captured_dc.rms_stats.speech_p75_rms.is_none());

    // 300 Hz speech-band tone at RMS 0.06 registers cleanly in rms_stats.
    let vad2 = ScriptedVad {
        frame_samples: 512,
        ..Default::default()
    };
    let (ready_tx2, _ready2) = mpsc::channel();
    let mut sink2 = CaptureSink::new(
        CaptureVad::new(Box::new(vad2), 2, 4),
        VadPolicy::Disabled,
        false,
        None,
        None,
        Arc::new(|_| {}),
        Arc::new(|_: &[f32]| {}),
        ready_tx2,
    );
    let amp = 0.06f32 * std::f32::consts::SQRT_2;
    for frame_idx in 0..16 {
        let frame: Vec<f32> = (0..512)
            .map(|i| {
                let t = (frame_idx * 512 + i) as f32 / 16_000.0;
                amp * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect();
        sink2.process_chunk(chunk(&frame, 512));
    }
    let captured_speech = sink2.finish();
    assert_eq!(captured_speech.rms_stats.active_speech_frames, 16);
    assert!(captured_speech.rms_stats.speech_p75_rms.unwrap() > 0.05);
}

#[test]
fn disabled_vad_after_near_field_session_does_not_leak_stale_telemetry() {
    use crate::audio_toolkit::audio::{NearFieldGateConfig, NearFieldSensitivity};
    use crate::audio_toolkit::vad::SmoothedVad;

    let inner = ScriptedVad {
        frame_samples: FRAME,
        ..Default::default()
    };
    let smoothed = SmoothedVad::new(Box::new(inner), 2, 2, 1);
    let vad = CaptureVad::new(Box::new(smoothed), 2, 4);
    let nf_cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, FRAME);
    let (tx1, _rx1) = mpsc::channel();
    let mut sink1 = CaptureSink::new(
        vad,
        VadPolicy::Offline,
        false,
        Some(nf_cfg),
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx1,
    );
    let far_frame = [0.008_f32, -0.008, 0.008, -0.008];
    for _ in 0..6 {
        sink1.process_chunk(chunk(&far_frame, FRAME));
    }
    let cap1 = sink1.finish();
    assert!(cap1.rms_stats.rejected_voiced_frames > 0);
    let vad = cap1.vad;

    let (tx2, _rx2) = mpsc::channel();
    let mut sink2 = CaptureSink::new(
        vad,
        VadPolicy::Disabled,
        false,
        None,
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx2,
    );
    sink2.process_chunk(chunk(&far_frame, FRAME));
    let cap2 = sink2.finish();
    assert_eq!(cap2.rms_stats.rejected_voiced_frames, 0);
    assert_eq!(cap2.rms_stats.mean_acoustic_penalty_db, 0.0);
}

#[test]
fn capture_sink_spectral_suppressor_attenuates_noise_and_preserves_sample_count() {
    use crate::audio_toolkit::audio::{safe_frame_rms, NearFieldGateConfig, NearFieldSensitivity};
    use crate::audio_toolkit::vad::SmoothedVad;

    const LARGE_FRAME: usize = 512;
    let inner = ScriptedVad {
        frame_samples: LARGE_FRAME,
        ..Default::default()
    };
    let smoothed = SmoothedVad::new(Box::new(inner), 2, 2, 1);
    let vad = CaptureVad::new(Box::new(smoothed), 2, 4);
    let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, LARGE_FRAME);
    let (tx, _rx) = mpsc::channel();
    let mut sink = CaptureSink::new(
        vad,
        VadPolicy::Offline,
        false,
        Some(cfg),
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx,
    );

    // 1. Feed broadband noise frames (first sample = 0.0 -> ScriptedVad marks Noise -> observe_noise)
    let mut seed = 0x1234_5678u32;
    let mut noise_frame = |amp: f32, first_nonzero: bool| -> Vec<f32> {
        let mut v: Vec<f32> = (0..LARGE_FRAME)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * amp
            })
            .collect();
        v[0] = if first_nonzero { amp } else { 0.0 };
        v
    };
    for _ in 0..16 {
        let nf = noise_frame(0.03, false);
        sink.process_chunk(chunk(&nf, LARGE_FRAME));
    }

    // 2. Feed 10 near-field speech frames (350 Hz tone + overlapping noise)
    for f in 0..10 {
        let mut frame = noise_frame(0.02, true);
        for (i, slot) in frame.iter_mut().enumerate() {
            let t = (f * LARGE_FRAME + i) as f32 / 16_000.0;
            *slot += 0.15 * (2.0 * std::f32::consts::PI * 350.0 * t).sin();
        }
        frame[0] = 0.15; // ensure ScriptedVad marks voice
        sink.process_chunk(chunk(&frame, LARGE_FRAME));
    }

    let captured = sink.finish();
    // Prefill (2 frames) + 10 speech frames = 12 frames = 6144 samples exactly preserved after flush
    assert_eq!(captured.samples.len(), 12 * LARGE_FRAME);
    assert!(captured.samples.iter().all(|s| s.is_finite()));
    assert!(safe_frame_rms(&captured.samples[2 * LARGE_FRAME..]) > 0.08);

    // Run an identical unsuppressed control sink (near_field_config = None) and verify
    // the spectral suppressor attenuated the noise-only prefill frames.
    let inner_ctrl = ScriptedVad {
        frame_samples: LARGE_FRAME,
        ..Default::default()
    };
    let smoothed_ctrl = SmoothedVad::new(Box::new(inner_ctrl), 2, 2, 1);
    let vad_ctrl = CaptureVad::new(Box::new(smoothed_ctrl), 2, 4);
    let (tx_ctrl, _rx_ctrl) = mpsc::channel();
    let mut ctrl_sink = CaptureSink::new(
        vad_ctrl,
        VadPolicy::Offline,
        false,
        None,
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx_ctrl,
    );
    let mut seed2 = 0x1234_5678u32;
    let mut noise_frame2 = |amp: f32, first_nonzero: bool| -> Vec<f32> {
        let mut v: Vec<f32> = (0..LARGE_FRAME)
            .map(|_| {
                seed2 = seed2.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed2 >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * amp
            })
            .collect();
        v[0] = if first_nonzero { amp } else { 0.0 };
        v
    };
    for _ in 0..16 {
        let nf = noise_frame2(0.03, false);
        ctrl_sink.process_chunk(chunk(&nf, LARGE_FRAME));
    }
    for f in 0..10 {
        let mut frame = noise_frame2(0.02, true);
        for (i, slot) in frame.iter_mut().enumerate() {
            let t = (f * LARGE_FRAME + i) as f32 / 16_000.0;
            *slot += 0.15 * (2.0 * std::f32::consts::PI * 350.0 * t).sin();
        }
        frame[0] = 0.15;
        ctrl_sink.process_chunk(chunk(&frame, LARGE_FRAME));
    }
    let ctrl_captured = ctrl_sink.finish();
    let suppressed_prefill_rms = safe_frame_rms(&captured.samples[..2 * LARGE_FRAME]);
    let control_prefill_rms = safe_frame_rms(&ctrl_captured.samples[..2 * LARGE_FRAME]);
    assert!(
        suppressed_prefill_rms < control_prefill_rms * 0.70,
        "L4 suppressor should attenuate noise-only prefill frames (suppressed={suppressed_prefill_rms:.4}, control={control_prefill_rms:.4})"
    );
}
