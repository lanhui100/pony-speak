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

    // Below minimum speech (160ms = 2560 samples) with no preview text: silence never fires
    assert_eq!(tracker.observe(true, 1600, 0, t0, false, 0), (false, true));
    assert_eq!(
        tracker.observe(false, 512, 0, t0 + Duration::from_secs(3), true, 0),
        (false, false)
    );

    // Accumulate >= 2560 samples of active speech
    let t1 = t0 + Duration::from_secs(4);
    assert_eq!(tracker.observe(true, 1200, 0, t1, false, 0), (false, true));

    // Default Natural pace: 1200ms semantic / 3000ms fallback
    assert_eq!(
        tracker.observe(false, 512, 0, t1 + Duration::from_millis(1150), true, 0),
        (false, false)
    );
    assert_eq!(
        tracker.observe(false, 512, 0, t1 + Duration::from_millis(1250), false, 0),
        (false, false)
    );
    assert_eq!(
        tracker.observe(false, 512, 0, t1 + Duration::from_millis(1250), true, 0),
        (true, false)
    );
    // Fires at most once per session
    assert_eq!(
        tracker.observe(false, 512, 0, t1 + Duration::from_secs(5), true, 0),
        (false, false)
    );

    // Default Natural fallback without semantic turn fires at >= 3000ms
    let mut fallback = AutoSendTracker::new();
    assert_eq!(fallback.observe(true, 6000, 0, t0, false, 0), (false, true));
    assert_eq!(
        fallback.observe(false, 512, 0, t0 + Duration::from_millis(2900), false, 0),
        (false, false)
    );
    assert_eq!(
        fallback.observe(false, 512, 0, t0 + Duration::from_millis(3050), false, 0),
        (true, false)
    );

    // Custom Compact (900/2000) and Relaxed (1800/4000) windows
    let (compact_sem, compact_fb) = crate::settings::AutoSendPace::Compact.silence_windows();
    let mut compact = AutoSendTracker::with_windows(compact_sem, compact_fb);
    assert_eq!(compact.observe(true, 6000, 0, t0, false, 0), (false, true));
    assert_eq!(
        compact.observe(false, 512, 0, t0 + Duration::from_millis(950), true, 0),
        (true, false)
    );

    let (relaxed_sem, relaxed_fb) = crate::settings::AutoSendPace::Relaxed.silence_windows();
    let mut relaxed = AutoSendTracker::with_windows(relaxed_sem, relaxed_fb);
    assert_eq!(relaxed.observe(true, 6000, 0, t0, false, 0), (false, true));
    assert_eq!(
        relaxed.observe(false, 512, 0, t0 + Duration::from_millis(3900), false, 0),
        (false, false)
    );
    assert_eq!(
        relaxed.observe(false, 512, 0, t0 + Duration::from_millis(4050), false, 0),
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

#[test]
fn auto_send_tracker_fires_on_short_two_syllable_reply_and_preview_text() {
    use super::AutoSendTracker;
    use std::time::{Duration, Instant};

    let t0 = Instant::now();

    // 1. Brisk 2-syllable reply (~160 ms = 2560 samples) fires after fallback silence
    let mut short_reply = AutoSendTracker::new();
    assert_eq!(
        short_reply.observe(true, 2560, 0, t0, false, 0),
        (false, true)
    );
    assert_eq!(
        short_reply.observe(false, 512, 0, t0 + Duration::from_millis(2950), false, 0),
        (false, false)
    );
    assert_eq!(
        short_reply.observe(false, 512, 0, t0 + Duration::from_millis(3050), false, 0),
        (true, false)
    );

    // 2. Preview text emitted ("同意") triggers auto-send even when active speech
    //    was shorter than MIN_AUTO_SEND_SPEECH_SAMPLES (e.g. 128 ms)
    let mut short_with_preview = AutoSendTracker::new();
    assert_eq!(
        short_with_preview.observe(true, 2048, 0, t0, false, 1),
        (false, true)
    );
    assert_eq!(
        short_with_preview.observe(false, 512, 0, t0 + Duration::from_millis(3050), false, 1),
        (true, false)
    );

    // 3. Soft whisper below RMS floor (0 active speech samples) refreshes the silence
    //    anchor whenever preview generation advances, and auto-sends after silence once
    //    preview stops changing.
    let mut soft_with_preview = AutoSendTracker::new();
    let t_preview_1 = t0 + Duration::from_millis(500);
    assert_eq!(
        soft_with_preview.observe(false, 512, 0, t_preview_1, false, 1),
        (false, false)
    );
    let t_preview_2 = t_preview_1 + Duration::from_millis(2000);
    // New preview token arrives: refreshes last_speech_at to t_preview_2.
    assert_eq!(
        soft_with_preview.observe(false, 512, 0, t_preview_2, false, 2),
        (false, false)
    );
    // 1500ms after t_preview_2 (3500ms after t_preview_1): must NOT fire mid-sentence.
    assert_eq!(
        soft_with_preview.observe(
            false,
            512,
            0,
            t_preview_2 + Duration::from_millis(1500),
            false,
            2
        ),
        (false, false)
    );
    // 3050ms after t_preview_2 with no further preview change: fires auto-send.
    assert_eq!(
        soft_with_preview.observe(
            false,
            512,
            0,
            t_preview_2 + Duration::from_millis(3050),
            false,
            2
        ),
        (true, false)
    );
}

#[test]
fn capture_sink_credits_withheld_onset_frames_toward_auto_send() {
    use crate::audio_toolkit::vad::SmoothedVad;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    const ONSET_TEST_FRAME: usize = 512;

    let inner = ScriptedVad {
        frame_samples: ONSET_TEST_FRAME,
        ..Default::default()
    };
    // prefill=2, hangover=2, onset=2 (first 1 voiced frame is withheld during onset)
    let smoothed = SmoothedVad::new(Box::new(inner), 2, 2, 2);
    let fired = Arc::new(AtomicBool::new(false));
    let hooks = super::AutoSendHooks {
        on_auto_send: {
            let fired = Arc::clone(&fired);
            Arc::new(move || fired.store(true, Ordering::SeqCst))
        },
        is_semantic_turn_ended: Arc::new(|| false),
        preview_text_generation: Arc::new(|| 0),
        on_speech_resumed: Arc::new(|| {}),
        semantic_silence: Duration::from_millis(50),
        fallback_silence: Duration::from_millis(10),
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let on_audio: AudioFrameCallback = Arc::new(|_| {});
    let (ready_tx, _ready) = mpsc::channel();

    let mut sink = CaptureSink::new(
        CaptureVad::new(Box::new(smoothed), 2, ONSET_TEST_FRAME),
        VadPolicy::Streaming,
        false,
        None,
        Some(hooks),
        on_levels,
        on_audio,
        ready_tx,
    );

    // 5 voiced frames (5 * 512 = 2560 samples = 160 ms):
    // Frame 1 is withheld in onset (VadFrame::Noise, is_in_onset == true);
    // Frames 2..=5 emit VadFrame::Speech. Without onset credit, only 4 * 512 = 2048
    // samples would be counted (< 2560), so auto-send would never fire.
    // Shift index by +1 so speech[0] != 0.0 (ScriptedVad checks frame[0] != 0.0).
    let speech: Vec<f32> = (0..ONSET_TEST_FRAME)
        .map(|i| (((i + 1) as f32) * 300.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.1)
        .collect();
    for _ in 0..5 {
        sink.process_chunk(chunk(&speech, ONSET_TEST_FRAME));
    }
    assert_eq!(sink.auto_send_tracker.speech_samples, 5 * ONSET_TEST_FRAME);

    // Post-speech silence past fallback_silence (10 ms) fires auto-send.
    std::thread::sleep(Duration::from_millis(20));
    let silence = vec![0.0; ONSET_TEST_FRAME];
    for _ in 0..6 {
        sink.process_chunk(chunk(&silence, ONSET_TEST_FRAME));
    }
    assert!(
        fired.load(Ordering::SeqCst),
        "auto-send should fire once withheld onset frames are credited"
    );
}

#[test]
fn dual_path_decoupling_keeps_raw_ambient_floor_for_near_field_gate_when_denoiser_enabled() {
    use crate::audio_toolkit::audio::{AmbientRegime, NearFieldGateConfig, NearFieldSensitivity};
    use crate::audio_toolkit::vad::SmoothedVad;

    const LARGE_FRAME: usize = 512;
    let inner = ScriptedVad {
        frame_samples: LARGE_FRAME,
        ..Default::default()
    };
    let smoothed = SmoothedVad::new(Box::new(inner), 15, 2, 2);
    let vad = CaptureVad::new(Box::new(smoothed), 2, 4);
    let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, LARGE_FRAME);
    let (tx, _rx) = mpsc::channel();
    let mut sink = CaptureSink::new(
        vad,
        VadPolicy::Offline,
        true, // RNNoise enabled!
        Some(cfg),
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx,
    );

    // 1. Feed sustained noisy ambient (~0.025 RMS) marked Noise (first sample = 0.0)
    let mut seed = 0x55AA_1234u32;
    let mut noise_frame = |amp: f32, first_val: f32| -> Vec<f32> {
        let mut v: Vec<f32> = (0..LARGE_FRAME)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * amp
            })
            .collect();
        v[0] = first_val;
        v
    };
    for _ in 0..140 {
        let nf = noise_frame(0.045, 0.0);
        sink.process_chunk(chunk(&nf, LARGE_FRAME));
    }

    // 2. Feed 12 near-field speech frames (300 Hz tone @ ~0.12 RMS)
    for f in 0..12 {
        let mut frame = noise_frame(0.015, 0.12);
        for (i, slot) in frame.iter_mut().enumerate() {
            let t = (f * LARGE_FRAME + i) as f32 / 16_000.0;
            *slot += 0.17 * (2.0 * std::f32::consts::PI * 300.0 * t).sin();
        }
        frame[0] = 0.12;
        sink.process_chunk(chunk(&frame, LARGE_FRAME));
    }

    let captured = sink.finish();
    // Because NearFieldGate saw RAW PCM (not RNNoise-collapsed silence), it must
    // classify the environment as Noisy and trim excess prefill frames!
    assert_eq!(captured.rms_stats.ambient_regime, AmbientRegime::Noisy);
    assert!(captured.rms_stats.ambient_noise_floor_rms >= 0.018);
    assert!(captured.rms_stats.prefill_trimmed_samples > 0);
    assert!(!captured.samples.is_empty());
    assert!(captured.samples.iter().all(|s| s.is_finite()));
}

#[test]
fn denoiser_dual_path_preserves_exact_sample_count_across_multiple_speech_noise_segments() {
    const LARGE_FRAME: usize = 512;
    let vad = ScriptedVad {
        frame_samples: LARGE_FRAME,
        ..Default::default()
    };
    let (tx, _rx) = mpsc::channel();
    let mut sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 2, 4),
        VadPolicy::Offline,
        true,
        None,
        None,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        tx,
    );

    let noise = vec![0.0_f32; LARGE_FRAME];
    let speech: Vec<f32> = (0..LARGE_FRAME)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.15 * (2.0 * std::f32::consts::PI * 320.0 * t).sin() + 0.01
        })
        .collect();

    // Noise (3) -> Speech (4) -> Noise (5) -> Speech (3) -> Noise (2)
    for _ in 0..3 {
        sink.process_chunk(chunk(&noise, LARGE_FRAME));
    }
    for _ in 0..4 {
        sink.process_chunk(chunk(&speech, LARGE_FRAME));
    }
    for _ in 0..5 {
        sink.process_chunk(chunk(&noise, LARGE_FRAME));
    }
    for _ in 0..3 {
        sink.process_chunk(chunk(&speech, LARGE_FRAME));
    }
    for _ in 0..2 {
        sink.process_chunk(chunk(&noise, LARGE_FRAME));
    }

    let captured = sink.finish();
    // 4 + 3 = 7 speech frames exactly (512 is not a multiple of 160, verifying
    // observe_noise never leaks into pending_16k and flush drains exact remainders).
    assert_eq!(captured.samples.len(), 7 * LARGE_FRAME);
    assert!(captured.samples.iter().all(|s| s.is_finite()));
}
