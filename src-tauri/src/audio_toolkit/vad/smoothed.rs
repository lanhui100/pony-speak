use super::{VadFrame, VadTailReport, VoiceActivityDetector};
use crate::audio_toolkit::audio::{
    AmbientRegime, NearFieldGate, NearFieldGateConfig, NearFieldGateTelemetry,
};
use crate::audio_toolkit::constants;

/// Maximum non-voiced prefill lead-in (ms) kept before onset in Noisy regime
/// so excess café/office background noise is not dumped into ASR.
const NOISY_PREFILL_KEEP_MS: u64 = 128;
use anyhow::Result;
use std::collections::VecDeque;

/// One pre-roll buffer slot. `emitted` and `voiced` exist only to power the
/// end-of-recording `tail_report()` diagnostic; they never affect emission.
struct BufferedFrame {
    samples: Vec<f32>,
    emitted: bool,
    voiced: bool,
}

pub struct SmoothedVad {
    inner_vad: Box<dyn VoiceActivityDetector>,
    near_field_gate: Option<NearFieldGate>,
    prefill_frames: usize,
    hangover_frames: usize,
    onset_frames: usize,

    frame_buffer: VecDeque<BufferedFrame>,
    hangover_counter: usize,
    onset_counter: usize,
    in_speech: bool,
    prefill_trimmed_samples: usize,

    temp_out: Vec<f32>,
}

impl SmoothedVad {
    pub fn new(
        inner_vad: Box<dyn VoiceActivityDetector>,
        prefill_frames: usize,
        hangover_frames: usize,
        onset_frames: usize,
    ) -> Self {
        Self {
            inner_vad,
            near_field_gate: None,
            prefill_frames,
            hangover_frames,
            onset_frames,
            frame_buffer: VecDeque::new(),
            hangover_counter: 0,
            onset_counter: 0,
            in_speech: false,
            prefill_trimmed_samples: 0,
            temp_out: Vec::new(),
        }
    }

    fn mark_last_emitted(&mut self) {
        if let Some(frame) = self.frame_buffer.back_mut() {
            frame.emitted = true;
        }
    }
}

impl VoiceActivityDetector for SmoothedVad {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> Result<VadFrame<'a>> {
        // 1. Buffer every incoming frame for possible pre-roll
        self.frame_buffer.push_back(BufferedFrame {
            samples: frame.to_vec(),
            emitted: false,
            voiced: false,
        });
        while self.frame_buffer.len() > self.prefill_frames + 1 {
            self.frame_buffer.pop_front();
        }

        // 2. Delegate to the wrapped boolean VAD first so recurrent models
        // (e.g. Silero LSTM) keep continuous state, then apply near-field gating.
        let raw_voice = self.inner_vad.is_voice(frame)?;
        let is_voice = match self.near_field_gate.as_mut() {
            Some(gate) => gate.observe(frame, raw_voice),
            None => raw_voice,
        };
        if let Some(last) = self.frame_buffer.back_mut() {
            last.voiced = is_voice;
        }

        match (self.in_speech, is_voice) {
            // Potential start of speech - need to accumulate onset frames
            (false, true) => {
                self.onset_counter += 1;
                if self.onset_counter >= self.onset_frames {
                    // We have enough consecutive voice frames to trigger speech
                    self.in_speech = true;
                    self.hangover_counter = self.hangover_frames;
                    self.onset_counter = 0; // Reset for next time

                    // Collect prefill + current frame. In Noisy regime, trim
                    // excess leading unvoiced prefill beyond NOISY_PREFILL_KEEP_MS
                    // so pure background noise before speech onset is not fed to ASR.
                    let trim_unvoiced_keep = self
                        .near_field_gate
                        .as_ref()
                        .filter(|g| g.ambient_regime() == AmbientRegime::Noisy)
                        .map(|_| {
                            let fs = self.inner_vad.frame_samples().max(1) as u64;
                            let keep =
                                (NOISY_PREFILL_KEEP_MS * constants::WHISPER_SAMPLE_RATE as u64)
                                    .div_ceil(fs * 1000) as usize;
                            keep.max(1) + self.onset_frames
                        });
                    self.temp_out.clear();
                    let unemitted_count = self.frame_buffer.iter().filter(|f| !f.emitted).count();
                    let skip_leading = trim_unvoiced_keep
                        .map(|keep| unemitted_count.saturating_sub(keep))
                        .unwrap_or(0);
                    let mut skipped = 0usize;
                    for buffered in self.frame_buffer.iter_mut().filter(|f| !f.emitted) {
                        buffered.emitted = true;
                        if skipped < skip_leading && !buffered.voiced {
                            self.prefill_trimmed_samples = self
                                .prefill_trimmed_samples
                                .saturating_add(buffered.samples.len());
                            skipped += 1;
                            continue;
                        }
                        self.temp_out.extend(buffered.samples.iter());
                    }
                    Ok(VadFrame::Speech(&self.temp_out))
                } else {
                    // Not enough frames yet, still silence
                    Ok(VadFrame::Noise)
                }
            }

            // Ongoing Speech
            (true, true) => {
                self.hangover_counter = self.hangover_frames;
                self.mark_last_emitted();
                Ok(VadFrame::Speech(frame))
            }

            // End of Speech or interruption during onset phase
            (true, false) => {
                if self.hangover_counter > 0 {
                    self.hangover_counter -= 1;
                    self.mark_last_emitted();
                    Ok(VadFrame::Speech(frame))
                } else {
                    self.in_speech = false;
                    Ok(VadFrame::Noise)
                }
            }

            // Silence or broken onset sequence
            (false, false) => {
                self.onset_counter = 0; // Reset onset counter on silence
                Ok(VadFrame::Noise)
            }
        }
    }

    fn frame_samples(&self) -> usize {
        self.inner_vad.frame_samples()
    }

    fn set_hangover_frames(&mut self, frames: usize) {
        self.hangover_frames = frames;
    }

    fn set_near_field_gate(&mut self, config: Option<NearFieldGateConfig>) {
        self.near_field_gate = config.map(NearFieldGate::new);
    }

    fn near_field_telemetry(&self) -> Option<NearFieldGateTelemetry> {
        self.near_field_gate.as_ref().map(|g| {
            let mut t = g.telemetry();
            t.prefill_trimmed_samples = self.prefill_trimmed_samples;
            t
        })
    }

    fn is_in_onset(&self) -> bool {
        self.onset_counter > 0
    }

    /// Trailing run of withheld frames plus smoothing state. Interior
    /// withheld frames (before already-emitted speech) are not counted.
    fn tail_report(&self) -> Option<VadTailReport> {
        let mut withheld_frames = 0;
        let mut withheld_voiced_frames = 0;
        for frame in self
            .frame_buffer
            .iter()
            .rev()
            .take_while(|frame| !frame.emitted)
        {
            withheld_frames += 1;
            if frame.voiced {
                withheld_voiced_frames += 1;
            }
        }

        Some(VadTailReport {
            withheld_frames,
            withheld_voiced_frames,
            in_speech: self.in_speech,
            onset_counter: self.onset_counter,
            hangover_counter: self.hangover_counter,
        })
    }

    fn reset(&mut self) {
        self.inner_vad.reset();
        if let Some(gate) = self.near_field_gate.as_mut() {
            gate.reset();
        }
        self.frame_buffer.clear();
        self.hangover_counter = 0;
        self.onset_counter = 0;
        self.in_speech = false;
        self.prefill_trimmed_samples = 0;
        self.temp_out.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inner VAD that replays a scripted voice/no-voice sequence.
    struct ScriptedVad {
        script: VecDeque<bool>,
    }

    impl ScriptedVad {
        fn new(script: &[bool]) -> Self {
            Self {
                script: script.iter().copied().collect(),
            }
        }
    }

    impl VoiceActivityDetector for ScriptedVad {
        fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> Result<VadFrame<'a>> {
            if self.script.pop_front().unwrap_or(false) {
                Ok(VadFrame::Speech(frame))
            } else {
                Ok(VadFrame::Noise)
            }
        }

        fn frame_samples(&self) -> usize {
            4
        }
    }

    fn frame(value: f32) -> Vec<f32> {
        vec![value; 4]
    }

    fn smoothed(script: &[bool], onset_frames: usize) -> SmoothedVad {
        SmoothedVad::new(Box::new(ScriptedVad::new(script)), 3, 2, onset_frames)
    }

    #[test]
    fn tail_report_counts_withheld_onset_tail() {
        // One voiced frame at the end: onset (2 frames) never confirms, so
        // both trailing frames are withheld and one of them is voiced —
        // consistent with a final word cut off at the stop boundary.
        let mut vad = smoothed(&[false, true], 2);
        assert!(!vad.push_frame(&frame(0.1)).unwrap().is_speech());
        assert!(!vad.push_frame(&frame(0.9)).unwrap().is_speech());

        let report = vad.tail_report().expect("smoothed VAD always reports");
        assert_eq!(report.withheld_frames, 2);
        assert_eq!(report.withheld_voiced_frames, 1);
        assert_eq!(report.onset_counter, 1);
        assert!(!report.in_speech);
    }

    #[test]
    fn tail_report_counts_only_trailing_run() {
        // Speech emitted through hangover, then silence past the hangover is
        // withheld. Only the trailing run counts — frames older than an
        // emitted frame are excluded.
        let mut vad = smoothed(&[true, true, false, false, false, false], 2);
        for v in [0.1, 0.2, 0.3, 0.4] {
            let _ = vad.push_frame(&frame(v)).unwrap();
        }
        assert!(!vad.push_frame(&frame(0.5)).unwrap().is_speech()); // past hangover
        assert!(!vad.push_frame(&frame(0.6)).unwrap().is_speech());

        let report = vad.tail_report().unwrap();
        assert_eq!(report.withheld_frames, 2);
        assert_eq!(report.withheld_voiced_frames, 0);
    }

    #[test]
    fn near_field_gate_blocks_distant_voice_and_recovers_prefill_on_near_voice() {
        use crate::audio_toolkit::audio::{NearFieldGateConfig, NearFieldSensitivity};

        // Inner VAD marks every frame as voice, but first 3 frames are distant (0.006),
        // followed by 2 near-field frames (0.08).
        let mut vad = smoothed(&[true, true, true, true, true], 2);
        vad.set_near_field_gate(Some(NearFieldGateConfig::new(
            NearFieldSensitivity::Balanced,
            0.08,
            4,
        )));

        assert!(!vad.push_frame(&frame(0.006)).unwrap().is_speech());
        assert!(!vad.push_frame(&frame(0.006)).unwrap().is_speech());
        assert!(!vad.push_frame(&frame(0.006)).unwrap().is_speech());
        // First near-field frame starts onset (1/2)
        assert!(!vad.push_frame(&frame(0.08)).unwrap().is_speech());
        // Second near-field frame triggers onset (2/2) and flushes prefill + current frame
        let near = frame(0.08);
        let out = vad.push_frame(&near).unwrap();
        assert!(out.is_speech());
    }
}
