//! A recording's live decode: a stream the model decodes as audio arrives,
//! adaptive chunked preview for non-streaming models, or long-form chunks
//! decoded as the recording goes.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use log::{debug, error, info};
use opentelemetry::Context;
use transcribe_cpp::StreamOptions;

use super::chunked::{ChunkSetup, ChunkedDecode, PendingSetup};
use super::policy::LiveDecode;
use super::preview::ChunkedPreviewDecode;
use super::{
    emit_stream_text, join_chunks, lock_perf, remote_run_setup, PreviewScript, RunOutcome,
    RunSetup, StreamFinalizeReply, StreamPerf, TranscriptionManager,
};
use crate::audio_toolkit::OutputLanguageEvidence;
use crate::engine_supervisor::{EngineError, LoadedInfo, StreamHandle, StreamProgress};
use crate::remote_asr::qwen_audio_4::{recent_remote_utterance_memory, QwenAudio4Config};
use crate::remote_asr::{RemoteStreamHandle, RemoteStreamSnapshot};
use crate::settings::{get_settings, AppSettings};
use std::time::Duration;

/// One recording's live decode.
pub(super) struct LiveSession<'a> {
    decoder: LiveDecoder<'a>,
}

enum LiveDecoder<'a> {
    /// With the run setup its result finishes with.
    Stream(StreamSession<'a>, Box<RunSetup>),
    /// Remote WebSocket streaming ASR (e.g. Alibaba Cloud `qwen-audio-4-asr-streaming`).
    RemoteStream(RemoteStreamSession, Box<RunSetup>),
    /// App-layer adaptive chunked preview for non-streaming models.
    ChunkedPreview(Box<ChunkedPreviewDecode<'a>>),
    /// Its setup is resolved by its first chunk.
    Chunked(Box<ChunkedDecode<'a>>),
}

/// A decoded text and the language the model detected in it, if any.
type Decoded = (String, Option<String>);

impl<'a> LiveSession<'a> {
    /// Begins the live decode `mode` picks on the loaded model. `None` when
    /// there is none or it couldn't begin: the recording is then transcribed
    /// in batch when it stops.
    pub(super) fn begin(
        tm: &'a TranscriptionManager,
        mode: LiveDecode,
        info: &LoadedInfo,
        model_id: &str,
        parent_cx: Option<Context>,
    ) -> Option<Self> {
        crate::actions::clear_interim_preview_history();
        if mode == LiveDecode::None {
            return None;
        }
        // The same run setup as the batch path: task + language gated
        // against what the model actually advertises.
        let settings = get_settings(&tm.app_handle);
        let plan = tm.language_plan(&settings, model_id, info);
        let decoder = match mode {
            LiveDecode::None => unreachable!("returned above"),
            LiveDecode::Stream => {
                // A stream's language is fixed before any audio, so it can't
                // be detected; a detect plan falls back.
                let setup = tm.setup_for(info, &settings, &plan, &[]);
                let stream = StreamSession::begin(tm, info, &settings, &setup, model_id)?;
                LiveDecoder::Stream(stream, Box::new(setup))
            }
            LiveDecode::ChunkedPreview => {
                LiveDecoder::ChunkedPreview(Box::new(ChunkedPreviewDecode::new(
                    tm,
                    tm.engine.cancel_mark(),
                    PendingSetup {
                        plan,
                        info: info.clone(),
                        settings,
                    },
                    model_id,
                    parent_cx,
                )))
            }
            LiveDecode::Chunked => {
                info!("Live long-form chunking started (model '{}')", model_id);
                let backend = settings.vad_backend;
                LiveDecoder::Chunked(Box::new(ChunkedDecode::new(
                    tm,
                    tm.engine.cancel_mark(),
                    ChunkSetup::Pending(Box::new(PendingSetup {
                        plan,
                        info: info.clone(),
                        settings,
                    })),
                    model_id,
                    backend,
                )))
            }
        };
        Some(Self { decoder })
    }

    /// Begins a remote WebSocket streaming ASR session (e.g. Qwen-Audio-4).
    /// Returns `None` if configuration or startup fails so the caller can fall
    /// back to batch decode (which will surface the exact error).
    pub(super) fn begin_remote(
        tm: &'a TranscriptionManager,
        settings: &AppSettings,
    ) -> Option<Self> {
        crate::actions::clear_interim_preview_history();
        let setup = remote_run_setup(settings);
        let session = RemoteStreamSession::begin(tm, settings, &setup)?;
        Some(Self {
            decoder: LiveDecoder::RemoteStream(session, Box::new(setup)),
        })
    }

    pub(super) fn wants_idle_tick(&self) -> bool {
        matches!(self.decoder, LiveDecoder::ChunkedPreview(_))
    }

    pub(super) fn on_idle_tick(&mut self) {
        if let LiveDecoder::ChunkedPreview(preview) = &mut self.decoder {
            preview.on_idle_tick();
        }
    }

    pub(super) fn feed(&mut self, pcm: Vec<f32>) {
        match &mut self.decoder {
            LiveDecoder::Stream(stream, _) => stream.feed(pcm),
            LiveDecoder::RemoteStream(remote, _) => remote.feed(pcm),
            LiveDecoder::ChunkedPreview(preview) => preview.feed(pcm),
            LiveDecoder::Chunked(chunks) => chunks.push(pcm),
        }
    }

    /// Feed trailing audio right before `finish()` when `Finalize` is already
    /// queued: appends to the active buffer without running an extra preview.
    pub(super) fn feed_final(&mut self, pcm: Vec<f32>) {
        match &mut self.decoder {
            LiveDecoder::Stream(stream, _) => stream.feed(pcm),
            LiveDecoder::RemoteStream(remote, _) => remote.feed(pcm),
            LiveDecoder::ChunkedPreview(preview) => preview.push_final_tail(pcm),
            LiveDecoder::Chunked(chunks) => chunks.push(pcm),
        }
    }

    /// The live result; `None` to transcribe the recording in batch instead.
    /// `recorded_samples` is the whole recording's length.
    pub(super) fn finish(self, recorded_samples: usize) -> StreamFinalizeReply {
        match self.decoder {
            LiveDecoder::Stream(stream, setup) => {
                Ok(stream
                    .finish()?
                    .map(|(text, model_detected_language)| RunOutcome {
                        setup: *setup,
                        text,
                        model_detected_language,
                        chunk_count: Some(1),
                        mean_token_confidence: None,
                    }))
            }
            LiveDecoder::RemoteStream(remote, setup) => {
                Ok(remote
                    .finish()?
                    .map(|(text, model_detected_language)| RunOutcome {
                        setup: *setup,
                        text,
                        model_detected_language,
                        chunk_count: Some(1),
                        mean_token_confidence: None,
                    }))
            }
            LiveDecoder::ChunkedPreview(preview) => preview.finish(recorded_samples),
            LiveDecoder::Chunked(chunks) => finish_chunks(*chunks, recorded_samples),
        }
    }
}

fn finish_chunks(
    chunks: ChunkedDecode<'_>,
    recorded_samples: usize,
) -> Result<Option<RunOutcome>, EngineError> {
    // A failure stops the decode short of the recording; report the failure.
    if chunks.samples() != recorded_samples && !chunks.failed() {
        debug!(
            "Live chunks saw {} of the recording's {} samples; transcribing it in batch",
            chunks.samples(),
            recorded_samples
        );
        return Ok(None);
    }
    let while_recording = chunks.decoded();
    match chunks.finish() {
        Ok((transcripts, setup)) => {
            if while_recording > 0 {
                info!(
                    "{} of {} chunks were decoded while recording",
                    while_recording,
                    transcripts.len()
                );
            }
            let chunk_count = transcripts.len();
            let (text, model_detected_language, mean_token_confidence) = join_chunks(transcripts);
            Ok(Some(RunOutcome {
                setup,
                text,
                model_detected_language,
                chunk_count: Some(chunk_count),
                mean_token_confidence,
            }))
        }
        Err(EngineError::Cancelled) => Err(EngineError::Cancelled),
        Err(e) => {
            info!("Live chunks failed ({}); transcribing in batch", e);
            Ok(None)
        }
    }
}

/// A stream the model decodes as audio arrives, with preview text emitted
/// to the overlay.
struct StreamSession<'a> {
    tm: &'a TranscriptionManager,
    model_id: String,
    stream: StreamHandle,
    perf: Arc<Mutex<StreamPerf>>,
    /// In auto mode the model's own LID is the best remaining evidence; the
    /// snapshot is only materialized when it can change the outcome.
    want_language: bool,
}

impl<'a> StreamSession<'a> {
    fn begin(
        tm: &'a TranscriptionManager,
        info: &LoadedInfo,
        settings: &AppSettings,
        setup: &RunSetup,
        model_id: &str,
    ) -> Option<Self> {
        let output_language = setup.output_language(settings, None);

        // Feed results arrive on the engine's thread; this callback only
        // converts and emits preview text.
        let perf = Arc::new(Mutex::new(StreamPerf::new()));
        let on_progress = {
            let perf = Arc::clone(&perf);
            let app_handle = tm.app_handle.clone();
            let preview_script = PreviewScript::new(settings.chinese_script, &output_language);
            move |progress: StreamProgress| {
                let mut perf = lock_perf(&perf);
                perf.record_compute(progress.elapsed);
                perf.record_update(&progress.update);
                if let Some(text) = progress.text {
                    perf.record_emit();
                    let (committed, tentative) =
                        preview_script.convert(&text.committed, &text.tentative);
                    emit_stream_text(&app_handle, &committed, &tentative);
                }
                perf.maybe_log();
            }
        };

        // Run the stream in the engine's worker process. Feeds are queued
        // without waiting; a crashed or hung worker makes finalize report no
        // result, and the caller falls back to batch transcription.
        // StreamOptions::default() uses CommitPolicy::Auto and lets the
        // family pick its own streaming strategy (no family-specific ext).
        let stream = match tm.engine.start_stream(
            setup.run_options.clone(),
            StreamOptions::default(),
            on_progress,
        ) {
            Ok(stream) => stream,
            Err(e) => {
                error!("Failed to begin stream: {}", e);
                tm.forget_model_if_engine_dropped(model_id, &e.to_string());
                return None;
            }
        };

        tm.stream_active.store(true, Ordering::Release);
        info!(
            "Live streaming transcription started (model '{}', backend '{}')",
            model_id, info.backend
        );
        Some(Self {
            tm,
            model_id: model_id.to_string(),
            stream,
            perf,
            want_language: matches!(output_language, OutputLanguageEvidence::Unknown),
        })
    }

    fn feed(&mut self, pcm: Vec<f32>) {
        lock_perf(&self.perf).record_feed(pcm.len());
        self.stream.feed(pcm);
    }

    fn finish(self) -> Result<Option<Decoded>, EngineError> {
        let result = match self.stream.finalize(self.want_language) {
            // After finalize the committed prefix holds the full text;
            // display() = committed + tentative is the safe read.
            Ok(Some(finalized)) => {
                let mut perf = lock_perf(&self.perf);
                perf.record_compute(finalized.elapsed);
                perf.record_update(&finalized.update);
                if finalized.text.full.trim().is_empty() {
                    // A stream can miss what a run over the whole recording
                    // finds, so empty text retries in batch.
                    info!("Live transcription produced no text; retrying in batch");
                    Ok(None)
                } else {
                    Ok(Some((finalized.text.full, finalized.language)))
                }
            }
            Ok(None) => {
                error!(
                    "Live transcription could not be finalized; \
                     falling back to batch transcription"
                );
                self.tm.forget_model_if_engine_dropped(
                    &self.model_id,
                    "live transcription failed and the model could not be restarted",
                );
                Ok(None)
            }
            Err(e) => {
                info!("Live transcription finalize stopped: {}", e);
                Err(e)
            }
        };
        let chars = match &result {
            Ok(Some((text, _))) => text.len(),
            _ => 0,
        };
        lock_perf(&self.perf).log_finalized(chars);
        result
    }
}

/// A remote WebSocket streaming ASR session (`qwen-audio-4-asr-streaming`)
/// emitting live `committed` / `tentative` snapshots to the overlay.
struct RemoteStreamSession {
    handle: Option<RemoteStreamHandle>,
    app_handle: tauri::AppHandle,
}

impl RemoteStreamSession {
    fn begin(tm: &TranscriptionManager, settings: &AppSettings, setup: &RunSetup) -> Option<Self> {
        let mut config = match QwenAudio4Config::from_settings(settings) {
            Ok(cfg) => cfg,
            Err(e) => {
                error!("Remote ASR streaming config invalid: {e}");
                return None;
            }
        };
        if settings.context_session_memory_enabled {
            config.context_utterances = recent_remote_utterance_memory().snapshot();
        } else {
            recent_remote_utterance_memory().clear();
        }

        let output_language = setup.output_language(settings, None);
        let app_handle = tm.app_handle.clone();
        let preview_script = PreviewScript::new(settings.chinese_script, &output_language);

        let handle = match RemoteStreamHandle::start(
            config.clone(),
            move |snapshot: RemoteStreamSnapshot| {
                let (committed, tentative) =
                    preview_script.convert(&snapshot.committed, &snapshot.tentative);
                emit_stream_text(&app_handle, &committed, &tentative);
            },
        ) {
            Ok(handle) => handle,
            Err(e) => {
                error!("Failed to start remote ASR stream: {e}");
                return None;
            }
        };

        tm.stream_active.store(true, Ordering::Release);
        info!(
            "Live remote streaming transcription started (model '{}', region '{}')",
            config.model, config.region
        );
        Some(Self {
            handle: Some(handle),
            app_handle: tm.app_handle.clone(),
        })
    }

    fn feed(&mut self, pcm: Vec<f32>) {
        if let Some(handle) = &self.handle {
            handle.feed(pcm);
        }
    }

    fn finish(mut self) -> Result<Option<Decoded>, EngineError> {
        let Some(handle) = self.handle.take() else {
            return Ok(None);
        };
        match handle.finish(Duration::from_secs(15)) {
            Ok(result) => {
                if result.text.trim().is_empty() {
                    info!("Remote live transcription produced no text; retrying in batch");
                    Ok(None)
                } else {
                    if get_settings(&self.app_handle).context_session_memory_enabled {
                        recent_remote_utterance_memory().push(&result.text);
                    } else {
                        recent_remote_utterance_memory().clear();
                    }
                    Ok(Some((result.text, result.language)))
                }
            }
            Err(e) => {
                error!("Remote live transcription failed ({e}); falling back to batch");
                Ok(None)
            }
        }
    }
}

impl Drop for RemoteStreamSession {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.cancel();
        }
    }
}
