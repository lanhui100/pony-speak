//! Enhanced voiceprint recognition manager (`VoiceprintManager`).
//!
//! Coordinates lazy model loading, SHA-256 verified ONNX model download,
//! multi-template speaker profile management, and dictation-time verification.

pub mod embedder;
pub mod gate;
pub mod profile;
pub mod stream_gate;

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use specta::Type;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager};

use crate::settings::{AppSettings, ModelUnloadTimeout};

pub use embedder::{
    SpeakerEmbedder, TractSpeakerEmbedder, VOICEPRINT_EMBEDDING_DIM, VOICEPRINT_MODEL_FILENAME,
    VOICEPRINT_MODEL_ID, VOICEPRINT_MODEL_SHA256, VOICEPRINT_MODEL_SIZE_BYTES,
    VOICEPRINT_MODEL_URL,
};
pub use gate::{
    evaluate_utterance, SpeakerLockState, VoiceprintDecisionKind, VoiceprintOutcome,
    VoiceprintScope, VoiceprintSensitivity,
};
pub use profile::{
    validate_enrollment_audio, EnrollmentQuality, VoiceprintProfile, RECOMMENDED_ENROLLMENT_SAMPLES,
};
pub use stream_gate::{
    ApplyScoreAction, PreStreamCheckJob, PreStreamCheckStage, PreviewGateState, StreamGateSession,
};

const MODEL_SUBDIR: &str = "models/voiceprint";
const PROFILE_FILENAME: &str = "voiceprint_profile.json";

/// Status snapshot exposed to the frontend settings UI.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct VoiceprintStatus {
    pub model_downloaded: bool,
    pub model_downloading: bool,
    pub model_size_mb: u32,
    pub profile_enrolled: bool,
    pub sample_count: u32,
    pub recommended_samples: u32,
    pub updated_at: Option<i64>,
}

/// Progress event emitted on `"voiceprint-download-progress"`.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct VoiceprintDownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    pub percentage: f64,
}

/// Result returned after enrolling one voiceprint sample.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct VoiceprintEnrollResult {
    pub sample_count: u32,
    pub recommended_samples: u32,
    pub consistency: f32,
    pub quality: EnrollmentQuality,
}

/// Result returned by the live verification test in Settings.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct VoiceprintTestResult {
    pub score: f32,
    pub decision: VoiceprintDecisionKind,
    pub high_threshold: f32,
    pub low_threshold: f32,
    pub audio_ms: u32,
    pub infer_ms: u32,
}

pub struct VoiceprintManager {
    model_path: PathBuf,
    profile_path: PathBuf,
    embedder: Mutex<Option<Box<dyn SpeakerEmbedder>>>,
    profile: RwLock<Option<VoiceprintProfile>>,
    lock_state: Mutex<SpeakerLockState>,
    downloading: AtomicBool,
    download_cancelled: AtomicBool,
    last_activity_ms: AtomicU64,
    stream_gate: Mutex<StreamGateSession>,
    stream_gate_pending: AtomicBool,
}

impl VoiceprintManager {
    pub fn new(app_data_dir: &Path) -> Self {
        let model_path = app_data_dir
            .join(MODEL_SUBDIR)
            .join(VOICEPRINT_MODEL_FILENAME);
        let profile_path = app_data_dir.join(PROFILE_FILENAME);
        let loaded_profile = match VoiceprintProfile::load(&profile_path) {
            Ok(p) => p,
            Err(e) => {
                warn!("Failed to load existing voiceprint profile: {e}");
                None
            }
        };

        Self {
            model_path,
            profile_path,
            embedder: Mutex::new(None),
            profile: RwLock::new(loaded_profile),
            lock_state: Mutex::new(SpeakerLockState::default()),
            downloading: AtomicBool::new(false),
            download_cancelled: AtomicBool::new(false),
            last_activity_ms: AtomicU64::new(0),
            stream_gate: Mutex::new(StreamGateSession::default()),
            stream_gate_pending: AtomicBool::new(false),
        }
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    fn touch_activity(&self) {
        self.last_activity_ms
            .store(Self::now_ms(), Ordering::Relaxed);
    }

    pub fn is_model_downloaded(&self) -> bool {
        fs::metadata(&self.model_path)
            .map(|m| m.is_file() && m.len() == VOICEPRINT_MODEL_SIZE_BYTES)
            .unwrap_or(false)
    }

    /// Return the enrolled voiceprint profile's median sample RMS without
    /// loading the ONNX model, for bootstrapping the near-field energy baseline.
    pub fn median_enrolled_rms(&self) -> Option<f32> {
        let guard = self.profile.try_read().ok()?;
        guard
            .as_ref()
            .and_then(VoiceprintProfile::effective_near_field_rms)
    }

    pub fn status(&self) -> VoiceprintStatus {
        let guard = self.profile.read().unwrap_or_else(|e| e.into_inner());
        let (enrolled, count, updated_at) = match guard.as_ref() {
            Some(p) => (
                !p.samples.is_empty(),
                p.samples.len() as u32,
                Some(p.updated_at),
            ),
            None => (false, 0, None),
        };
        VoiceprintStatus {
            model_downloaded: self.is_model_downloaded(),
            model_downloading: self.downloading.load(Ordering::Acquire),
            model_size_mb: ((VOICEPRINT_MODEL_SIZE_BYTES + 524_288) / 1_048_576) as u32,
            profile_enrolled: enrolled,
            sample_count: count,
            recommended_samples: RECOMMENDED_ENROLLMENT_SAMPLES as u32,
            updated_at,
        }
    }

    /// Release the in-memory ONNX model (e.g. on idle timeout or model deletion).
    pub fn unload_model(&self) {
        let mut guard = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        if guard.take().is_some() {
            info!("Unloaded voiceprint model from memory");
        }
    }

    /// Unload the in-memory ONNX embedder if it has been idle longer than `timeout`.
    pub fn maybe_unload_idle(&self, timeout: ModelUnloadTimeout) {
        let Some(limit_seconds) = timeout.to_seconds() else {
            return;
        };
        let last = self.last_activity_ms.load(Ordering::Relaxed);
        if last == 0 {
            return;
        }
        let idle_ms = Self::now_ms().saturating_sub(last);
        if idle_ms > limit_seconds * 1000 {
            if let Ok(mut guard) = self.embedder.try_lock() {
                if guard.take().is_some() {
                    info!(
                        "Voiceprint model idle for {}s (limit: {}s), unloaded from memory",
                        idle_ms / 1000,
                        limit_seconds
                    );
                }
            }
        }
    }

    fn ensure_embedder_loaded<'a>(
        &self,
        guard: &'a mut Option<Box<dyn SpeakerEmbedder>>,
    ) -> Result<&'a mut dyn SpeakerEmbedder> {
        self.touch_activity();
        if guard.is_none() {
            if !self.is_model_downloaded() {
                return Err(anyhow!("Voiceprint model is not downloaded"));
            }
            let loaded = TractSpeakerEmbedder::load(&self.model_path)?;
            *guard = Some(Box::new(loaded));
        }
        Ok(guard.as_mut().expect("embedder initialized").as_mut())
    }

    /// Download and SHA-256 verify the WeSpeaker ResNet34 ONNX model.
    pub async fn download_model(&self, app: &AppHandle) -> Result<()> {
        if self.is_model_downloaded() {
            return Ok(());
        }
        if self
            .downloading
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(anyhow!("Voiceprint model download already in progress"));
        }

        struct ResetFlag<'a>(&'a AtomicBool);
        impl Drop for ResetFlag<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        self.download_cancelled.store(false, Ordering::Release);
        let _reset = ResetFlag(&self.downloading);

        if let Some(parent) = self.model_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let client = reqwest::Client::builder()
            .user_agent("Pony-Speak")
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .build()
            .context("Failed to build HTTP client")?;

        let response = client
            .get(VOICEPRINT_MODEL_URL)
            .send()
            .await
            .context("Failed to start voiceprint model download")?
            .error_for_status()
            .context("Voiceprint model download returned HTTP error")?;

        let total = response
            .content_length()
            .unwrap_or(VOICEPRINT_MODEL_SIZE_BYTES);
        let tmp_path = self.model_path.with_extension("onnx.part");

        struct TempFileGuard {
            path: PathBuf,
            committed: bool,
        }
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                if !self.committed {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
        let mut tmp_guard = TempFileGuard {
            path: tmp_path.clone(),
            committed: false,
        };

        let mut file =
            File::create(&tmp_path).with_context(|| format!("Failed to create {:?}", tmp_path))?;
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        let mut last_emit = Instant::now();

        let mut stream = response.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            if self.download_cancelled.load(Ordering::Acquire) {
                drop(file);
                return Err(anyhow!("Voiceprint model download cancelled"));
            }
            let chunk = chunk_res.context("Network error while downloading voiceprint model")?;
            file.write_all(&chunk)?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;

            if last_emit.elapsed().as_millis() >= 120 || downloaded >= total {
                let pct = if total > 0 {
                    (downloaded as f64 / total as f64 * 100.0).min(100.0)
                } else {
                    0.0
                };
                let _ = app.emit(
                    "voiceprint-download-progress",
                    VoiceprintDownloadProgress {
                        downloaded,
                        total,
                        percentage: pct,
                    },
                );
                last_emit = Instant::now();
            }
        }
        file.sync_all()?;
        drop(file);

        if self.download_cancelled.load(Ordering::Acquire) {
            return Err(anyhow!("Voiceprint model download cancelled"));
        }

        if downloaded != VOICEPRINT_MODEL_SIZE_BYTES {
            return Err(anyhow!(
                "Voiceprint model size mismatch (expected {} bytes, got {} bytes)",
                VOICEPRINT_MODEL_SIZE_BYTES,
                downloaded
            ));
        }

        let digest = format!("{:x}", hasher.finalize());
        if digest != VOICEPRINT_MODEL_SHA256 {
            return Err(anyhow!(
                "Voiceprint model SHA-256 mismatch (expected {}, got {})",
                VOICEPRINT_MODEL_SHA256,
                digest
            ));
        }

        fs::rename(&tmp_path, &self.model_path)?;
        tmp_guard.committed = true;
        info!(
            "Voiceprint model downloaded and verified ({} bytes)",
            downloaded
        );
        Ok(())
    }

    pub fn delete_model(&self) -> Result<()> {
        self.download_cancelled.store(true, Ordering::Release);
        self.unload_model();
        self.lock_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        if self.model_path.exists() {
            fs::remove_file(&self.model_path)?;
        }
        let tmp_path = self.model_path.with_extension("onnx.part");
        if tmp_path.exists() {
            let _ = fs::remove_file(&tmp_path);
        }
        Ok(())
    }

    /// Enroll one recorded 16 kHz mono float32 audio take into the profile.
    pub fn enroll_sample(&self, pcm_16k: &[f32]) -> Result<VoiceprintEnrollResult> {
        let quality = validate_enrollment_audio(pcm_16k)?;
        let window = gate::select_highest_energy_window(pcm_16k, gate::MAX_SINGLE_VERIFY_SAMPLES);

        let embedding = {
            let mut emb_guard = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
            let embedder = self.ensure_embedder_loaded(&mut emb_guard)?;
            embedder.embed(window)?
        };

        let mut prof_guard = self.profile.write().unwrap_or_else(|e| e.into_inner());
        let consistency = match prof_guard.as_mut() {
            Some(profile) => profile.add_sample(embedding, &quality)?,
            None => {
                let profile = VoiceprintProfile::from_first_sample(embedding, &quality)?;
                *prof_guard = Some(profile);
                1.0
            }
        };

        let profile = prof_guard.as_ref().expect("profile present");
        profile.save(&self.profile_path)?;
        let sample_count = profile.samples.len() as u32;

        // Clear any stale speaker lock after profile update.
        self.lock_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();

        Ok(VoiceprintEnrollResult {
            sample_count,
            recommended_samples: RECOMMENDED_ENROLLMENT_SAMPLES as u32,
            consistency,
            quality,
        })
    }

    /// Delete the enrolled voiceprint profile from memory and disk.
    pub fn delete_profile(&self) -> Result<()> {
        {
            let mut prof_guard = self.profile.write().unwrap_or_else(|e| e.into_inner());
            *prof_guard = None;
        }
        self.lock_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        if self.profile_path.exists() {
            fs::remove_file(&self.profile_path)?;
        }
        Ok(())
    }

    /// Live verification test for Settings UI (does not mutate speaker lock).
    pub fn verify_live_test(
        &self,
        pcm_16k: &[f32],
        sensitivity: VoiceprintSensitivity,
    ) -> Result<VoiceprintTestResult> {
        let profile = {
            let guard = self.profile.read().unwrap_or_else(|e| e.into_inner());
            guard
                .clone()
                .ok_or_else(|| anyhow!("No voiceprint profile enrolled yet"))?
        };

        let mut emb_guard = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        let embedder = self.ensure_embedder_loaded(&mut emb_guard)?;
        let mut ephemeral_lock = SpeakerLockState::default();
        let outcome = evaluate_utterance(
            embedder,
            &profile,
            &mut ephemeral_lock,
            pcm_16k,
            sensitivity,
            true,
            false,
            Instant::now(),
        )?;

        Ok(VoiceprintTestResult {
            score: outcome.score,
            decision: outcome.decision,
            high_threshold: outcome.high_threshold,
            low_threshold: outcome.low_threshold,
            audio_ms: outcome.audio_ms,
            infer_ms: outcome.infer_ms,
        })
    }

    /// Main dictation-pipeline entry point. Returns `Skipped` gracefully if
    /// disabled, out of scope, not enrolled, or model not downloaded.
    pub fn verify_and_filter(
        &self,
        pcm_16k: &[f32],
        settings: &AppSettings,
        is_hands_free: bool,
    ) -> VoiceprintOutcome {
        if !settings.voiceprint_enabled {
            return VoiceprintOutcome::skipped(pcm_16k.len());
        }
        if settings.voiceprint_scope == VoiceprintScope::HandsFreeOnly && !is_hands_free {
            return VoiceprintOutcome::skipped(pcm_16k.len());
        }
        if !self.is_model_downloaded() {
            return VoiceprintOutcome::skipped(pcm_16k.len());
        }

        let profile = {
            let guard = self.profile.read().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                Some(p) if !p.samples.is_empty() => p.clone(),
                _ => return VoiceprintOutcome::skipped(pcm_16k.len()),
            }
        };

        let mut emb_guard = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        let embedder = match self.ensure_embedder_loaded(&mut emb_guard) {
            Ok(e) => e,
            Err(e) => {
                warn!("Voiceprint model load failed; failing open: {e}");
                return VoiceprintOutcome::skipped(pcm_16k.len());
            }
        };

        let mut lock_guard = self.lock_state.lock().unwrap_or_else(|e| e.into_inner());
        match evaluate_utterance(
            embedder,
            &profile,
            &mut lock_guard,
            pcm_16k,
            settings.voiceprint_sensitivity,
            is_hands_free,
            settings.voiceprint_segment_filter,
            Instant::now(),
        ) {
            Ok(outcome) => outcome,
            Err(e) => {
                warn!("Voiceprint verification error; failing open: {e}");
                VoiceprintOutcome::skipped(pcm_16k.len())
            }
        }
    }

    /// Initialize the speculative pre-stream preview gate when a streaming ASR
    /// session starts. Immediately opens the gate if voiceprint is disabled,
    /// out of scope, unready, or within the 4.5s confirmed speaker-lock window.
    pub fn begin_stream_gate(&self, settings: &AppSettings, worker_id: u64, is_hands_free: bool) {
        let (has_profile_samples, enrolled_rms) = {
            let guard = self.profile.read().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                Some(p) => (!p.samples.is_empty(), p.effective_near_field_rms()),
                None => (false, None),
            }
        };
        let should_gate = settings.voiceprint_enabled
            && (settings.voiceprint_scope != VoiceprintScope::HandsFreeOnly || is_hands_free)
            && self.is_model_downloaded()
            && has_profile_samples
            && !self
                .lock_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_locked(Instant::now());

        let near_field_baseline_rms = settings.near_field_gate_enabled.then(|| {
            crate::settings::resolve_near_field_baseline_with_voiceprint(settings, enrolled_rms)
        });
        let mut gate = self.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.begin_with_baseline(
            should_gate,
            worker_id,
            settings.voiceprint_sensitivity,
            is_hands_free,
            near_field_baseline_rms,
        );
        self.stream_gate_pending
            .store(should_gate, Ordering::Release);
    }

    /// Close the preview gate as `Rejected` (sticky until the next stream starts
    /// or `reset_stream_gate` runs) so trailing decodes from a cancelling worker
    /// cannot flash text on the overlay.
    pub fn cancel_stream_gate(&self) {
        let mut gate = self.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.cancel();
        self.stream_gate_pending.store(false, Ordering::Release);
    }

    /// Reset the preview gate to `Open` when finalizing a live stream.
    pub fn reset_stream_gate(&self) {
        let mut gate = self.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.reset_open();
        self.stream_gate_pending.store(false, Ordering::Release);
    }

    /// Serialize preview gating and emission under `stream_gate` so a newly
    /// approved held snapshot can never race with or overwrite a newer live
    /// emission or leak after cancellation.
    pub fn emit_gated_preview_text(&self, app: &AppHandle, committed: &str, tentative: &str) {
        let mut gate = self.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
        if gate.intercept_preview(committed, tentative) {
            crate::managers::transcription::emit_stream_text_unconditional(
                app, committed, tentative,
            );
        }
    }

    /// Feed live 16 kHz VAD-accepted speech frames into the pre-stream gate.
    /// Lock-free single atomic load when no pre-stream verification is pending.
    pub fn feed_stream_audio(self: &Arc<Self>, app: &AppHandle, frame: &[f32]) {
        if !self.stream_gate_pending.load(Ordering::Acquire) {
            return;
        }
        let job = {
            let mut gate = self.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
            gate.push_audio(frame)
        };
        if let Some(job) = job {
            let vp = Arc::clone(self);
            let app_clone = app.clone();
            tauri::async_runtime::spawn_blocking(move || {
                Self::run_pre_stream_check(vp, app_clone, job);
            });
        }
    }

    fn run_pre_stream_check(vp: Arc<Self>, app: AppHandle, mut job: PreStreamCheckJob) {
        loop {
            let profile = {
                let guard = vp.profile.read().unwrap_or_else(|e| e.into_inner());
                match guard.as_ref() {
                    Some(p) if !p.samples.is_empty() => p.clone(),
                    _ => {
                        let mut gate = vp.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
                        vp.stream_gate_pending.store(false, Ordering::Release);
                        if let Some(Some((c, t))) = gate.fail_open(job.session_id) {
                            crate::managers::transcription::emit_stream_text_unconditional(
                                &app, &c, &t,
                            );
                        }
                        return;
                    }
                }
            };

            let started = Instant::now();
            let score_res = (|| -> Result<f32> {
                let mut emb_guard = vp.embedder.lock().unwrap_or_else(|e| e.into_inner());
                let embedder = vp.ensure_embedder_loaded(&mut emb_guard)?;
                let emb = embedder.embed(&job.pcm)?;
                Ok(profile.score_embedding(&emb))
            })();

            match score_res {
                Ok(score) if score.is_finite() => {
                    let infer_ms = started.elapsed().as_millis();
                    let next_or_cancel = {
                        let energy_ratio_db = if job.stage == PreStreamCheckStage::Stage1 {
                            job.near_field_baseline_rms.and_then(|base| {
                                crate::audio_toolkit::CaptureRmsStats::stage1_energy_ratio_db(
                                    &job.pcm, 512, base,
                                )
                            })
                        } else {
                            None
                        };
                        let mut gate = vp.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
                        let action = gate.apply_score_with_energy(
                            job.session_id,
                            job.stage,
                            score,
                            energy_ratio_db,
                        );
                        if !matches!(action, ApplyScoreAction::Ignore) {
                            let still_pending = matches!(
                                action,
                                ApplyScoreAction::WaitForStage2 | ApplyScoreAction::RunStage2Now(_)
                            );
                            vp.stream_gate_pending
                                .store(still_pending, Ordering::Release);
                        }

                        match action {
                            ApplyScoreAction::Ignore => None,
                            ApplyScoreAction::Approved(pending) => {
                                info!(
                                    "Pre-stream voiceprint {:?} approved preview (score={:.3}, infer={}ms)",
                                    job.stage, score, infer_ms
                                );
                                if let Some((c, t)) = pending {
                                    crate::managers::transcription::emit_stream_text_unconditional(
                                        &app, &c, &t,
                                    );
                                }
                                None
                            }
                            ApplyScoreAction::WaitForStage2 => {
                                info!(
                                    "Pre-stream voiceprint {:?} in gray zone (score={:.3}, infer={}ms); waiting for Stage 2",
                                    job.stage, score, infer_ms
                                );
                                None
                            }
                            ApplyScoreAction::RunStage2Now(next_job) => {
                                info!(
                                    "Pre-stream voiceprint {:?} in gray zone (score={:.3}, infer={}ms); running Stage 2 immediately",
                                    job.stage, score, infer_ms
                                );
                                Some(Ok(next_job))
                            }
                            ApplyScoreAction::Rejected { worker_id } => {
                                info!(
                                    "Pre-stream voiceprint {:?} rejected preview & cancelled stream (score={:.3}, infer={}ms)",
                                    job.stage, score, infer_ms
                                );
                                Some(Err(worker_id))
                            }
                        }
                    };

                    match next_or_cancel {
                        None => return,
                        Some(Ok(next_job)) => {
                            job = next_job;
                            continue;
                        }
                        Some(Err(worker_id)) => {
                            if let Some(tm) = app.try_state::<Arc<crate::managers::transcription::TranscriptionManager>>() {
                                tm.cancel_stream_if_worker(worker_id);
                            }
                            return;
                        }
                    }
                }
                Ok(_) => {
                    warn!("Pre-stream voiceprint produced non-finite score; failing open");
                    let mut gate = vp.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
                    vp.stream_gate_pending.store(false, Ordering::Release);
                    if let Some(Some((c, t))) = gate.fail_open(job.session_id) {
                        crate::managers::transcription::emit_stream_text_unconditional(
                            &app, &c, &t,
                        );
                    }
                    return;
                }
                Err(e) => {
                    warn!("Pre-stream voiceprint check failed; failing open: {e}");
                    let mut gate = vp.stream_gate.lock().unwrap_or_else(|e| e.into_inner());
                    vp.stream_gate_pending.store(false, Ordering::Release);
                    if let Some(Some((c, t))) = gate.fail_open(job.session_id) {
                        crate::managers::transcription::emit_stream_text_unconditional(
                            &app, &c, &t,
                        );
                    }
                    return;
                }
            }
        }
    }
}
