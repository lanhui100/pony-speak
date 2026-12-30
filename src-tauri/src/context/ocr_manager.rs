//! On-demand downloadable PP-OCRv4 Mobile ONNX model manager (`OcrModelManager`).
//!
//! Models are never bundled in the installer. Instead, they are downloaded on
//! demand (or triggered in the background on Windows when OCR mode is active),
//! verified by exact byte size and SHA-256 both on download and in-memory right
//! before cold-loading `PaddleOcrEngine` (zero TOCTOU), cached lazily in
//! memory, and unloaded automatically when idle. While models are absent or
//! downloading, callers seamlessly fall back to the OS default OCR engine
//! (Windows WinRT / macOS Vision).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use specta::Type;
use tauri::{AppHandle, Emitter};

use crate::context::paddle_ocr::{
    PaddleOcrEngine, PADDLE_OCR_DET_FILENAME, PADDLE_OCR_DET_SHA256, PADDLE_OCR_DET_SIZE_BYTES,
    PADDLE_OCR_DET_URLS, PADDLE_OCR_HF_COMMIT, PADDLE_OCR_MODEL_SUBDIR, PADDLE_OCR_REC_FILENAME,
    PADDLE_OCR_REC_SHA256, PADDLE_OCR_REC_SIZE_BYTES, PADDLE_OCR_REC_URLS,
    PADDLE_OCR_TOTAL_SIZE_BYTES,
};
use crate::settings::ModelUnloadTimeout;

const PROGRESS_EVENT_NAME: &str = "ocr-model-download-progress";
const STATUS_EVENT_NAME: &str = "ocr-model-status-changed";
const MAX_MIRROR_ROUNDS: usize = 2;
const AUTO_DOWNLOAD_COOLDOWN_MS: u64 = 10 * 60 * 1000;

/// Status snapshot exposed to the frontend settings UI.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct OcrModelStatus {
    pub downloaded: bool,
    pub downloading: bool,
    pub size_mb: u32,
    /// Active on-device OCR backend (`"paddle_ocr"`, `"windows_winrt"`,
    /// `"macos_vision"`, or `"unavailable"`).
    pub active_backend: String,
    /// Whether the downloadable PaddleOCR engine is recommended on this OS
    /// (true on Windows where WinRT OCR struggles with dark-theme IDEs and
    /// mixed CJK/English; false on macOS where Apple Vision is built in).
    pub recommended: bool,
}

/// Progress event emitted on `"ocr-model-download-progress"`.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct OcrModelDownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    pub percentage: f64,
}

struct ArtifactSpec {
    name: &'static str,
    urls: &'static [&'static str],
    expected_size: u64,
    expected_sha256: &'static str,
}

const ARTIFACTS: [ArtifactSpec; 2] = [
    ArtifactSpec {
        name: PADDLE_OCR_DET_FILENAME,
        urls: PADDLE_OCR_DET_URLS,
        expected_size: PADDLE_OCR_DET_SIZE_BYTES,
        expected_sha256: PADDLE_OCR_DET_SHA256,
    },
    ArtifactSpec {
        name: PADDLE_OCR_REC_FILENAME,
        urls: PADDLE_OCR_REC_URLS,
        expected_size: PADDLE_OCR_REC_SIZE_BYTES,
        expected_sha256: PADDLE_OCR_REC_SHA256,
    },
];

pub struct OcrModelManager {
    model_dir: PathBuf,
    engine: Mutex<Option<PaddleOcrEngine>>,
    /// Serializes cancellation/suppression transitions and file commit vs.
    /// `delete_models` so a cancelled download can never resurrect deleted
    /// files or override a user-initiated cancel/delete.
    fs_control_lock: Mutex<()>,
    downloading: AtomicBool,
    download_cancelled: AtomicBool,
    /// Set when the user explicitly cancels or deletes the model during this
    /// app session so background auto-download does not immediately re-fetch.
    auto_download_suppressed: AtomicBool,
    last_activity_ms: AtomicU64,
    last_auto_download_attempt_ms: AtomicU64,
}

impl OcrModelManager {
    pub fn new(app_data_dir: &Path) -> Self {
        Self {
            model_dir: app_data_dir.join(PADDLE_OCR_MODEL_SUBDIR),
            engine: Mutex::new(None),
            fs_control_lock: Mutex::new(()),
            downloading: AtomicBool::new(false),
            download_cancelled: AtomicBool::new(false),
            auto_download_suppressed: AtomicBool::new(false),
            last_activity_ms: AtomicU64::new(0),
            last_auto_download_attempt_ms: AtomicU64::new(0),
        }
    }

    pub fn det_path(&self) -> PathBuf {
        self.model_dir.join(PADDLE_OCR_DET_FILENAME)
    }

    pub fn rec_path(&self) -> PathBuf {
        self.model_dir.join(PADDLE_OCR_REC_FILENAME)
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

    /// Fast metadata-only check that both model files exist with exact expected
    /// byte sizes. Full SHA-256 verification runs both on download and in-memory
    /// before cold-loading `PaddleOcrEngine`.
    pub fn is_downloaded(&self) -> bool {
        file_has_exact_size(&self.det_path(), PADDLE_OCR_DET_SIZE_BYTES)
            && file_has_exact_size(&self.rec_path(), PADDLE_OCR_REC_SIZE_BYTES)
    }

    pub fn is_downloading(&self) -> bool {
        self.downloading.load(Ordering::Acquire)
    }

    pub fn status(&self) -> OcrModelStatus {
        let downloaded = self.is_downloaded();
        let active_backend = if cfg!(target_os = "windows") {
            if downloaded {
                "paddle_ocr"
            } else {
                "windows_winrt"
            }
        } else if cfg!(target_os = "macos") {
            "macos_vision"
        } else {
            "unavailable"
        };

        OcrModelStatus {
            downloaded,
            downloading: self.is_downloading(),
            size_mb: ((PADDLE_OCR_TOTAL_SIZE_BYTES + 524_288) / 1_048_576) as u32,
            active_backend: active_backend.to_string(),
            recommended: cfg!(target_os = "windows"),
        }
    }

    /// Release the in-memory ONNX sessions (e.g. on idle timeout or deletion).
    pub fn unload_engine(&self) {
        let mut guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        if guard.take().is_some() {
            info!("Unloaded PaddleOCR model from memory");
        }
    }

    /// Unload the in-memory PaddleOCR engine if it has been idle longer than
    /// `timeout`.
    pub fn maybe_unload_idle(&self, timeout: ModelUnloadTimeout) {
        let Some(limit_seconds) = timeout.to_seconds() else {
            return;
        };
        let last = self.last_activity_ms.load(Ordering::Relaxed);
        if last == 0 {
            return;
        }
        let idle_ms = Self::now_ms().saturating_sub(last);
        if idle_ms > limit_seconds.saturating_mul(1000) {
            if let Ok(mut guard) = self.engine.try_lock() {
                if guard.take().is_some() {
                    info!(
                        "PaddleOCR model idle for {}s (limit: {}s), unloaded from memory",
                        idle_ms / 1000,
                        limit_seconds
                    );
                }
            }
        }
    }

    /// Cancel an in-progress download and suppress background auto-download
    /// for the rest of this session until the user explicitly requests a
    /// download.
    pub fn cancel_download(&self) {
        let _ctrl = self
            .fs_control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.download_cancelled.store(true, Ordering::Release);
        self.auto_download_suppressed.store(true, Ordering::Release);
    }

    /// Delete downloaded OCR model files (and any partial `.part` files),
    /// unload in-memory sessions, and suppress auto-download for this session.
    pub fn delete_models(&self) -> Result<()> {
        // Set cancel & suppression first so any active download stops promptly.
        {
            let _ctrl = self
                .fs_control_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.download_cancelled.store(true, Ordering::Release);
            self.auto_download_suppressed.store(true, Ordering::Release);
        }

        // Unload in-memory sessions before removing files (never holding
        // `fs_control_lock` while waiting for `engine`).
        self.unload_engine();

        // Remove `.part` files first, then final model files under
        // `fs_control_lock` so an in-flight download cannot commit a renamed
        // file after `delete_models` returns.
        let _ctrl = self
            .fs_control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for spec in &ARTIFACTS {
            let path = self.model_dir.join(spec.name);
            let tmp_path = part_path_for(&path);
            if tmp_path.exists() {
                let _ = fs::remove_file(&tmp_path);
            }
            if path.exists() {
                fs::remove_file(&path)
                    .with_context(|| format!("Failed to remove OCR model {}", spec.name))?;
            }
        }
        Ok(())
    }

    /// Trigger a non-blocking background download when OCR mode runs and models
    /// are not yet present, subject to session suppression and a 10-minute
    /// retry cooldown.
    pub fn maybe_trigger_auto_download(self: &Arc<Self>, app: &AppHandle) {
        if self.is_downloaded()
            || self.is_downloading()
            || self.auto_download_suppressed.load(Ordering::Acquire)
        {
            return;
        }
        let now = Self::now_ms();
        let prev = self.last_auto_download_attempt_ms.load(Ordering::Acquire);
        if prev != 0 && now.saturating_sub(prev) < AUTO_DOWNLOAD_COOLDOWN_MS {
            return;
        }
        if self
            .last_auto_download_attempt_ms
            .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let mgr = Arc::clone(self);
        let app_clone = app.clone();
        tauri::async_runtime::spawn(async move {
            info!("Starting background PaddleOCR model download (~15 MB)");
            if let Err(e) = mgr.download_models_internal(&app_clone, false).await {
                warn!("Background PaddleOCR model download failed (using system OCR): {e:#}");
            }
        });
    }

    /// Explicitly download and SHA-256 verify both PP-OCRv4 ONNX models.
    pub async fn download_models(&self, app: &AppHandle) -> Result<()> {
        self.download_models_internal(app, true).await
    }

    async fn download_models_internal(&self, app: &AppHandle, user_initiated: bool) -> Result<()> {
        // Acquire the single-flight download guard BEFORE mutating any
        // suppression or cancellation flags.
        if self
            .downloading
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(anyhow!("OCR model download already in progress"));
        }

        struct ResetFlag<'a> {
            mgr: &'a OcrModelManager,
            app: &'a AppHandle,
        }
        impl Drop for ResetFlag<'_> {
            fn drop(&mut self) {
                self.mgr.downloading.store(false, Ordering::Release);
                let _ = self.app.emit(STATUS_EVENT_NAME, self.mgr.status());
            }
        }
        let _reset = ResetFlag { mgr: self, app };
        let _ = app.emit(STATUS_EVENT_NAME, self.status());

        // Atomically check suppression (for background auto-downloads) or
        // clear suppression (for explicit user downloads) under
        // `fs_control_lock` so a concurrent `cancel_download`/`delete_models`
        // can never be silently overwritten.
        {
            let _ctrl = self
                .fs_control_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if user_initiated {
                self.auto_download_suppressed
                    .store(false, Ordering::Release);
            } else if self.auto_download_suppressed.load(Ordering::Acquire) {
                return Err(anyhow!("Background OCR model auto-download is suppressed"));
            }
            self.download_cancelled.store(false, Ordering::Release);
        }

        // Fast-path: check if both models are already valid on disk (offloaded
        // to blocking pool so SHA-256 I/O never stalls Tokio worker threads).
        let det_path = self.det_path();
        let rec_path = self.rec_path();
        let already_valid = tokio::task::spawn_blocking(move || {
            verify_file_integrity(&det_path, PADDLE_OCR_DET_SIZE_BYTES, PADDLE_OCR_DET_SHA256)
                && verify_file_integrity(
                    &rec_path,
                    PADDLE_OCR_REC_SIZE_BYTES,
                    PADDLE_OCR_REC_SHA256,
                )
        })
        .await
        .unwrap_or(false);
        if already_valid {
            return Ok(());
        }

        fs::create_dir_all(&self.model_dir).context("Failed to create OCR model directory")?;

        let client = reqwest::Client::builder()
            .user_agent("Pony-Speak")
            .connect_timeout(Duration::from_secs(8))
            .read_timeout(Duration::from_secs(45))
            .build()
            .context("Failed to build HTTP client")?;

        let mut completed_bytes: u64 = 0;

        for spec in &ARTIFACTS {
            if self.download_cancelled.load(Ordering::Acquire) {
                return Err(anyhow!("OCR model download cancelled"));
            }

            let final_path = self.model_dir.join(spec.name);
            let check_path = final_path.clone();
            let expected_size = spec.expected_size;
            let expected_sha = spec.expected_sha256;
            let valid_on_disk = tokio::task::spawn_blocking(move || {
                verify_file_integrity(&check_path, expected_size, expected_sha)
            })
            .await
            .unwrap_or(false);

            if valid_on_disk {
                completed_bytes = completed_bytes.saturating_add(spec.expected_size);
                emit_progress(app, completed_bytes, PADDLE_OCR_TOTAL_SIZE_BYTES);
                continue;
            }

            self.download_single_artifact(&client, app, spec, &final_path, completed_bytes)
                .await?;
            completed_bytes = completed_bytes.saturating_add(spec.expected_size);
            emit_progress(app, completed_bytes, PADDLE_OCR_TOTAL_SIZE_BYTES);
        }

        // Drop any stale in-memory engine instance without blocking the Tokio
        // runtime if inference is active (try_lock is sufficient here because
        // freshly downloaded models will be picked up after idle unload or
        // next cold load; if unlocked, drop immediately).
        if let Ok(mut guard) = self.engine.try_lock() {
            guard.take();
        }
        info!(
            "PaddleOCR models downloaded and SHA-256 verified ({} bytes)",
            PADDLE_OCR_TOTAL_SIZE_BYTES
        );
        Ok(())
    }

    async fn download_single_artifact(
        &self,
        client: &reqwest::Client,
        app: &AppHandle,
        spec: &ArtifactSpec,
        final_path: &Path,
        base_completed_bytes: u64,
    ) -> Result<()> {
        let hf_endpoint = std::env::var("HF_ENDPOINT").ok();
        let urls = resolve_candidate_urls(spec, hf_endpoint.as_deref());
        let mut last_err: Option<anyhow::Error> = None;

        for round in 1..=MAX_MIRROR_ROUNDS {
            for (idx, url) in urls.iter().enumerate() {
                if self.download_cancelled.load(Ordering::Acquire) {
                    return Err(anyhow!("OCR model download cancelled"));
                }

                match self
                    .download_single_attempt(
                        client,
                        app,
                        spec,
                        url,
                        final_path,
                        base_completed_bytes,
                    )
                    .await
                {
                    Ok(()) => return Ok(()),
                    Err(e) => {
                        if self.download_cancelled.load(Ordering::Acquire) {
                            return Err(anyhow!("OCR model download cancelled"));
                        }
                        warn!(
                            "OCR model {} download failed (round {}/{}, mirror {}/{} {}): {e:#}",
                            spec.name,
                            round,
                            MAX_MIRROR_ROUNDS,
                            idx + 1,
                            urls.len(),
                            url
                        );
                        last_err = Some(e);
                    }
                }
            }

            if round < MAX_MIRROR_ROUNDS {
                // Brief cancellable pause before retrying mirrors on the next round.
                for _ in 0..5 {
                    if self.download_cancelled.load(Ordering::Acquire) {
                        return Err(anyhow!("OCR model download cancelled"));
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("OCR model download failed")))
    }

    async fn download_single_attempt(
        &self,
        client: &reqwest::Client,
        app: &AppHandle,
        spec: &ArtifactSpec,
        url: &str,
        final_path: &Path,
        base_completed_bytes: u64,
    ) -> Result<()> {
        let response = client
            .get(url)
            .send()
            .await
            .with_context(|| format!("Failed to start download for {}", spec.name))?
            .error_for_status()
            .with_context(|| format!("HTTP error downloading {}", spec.name))?;

        let tmp_path = part_path_for(final_path);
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

        let mut file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temporary file for {}", spec.name))?;
        let mut hasher = Sha256::new();
        let mut downloaded_this_file: u64 = 0;
        let mut last_emit = Instant::now();

        let mut stream = response.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            if self.download_cancelled.load(Ordering::Acquire) {
                drop(file);
                return Err(anyhow!("OCR model download cancelled"));
            }
            let chunk = chunk_res
                .with_context(|| format!("Network error while downloading {}", spec.name))?;
            downloaded_this_file = downloaded_this_file
                .checked_add(chunk.len() as u64)
                .ok_or_else(|| anyhow!("Downloaded byte count overflow for {}", spec.name))?;
            if downloaded_this_file > spec.expected_size {
                drop(file);
                return Err(anyhow!(
                    "OCR model {} exceeded expected size ({} bytes)",
                    spec.name,
                    spec.expected_size
                ));
            }
            file.write_all(&chunk)?;
            hasher.update(&chunk);

            if last_emit.elapsed().as_millis() >= 120 || downloaded_this_file == spec.expected_size
            {
                emit_progress(
                    app,
                    base_completed_bytes.saturating_add(downloaded_this_file),
                    PADDLE_OCR_TOTAL_SIZE_BYTES,
                );
                last_emit = Instant::now();
            }
        }

        file.sync_all()?;
        drop(file);

        if downloaded_this_file != spec.expected_size {
            return Err(anyhow!(
                "OCR model {} size mismatch (expected {} bytes, got {} bytes)",
                spec.name,
                spec.expected_size,
                downloaded_this_file
            ));
        }

        let digest = format!("{:x}", hasher.finalize());
        if digest != spec.expected_sha256 {
            return Err(anyhow!(
                "OCR model {} SHA-256 mismatch (expected {}, got {})",
                spec.name,
                spec.expected_sha256,
                digest
            ));
        }

        // Atomically commit under `fs_control_lock` after re-checking
        // `download_cancelled`, so a concurrent `delete_models` can never have
        // its deleted file resurrected, and `fs::rename` replaces any existing
        // target atomically on both Unix and Windows without pre-deleting it.
        let _ctrl = self
            .fs_control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.download_cancelled.load(Ordering::Acquire) {
            return Err(anyhow!("OCR model download cancelled"));
        }
        fs::rename(&tmp_path, final_path)
            .with_context(|| format!("Failed to commit OCR model {}", spec.name))?;
        tmp_guard.committed = true;
        Ok(())
    }

    /// Run PP-OCRv4 recognition on a 4-bytes-per-pixel image if the models are
    /// downloaded and pass in-memory SHA-256 verification before cold load.
    ///
    /// Returns `None` when models are absent, currently being unloaded/deleted,
    /// fail integrity verification, or fail inference — allowing the caller to
    /// fall back seamlessly to the OS default OCR engine.
    pub fn recognize_4bpp_if_ready(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        is_bgra: bool,
        cancel: &AtomicBool,
    ) -> Option<Vec<String>> {
        if cancel.load(Ordering::Acquire) || !self.is_downloaded() {
            return None;
        }

        let mut guard = self.engine.try_lock().ok()?;
        self.touch_activity();

        if guard.is_none() {
            let det_bytes = read_and_verify_bytes(
                &self.det_path(),
                PADDLE_OCR_DET_SIZE_BYTES,
                PADDLE_OCR_DET_SHA256,
            );
            let rec_bytes = read_and_verify_bytes(
                &self.rec_path(),
                PADDLE_OCR_REC_SIZE_BYTES,
                PADDLE_OCR_REC_SHA256,
            );
            let (Some(det_bytes), Some(rec_bytes)) = (det_bytes, rec_bytes) else {
                warn!(
                    "On-disk PaddleOCR model failed SHA-256 verification; falling back to system OCR"
                );
                return None;
            };
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            match PaddleOcrEngine::load_from_bytes(&det_bytes, &rec_bytes) {
                Ok(loaded) => {
                    info!("Loaded PP-OCRv4 mobile ONNX engine");
                    *guard = Some(loaded);
                }
                Err(e) => {
                    warn!("Failed to load PaddleOCR engine (falling back to system OCR): {e:#}");
                    return None;
                }
            }
        }

        let engine = guard.as_ref()?;
        match engine.recognize_4bpp(pixels, width, height, is_bgra, cancel) {
            Ok(lines) => Some(lines),
            Err(e) => {
                warn!("PaddleOCR inference failed (falling back to system OCR): {e:#}");
                None
            }
        }
    }
}

fn resolve_candidate_urls(spec: &ArtifactSpec, hf_endpoint: Option<&str>) -> Vec<String> {
    let mut urls = Vec::with_capacity(spec.urls.len() + 1);
    if let Some(raw) = hf_endpoint {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
            urls.push(format!(
                "{trimmed}/SWHL/RapidOCR/resolve/{PADDLE_OCR_HF_COMMIT}/PP-OCRv4/{}",
                spec.name
            ));
        }
    }
    for &u in spec.urls {
        if !urls.iter().any(|existing| existing == u) {
            urls.push(u.to_string());
        }
    }
    urls
}

fn part_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn emit_progress(app: &AppHandle, downloaded: u64, total: u64) {
    let pct = if total > 0 {
        (downloaded as f64 / total as f64 * 100.0).min(100.0)
    } else {
        0.0
    };
    let _ = app.emit(
        PROGRESS_EVENT_NAME,
        OcrModelDownloadProgress {
            downloaded,
            total,
            percentage: pct,
        },
    );
}

fn file_has_exact_size(path: &Path, expected_size: u64) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() == expected_size)
        .unwrap_or(false)
}

/// Read up to `expected_size` bytes from `path` into memory, verifying exact
/// byte length and SHA-256 digest in a single pass (zero TOCTOU).
fn read_and_verify_bytes(
    path: &Path,
    expected_size: u64,
    expected_sha256: &str,
) -> Option<Vec<u8>> {
    if !file_has_exact_size(path, expected_size) {
        return None;
    }
    let expected_usize = usize::try_from(expected_size).ok()?;
    let mut file = File::open(path).ok()?;
    let mut data = Vec::with_capacity(expected_usize);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        if data.len().checked_add(n)? > expected_usize {
            return None;
        }
        hasher.update(&buf[..n]);
        data.extend_from_slice(&buf[..n]);
    }

    if data.len() != expected_usize {
        return None;
    }
    if format!("{:x}", hasher.finalize()) != expected_sha256 {
        return None;
    }
    Some(data)
}

fn verify_file_integrity(path: &Path, expected_size: u64, expected_sha256: &str) -> bool {
    if !file_has_exact_size(path, expected_size) {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_read: u64 = 0;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total_read = total_read.saturating_add(n as u64);
                if total_read > expected_size {
                    return false;
                }
                hasher.update(&buf[..n]);
            }
            Err(_) => return false,
        }
    }
    if total_read != expected_size {
        return false;
    }
    format!("{:x}", hasher.finalize()) == expected_sha256
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_path_appends_suffix_cleanly() {
        let p = PathBuf::from("/tmp/models/ocr/ch_PP-OCRv4_det_infer.onnx");
        assert_eq!(
            part_path_for(&p),
            PathBuf::from("/tmp/models/ocr/ch_PP-OCRv4_det_infer.onnx.part")
        );
    }

    #[test]
    fn verify_and_read_bytes_reject_missing_or_mismatched_files() {
        let dir =
            std::env::temp_dir().join(format!("pony_speak_ocr_mgr_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let f = dir.join("sample.bin");
        fs::write(&f, b"hello").unwrap();

        let hello_sha = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        assert!(verify_file_integrity(&f, 5, hello_sha));
        assert_eq!(
            read_and_verify_bytes(&f, 5, hello_sha).as_deref(),
            Some(b"hello".as_slice())
        );
        assert!(!verify_file_integrity(&f, 6, hello_sha));
        assert!(read_and_verify_bytes(&f, 6, hello_sha).is_none());
        assert!(!verify_file_integrity(&f, 5, "0000"));
        assert!(read_and_verify_bytes(&f, 5, "0000").is_none());
        assert!(!verify_file_integrity(
            &dir.join("missing.bin"),
            5,
            hello_sha
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognize_returns_none_when_models_missing() {
        let dir =
            std::env::temp_dir().join(format!("pony_speak_ocr_mgr_missing_{}", std::process::id()));
        let mgr = OcrModelManager::new(&dir);
        assert!(!mgr.is_downloaded());
        let cancel = AtomicBool::new(false);
        let buf = vec![0u8; 16 * 16 * 4];
        assert!(mgr
            .recognize_4bpp_if_ready(&buf, 16, 16, true, &cancel)
            .is_none());
    }

    #[test]
    fn artifacts_have_multiple_https_mirrors_with_modelscope_first() {
        for spec in &ARTIFACTS {
            assert!(
                spec.urls.len() >= 3,
                "{} should have multiple fallback mirrors",
                spec.name
            );
            assert!(
                spec.urls[0].starts_with("https://www.modelscope.cn/"),
                "{} should try ModelScope mirror first",
                spec.name
            );
            for &url in spec.urls {
                assert!(
                    url.starts_with("https://"),
                    "mirror URL must be HTTPS: {url}"
                );
                assert!(
                    url.ends_with(spec.name),
                    "mirror URL must match artifact filename: {url}"
                );
            }
        }
    }

    #[test]
    fn resolve_candidate_urls_prepends_valid_hf_endpoint_and_dedups() {
        let spec = &ARTIFACTS[0];
        let custom = resolve_candidate_urls(spec, Some("https://mirror.example.com/"));
        assert_eq!(
            custom[0],
            format!(
                "https://mirror.example.com/SWHL/RapidOCR/resolve/{}/PP-OCRv4/{}",
                PADDLE_OCR_HF_COMMIT, spec.name
            )
        );
        assert_eq!(custom.len(), spec.urls.len() + 1);

        let deduped = resolve_candidate_urls(spec, Some("https://hf-mirror.com"));
        assert_eq!(deduped.len(), spec.urls.len());
        assert!(deduped[0].starts_with("https://hf-mirror.com/"));

        let invalid = resolve_candidate_urls(spec, Some("not-a-url"));
        assert_eq!(invalid.len(), spec.urls.len());
        assert_eq!(invalid[0], spec.urls[0]);
    }
}
