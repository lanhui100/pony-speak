use std::sync::Arc;

use tauri::{AppHandle, Manager, State};

use crate::audio_toolkit::VadPolicy;
use crate::managers::audio::AudioRecordingManager;
use crate::settings::{get_settings, write_settings, VoiceprintScope, VoiceprintSensitivity};
use crate::voiceprint::{
    VoiceprintEnrollResult, VoiceprintManager, VoiceprintStatus, VoiceprintTestResult,
};

const VOICEPRINT_CAPTURE_BINDING: &str = "voiceprint_capture";

#[tauri::command]
#[specta::specta]
pub fn get_voiceprint_status(vp: State<'_, Arc<VoiceprintManager>>) -> VoiceprintStatus {
    vp.status()
}

#[tauri::command]
#[specta::specta]
pub async fn download_voiceprint_model(
    app: AppHandle,
    vp: State<'_, Arc<VoiceprintManager>>,
) -> Result<VoiceprintStatus, String> {
    vp.download_model(&app)
        .await
        .map_err(|e| format!("{e:#}"))?;
    Ok(vp.status())
}

#[tauri::command]
#[specta::specta]
pub fn delete_voiceprint_model(
    app: AppHandle,
    vp: State<'_, Arc<VoiceprintManager>>,
) -> Result<VoiceprintStatus, String> {
    vp.delete_model().map_err(|e| format!("{e:#}"))?;
    // Disable voiceprint gating if the model was removed.
    let mut settings = get_settings(&app);
    if settings.voiceprint_enabled {
        settings.voiceprint_enabled = false;
        write_settings(&app, settings);
    }
    Ok(vp.status())
}

#[tauri::command]
#[specta::specta]
pub async fn start_voiceprint_capture(
    rm: State<'_, Arc<AudioRecordingManager>>,
) -> Result<(), String> {
    let rm = Arc::clone(&rm);
    tauri::async_runtime::spawn_blocking(move || {
        let readiness = rm
            .try_start_recording(VOICEPRINT_CAPTURE_BINDING, VadPolicy::Offline)
            .map_err(|e| format!("Failed to start microphone capture: {e:#}"))?;
        if !readiness.wait() {
            return Err("Microphone capture failed to become ready".to_string());
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("Capture task panicked: {e}"))?
}

#[tauri::command]
#[specta::specta]
pub fn cancel_voiceprint_capture(rm: State<'_, Arc<AudioRecordingManager>>) {
    rm.cancel_recording_for_binding(VOICEPRINT_CAPTURE_BINDING);
}

#[tauri::command]
#[specta::specta]
pub async fn stop_and_enroll_voiceprint_sample(
    rm: State<'_, Arc<AudioRecordingManager>>,
    vp: State<'_, Arc<VoiceprintManager>>,
) -> Result<VoiceprintEnrollResult, String> {
    let rm = Arc::clone(&rm);
    let vp = Arc::clone(&vp);
    tauri::async_runtime::spawn_blocking(move || {
        let cancel_gen = rm.cancel_generation();
        let samples = rm
            .stop_recording_raw(VOICEPRINT_CAPTURE_BINDING, cancel_gen)
            .ok_or_else(|| "No active voiceprint recording found".to_string())?;
        vp.enroll_sample(&samples).map_err(|e| format!("{e:#}"))
    })
    .await
    .map_err(|e| format!("Enrollment task panicked: {e}"))?
}

#[tauri::command]
#[specta::specta]
pub async fn stop_and_verify_voiceprint_test(
    app: AppHandle,
    rm: State<'_, Arc<AudioRecordingManager>>,
    vp: State<'_, Arc<VoiceprintManager>>,
) -> Result<VoiceprintTestResult, String> {
    let sensitivity = get_settings(&app).voiceprint_sensitivity;
    let rm = Arc::clone(&rm);
    let vp = Arc::clone(&vp);
    tauri::async_runtime::spawn_blocking(move || {
        let cancel_gen = rm.cancel_generation();
        let samples = rm
            .stop_recording_raw(VOICEPRINT_CAPTURE_BINDING, cancel_gen)
            .ok_or_else(|| "No active voiceprint test recording found".to_string())?;
        vp.verify_live_test(&samples, sensitivity)
            .map_err(|e| format!("{e:#}"))
    })
    .await
    .map_err(|e| format!("Verification test task panicked: {e}"))?
}

#[tauri::command]
#[specta::specta]
pub fn delete_voiceprint_profile(
    app: AppHandle,
    vp: State<'_, Arc<VoiceprintManager>>,
) -> Result<VoiceprintStatus, String> {
    vp.delete_profile().map_err(|e| format!("{e:#}"))?;
    let mut settings = get_settings(&app);
    if settings.voiceprint_enabled {
        settings.voiceprint_enabled = false;
        write_settings(&app, settings);
    }
    Ok(vp.status())
}

#[tauri::command]
#[specta::specta]
pub fn change_voiceprint_enabled_setting(app: AppHandle, enabled: bool) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.voiceprint_enabled = enabled;
    write_settings(&app, settings);
    if !enabled {
        if let Some(vp) = app.try_state::<Arc<VoiceprintManager>>() {
            vp.unload_model();
        }
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_voiceprint_scope_setting(
    app: AppHandle,
    scope: VoiceprintScope,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.voiceprint_scope = scope;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_voiceprint_sensitivity_setting(
    app: AppHandle,
    sensitivity: VoiceprintSensitivity,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.voiceprint_sensitivity = sensitivity;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_voiceprint_segment_filter_setting(
    app: AppHandle,
    enabled: bool,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.voiceprint_segment_filter = enabled;
    write_settings(&app, settings);
    Ok(())
}
