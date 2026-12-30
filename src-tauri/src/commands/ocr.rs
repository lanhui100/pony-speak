use std::sync::Arc;

use tauri::{AppHandle, State};

use crate::context::ocr_manager::{OcrModelManager, OcrModelStatus};

#[tauri::command]
#[specta::specta]
pub fn get_ocr_model_status(ocr: State<'_, Arc<OcrModelManager>>) -> OcrModelStatus {
    ocr.status()
}

#[tauri::command]
#[specta::specta]
pub async fn download_ocr_model(
    app: AppHandle,
    ocr: State<'_, Arc<OcrModelManager>>,
) -> Result<OcrModelStatus, String> {
    ocr.download_models(&app)
        .await
        .map_err(|e| format!("{e:#}"))?;
    Ok(ocr.status())
}

#[tauri::command]
#[specta::specta]
pub fn cancel_ocr_model_download(ocr: State<'_, Arc<OcrModelManager>>) -> OcrModelStatus {
    ocr.cancel_download();
    ocr.status()
}

#[tauri::command]
#[specta::specta]
pub async fn delete_ocr_model(
    ocr: State<'_, Arc<OcrModelManager>>,
) -> Result<OcrModelStatus, String> {
    let ocr_arc = Arc::clone(&ocr);
    tauri::async_runtime::spawn_blocking(move || ocr_arc.delete_models())
        .await
        .map_err(|e| format!("OCR model delete task failed: {e}"))?
        .map_err(|e| format!("{e:#}"))?;
    Ok(ocr.status())
}
