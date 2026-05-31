use std::path::{Path, PathBuf};

use cap_gaze_correction::{EyeContactConfig, GazeError};
use cap_project::RecordingMeta;
use serde::Serialize;
use specta::Type;
use tauri::AppHandle;
use tauri_specta::Event;

use crate::general_settings::GeneralSettingsStore;

#[derive(Debug, Serialize, Type, tauri_specta::Event, Clone)]
pub struct EyeContactProgress {
    pub progress: f64,
    pub message: String,
}

#[tauri::command]
#[specta::specta]
pub async fn apply_eye_contact_correction(
    app: AppHandle,
    project_path: String,
) -> Result<bool, String> {
    let config = GeneralSettingsStore::get(&app)
        .ok()
        .flatten()
        .map(|settings| settings.eye_contact_config)
        .unwrap_or_default()
        .validated();

    if !config.enabled {
        return Ok(false);
    }

    let path = PathBuf::from(&project_path);
    let meta = RecordingMeta::load_for_project(&path)
        .map_err(|e| format!("Failed to load recording meta: {e}"))?;

    let Some(camera_rel) = meta.camera_path() else {
        return Ok(false);
    };
    let camera_path = meta.path(&camera_rel);

    EyeContactProgress {
        progress: 0.0,
        message: "Starting eye-contact correction".to_string(),
    }
    .emit(&app)
    .ok();

    correct_camera_video(&app, &camera_path, &config)
        .await
        .map_err(|e| e.to_string())?;

    EyeContactProgress {
        progress: 1.0,
        message: "Eye-contact correction complete".to_string(),
    }
    .emit(&app)
    .ok();

    Ok(true)
}

async fn correct_camera_video(
    _app: &AppHandle,
    _camera_path: &Path,
    _config: &EyeContactConfig,
) -> Result<(), GazeError> {
    Err(GazeError::NotImplemented(
        "camera video transcode and landmark-detection backend",
    ))
}
