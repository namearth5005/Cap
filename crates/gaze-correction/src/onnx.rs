use std::path::PathBuf;

use crate::{FaceDetector, FaceLandmarks, GazeError, RgbFrame};

pub struct FaceLandmarkDetector {
    model_path: PathBuf,
}

impl FaceLandmarkDetector {
    pub fn from_path(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
        }
    }

    pub fn model_path(&self) -> &PathBuf {
        &self.model_path
    }
}

impl FaceDetector for FaceLandmarkDetector {
    fn detect(&self, _frame: &RgbFrame) -> Result<Vec<FaceLandmarks>, GazeError> {
        Err(GazeError::NotImplemented(
            "ONNX face-landmark detection backend pending model integration",
        ))
    }
}
