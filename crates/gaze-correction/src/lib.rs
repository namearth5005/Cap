pub mod warp;

#[cfg(feature = "onnx")]
pub mod onnx;

pub use cap_project::{EyeContactConfig, EyeContactModel};

#[derive(Debug)]
pub enum GazeError {
    InvalidFrame,
    DetectorUnavailable,
    ModelLoad(String),
    Inference(String),
    NotImplemented(&'static str),
}

impl std::fmt::Display for GazeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidFrame => write!(f, "frame buffer does not match its dimensions"),
            Self::DetectorUnavailable => write!(f, "no face-landmark detector is available"),
            Self::ModelLoad(m) => write!(f, "failed to load model: {m}"),
            Self::Inference(m) => write!(f, "inference failed: {m}"),
            Self::NotImplemented(m) => write!(f, "not implemented: {m}"),
        }
    }
}

impl std::error::Error for GazeError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn distance(self, other: Point) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EyeLandmarks {
    pub iris_center: Point,
    pub eye_center: Point,
    pub iris_radius: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct FaceLandmarks {
    pub left_eye: EyeLandmarks,
    pub right_eye: EyeLandmarks,
}

pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; (width as usize) * (height as usize) * 3],
        }
    }

    pub fn from_data(width: u32, height: u32, data: Vec<u8>) -> Result<Self, GazeError> {
        if data.len() != (width as usize) * (height as usize) * 3 {
            return Err(GazeError::InvalidFrame);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    fn index(&self, x: u32, y: u32) -> usize {
        ((y * self.width + x) * 3) as usize
    }

    pub fn contains(&self, x: i64, y: i64) -> bool {
        x >= 0 && y >= 0 && (x as u32) < self.width && (y as u32) < self.height
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = self.index(x, y);
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgb: [u8; 3]) {
        let i = self.index(x, y);
        self.data[i] = rgb[0];
        self.data[i + 1] = rgb[1];
        self.data[i + 2] = rgb[2];
    }
}

pub trait FaceDetector {
    fn detect(&self, frame: &RgbFrame) -> Result<Vec<FaceLandmarks>, GazeError>;
}

pub trait GazeRedirector {
    fn redirect(&self, frame: &mut RgbFrame, faces: &[FaceLandmarks]) -> Result<(), GazeError>;
}

pub fn redirector_for(config: &EyeContactConfig) -> Box<dyn GazeRedirector + Send> {
    let strength = config.strength as f32;
    match config.model {
        EyeContactModel::Warp | EyeContactModel::Onnx => {
            Box::new(warp::WarpRedirector::new(strength))
        }
    }
}

pub struct GazeCorrector<D: FaceDetector> {
    detector: D,
    redirector: Box<dyn GazeRedirector + Send>,
}

impl<D: FaceDetector> GazeCorrector<D> {
    pub fn new(detector: D, config: &EyeContactConfig) -> Self {
        Self {
            detector,
            redirector: redirector_for(config),
        }
    }

    pub fn correct_frame(&self, frame: &mut RgbFrame) -> Result<bool, GazeError> {
        let faces = self.detector.detect(frame)?;
        if faces.is_empty() {
            return Ok(false);
        }
        self.redirector.redirect(frame, &faces)?;
        Ok(true)
    }
}
