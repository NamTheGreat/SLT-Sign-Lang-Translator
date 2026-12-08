//! Rust landmark extraction matching `slt-core` / GISLR topology.
//!
//! Primary runtime backend: `MediaPipeHolistic`, which `dlopen`s `libmediapipe`
//! via the MediaPipe Tasks C ABI (`HolisticLandmarker`) with zero C++ build-time
//! coupling. Also ships `ReplayExtractor` and `verify_clip_parity` for offline
//! self-checks and deterministic tests.

pub mod clip;
pub mod mediapipe;

use std::fmt;

use slt_core::RawFrame;

pub use clip::{ReplayExtractor, verify_clip_parity};
pub use mediapipe::{HolisticConfig, MediaPipeHolistic};

/// Packed 8-bit sRGB image buffer (`width * height * 3` bytes).
#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, LandmarkError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| LandmarkError::InvalidFrame("frame dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(LandmarkError::InvalidFrame(format!(
                "expected {expected} RGB bytes for {width}x{height}, got {}",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

#[derive(Debug)]
pub enum LandmarkError {
    InvalidFrame(String),
    LoadFailed(String),
    InitFailed(String),
    DetectFailed(String),
}

impl fmt::Display for LandmarkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFrame(m) => write!(f, "invalid frame: {m}"),
            Self::LoadFailed(m) => write!(f, "failed to load landmark library: {m}"),
            Self::InitFailed(m) => write!(f, "failed to initialize landmarker: {m}"),
            Self::DetectFailed(m) => write!(f, "landmark detection failed: {m}"),
        }
    }
}

impl std::error::Error for LandmarkError {}

/// Extracts upper-body pose + both hands in `slt-core` layout from an RGB frame.
pub trait LandmarkExtractor {
    fn extract(&mut self, frame: &RgbFrame, timestamp_ms: i64) -> Result<RawFrame, LandmarkError>;
}
