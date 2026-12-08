//! Minimal `nokhwa` webcam capture returning packed sRGB `RgbFrame`s.
//!
//! Uses `decode_image::<RgbFormat>` so macOS AVFoundation NV12 / YUYV buffers
//! are converted cleanly into packed RGB without manual planar math.

use nokhwa::{
    Camera,
    pixel_format::RgbFormat,
    utils::{CameraIndex, RequestedFormat, RequestedFormatType},
};
use slt_landmarks::RgbFrame;

pub struct WebcamCapture {
    cam: Camera,
}

impl WebcamCapture {
    pub fn open(index: u32) -> Result<Self, String> {
        let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
        let mut cam = Camera::new(CameraIndex::Index(index), req)
            .map_err(|e| format!("failed to open camera {index}: {e}"))?;
        cam.open_stream()
            .map_err(|e| format!("failed to start camera stream: {e}"))?;
        Ok(Self { cam })
    }

    pub fn next_rgb_frame(&mut self) -> Result<RgbFrame, String> {
        let buf = self
            .cam
            .frame()
            .map_err(|e| format!("camera frame error: {e}"))?;
        let decoded = buf
            .decode_image::<RgbFormat>()
            .map_err(|e| format!("RGB decode error (macOS NV12/YUYV?): {e}"))?;
        let (w, h) = (decoded.width(), decoded.height());
        RgbFrame::new(w, h, decoded.into_raw()).map_err(|e| e.to_string())
    }
}
