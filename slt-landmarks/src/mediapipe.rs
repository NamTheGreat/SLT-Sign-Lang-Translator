//! MediaPipe Tasks `HolisticLandmarker` C ABI bindings loaded at runtime via `dlopen`.
//!
//! Layout follows MediaPipe Tasks C API (`holistic_landmarker.h`, `landmark.h`,
//! `mp_image.h`) so `libmediapipe.dylib` can be loaded dynamically without linking
//! C++ or Bazel at build time.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;

use libloading::{Library, Symbol};
use slt_core::{HAND_COUNT, POSE_UPPER_COUNT, RawFrame};

use crate::{LandmarkError, LandmarkExtractor, RgbFrame};

/// MediaPipe `RunningMode::VIDEO` (= 2).
const RUNNING_MODE_VIDEO: c_int = 2;
/// MediaPipe `ImageFormat::SRGB` (= 1).
const IMAGE_FORMAT_SRGB: c_int = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NormalizedLandmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub has_visibility: bool,
    pub visibility: f32,
    pub has_presence: bool,
    pub presence: f32,
    pub name: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NormalizedLandmarks {
    pub landmarks: *const NormalizedLandmark,
    pub landmarks_count: u32,
}

impl NormalizedLandmarks {
    fn as_slice(&self) -> &[NormalizedLandmark] {
        if self.landmarks.is_null() || self.landmarks_count == 0 {
            &[]
        } else {
            // SAFETY: pointer and count are populated by MediaPipe C API or unit tests.
            unsafe { std::slice::from_raw_parts(self.landmarks, self.landmarks_count as usize) }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HolisticLandmarkerResult {
    pub face_landmarks: NormalizedLandmarks,
    pub pose_landmarks: NormalizedLandmarks,
    pub pose_world_landmarks: NormalizedLandmarks,
    pub left_hand_landmarks: NormalizedLandmarks,
    pub left_hand_world_landmarks: NormalizedLandmarks,
    pub right_hand_landmarks: NormalizedLandmarks,
    pub right_hand_world_landmarks: NormalizedLandmarks,
}

impl Default for HolisticLandmarkerResult {
    fn default() -> Self {
        let empty = NormalizedLandmarks {
            landmarks: ptr::null(),
            landmarks_count: 0,
        };
        Self {
            face_landmarks: empty,
            pose_landmarks: empty,
            pose_world_landmarks: empty,
            left_hand_landmarks: empty,
            left_hand_world_landmarks: empty,
            right_hand_landmarks: empty,
            right_hand_world_landmarks: empty,
        }
    }
}

#[repr(C)]
struct BaseOptions {
    model_asset_buffer: *const c_char,
    model_asset_buffer_count: u32,
    model_asset_path: *const c_char,
}

#[repr(C)]
struct HolisticLandmarkerOptions {
    base_options: BaseOptions,
    running_mode: c_int,
    min_face_detection_confidence: f32,
    min_face_suppression_threshold: f32,
    min_face_presence_confidence: f32,
    min_pose_detection_confidence: f32,
    min_pose_suppression_threshold: f32,
    min_pose_presence_confidence: f32,
    min_hand_landmarks_confidence: f32,
    output_face_blendshapes: bool,
    output_segmentation_mask: bool,
    result_callback: *const c_void,
}

#[repr(C)]
struct ImageFrame {
    format: c_int,
    image_buffer: *const u8,
    width: c_int,
    height: c_int,
}

#[repr(C)]
struct MpImage {
    image_type: c_int, // 0 = IMAGE_FRAME
    image_frame: ImageFrame,
}

type CreateFn =
    unsafe extern "C" fn(*const HolisticLandmarkerOptions, *mut *mut c_char) -> *mut c_void;
type DetectVideoFn = unsafe extern "C" fn(
    *mut c_void,
    *const MpImage,
    i64,
    *mut HolisticLandmarkerResult,
    *mut *mut c_char,
) -> c_int;
type CloseResultFn = unsafe extern "C" fn(*mut HolisticLandmarkerResult);
type CloseFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type FreeErrFn = unsafe extern "C" fn(*mut c_char);

#[derive(Debug, Clone)]
pub struct HolisticConfig {
    pub min_pose_confidence: f32,
    pub min_hand_confidence: f32,
}

impl Default for HolisticConfig {
    fn default() -> Self {
        Self {
            min_pose_confidence: 0.5,
            min_hand_confidence: 0.5,
        }
    }
}

/// Converts a MediaPipe C ABI `HolisticLandmarkerResult` into `slt-core`'s
/// GISLR-compatible `RawFrame` (upper-body pose 0..22 + left/right 21-point hands).
/// Missing landmarks remain `NaN` so `slt_core::hand_present` and `normalize_frame`
/// handle gaps identically to GISLR Parquet rows.
pub fn result_to_raw_frame(res: &HolisticLandmarkerResult) -> RawFrame {
    let mut raw = RawFrame::default();

    for (i, lm) in res
        .pose_landmarks
        .as_slice()
        .iter()
        .take(POSE_UPPER_COUNT)
        .enumerate()
    {
        raw.pose[i] = [lm.x, lm.y, lm.z];
    }
    for (i, lm) in res
        .left_hand_landmarks
        .as_slice()
        .iter()
        .take(HAND_COUNT)
        .enumerate()
    {
        raw.left_hand[i] = [lm.x, lm.y, lm.z];
    }
    for (i, lm) in res
        .right_hand_landmarks
        .as_slice()
        .iter()
        .take(HAND_COUNT)
        .enumerate()
    {
        raw.right_hand[i] = [lm.x, lm.y, lm.z];
    }

    raw
}

/// Runtime-loaded MediaPipe `HolisticLandmarker` over `libmediapipe.dylib`.
///
/// shortcut: loads C ABI symbols dynamically (`dlopen`) rather than linking C++;
/// upgrade only if MediaPipe publishes an official Rust crate.
pub struct MediaPipeHolistic {
    _lib: Library,
    handle: *mut c_void,
    detect_video: DetectVideoFn,
    close_result: CloseResultFn,
    close: CloseFn,
    free_err: Option<FreeErrFn>,
}

// SAFETY: `MediaPipeHolistic` is exclusively owned behind `&mut self` for detection.
unsafe impl Send for MediaPipeHolistic {}

impl MediaPipeHolistic {
    pub fn open(
        lib_path: impl AsRef<Path>,
        model_path: impl AsRef<Path>,
        cfg: HolisticConfig,
    ) -> Result<Self, LandmarkError> {
        let model_cstr = CString::new(model_path.as_ref().to_string_lossy().as_bytes())
            .map_err(|e| LandmarkError::InitFailed(format!("invalid model path: {e}")))?;

        // SAFETY: caller supplies path to MediaPipe Tasks C shared library.
        let lib = unsafe { Library::new(lib_path.as_ref()) }
            .map_err(|e| LandmarkError::LoadFailed(format!("{}: {e}", lib_path.as_ref().display())))?;

        let (create, detect_video, close_result, close, free_err) = unsafe {
            let create: Symbol<'_, CreateFn> = lib
                .get(b"holistic_landmarker_create\0")
                .map_err(|e| LandmarkError::LoadFailed(e.to_string()))?;
            let detect_video: Symbol<'_, DetectVideoFn> = lib
                .get(b"holistic_landmarker_detect_for_video\0")
                .map_err(|e| LandmarkError::LoadFailed(e.to_string()))?;
            let close_result: Symbol<'_, CloseResultFn> = lib
                .get(b"holistic_landmarker_close_result\0")
                .map_err(|e| LandmarkError::LoadFailed(e.to_string()))?;
            let close: Symbol<'_, CloseFn> = lib
                .get(b"holistic_landmarker_close\0")
                .map_err(|e| LandmarkError::LoadFailed(e.to_string()))?;
            let free_err: Option<FreeErrFn> = lib
                .get::<FreeErrFn>(b"holistic_landmarker_free_error\0")
                .ok()
                .map(|s| *s);
            (*create, *detect_video, *close_result, *close, free_err)
        };

        let opts = HolisticLandmarkerOptions {
            base_options: BaseOptions {
                model_asset_buffer: ptr::null(),
                model_asset_buffer_count: 0,
                model_asset_path: model_cstr.as_ptr(),
            },
            running_mode: RUNNING_MODE_VIDEO,
            min_face_detection_confidence: 0.5,
            min_face_suppression_threshold: 0.5,
            min_face_presence_confidence: 0.5,
            min_pose_detection_confidence: cfg.min_pose_confidence,
            min_pose_suppression_threshold: 0.5,
            min_pose_presence_confidence: cfg.min_pose_confidence,
            min_hand_landmarks_confidence: cfg.min_hand_confidence,
            output_face_blendshapes: false,
            output_segmentation_mask: false,
            result_callback: ptr::null(),
        };

        let mut err_ptr: *mut c_char = ptr::null_mut();
        let handle = unsafe { create(&opts, &mut err_ptr) };
        if handle.is_null() {
            let msg = take_c_error(err_ptr, free_err);
            return Err(LandmarkError::InitFailed(msg));
        }

        Ok(Self {
            _lib: lib,
            handle,
            detect_video,
            close_result,
            close,
            free_err,
        })
    }
}

impl LandmarkExtractor for MediaPipeHolistic {
    fn extract(&mut self, frame: &RgbFrame, timestamp_ms: i64) -> Result<RawFrame, LandmarkError> {
        let mp_img = MpImage {
            image_type: 0,
            image_frame: ImageFrame {
                format: IMAGE_FORMAT_SRGB,
                image_buffer: frame.rgb.as_ptr(),
                width: frame.width as c_int,
                height: frame.height as c_int,
            },
        };

        let mut result = HolisticLandmarkerResult::default();
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let status = unsafe {
            (self.detect_video)(
                self.handle,
                &mp_img,
                timestamp_ms,
                &mut result,
                &mut err_ptr,
            )
        };
        if status != 0 {
            let msg = take_c_error(err_ptr, self.free_err);
            return Err(LandmarkError::DetectFailed(msg));
        }

        let raw = result_to_raw_frame(&result);
        unsafe { (self.close_result)(&mut result) };
        Ok(raw)
    }
}

impl Drop for MediaPipeHolistic {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let mut err_ptr: *mut c_char = ptr::null_mut();
            unsafe {
                let _ = (self.close)(self.handle, &mut err_ptr);
                if !err_ptr.is_null()
                    && let Some(free_fn) = self.free_err
                {
                    free_fn(err_ptr);
                }
            }
            self.handle = ptr::null_mut();
        }
    }
}

fn take_c_error(err_ptr: *mut c_char, free_err: Option<FreeErrFn>) -> String {
    if err_ptr.is_null() {
        return "unknown MediaPipe C API error".into();
    }
    let msg = unsafe { CStr::from_ptr(err_ptr) }
        .to_string_lossy()
        .into_owned();
    if let Some(free_fn) = free_err {
        unsafe { free_fn(err_ptr) };
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use slt_core::{HAND_DIM, LEFT_SHOULDER, POS_DIM, POSE_DIM, RIGHT_SHOULDER, hand_present, normalize_frame};

    fn lm(x: f32, y: f32, z: f32) -> NormalizedLandmark {
        NormalizedLandmark {
            x,
            y,
            z,
            has_visibility: true,
            visibility: 1.0,
            has_presence: true,
            presence: 1.0,
            name: ptr::null(),
        }
    }

    #[test]
    fn c_abi_result_maps_pose_and_hands_identically_to_gislr() {
        // 33 pose landmarks (indices 23..32 are legs and must be dropped)
        let mut pose_vec: Vec<NormalizedLandmark> = (0..33)
            .map(|i| lm(i as f32 * 0.01, i as f32 * 0.02, 0.0))
            .collect();
        pose_vec[LEFT_SHOULDER] = lm(0.4, 0.5, 0.0);
        pose_vec[RIGHT_SHOULDER] = lm(0.6, 0.5, 0.0);

        let lh_vec: Vec<NormalizedLandmark> = (0..HAND_COUNT)
            .map(|i| lm(0.3 + i as f32 * 0.01, 0.6, 0.0))
            .collect();

        let res = HolisticLandmarkerResult {
            pose_landmarks: NormalizedLandmarks {
                landmarks: pose_vec.as_ptr(),
                landmarks_count: pose_vec.len() as u32,
            },
            left_hand_landmarks: NormalizedLandmarks {
                landmarks: lh_vec.as_ptr(),
                landmarks_count: lh_vec.len() as u32,
            },
            ..Default::default()
        };

        let raw = result_to_raw_frame(&res);
        assert!(hand_present(&raw.left_hand));
        assert!(!hand_present(&raw.right_hand));

        let norm = normalize_frame(&raw);
        assert_eq!(norm.len(), POS_DIM);
        assert!(norm.iter().all(|v| v.is_finite()));
        // Right hand absent -> exact zeros in [POSE_DIM + HAND_DIM .. POS_DIM].
        assert!(norm[POSE_DIM + HAND_DIM..POS_DIM].iter().all(|&v| v == 0.0));
        // Left shoulder normalized to [-0.5, 0, 0] around mid-shoulder (0.5, 0.5) / width 0.2.
        assert!((norm[LEFT_SHOULDER * 3] + 0.5).abs() < 1e-5);
        assert!((norm[RIGHT_SHOULDER * 3] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn missing_dylib_returns_clean_load_error() {
        let err = MediaPipeHolistic::open(
            "/nonexistent/libmediapipe.dylib",
            "/nonexistent/holistic.task",
            HolisticConfig::default(),
        )
        .err()
        .expect("should fail cleanly");
        assert!(matches!(err, LandmarkError::LoadFailed(_)));
    }
}
