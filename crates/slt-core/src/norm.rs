//! Shared upper-body landmark normalization and frame-to-frame velocity deltas.
//!
//! Layout per normalized position frame (`POS_DIM = 195`):
//! - Upper-body pose: indices 0..23 (23 * 3 = 69), dropping legs 23..32
//! - Left hand: 21 * 3 = 63
//! - Right hand: 21 * 3 = 63
//!
//! With velocity deltas (`FEATURE_DIM = 390`): `[pos(195), pos[t] - pos[t-1](195)]`.

pub const POSE_UPPER_COUNT: usize = 23;
pub const HAND_COUNT: usize = 21;
pub const LEFT_SHOULDER: usize = 11;
pub const RIGHT_SHOULDER: usize = 12;

pub const POSE_DIM: usize = POSE_UPPER_COUNT * 3;
pub const HAND_DIM: usize = HAND_COUNT * 3;
pub const POS_DIM: usize = POSE_DIM + HAND_DIM * 2;
pub const FEATURE_DIM: usize = POS_DIM * 2;

pub const NO_SIGN_LABEL: &str = "NO_SIGN";

const EPS: f32 = 1e-6;

/// Raw MediaPipe Holistic frame before normalization (legs already excluded).
#[derive(Debug, Clone, Copy)]
pub struct RawFrame {
    pub pose: [[f32; 3]; POSE_UPPER_COUNT],
    pub left_hand: [[f32; 3]; HAND_COUNT],
    pub right_hand: [[f32; 3]; HAND_COUNT],
}

impl Default for RawFrame {
    fn default() -> Self {
        Self {
            pose: [[f32::NAN; 3]; POSE_UPPER_COUNT],
            left_hand: [[f32::NAN; 3]; HAND_COUNT],
            right_hand: [[f32::NAN; 3]; HAND_COUNT],
        }
    }
}

#[inline]
fn is_finite_pt(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// True when the hand has finite wrist and non-degenerate extent (distinguishes
/// real hands from GISLR `NaN` gaps and MediaPipe all-zero missing hands).
pub fn hand_present(hand: &[[f32; 3]; HAND_COUNT]) -> bool {
    let wrist = hand[0];
    if !is_finite_pt(wrist) {
        return false;
    }
    hand.iter().skip(1).any(|&p| {
        is_finite_pt(p) && norm3([p[0] - wrist[0], p[1] - wrist[1], p[2] - wrist[2]]) > EPS
    })
}

/// Normalize upper-body pose (0..22) relative to mid-shoulder `(11+12)/2`,
/// scaled by shoulder width. Non-finite points become `[0, 0, 0]`.
pub fn normalize_pose(pose: &[[f32; 3]; POSE_UPPER_COUNT]) -> [f32; POSE_DIM] {
    let mut out = [0.0f32; POSE_DIM];
    let ls = pose[LEFT_SHOULDER];
    let rs = pose[RIGHT_SHOULDER];
    if !is_finite_pt(ls) || !is_finite_pt(rs) {
        return out;
    }

    let width = norm3([ls[0] - rs[0], ls[1] - rs[1], ls[2] - rs[2]]);
    if width <= EPS {
        return out;
    }

    let mid = [
        (ls[0] + rs[0]) * 0.5,
        (ls[1] + rs[1]) * 0.5,
        (ls[2] + rs[2]) * 0.5,
    ];

    for (i, &p) in pose.iter().enumerate() {
        if is_finite_pt(p) {
            out[i * 3] = (p[0] - mid[0]) / width;
            out[i * 3 + 1] = (p[1] - mid[1]) / width;
            out[i * 3 + 2] = (p[2] - mid[2]) / width;
        }
    }
    out
}

/// Normalize a 21-point hand relative to wrist (index 0), scaled by max finger
/// distance from wrist. Missing (`NaN` or all-zero) hands become all zeros.
pub fn normalize_hand(hand: &[[f32; 3]; HAND_COUNT]) -> [f32; HAND_DIM] {
    let mut out = [0.0f32; HAND_DIM];
    let wrist = hand[0];
    if !is_finite_pt(wrist) {
        return out;
    }

    let mut centered = [[0.0f32; 3]; HAND_COUNT];
    let mut valid = [false; HAND_COUNT];
    let mut scale = 0.0f32;

    for (i, &p) in hand.iter().enumerate() {
        if is_finite_pt(p) {
            let c = [p[0] - wrist[0], p[1] - wrist[1], p[2] - wrist[2]];
            let d = norm3(c);
            if d > scale {
                scale = d;
            }
            centered[i] = c;
            valid[i] = true;
        }
    }

    if scale <= EPS {
        return out;
    }

    for i in 0..HAND_COUNT {
        if valid[i] {
            out[i * 3] = centered[i][0] / scale;
            out[i * 3 + 1] = centered[i][1] / scale;
            out[i * 3 + 2] = centered[i][2] / scale;
        }
    }
    out
}

/// Normalize one raw frame into a 195-float position vector.
pub fn normalize_frame(frame: &RawFrame) -> [f32; POS_DIM] {
    let pose = normalize_pose(&frame.pose);
    let left = normalize_hand(&frame.left_hand);
    let right = normalize_hand(&frame.right_hand);

    let mut out = [0.0f32; POS_DIM];
    out[..POSE_DIM].copy_from_slice(&pose);
    out[POSE_DIM..POSE_DIM + HAND_DIM].copy_from_slice(&left);
    out[POSE_DIM + HAND_DIM..].copy_from_slice(&right);
    out
}

/// Append frame-to-frame velocity deltas (`pos[t] - pos[t-1]`, zero at `t = 0`).
pub fn append_velocity(frames: &[[f32; POS_DIM]]) -> Vec<[f32; FEATURE_DIM]> {
    let mut out = Vec::with_capacity(frames.len());
    for (t, cur) in frames.iter().enumerate() {
        let mut feat = [0.0f32; FEATURE_DIM];
        feat[..POS_DIM].copy_from_slice(cur);
        if t > 0 {
            let prev = &frames[t - 1];
            for i in 0..POS_DIM {
                feat[POS_DIM + i] = cur[i] - prev[i];
            }
        }
        out.push(feat);
    }
    out
}

/// Streaming velocity helper for live inference without allocating full sequences.
#[derive(Debug, Default, Clone)]
pub struct VelocityTracker {
    prev: Option<[f32; POS_DIM]>,
}

impl VelocityTracker {
    pub fn push(&mut self, pos: [f32; POS_DIM]) -> [f32; FEATURE_DIM] {
        let mut feat = [0.0f32; FEATURE_DIM];
        feat[..POS_DIM].copy_from_slice(&pos);
        if let Some(prev) = self.prev {
            for i in 0..POS_DIM {
                feat[POS_DIM + i] = pos[i] - prev[i];
            }
        }
        self.prev = Some(pos);
        feat
    }

    pub fn reset(&mut self) {
        self.prev = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_centers_on_mid_shoulder_and_scales_by_width() {
        let mut pose = [[f32::NAN; 3]; POSE_UPPER_COUNT];
        pose[0] = [5.0, 2.0, 0.0]; // nose above mid-shoulder
        pose[LEFT_SHOULDER] = [4.0, 0.0, 0.0];
        pose[RIGHT_SHOULDER] = [6.0, 0.0, 0.0]; // width = 2, mid = (5, 0, 0)

        let norm = normalize_pose(&pose);
        assert_eq!(&norm[0..3], &[0.0, 1.0, 0.0]);
        assert_eq!(&norm[LEFT_SHOULDER * 3..LEFT_SHOULDER * 3 + 3], &[-0.5, 0.0, 0.0]);
        assert_eq!(&norm[RIGHT_SHOULDER * 3..RIGHT_SHOULDER * 3 + 3], &[0.5, 0.0, 0.0]);
        assert!(norm.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn missing_shoulders_or_nan_hands_never_produce_nan() {
        let raw = RawFrame::default();
        let out = normalize_frame(&raw);
        assert!(out.iter().all(|&v| v == 0.0));
        assert!(!hand_present(&raw.left_hand));
        assert!(!hand_present(&[[0.0; 3]; HAND_COUNT]));
    }

    #[test]
    fn hand_normalizes_relative_to_wrist_and_max_extent() {
        let mut hand = [[1.0, 2.0, 0.0]; HAND_COUNT];
        hand[8] = [1.0, 6.0, 0.0]; // distance 4 from wrist
        hand[12] = [3.0, 2.0, 0.0]; // distance 2 from wrist
        hand[4] = [f32::NAN, 0.0, 0.0]; // single bad point must not poison norm

        assert!(hand_present(&hand));
        let norm = normalize_hand(&hand);
        assert_eq!(&norm[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&norm[8 * 3..8 * 3 + 3], &[0.0, 1.0, 0.0]);
        assert_eq!(&norm[12 * 3..12 * 3 + 3], &[0.5, 0.0, 0.0]);
        assert_eq!(&norm[4 * 3..4 * 3 + 3], &[0.0, 0.0, 0.0]);
        assert!(norm.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn velocity_matches_batch_and_streaming() {
        let mut f0 = [0.0f32; POS_DIM];
        let mut f1 = [0.0f32; POS_DIM];
        f0[0] = 1.0;
        f1[0] = 3.5;
        f1[POSE_DIM] = -0.25;

        let batch = append_velocity(&[f0, f1]);
        assert_eq!(batch[0][POS_DIM], 0.0);
        assert_eq!(batch[1][POS_DIM], 2.5);
        assert_eq!(batch[1][POS_DIM + POSE_DIM], -0.25);

        let mut tracker = VelocityTracker::default();
        assert_eq!(tracker.push(f0), batch[0]);
        assert_eq!(tracker.push(f1), batch[1]);
    }
}
