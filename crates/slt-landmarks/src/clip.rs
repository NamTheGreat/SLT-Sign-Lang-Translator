//! Deterministic clip replay extractor and landmark-vector parity self-check.

use slt_core::{FEATURE_DIM, RawFrame, append_velocity, normalize_frame};

use crate::{LandmarkError, LandmarkExtractor, RgbFrame};

/// Replays a saved clip of `RawFrame`s (loops at end) for offline tests and harnesses.
#[derive(Debug, Clone)]
pub struct ReplayExtractor {
    frames: Vec<RawFrame>,
    cursor: usize,
}

impl ReplayExtractor {
    pub fn new(frames: Vec<RawFrame>) -> Self {
        Self { frames, cursor: 0 }
    }
}

impl LandmarkExtractor for ReplayExtractor {
    fn extract(&mut self, _frame: &RgbFrame, _timestamp_ms: i64) -> Result<RawFrame, LandmarkError> {
        if self.frames.is_empty() {
            return Ok(RawFrame::default());
        }
        let out = self.frames[self.cursor % self.frames.len()];
        self.cursor += 1;
        Ok(out)
    }
}

/// Verifies that two extracted clips produce identical normalized + velocity
/// feature vectors (`FEATURE_DIM = 390`) within `tol`.
pub fn verify_clip_parity(
    expected: &[RawFrame],
    actual: &[RawFrame],
    tol: f32,
) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!(
            "clip length mismatch: expected {}, got {}",
            expected.len(),
            actual.len()
        ));
    }
    let exp_pos: Vec<_> = expected.iter().map(normalize_frame).collect();
    let act_pos: Vec<_> = actual.iter().map(normalize_frame).collect();
    let exp_feat = append_velocity(&exp_pos);
    let act_feat = append_velocity(&act_pos);

    for (t, (e, a)) in exp_feat.iter().zip(act_feat.iter()).enumerate() {
        for c in 0..FEATURE_DIM {
            let diff = (e[c] - a[c]).abs();
            if !diff.is_finite() || diff > tol {
                return Err(format!(
                    "parity mismatch at frame {t}, channel {c}: expected {}, got {} (diff {diff} > {tol})",
                    e[c], a[c]
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use slt_core::{LEFT_SHOULDER, RIGHT_SHOULDER};

    fn sample_clip() -> Vec<RawFrame> {
        (0..4)
            .map(|t| {
                let mut f = RawFrame::default();
                f.pose[LEFT_SHOULDER] = [0.4, 0.5, 0.0];
                f.pose[RIGHT_SHOULDER] = [0.6, 0.5, 0.0];
                for (i, pt) in f.left_hand.iter_mut().enumerate() {
                    *pt = [0.3 + i as f32 * 0.01, 0.5 - t as f32 * 0.02, 0.0];
                }
                f
            })
            .collect()
    }

    #[test]
    fn saved_clip_parity_self_check_passes_and_detects_drift() {
        let clip = sample_clip();
        let mut extractor = ReplayExtractor::new(clip.clone());
        let dummy = RgbFrame::new(2, 2, vec![0u8; 12]).unwrap();

        let extracted: Vec<RawFrame> = (0..clip.len())
            .map(|i| extractor.extract(&dummy, i as i64 * 33).unwrap())
            .collect();

        verify_clip_parity(&clip, &extracted, 1e-5).expect("identical clip must pass");

        let mut drifted = extracted;
        drifted[2].left_hand[5][1] += 0.05;
        let err = verify_clip_parity(&clip, &drifted, 1e-5).unwrap_err();
        assert!(err.contains("parity mismatch at frame 2"), "got: {err}");
    }

    #[test]
    fn rejects_invalid_rgb_buffer_size() {
        assert!(RgbFrame::new(4, 4, vec![0u8; 10]).is_err());
        assert!(RgbFrame::new(0, 4, vec![]).is_err());
    }
}
