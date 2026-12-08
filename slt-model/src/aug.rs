//! Sequence-level landmark augmentations applied to normalized `[T, POS_DIM]`
//! positions BEFORE `slt_core::append_velocity`.
//!
//! Fixes two bugs from the legacy Python trainer:
//! 1. One consistent 2D rotation angle + scale factor is sampled per sequence
//!    (not re-rolled independently per frame).
//! 2. Missing hands (all zeros) are masked back to exact zero AFTER Gaussian
//!    jitter so absent hands never become random noise.

use std::f32::consts::TAU;

use slt_core::{HAND_DIM, POS_DIM, POSE_DIM};

#[derive(Debug, Clone, Copy)]
pub struct AugConfig {
    /// Max in-plane rotation in degrees (sampled uniformly in `[-max_rot_deg, +max_rot_deg]`).
    pub max_rot_deg: f32,
    /// Uniform scale jitter around 1.0 (e.g. `0.10` => `[0.90, 1.10]`).
    pub scale_jitter: f32,
    /// Per-coordinate Gaussian noise standard deviation.
    pub noise_std: f32,
}

impl Default for AugConfig {
    fn default() -> Self {
        Self {
            max_rot_deg: 12.0,
            scale_jitter: 0.10,
            noise_std: 0.015,
        }
    }
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn uniform01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    /// Uniform float in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform01()
    }

    /// Standard normal `N(0, 1)` via Box-Muller.
    pub fn normal01(&mut self) -> f32 {
        let u1 = self.uniform01().max(1e-7);
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn perturb_block(
    dst: &mut [f32],
    cos_t: f32,
    sin_t: f32,
    scale: f32,
    noise_std: f32,
    rng: &mut Rng,
) {
    let (pts, _) = dst.as_chunks_mut::<3>();
    for pt in pts {
        // Keep missing landmarks (exact zero) at zero.
        if pt[0] == 0.0 && pt[1] == 0.0 && pt[2] == 0.0 {
            continue;
        }
        let rx = (pt[0] * cos_t - pt[1] * sin_t) * scale;
        let ry = (pt[0] * sin_t + pt[1] * cos_t) * scale;
        let rz = pt[2] * scale;
        if noise_std > 0.0 {
            pt[0] = rx + rng.normal01() * noise_std;
            pt[1] = ry + rng.normal01() * noise_std;
            pt[2] = rz + rng.normal01() * noise_std;
        } else {
            pt[0] = rx;
            pt[1] = ry;
            pt[2] = rz;
        }
    }
}

/// Apply sequence-consistent rotation + scale + Gaussian jitter with post-noise
/// missing-hand masking.
pub fn augment_sequence(
    frames: &[[f32; POS_DIM]],
    cfg: &AugConfig,
    rng: &mut Rng,
) -> Vec<[f32; POS_DIM]> {
    let theta = if cfg.max_rot_deg > 0.0 {
        rng.uniform(-cfg.max_rot_deg, cfg.max_rot_deg).to_radians()
    } else {
        0.0
    };
    let (sin_t, cos_t) = theta.sin_cos();

    let scale = if cfg.scale_jitter > 0.0 {
        rng.uniform(1.0 - cfg.scale_jitter, 1.0 + cfg.scale_jitter)
    } else {
        1.0
    };

    let left_end = POSE_DIM + HAND_DIM;

    frames
        .iter()
        .map(|src| {
            let left_ok = src[POSE_DIM..left_end].iter().any(|&v| v != 0.0);
            let right_ok = src[left_end..POS_DIM].iter().any(|&v| v != 0.0);

            let mut out = *src;
            perturb_block(&mut out[..POSE_DIM], cos_t, sin_t, scale, cfg.noise_std, rng);

            if left_ok {
                perturb_block(
                    &mut out[POSE_DIM..left_end],
                    cos_t,
                    sin_t,
                    scale,
                    cfg.noise_std,
                    rng,
                );
            } else {
                out[POSE_DIM..left_end].fill(0.0);
            }

            if right_ok {
                perturb_block(
                    &mut out[left_end..POS_DIM],
                    cos_t,
                    sin_t,
                    scale,
                    cfg.noise_std,
                    rng,
                );
            } else {
                out[left_end..POS_DIM].fill(0.0);
            }

            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_hands_stay_exact_zero_after_noise() {
        let mut frame = [0.0f32; POS_DIM];
        frame[0] = 0.5;
        frame[1] = -0.25;
        // Present left hand, absent right hand.
        frame[POSE_DIM + 3] = 1.0;

        let cfg = AugConfig {
            max_rot_deg: 20.0,
            scale_jitter: 0.2,
            noise_std: 0.5,
        };
        let mut rng = Rng::new(42);
        let aug = augment_sequence(&[frame, frame], &cfg, &mut rng);

        let left_end = POSE_DIM + HAND_DIM;
        for f in &aug {
            assert!(f[POSE_DIM..left_end].iter().any(|&v| v != 0.0));
            assert!(f[left_end..POS_DIM].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn rotation_is_consistent_across_all_frames() {
        let mut f0 = [0.0f32; POS_DIM];
        f0[0] = 1.0;
        f0[1] = 0.0;
        let mut f1 = [0.0f32; POS_DIM];
        f1[0] = 0.0;
        f1[1] = 1.0;

        let cfg = AugConfig {
            max_rot_deg: 25.0,
            scale_jitter: 0.0,
            noise_std: 0.0,
        };
        let mut rng = Rng::new(7);
        let aug = augment_sequence(&[f0, f1], &cfg, &mut rng);

        let a0 = aug[0][1].atan2(aug[0][0]);
        let a1 = aug[1][1].atan2(aug[1][0]) - std::f32::consts::FRAC_PI_2;
        assert!((a0 - a1).abs() < 1e-5, "angles differed: {a0} vs {a1}");
    }
}
