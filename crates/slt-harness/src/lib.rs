//! Live sign-language inference pipeline: hand-in-frame + motion-velocity IDLE gate,
//! sliding-window Burn inference, `GlossAssembler`, and macOS webcam capture.

pub mod camera;

use std::collections::VecDeque;

use burn::{prelude::*, tensor::activation};
use slt_core::{
    DatasetSplit, FEATURE_DIM, GlossAssembler, GlossConfig, GlossEvent, NO_SIGN_LABEL, POS_DIM,
    POSE_DIM, RawFrame, VelocityTracker, hand_present, normalize_frame,
};
use slt_model::{ModelMeta, SignModel};

#[derive(Debug, Clone, Copy)]
pub struct IdleGateConfig {
    /// Minimum RMS across the 195 velocity channels to treat the signer as active.
    pub min_motion_rms: f32,
    /// When true, both hands missing forces `NO_SIGN` even if pose moves.
    pub require_hand: bool,
}

impl Default for IdleGateConfig {
    fn default() -> Self {
        Self {
            min_motion_rms: 0.008,
            require_hand: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GateStatus {
    pub is_idle: bool,
    pub hand_in_frame: bool,
    pub motion_rms: f32,
}

/// Computes RMS over the velocity half (`[POS_DIM..FEATURE_DIM]`) of a feature frame.
pub fn velocity_rms(feat: &[f32; FEATURE_DIM]) -> f32 {
    let sum_sq: f32 = feat[POS_DIM..FEATURE_DIM].iter().map(|&v| v * v).sum();
    (sum_sq / (POS_DIM as f32)).sqrt()
}

pub fn eval_idle_gate(
    cfg: IdleGateConfig,
    hand_in_frame: bool,
    feat: &[f32; FEATURE_DIM],
) -> GateStatus {
    let motion_rms = velocity_rms(feat);
    let is_idle = (cfg.require_hand && !hand_in_frame) || motion_rms < cfg.min_motion_rms;
    GateStatus {
        is_idle,
        hand_in_frame,
        motion_rms,
    }
}

#[derive(Debug, Clone)]
pub struct FramePrediction {
    pub label: String,
    pub confidence: f32,
    pub gate: GateStatus,
    pub event: GlossEvent,
}

pub struct LivePipeline {
    model: SignModel,
    meta: ModelMeta,
    device: Device,
    vel: VelocityTracker,
    window: VecDeque<[f32; FEATURE_DIM]>,
    gate_cfg: IdleGateConfig,
    gloss: GlossAssembler,
}

impl LivePipeline {
    pub fn new(
        model: SignModel,
        meta: ModelMeta,
        device: Device,
        gate_cfg: IdleGateConfig,
        gloss_cfg: GlossConfig,
    ) -> Self {
        let cap = meta.seq_len.max(1);
        Self {
            model,
            meta,
            device,
            vel: VelocityTracker::default(),
            window: VecDeque::with_capacity(cap),
            gate_cfg,
            gloss: GlossAssembler::new(gloss_cfg),
        }
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    pub fn current_gloss(&self) -> &[String] {
        self.gloss.current_buffer()
    }

    pub fn reset(&mut self) {
        self.vel.reset();
        self.window.clear();
        self.gloss.reset();
    }

    pub fn push_raw(&mut self, raw: &RawFrame, now_ms: u64) -> FramePrediction {
        let hand_in_frame = hand_present(&raw.left_hand) || hand_present(&raw.right_hand);
        let pos = normalize_frame(raw);
        self.push_normalized(&pos, hand_in_frame, now_ms)
    }

    pub fn push_normalized(
        &mut self,
        pos: &[f32; POS_DIM],
        hand_in_frame: bool,
        now_ms: u64,
    ) -> FramePrediction {
        let feat = self.vel.push(*pos);
        if self.window.len() == self.meta.seq_len {
            self.window.pop_front();
        }
        self.window.push_back(feat);

        let gate = eval_idle_gate(self.gate_cfg, hand_in_frame, &feat);
        if gate.is_idle || self.window.len() < self.meta.seq_len {
            let event = self.gloss.process(NO_SIGN_LABEL, 1.0, now_ms);
            return FramePrediction {
                label: NO_SIGN_LABEL.to_string(),
                confidence: 1.0,
                gate,
                event,
            };
        }

        let (label, confidence) = self.predict_window();
        let event = self.gloss.process(&label, confidence, now_ms);
        FramePrediction {
            label,
            confidence,
            gate,
            event,
        }
    }

    fn predict_window(&self) -> (String, f32) {
        let seq_len = self.meta.seq_len;
        let mut flat = Vec::with_capacity(seq_len * FEATURE_DIM);
        for f in &self.window {
            flat.extend_from_slice(f);
        }
        let x = Tensor::<1>::from_floats(flat.as_slice(), &self.device)
            .reshape([1, seq_len, FEATURE_DIM]);
        let probs = activation::softmax(self.model.forward(x), 1)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap_or_default();

        let mut best_idx = 0usize;
        let mut best_prob = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_idx = i;
            }
        }
        let label = self
            .meta
            .classes
            .get(best_idx)
            .cloned()
            .unwrap_or_else(|| NO_SIGN_LABEL.to_string());
        (label, best_prob)
    }

    /// Replays a `.sltd` split through the live pipeline (including IDLE gate)
    /// to measure unseen-signer accuracy and false-positive rate on `NO_SIGN`.
    pub fn evaluate_split_live(&mut self, split: &DatasetSplit) -> (usize, usize) {
        let mut correct = 0usize;
        let mut total = 0usize;
        for sample in &split.samples {
            self.reset();
            let expected = split
                .classes
                .get(sample.label as usize)
                .map(String::as_str)
                .unwrap_or(NO_SIGN_LABEL);
            let mut last_label = NO_SIGN_LABEL.to_string();
            for (t, pos) in sample.frames.iter().enumerate() {
                let hand_ok = pos[POSE_DIM..POS_DIM].iter().any(|&v| v != 0.0);
                let pred = self.push_normalized(pos, hand_ok, (t as u64) * 33);
                last_label = pred.label;
            }
            if last_label == expected {
                correct += 1;
            }
            total += 1;
        }
        (correct, total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slt_core::{LEFT_SHOULDER, RIGHT_SHOULDER, Sample};
    use slt_model::{AugConfig, SignModelConfig, TrainConfig, train_model};

    #[test]
    fn idle_gate_blocks_missing_hands_and_still_frames() {
        let cfg = IdleGateConfig::default();
        let still = [0.0f32; FEATURE_DIM];
        assert!(eval_idle_gate(cfg, true, &still).is_idle);

        let mut moving = [0.0f32; FEATURE_DIM];
        moving[POS_DIM] = 0.5;
        assert!(eval_idle_gate(cfg, false, &moving).is_idle);
        assert!(!eval_idle_gate(cfg, true, &moving).is_idle);
    }

    #[test]
    fn live_pipeline_gates_idle_and_classifies_moving_sign() {
        let device = Device::flex();
        let classes = vec![NO_SIGN_LABEL.to_string(), "hello".to_string()];
        let seq_len = 6;

        let make_sample = |label: u32, signer_id: i64| -> Sample {
            let frames = (0..seq_len)
                .map(|t| {
                    let mut f = [0.0f32; POS_DIM];
                    let tf = (t as f32) / (seq_len as f32);
                    if label == 0 {
                        f[0] = 0.05;
                    } else {
                        f[POSE_DIM + 3] = 0.2 + 0.6 * tf;
                        f[POSE_DIM + 4] = 0.5;
                        f[POSE_DIM + 6] = -0.1 + 0.6 * tf;
                    }
                    f
                })
                .collect();
            Sample {
                label,
                signer_id,
                frames,
            }
        };

        let train = DatasetSplit {
            seq_len,
            classes: classes.clone(),
            samples: (1..=4)
                .flat_map(|s| [make_sample(0, s), make_sample(1, s)])
                .collect(),
        };
        let val = DatasetSplit {
            seq_len,
            classes: classes.clone(),
            samples: vec![make_sample(0, 99), make_sample(1, 99)],
        };

        let out_dir = std::env::temp_dir().join("slt_harness_live_test");
        let _ = std::fs::remove_dir_all(&out_dir);
        let cfg = SignModelConfig::new(classes.len())
            .with_d_model(24)
            .with_d_ff(48)
            .with_n_heads(2)
            .with_n_layers(1)
            .with_dropout(0.0);
        let train_cfg = TrainConfig {
            epochs: 10,
            batch_size: 4,
            lr: 5e-3,
            weight_decay: 0.0,
            seed: 5,
            aug: AugConfig {
                max_rot_deg: 2.0,
                scale_jitter: 0.02,
                noise_std: 0.002,
            },
        };
        let (model, _) =
            train_model(cfg.clone(), &train_cfg, &train, &val, None, &out_dir, &device).unwrap();
        let _ = std::fs::remove_dir_all(&out_dir);

        let meta = ModelMeta {
            classes,
            seq_len,
            config: cfg,
        };
        let mut pipe = LivePipeline::new(
            model,
            meta,
            device,
            IdleGateConfig::default(),
            GlossConfig::default(),
        );

        let (correct, total) = pipe.evaluate_split_live(&val);
        assert_eq!(correct, total, "expected 100% live replay accuracy");

        // Verify RawFrame path with missing hands is gated as IDLE.
        pipe.reset();
        let mut no_hand = RawFrame::default();
        no_hand.pose[LEFT_SHOULDER] = [0.4, 0.5, 0.0];
        no_hand.pose[RIGHT_SHOULDER] = [0.6, 0.5, 0.0];
        let pred = pipe.push_raw(&no_hand, 100);
        assert!(pred.gate.is_idle);
        assert_eq!(pred.label, NO_SIGN_LABEL);

        // Verify RawFrame with moving hand passes gate.
        let mut with_hand = no_hand;
        for (i, pt) in with_hand.left_hand.iter_mut().enumerate() {
            *pt = [0.3 + i as f32 * 0.01, 0.5, 0.0];
        }
        let _ = pipe.push_raw(&with_hand, 133);
        for pt in with_hand.left_hand.iter_mut().skip(1) {
            pt[1] -= 0.15;
        }
        let pred2 = pipe.push_raw(&with_hand, 166);
        assert!(pred2.gate.hand_in_frame);
        assert!(!pred2.gate.is_idle);
    }
}
