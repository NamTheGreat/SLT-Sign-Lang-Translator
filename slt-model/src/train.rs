//! Training, evaluation, and `.bpk` burnpack checkpoint persistence for `SignModel`.

use std::error::Error;
use std::fs;
use std::path::Path;

use burn::{
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams},
    prelude::*,
};
use serde::{Deserialize, Serialize};
use slt_core::{DatasetSplit, FEATURE_DIM, Sample, append_velocity};

use crate::aug::{AugConfig, Rng, augment_sequence};
use crate::model::{SignModel, SignModelConfig};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    pub classes: Vec<String>,
    pub seq_len: usize,
    pub config: SignModelConfig,
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f32,
    pub seed: u64,
    pub aug: AugConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            batch_size: 32,
            lr: 3e-4,
            weight_decay: 1e-2,
            seed: 42,
            aug: AugConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalMetrics {
    pub loss: f32,
    pub accuracy: f32,
    pub count: usize,
}

#[derive(Debug, Clone)]
pub struct TrainReport {
    pub final_train_loss: f32,
    pub best_val_acc: f32,
    pub best_val_loss: f32,
    pub test: Option<EvalMetrics>,
}

fn batch_to_tensors(
    samples: &[&Sample],
    seq_len: usize,
    aug: Option<(&AugConfig, &mut Rng)>,
    device: &Device,
) -> (Tensor<3>, Tensor<1, Int>) {
    let b = samples.len();
    let mut flat = Vec::with_capacity(b * seq_len * FEATURE_DIM);
    let mut labels = Vec::with_capacity(b);

    let mut aug_state = aug;
    for s in samples {
        let with_vel = if let Some((cfg, rng)) = aug_state.as_mut() {
            let perturbed = augment_sequence(&s.frames, cfg, rng);
            append_velocity(&perturbed)
        } else {
            append_velocity(&s.frames)
        };
        for f in &with_vel {
            flat.extend_from_slice(f);
        }
        labels.push(s.label as i32);
    }

    let x = Tensor::<1>::from_floats(flat.as_slice(), device).reshape([b, seq_len, FEATURE_DIM]);
    let y = Tensor::<1, Int>::from_ints(labels.as_slice(), device);
    (x, y)
}

fn scalar_f32(t: Tensor<1>) -> f32 {
    t.into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(f32::NAN)
}

fn scalar_i64(t: Tensor<1, Int>) -> i64 {
    t.into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(0)
}

pub fn evaluate_split(
    model: &SignModel,
    split: &DatasetSplit,
    batch_size: usize,
    device: &Device,
) -> EvalMetrics {
    if split.samples.is_empty() {
        return EvalMetrics {
            loss: 0.0,
            accuracy: 0.0,
            count: 0,
        };
    }

    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut total_loss = 0.0f32;
    let mut correct = 0usize;
    let mut total = 0usize;

    for chunk in split.samples.chunks(batch_size.max(1)) {
        let refs: Vec<&Sample> = chunk.iter().collect();
        let (x, y) = batch_to_tensors(&refs, split.seq_len, None, device);
        let logits = model.forward(x);
        let loss = loss_fn.forward(logits.clone(), y.clone());
        let loss_val = scalar_f32(loss);
        let preds = logits.argmax(1).reshape([refs.len()]);
        let hit = scalar_i64(preds.equal(y).int().sum()) as usize;

        total_loss += loss_val * (refs.len() as f32);
        correct += hit;
        total += refs.len();
    }

    EvalMetrics {
        loss: total_loss / (total as f32),
        accuracy: (correct as f32) / (total as f32),
        count: total,
    }
}

pub fn save_checkpoint(
    model: &SignModel,
    meta: &ModelMeta,
    out_dir: impl AsRef<Path>,
) -> Result<(), Box<dyn Error>> {
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;
    model.clone().save_file(out_dir.join("model.bpk"))?;
    fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(meta)?,
    )?;
    Ok(())
}

pub fn load_checkpoint(
    ckpt_dir: impl AsRef<Path>,
    device: &Device,
) -> Result<(SignModel, ModelMeta), Box<dyn Error>> {
    let ckpt_dir = ckpt_dir.as_ref();
    let meta: ModelMeta = serde_json::from_str(&fs::read_to_string(ckpt_dir.join("meta.json"))?)?;
    let model = meta
        .config
        .init(device)
        .try_load_file(ckpt_dir.join("model.bpk"))?;
    Ok((model, meta))
}

pub fn train_model(
    model_cfg: SignModelConfig,
    train_cfg: &TrainConfig,
    train_split: &DatasetSplit,
    val_split: &DatasetSplit,
    test_split: Option<&DatasetSplit>,
    out_dir: impl AsRef<Path>,
    eval_device: &Device,
) -> Result<(SignModel, TrainReport), Box<dyn Error>> {
    if train_split.samples.is_empty() {
        return Err("train split is empty".into());
    }

    let train_device = eval_device.clone().autodiff();
    let mut model = model_cfg.init(&train_device);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(train_cfg.weight_decay)
        .init();
    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);

    let meta = ModelMeta {
        classes: train_split.classes.clone(),
        seq_len: train_split.seq_len,
        config: model_cfg,
    };

    let mut rng = Rng::new(train_cfg.seed);
    let mut indices: Vec<usize> = (0..train_split.samples.len()).collect();
    let batch_size = train_cfg.batch_size.max(1);

    let mut best_val_acc = -1.0f32;
    let mut best_val_loss = f32::INFINITY;
    let mut final_train_loss = 0.0f32;
    let mut best_model: Option<SignModel> = None;

    for epoch in 0..train_cfg.epochs {
        rng.shuffle(&mut indices);
        let mut epoch_loss = 0.0f32;
        let mut seen = 0usize;

        for batch_idx in indices.chunks(batch_size) {
            let refs: Vec<&Sample> = batch_idx.iter().map(|&i| &train_split.samples[i]).collect();
            let (x, y) = batch_to_tensors(
                &refs,
                train_split.seq_len,
                Some((&train_cfg.aug, &mut rng)),
                &train_device,
            );
            let logits = model.forward(x);
            let loss = loss_fn.forward(logits, y);
            let loss_val = scalar_f32(loss.clone());

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(train_cfg.lr, model, grads);

            epoch_loss += loss_val * (refs.len() as f32);
            seen += refs.len();
        }

        final_train_loss = epoch_loss / (seen.max(1) as f32);
        let valid_model = model.valid();
        let val_metrics = evaluate_split(&valid_model, val_split, batch_size, eval_device);

        if val_metrics.accuracy > best_val_acc
            || ((val_metrics.accuracy - best_val_acc).abs() < 1e-6
                && val_metrics.loss < best_val_loss)
        {
            best_val_acc = val_metrics.accuracy;
            best_val_loss = val_metrics.loss;
            save_checkpoint(&valid_model, &meta, &out_dir)?;
            best_model = Some(valid_model);
        }

        eprintln!(
            "epoch {:>3}/{} | train_loss={:.4} | val_loss={:.4} | val_acc={:.2}%",
            epoch + 1,
            train_cfg.epochs,
            final_train_loss,
            val_metrics.loss,
            val_metrics.accuracy * 100.0
        );
    }

    let best = best_model.unwrap_or_else(|| model.valid());
    let test = test_split.map(|ts| evaluate_split(&best, ts, batch_size, eval_device));

    Ok((
        best,
        TrainReport {
            final_train_loss,
            best_val_acc: best_val_acc.max(0.0),
            best_val_loss,
            test,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use slt_core::{NO_SIGN_LABEL, POS_DIM, POSE_DIM};

    fn synthetic_splits() -> (DatasetSplit, DatasetSplit) {
        let classes = vec![
            NO_SIGN_LABEL.to_string(),
            "hello".to_string(),
            "water".to_string(),
        ];
        let seq_len = 8;

        let make_sample = |label: u32, signer_id: i64| -> Sample {
            let mut frames = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let mut f = [0.0f32; POS_DIM];
                let tf = (t as f32) / (seq_len as f32);
                match label {
                    0 => {
                        // NO_SIGN: static pose, hands absent.
                        f[0] = 0.05;
                    }
                    1 => {
                        // hello: left hand moving right.
                        f[POSE_DIM + 3] = 0.2 + 0.6 * tf;
                        f[POSE_DIM + 4] = 0.5;
                    }
                    _ => {
                        // water: right hand moving up.
                        f[POSE_DIM + 63 + 3] = -0.3;
                        f[POSE_DIM + 63 + 4] = -0.4 + 0.8 * tf;
                    }
                }
                frames.push(f);
            }
            Sample {
                label,
                signer_id,
                frames,
            }
        };

        let mut train_samples = Vec::new();
        for signer in 1..=6 {
            for label in 0..3 {
                train_samples.push(make_sample(label, signer));
            }
        }
        let val_samples = vec![
            make_sample(0, 99),
            make_sample(1, 99),
            make_sample(2, 99),
        ];

        (
            DatasetSplit {
                seq_len,
                classes: classes.clone(),
                samples: train_samples,
            },
            DatasetSplit {
                seq_len,
                classes,
                samples: val_samples,
            },
        )
    }

    #[test]
    fn train_and_checkpoint_roundtrip_flex_cpu() {
        let device = Device::flex();
        let (train, val) = synthetic_splits();
        let out_dir = std::env::temp_dir().join("slt_model_flex_test");
        let _ = fs::remove_dir_all(&out_dir);

        let model_cfg = SignModelConfig::new(train.classes.len())
            .with_d_model(32)
            .with_d_ff(64)
            .with_n_heads(2)
            .with_n_layers(1)
            .with_dropout(0.0);
        let train_cfg = TrainConfig {
            epochs: 12,
            batch_size: 6,
            lr: 5e-3,
            weight_decay: 0.0,
            seed: 7,
            aug: AugConfig {
                max_rot_deg: 5.0,
                scale_jitter: 0.05,
                noise_std: 0.005,
            },
        };

        let (_model, report) =
            train_model(model_cfg, &train_cfg, &train, &val, None, &out_dir, &device).unwrap();
        assert!(report.final_train_loss.is_finite());
        assert!(
            report.best_val_acc >= 0.99,
            "expected ~100% on synthetic data, got {}",
            report.best_val_acc
        );

        let (loaded, meta) = load_checkpoint(&out_dir, &device).unwrap();
        assert_eq!(meta.classes, train.classes);
        let eval = evaluate_split(&loaded, &val, 4, &device);
        assert!(eval.accuracy >= 0.99);

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn metal_gpu_smoke_train_step() {
        let device = Device::metal(Default::default());
        let (train, val) = synthetic_splits();
        let out_dir = std::env::temp_dir().join("slt_model_metal_test");
        let _ = fs::remove_dir_all(&out_dir);

        let model_cfg = SignModelConfig::new(train.classes.len())
            .with_d_model(32)
            .with_d_ff(64)
            .with_n_heads(2)
            .with_n_layers(1)
            .with_dropout(0.0);
        let train_cfg = TrainConfig {
            epochs: 2,
            batch_size: 6,
            lr: 3e-3,
            weight_decay: 0.0,
            seed: 11,
            aug: AugConfig::default(),
        };

        let (_model, report) =
            train_model(model_cfg, &train_cfg, &train, &val, None, &out_dir, &device).unwrap();
        assert!(report.final_train_loss.is_finite());

        let (loaded, _meta) = load_checkpoint(&out_dir, &device).unwrap();
        let eval = evaluate_split(&loaded, &val, 4, &device);
        assert!(eval.loss.is_finite());

        let _ = fs::remove_dir_all(&out_dir);
    }
}
