//! Minimal Rust macOS webcam test harness for live accuracy & IDLE gate verification.

use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use burn::prelude::Device;
use slt_core::{DatasetSplit, GlossConfig};
use slt_harness::{IdleGateConfig, LivePipeline, camera::WebcamCapture};
use slt_landmarks::{HolisticConfig, LandmarkExtractor, MediaPipeHolistic};
use slt_model::load_checkpoint;

fn usage() -> ! {
    eprintln!(
        "Usage:\n  \
         slt-harness --model <ckpt_dir> --replay <split.sltd> [--cpu]\n  \
         slt-harness --model <ckpt_dir> --lib <libmediapipe.dylib> --task <holistic.task> [--camera 0] [--max-frames 300] [--cpu]"
    );
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }

    let mut model_dir: Option<PathBuf> = None;
    let mut replay_path: Option<PathBuf> = None;
    let mut lib_path: Option<PathBuf> = None;
    let mut task_path: Option<PathBuf> = None;
    let mut camera_idx: u32 = 0;
    let mut max_frames: usize = 300;
    let mut use_cpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--replay" => {
                i += 1;
                replay_path = args.get(i).map(PathBuf::from);
            }
            "--lib" => {
                i += 1;
                lib_path = args.get(i).map(PathBuf::from);
            }
            "--task" => {
                i += 1;
                task_path = args.get(i).map(PathBuf::from);
            }
            "--camera" => {
                i += 1;
                camera_idx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--max-frames" => {
                i += 1;
                max_frames = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(300);
            }
            "--cpu" => use_cpu = true,
            _ => usage(),
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| usage());
    let device = if use_cpu {
        Device::flex()
    } else {
        Device::metal(Default::default())
    };
    let (model, meta) = load_checkpoint(&model_dir, &device)?;
    let mut pipeline = LivePipeline::new(
        model,
        meta,
        device,
        IdleGateConfig::default(),
        GlossConfig::default(),
    );

    if let Some(split_path) = replay_path {
        let split = DatasetSplit::load(&split_path)?;
        let (correct, total) = pipeline.evaluate_split_live(&split);
        let pct = if total > 0 {
            (correct as f32 / total as f32) * 100.0
        } else {
            0.0
        };
        println!("replay live-gate accuracy: {correct}/{total} ({pct:.2}%)");
        return Ok(());
    }

    let (lib_path, task_path) = match (lib_path, task_path) {
        (Some(l), Some(t)) => (l, t),
        _ => usage(),
    };

    let mut cam = WebcamCapture::open(camera_idx)?;
    let mut extractor = MediaPipeHolistic::open(lib_path, task_path, HolisticConfig::default())?;
    let start = Instant::now();

    for frame_idx in 0..max_frames {
        let rgb = cam.next_rgb_frame()?;
        let now_ms = start.elapsed().as_millis() as u64;
        let raw = extractor.extract(&rgb, now_ms as i64)?;
        let pred = pipeline.push_raw(&raw, now_ms);
        println!(
            "#{frame_idx:04} | label={:<12} conf={:.2} | idle={} hand={} rms={:.4} | event={:?}",
            pred.label,
            pred.confidence,
            pred.gate.is_idle,
            pred.gate.hand_in_frame,
            pred.gate.motion_rms,
            pred.event
        );
    }

    Ok(())
}
