//! Background webcam + MediaPipe + Burn inference worker and async-free llama-server dispatcher.

use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, Sender, SyncSender},
};
use std::thread;
use std::time::{Duration, Instant};

use burn::prelude::Device;
use slt_core::{GlossConfig, RawFrame};
use slt_harness::{FramePrediction, IdleGateConfig, LivePipeline, camera::WebcamCapture};
use slt_landmarks::{HolisticConfig, LandmarkExtractor, MediaPipeHolistic, RgbFrame};
use slt_model::load_checkpoint;

use crate::llama::{LlamaConfig, translate_gloss};

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub model_dir: Option<PathBuf>,
    pub lib_path: Option<PathBuf>,
    pub task_path: Option<PathBuf>,
    pub camera_index: u32,
    pub use_cpu: bool,
    pub mirror_x: bool,
    pub llama: LlamaConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            lib_path: None,
            task_path: None,
            camera_index: 0,
            use_cpu: false,
            mirror_x: true,
            llama: LlamaConfig::default(),
        }
    }
}

pub struct FrameUpdate {
    pub rgb: RgbFrame,
    pub raw: RawFrame,
    pub pred: FramePrediction,
    pub fps: f32,
}

pub struct TranslationResult {
    pub gloss: Vec<String>,
    pub output: Result<String, String>,
}

pub enum WorkerCommand {
    ResetGloss,
}

pub struct CaptureHandle {
    pub frames_rx: Receiver<FrameUpdate>,
    pub status_rx: Receiver<String>,
    pub cmd_tx: Sender<WorkerCommand>,
    stop: Arc<AtomicBool>,
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

pub fn spawn_capture_worker(cfg: AppConfig) -> CaptureHandle {
    let (frames_tx, frames_rx): (SyncSender<FrameUpdate>, Receiver<FrameUpdate>) =
        mpsc::sync_channel(2);
    let (status_tx, status_rx) = mpsc::channel();
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    thread::spawn(move || {
        let (Some(model_dir), Some(lib_path), Some(task_path)) =
            (cfg.model_dir, cfg.lib_path, cfg.task_path)
        else {
            let _ = status_tx.send(
                "Standby mode: pass --model <ckpt_dir> --lib <libmediapipe.dylib> --task <holistic.task> for live capture.".to_string(),
            );
            return;
        };

        let device = if cfg.use_cpu {
            Device::flex()
        } else {
            Device::metal(Default::default())
        };

        let (model, meta) = match load_checkpoint(&model_dir, &device) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = status_tx.send(format!("Model load failed: {e}"));
                return;
            }
        };

        let mut extractor = match MediaPipeHolistic::open(
            &lib_path,
            &task_path,
            HolisticConfig::default(),
        ) {
            Ok(ex) => ex,
            Err(e) => {
                let _ = status_tx.send(format!("MediaPipe init failed: {e}"));
                return;
            }
        };

        let mut cam = match WebcamCapture::open(cfg.camera_index) {
            Ok(c) => c,
            Err(e) => {
                let _ = status_tx.send(format!("Camera open failed: {e}"));
                return;
            }
        };

        let mut pipeline = LivePipeline::new(
            model,
            meta,
            device,
            IdleGateConfig::default(),
            GlossConfig::default(),
        );

        let _ = status_tx.send("Live".to_string());
        let start = Instant::now();
        let mut last_tick = Instant::now();
        let mut fps_ema = 30.0f32;

        while !stop_flag.load(Ordering::Relaxed) {
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    WorkerCommand::ResetGloss => pipeline.reset(),
                }
            }

            let rgb = match cam.next_rgb_frame() {
                Ok(f) => f,
                Err(e) => {
                    let _ = status_tx.send(format!("Camera error: {e}"));
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };

            let now_ms = start.elapsed().as_millis() as u64;
            let raw = match extractor.extract(&rgb, now_ms as i64) {
                Ok(r) => r,
                Err(e) => {
                    let _ = status_tx.send(format!("Landmark error: {e}"));
                    continue;
                }
            };

            let pred = pipeline.push_raw(&raw, now_ms);
            let dt = last_tick.elapsed().as_secs_f32().max(1e-3);
            last_tick = Instant::now();
            fps_ema = fps_ema * 0.85 + (1.0 / dt) * 0.15;

            let _ = frames_tx.try_send(FrameUpdate {
                rgb,
                raw,
                pred,
                fps: fps_ema,
            });
        }
    });

    CaptureHandle {
        frames_rx,
        status_rx,
        cmd_tx,
        stop,
    }
}

pub fn spawn_translation_job(
    cfg: LlamaConfig,
    gloss: Vec<String>,
    tx: Sender<TranslationResult>,
) {
    thread::spawn(move || {
        let output = translate_gloss(&cfg, &gloss);
        let _ = tx.send(TranslationResult { gloss, output });
    });
}
