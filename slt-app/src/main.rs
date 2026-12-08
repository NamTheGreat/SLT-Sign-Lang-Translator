//! Entry point for the native Rust macOS Sign Language Translator desktop app.

use std::env;
use std::path::PathBuf;

use slt_app::{SltApp, worker::AppConfig};

fn parse_args() -> AppConfig {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cfg = AppConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                cfg.model_dir = args.get(i).map(PathBuf::from);
            }
            "--lib" => {
                i += 1;
                cfg.lib_path = args.get(i).map(PathBuf::from);
            }
            "--task" => {
                i += 1;
                cfg.task_path = args.get(i).map(PathBuf::from);
            }
            "--camera" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.camera_index = v;
                }
            }
            "--llama-url" => {
                i += 1;
                if let Some(u) = args.get(i) {
                    cfg.llama.endpoint = u.clone();
                }
            }
            "--cpu" => cfg.use_cpu = true,
            "--no-mirror" => cfg.mirror_x = false,
            _ => {}
        }
        i += 1;
    }
    cfg
}

fn main() -> eframe::Result<()> {
    let cfg = parse_args();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1120.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "SLT — Sign Language Translator",
        native_options,
        Box::new(|_cc| Ok(Box::new(SltApp::new(cfg)))),
    )
}
