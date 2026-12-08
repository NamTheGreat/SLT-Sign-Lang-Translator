//! Native Rust macOS Sign Language Translator (`egui` / `eframe`).

pub mod llama;
pub mod overlay;
pub mod worker;

use std::sync::mpsc::{self, Receiver, Sender};

use eframe::egui::{
    self, Color32, ColorImage, RichText, TextureHandle, TextureOptions, Vec2,
};
use slt_core::{GlossEvent, NO_SIGN_LABEL, RawFrame};

use crate::worker::{
    AppConfig, CaptureHandle, TranslationResult, WorkerCommand, spawn_capture_worker,
    spawn_translation_job,
};

pub struct SltApp {
    cfg: AppConfig,
    capture: CaptureHandle,
    status: String,
    texture: Option<TextureHandle>,
    frame_size: [usize; 2],
    last_raw: Option<RawFrame>,
    last_label: String,
    last_conf: f32,
    last_idle: bool,
    last_hand: bool,
    last_rms: f32,
    fps: f32,
    gloss_buffer: Vec<String>,
    sentences: Vec<(Vec<String>, String)>,
    llama_error: Option<String>,
    translating: bool,
    trans_tx: Sender<TranslationResult>,
    trans_rx: Receiver<TranslationResult>,
}

impl SltApp {
    pub fn new(cfg: AppConfig) -> Self {
        let capture = spawn_capture_worker(cfg.clone());
        let (trans_tx, trans_rx) = mpsc::channel();
        Self {
            cfg,
            capture,
            status: "Starting…".to_string(),
            texture: None,
            frame_size: [640, 480],
            last_raw: None,
            last_label: NO_SIGN_LABEL.to_string(),
            last_conf: 0.0,
            last_idle: true,
            last_hand: false,
            last_rms: 0.0,
            fps: 0.0,
            gloss_buffer: Vec::new(),
            sentences: Vec::new(),
            llama_error: None,
            translating: false,
            trans_tx,
            trans_rx,
        }
    }

    fn trigger_translation(&mut self, gloss: Vec<String>) {
        if gloss.is_empty() {
            return;
        }
        self.translating = true;
        self.llama_error = None;
        spawn_translation_job(self.cfg.llama.clone(), gloss, self.trans_tx.clone());
    }

    fn poll_workers(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.capture.status_rx.try_recv() {
            self.status = msg;
        }

        let mut latest = None;
        while let Ok(upd) = self.capture.frames_rx.try_recv() {
            match &upd.pred.event {
                GlossEvent::SignCommitted { buffer, .. } => {
                    self.gloss_buffer = buffer.clone();
                }
                GlossEvent::SentenceReady { gloss } => {
                    self.gloss_buffer.clear();
                    self.trigger_translation(gloss.clone());
                }
                GlossEvent::None => {}
            }
            latest = Some(upd);
        }

        if let Some(upd) = latest {
            let size = [upd.rgb.width as usize, upd.rgb.height as usize];
            let image = ColorImage::from_rgb(size, &upd.rgb.rgb);
            match &mut self.texture {
                Some(tex) => tex.set(image, TextureOptions::LINEAR),
                None => {
                    self.texture =
                        Some(ctx.load_texture("webcam_frame", image, TextureOptions::LINEAR));
                }
            }
            self.frame_size = size;
            self.last_raw = Some(upd.raw);
            self.last_label = upd.pred.label;
            self.last_conf = upd.pred.confidence;
            self.last_idle = upd.pred.gate.is_idle;
            self.last_hand = upd.pred.gate.hand_in_frame;
            self.last_rms = upd.pred.gate.motion_rms;
            self.fps = upd.fps;
        }

        while let Ok(res) = self.trans_rx.try_recv() {
            self.translating = false;
            match res.output {
                Ok(sentence) => {
                    if !sentence.is_empty() {
                        self.sentences.push((res.gloss, sentence));
                    }
                }
                Err(e) => {
                    self.llama_error = Some(e);
                }
            }
        }
    }
}

impl eframe::App for SltApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("SLT — Sign Language Translator");
                ui.separator();
                let badge_color = if self.last_idle {
                    Color32::GRAY
                } else {
                    Color32::from_rgb(60, 210, 120)
                };
                ui.label(
                    RichText::new(if self.last_idle { "IDLE" } else { "SIGNING" })
                        .strong()
                        .color(badge_color),
                );
                ui.separator();
                ui.label(format!("{:.1} FPS", self.fps));
                ui.separator();
                ui.checkbox(&mut self.cfg.mirror_x, "Mirror");
                if ui.button("Clear Gloss").clicked() {
                    self.gloss_buffer.clear();
                    let _ = self.capture.cmd_tx.send(WorkerCommand::ResetGloss);
                }
                if ui.button("Translate Now").clicked() && !self.gloss_buffer.is_empty() {
                    let gloss = std::mem::take(&mut self.gloss_buffer);
                    self.trigger_translation(gloss);
                }
            });
        });

        egui::SidePanel::right("telemetry_panel")
            .resizable(true)
            .default_width(300.0)
            .show(ctx, |ui| {
                ui.heading("Live Prediction");
                ui.label(
                    RichText::new(&self.last_label)
                        .size(28.0)
                        .strong()
                        .color(Color32::from_rgb(100, 220, 255)),
                );
                ui.add(
                    egui::ProgressBar::new(self.last_conf.clamp(0.0, 1.0))
                        .text(format!("{:.0}%", self.last_conf * 100.0)),
                );
                ui.small(format!(
                    "hand_in_frame={} | motion_rms={:.4}",
                    self.last_hand, self.last_rms
                ));

                ui.separator();
                ui.heading("Gloss Buffer");
                if self.gloss_buffer.is_empty() {
                    ui.weak("(waiting for signs…)");
                } else {
                    ui.label(RichText::new(self.gloss_buffer.join("  ·  ")).size(16.0));
                }

                ui.separator();
                ui.heading("llama-server Cleanup");
                ui.horizontal(|ui| {
                    ui.label("URL:");
                    ui.text_edit_singleline(&mut self.cfg.llama.endpoint);
                });
                if self.translating {
                    ui.label("Translating gloss…");
                }
                if let Some(err) = &self.llama_error {
                    ui.colored_label(Color32::from_rgb(255, 110, 110), err);
                }

                ui.separator();
                ui.heading("Transcript");
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for (gloss, sentence) in self.sentences.iter().rev() {
                        ui.group(|ui| {
                            ui.label(RichText::new(sentence).strong());
                            ui.small(gloss.join(" "));
                        });
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.small(&self.status);
            let avail = ui.available_size();
            let aspect = (self.frame_size[0] as f32) / (self.frame_size[1].max(1) as f32);
            let draw_w = avail.x.min(avail.y * aspect).max(1.0);
            let draw_h = draw_w / aspect;
            let (rect, _resp) = ui.allocate_exact_size(Vec2::new(draw_w, draw_h), egui::Sense::hover());

            if let Some(tex) = &self.texture {
                let uv = if self.cfg.mirror_x {
                    egui::Rect::from_min_max(egui::pos2(1.0, 0.0), egui::pos2(0.0, 1.0))
                } else {
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
                };
                ui.painter().image(tex.id(), rect, uv, Color32::WHITE);
            } else {
                ui.painter()
                    .rect_filled(rect, 6.0, Color32::from_rgb(24, 26, 32));
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "No camera stream active",
                    egui::FontId::proportional(18.0),
                    Color32::GRAY,
                );
            }

            if let Some(raw) = &self.last_raw {
                overlay::draw_landmarks(ui.painter(), rect, raw, self.cfg.mirror_x);
            }
        });

        ctx.request_repaint_after(std::time::Duration::from_millis(16));
    }
}
