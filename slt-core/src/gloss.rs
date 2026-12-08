//! Gloss accumulation state machine ported from `slt_app/lib/services/gloss_assembler.dart`.

use crate::norm::NO_SIGN_LABEL;

#[derive(Debug, Clone, Copy)]
pub struct GlossConfig {
    pub confidence_threshold: f32,
    pub cooldown_frames: u32,
    pub min_repeat_frames: u32,
    pub pause_timeout_ms: u64,
}

impl Default for GlossConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.75,
            cooldown_frames: 12,
            min_repeat_frames: 4,
            pause_timeout_ms: 2500,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlossEvent {
    None,
    SignCommitted { sign: String, buffer: Vec<String> },
    SentenceReady { gloss: Vec<String> },
}

#[derive(Debug, Clone)]
pub struct GlossAssembler {
    cfg: GlossConfig,
    buffer: Vec<String>,
    current_sign: Option<String>,
    current_count: u32,
    cooldown: u32,
    last_sign_time_ms: Option<u64>,
}

impl GlossAssembler {
    pub fn new(cfg: GlossConfig) -> Self {
        Self {
            cfg,
            buffer: Vec::new(),
            current_sign: None,
            current_count: 0,
            cooldown: 0,
            last_sign_time_ms: None,
        }
    }

    pub fn process(&mut self, label: &str, confidence: f32, now_ms: u64) -> GlossEvent {
        if !self.buffer.is_empty()
            && let Some(last) = self.last_sign_time_ms
            && now_ms.saturating_sub(last) > self.cfg.pause_timeout_ms
        {
            let gloss = std::mem::take(&mut self.buffer);
            self.reset();
            return GlossEvent::SentenceReady { gloss };
        }

        // Tick cooldown every frame and do not accumulate repeat frames while cooling down.
        if self.cooldown > 0 {
            self.cooldown -= 1;
            self.current_sign = None;
            self.current_count = 0;
            return GlossEvent::None;
        }

        if label == NO_SIGN_LABEL
            || !confidence.is_finite()
            || confidence < self.cfg.confidence_threshold
        {
            self.current_sign = None;
            self.current_count = 0;
            return GlossEvent::None;
        }

        if self.current_sign.as_deref() == Some(label) {
            self.current_count += 1;
        } else {
            self.current_sign = Some(label.to_string());
            self.current_count = 1;
        }

        if self.current_count >= self.cfg.min_repeat_frames {
            self.buffer.push(label.to_string());
            self.cooldown = self.cfg.cooldown_frames;
            self.last_sign_time_ms = Some(now_ms);
            self.current_count = 0;
            return GlossEvent::SignCommitted {
                sign: label.to_string(),
                buffer: self.buffer.clone(),
            };
        }

        GlossEvent::None
    }

    pub fn flush(&mut self) -> Option<GlossEvent> {
        if self.buffer.is_empty() {
            return None;
        }
        Some(GlossEvent::SentenceReady {
            gloss: std::mem::take(&mut self.buffer),
        })
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
        self.current_sign = None;
        self.current_count = 0;
        self.cooldown = 0;
        self.last_sign_time_ms = None;
    }

    pub fn current_buffer(&self) -> &[String] {
        &self.buffer
    }
}

impl Default for GlossAssembler {
    fn default() -> Self {
        Self::new(GlossConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commits_stable_sign_respects_cooldown_and_emits_sentence_on_pause() {
        let mut g = GlossAssembler::new(GlossConfig {
            confidence_threshold: 0.75,
            cooldown_frames: 2,
            min_repeat_frames: 3,
            pause_timeout_ms: 1000,
        });

        assert_eq!(g.process("HELLO", 0.9, 100), GlossEvent::None);
        assert_eq!(g.process("HELLO", 0.9, 133), GlossEvent::None);
        assert_eq!(
            g.process("HELLO", 0.9, 166),
            GlossEvent::SignCommitted {
                sign: "HELLO".into(),
                buffer: vec!["HELLO".into()],
            }
        );

        // Cooldown ticks down even during NO_SIGN frames.
        assert_eq!(g.process(NO_SIGN_LABEL, 0.99, 200), GlossEvent::None);
        assert_eq!(g.process(NO_SIGN_LABEL, 0.99, 233), GlossEvent::None);

        // NaN or low confidence resets stability without crashing.
        assert_eq!(g.process("WORLD", f32::NAN, 266), GlossEvent::None);
        assert_eq!(g.process("WORLD", 0.5, 300), GlossEvent::None);

        // Next stable sign commits after cooldown expired.
        assert_eq!(g.process("WORLD", 0.85, 333), GlossEvent::None);
        assert_eq!(g.process("WORLD", 0.85, 366), GlossEvent::None);
        assert_eq!(
            g.process("WORLD", 0.85, 400),
            GlossEvent::SignCommitted {
                sign: "WORLD".into(),
                buffer: vec!["HELLO".into(), "WORLD".into()],
            }
        );

        // Pause timeout emits sentence and clears buffer.
        assert_eq!(
            g.process(NO_SIGN_LABEL, 0.9, 1500),
            GlossEvent::SentenceReady {
                gloss: vec!["HELLO".into(), "WORLD".into()],
            }
        );
        assert!(g.current_buffer().is_empty());
    }

    #[test]
    fn held_sign_during_cooldown_does_not_immediately_double_commit() {
        let mut g = GlossAssembler::new(GlossConfig {
            confidence_threshold: 0.75,
            cooldown_frames: 2,
            min_repeat_frames: 3,
            pause_timeout_ms: 2000,
        });

        for t in [10, 20] {
            assert_eq!(g.process("HELLO", 0.9, t), GlossEvent::None);
        }
        assert!(matches!(
            g.process("HELLO", 0.9, 30),
            GlossEvent::SignCommitted { .. }
        ));

        // Still holding HELLO across 2 cooldown frames + 2 post-cooldown frames must not commit yet.
        for t in [40, 50, 60, 70] {
            assert_eq!(g.process("HELLO", 0.9, t), GlossEvent::None);
        }
        // 3rd post-cooldown frame commits cleanly.
        assert!(matches!(
            g.process("HELLO", 0.9, 80),
            GlossEvent::SignCommitted { .. }
        ));
    }
}
