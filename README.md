# SLT — On-Device Sign Language Translator

A pure-Rust, on-device **Sign Language Translator** monorepo built with **Burn 0.22** (Apple Metal GPU & CPU Flex backends), **MediaPipe Holistic** (C-ABI FFI), **egui/eframe** for the native macOS desktop app, and a local **`llama-server`** HTTP client for translating ASL gloss sequences into natural English.

---

## Architecture

### Workspace Crates

| Crate | Role |
| :--- | :--- |
| `crates/slt-core` | Shared landmark normalization (shoulder-centered upper-body pose + wrist-centered hands), streaming/batch velocity features, `.sltd` binary dataset format, and `GlossAssembler` state machine. |
| `crates/slt-data` | GISLR Parquet ingestion CLI (`slt-data`) with strict signer-disjoint train/val/test splits and `NO_SIGN` idle class generation. |
| `crates/slt-model` | Burn 0.22 sequence classifier (`SignModel`), temporal/spatial landmark augmentation, Metal/Flex training CLI (`slt-model`), and checkpoint save/load. |
| `crates/slt-landmarks` | Dynamic `libmediapipe.dylib` C-ABI loader (`MediaPipeHolistic`) mapping pose + hands identically to GISLR coordinates, plus clip parity checks. |
| `crates/slt-harness` | macOS webcam capture (`nokhwa`), motion/hand-presence `IDLE` gate, `LivePipeline`, and CLI (`slt-harness`) for offline `.sltd` replay or live webcam evaluation. |
| `crates/slt-app` | Native macOS `eframe`/`egui` 0.31 desktop UI with live mirrored camera feed, 2D skeleton overlay, live prediction/gate telemetry, gloss buffer, and zero-dependency HTTP/1.1 `llama-server` translation. |

### End-to-End Pipeline

1. **Capture & Landmarks:** `nokhwa` captures RGB frames; `slt-landmarks` extracts upper-body pose and 21-point left/right hand landmarks via MediaPipe Holistic.
2. **Normalization & Velocity:** `slt-core` normalizes pose relative to mid-shoulder/shoulder-width and each hand relative to wrist/max-extent, then appends frame-to-frame velocity features with exact parity between offline training and live streaming.
3. **IDLE Gate & Classification:** `slt-harness` gates frames with missing hands or low motion RMS into `NO_SIGN` before running `slt-model` on Apple Metal (or CPU Flex).
4. **Gloss Assembly & Translation:** `GlossAssembler` stabilizes predictions with repeat-frame and cooldown thresholds, buffers gloss tokens, and sends completed utterances to a local `llama-server` (`/v1/chat/completions`) for English cleanup.

---

## Quickstart

### Prerequisites

- Rust toolchain (Edition 2024 / Cargo workspace resolver 3)
- macOS with Apple Silicon (for Metal GPU acceleration; `--cpu` falls back to Burn Flex)
- Optional for live webcam inference: `libmediapipe.dylib` and `holistic_landmarker.task`
- Optional for gloss-to-English cleanup: local `llama-server` listening on port `8080` (`/v1/chat/completions`)

### Build, Test & Lint

```bash
# Clone the repository
git clone git@github.com:NamTheGreat/SLT-Sign-Lang-Translator.git
cd SLT-Sign-Lang-Translator

# Run all workspace unit tests (includes Metal GPU smoke test)
cargo test --workspace

# Run Clippy with warnings denied
cargo clippy --workspace --all-targets -- -D warnings

# Build optimized release binaries
cargo build --release --workspace
```

### 1. Ingest GISLR Dataset

Converts raw GISLR Parquet files into signer-disjoint `.sltd` splits (`train.sltd`, `val.sltd`, `test.sltd`):

```bash
cargo run --release -p slt-data -- \
  ./data/gislr ./data/processed \
  --seq-len 30 --top-k 50 --val 0.15 --test 0.15
```

### 2. Train Model (Metal GPU / CPU)

```bash
cargo run --release -p slt-model -- \
  ./data/processed ./checkpoints/gislr \
  --epochs 25 --batch-size 32 --lr 3e-4 --d-model 128 --layers 2 --heads 4
```

Pass `--cpu` to run on Burn's CPU Flex backend instead of Metal.

### 3. Evaluate with CLI Harness

Offline replay against a saved `.sltd` split:

```bash
cargo run --release -p slt-harness -- \
  --model ./checkpoints/gislr \
  --replay ./data/processed/test.sltd
```

Live webcam telemetry & IDLE gate check:

```bash
cargo run --release -p slt-harness -- \
  --model ./checkpoints/gislr \
  --lib ./libmediapipe.dylib \
  --task ./holistic_landmarker.task \
  --camera 0 --max-frames 300
```

### 4. Launch Native macOS App

```bash
cargo run --release -p slt-app -- \
  --model ./checkpoints/gislr \
  --lib ./libmediapipe.dylib \
  --task ./holistic_landmarker.task \
  --camera 0
```

Additional flags:
- `--llama-url <endpoint>` — override the default local `llama-server` `/v1/chat/completions` URL
- `--cpu` — force CPU Flex inference instead of Metal
- `--no-mirror` — disable horizontal webcam flip

---

## License

MIT License.
