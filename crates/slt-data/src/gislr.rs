//! Native Rust reader for Kaggle GISLR (`asl-signs`) Parquet landmarks with
//! strict signer-level train/val/test splitting and synthesized `NO_SIGN` samples.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use parquet::errors::ParquetError;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;

use slt_core::{
    DatasetSplit, HAND_COUNT, NO_SIGN_LABEL, POS_DIM, POSE_DIM, POSE_UPPER_COUNT, RawFrame, Sample,
    normalize_frame, resample_nearest,
};

#[derive(Debug)]
pub enum DataError {
    Io(io::Error),
    Parquet(ParquetError),
    Format(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Parquet(e) => write!(f, "parquet error: {e}"),
            Self::Format(msg) => write!(f, "format error: {msg}"),
        }
    }
}

impl std::error::Error for DataError {}

impl From<io::Error> for DataError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ParquetError> for DataError {
    fn from(e: ParquetError) -> Self {
        Self::Parquet(e)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GislrRow {
    pub path: PathBuf,
    pub signer_id: i64,
    pub sequence_id: i64,
    pub sign: String,
}

#[derive(Debug, Clone)]
pub struct SignerSplits {
    pub train: Vec<GislrRow>,
    pub val: Vec<GislrRow>,
    pub test: Vec<GislrRow>,
}

#[derive(Debug, Clone)]
pub struct IngestConfig {
    pub seq_len: usize,
    pub top_k_classes: Option<usize>,
    pub val_ratio: f32,
    pub test_ratio: f32,
    pub max_samples_per_split: Option<usize>,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            seq_len: 30,
            top_k_classes: None,
            val_ratio: 0.15,
            test_ratio: 0.15,
            max_samples_per_split: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IngestSummary {
    pub classes: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub test_samples: usize,
    pub skipped_files: usize,
}

/// Read GISLR `train.csv` (`path,participant_id,sequence_id,sign`).
/// Also accepts `signer_id` as an alias for `participant_id`.
pub fn read_train_csv(path: impl AsRef<Path>) -> Result<Vec<GislrRow>, DataError> {
    let file = File::open(path)?;
    let mut lines = BufReader::new(file).lines();

    let header_line = lines
        .next()
        .ok_or_else(|| DataError::Format("empty train.csv".into()))??;
    let headers: Vec<&str> = header_line.split(',').map(str::trim).collect();

    let find_col = |names: &[&str]| -> Result<usize, DataError> {
        headers
            .iter()
            .position(|h| names.contains(h))
            .ok_or_else(|| DataError::Format(format!("missing column {names:?} in train.csv")))
    };

    let path_idx = find_col(&["path"])?;
    let signer_idx = find_col(&["participant_id", "signer_id"])?;
    let seq_idx = find_col(&["sequence_id"])?;
    let sign_idx = find_col(&["sign"])?;

    let mut rows = Vec::new();
    for (line_no, line_res) in lines.enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        let need = path_idx.max(signer_idx).max(seq_idx).max(sign_idx);
        if cols.len() <= need {
            return Err(DataError::Format(format!(
                "train.csv line {} has {} columns",
                line_no + 2,
                cols.len()
            )));
        }
        let signer_id = cols[signer_idx].parse::<i64>().map_err(|e| {
            DataError::Format(format!("invalid signer_id at line {}: {e}", line_no + 2))
        })?;
        let sequence_id = cols[seq_idx].parse::<i64>().map_err(|e| {
            DataError::Format(format!("invalid sequence_id at line {}: {e}", line_no + 2))
        })?;
        rows.push(GislrRow {
            path: PathBuf::from(cols[path_idx]),
            signer_id,
            sequence_id,
            sign: cols[sign_idx].to_string(),
        });
    }
    Ok(rows)
}

fn field_to_i64(field: &Field) -> Option<i64> {
    match *field {
        Field::Byte(v) => Some(i64::from(v)),
        Field::Short(v) => Some(i64::from(v)),
        Field::Int(v) => Some(i64::from(v)),
        Field::Long(v) => Some(v),
        Field::UByte(v) => Some(i64::from(v)),
        Field::UShort(v) => Some(i64::from(v)),
        Field::UInt(v) => Some(i64::from(v)),
        _ => None,
    }
}

fn field_to_f32(field: &Field) -> Option<f32> {
    match *field {
        Field::Float(v) => Some(v),
        Field::Double(v) => Some(v as f32),
        Field::Null => None,
        _ => None,
    }
}

/// Read one GISLR Parquet landmark file into chronologically sorted `RawFrame`s.
/// Drops `"face"` and pose legs (`landmark_index >= 23`) before returning.
pub fn read_parquet_sequence(path: impl AsRef<Path>) -> Result<Vec<RawFrame>, DataError> {
    let file = File::open(path)?;
    let reader = SerializedFileReader::new(file)?;

    let cols = reader.metadata().file_metadata().schema_descr().columns();
    let col_idx = |name: &str| -> Result<usize, DataError> {
        cols.iter()
            .position(|c| c.name() == name)
            .ok_or_else(|| DataError::Format(format!("missing parquet column '{name}'")))
    };

    let i_frame = col_idx("frame")?;
    let i_type = col_idx("type")?;
    let i_lmidx = col_idx("landmark_index")?;
    let i_x = col_idx("x")?;
    let i_y = col_idx("y")?;
    let i_z = col_idx("z")?;

    let mut frames: BTreeMap<i64, RawFrame> = BTreeMap::new();

    for row_res in reader.get_row_iter(None)? {
        let row = row_res?;
        let mut frame_id: Option<i64> = None;
        let mut kind: Option<&str> = None;
        let mut lm_idx: Option<usize> = None;
        let mut x: Option<f32> = None;
        let mut y: Option<f32> = None;
        let mut z: Option<f32> = None;

        for (idx, (_name, field)) in row.get_column_iter().enumerate() {
            if idx == i_frame {
                frame_id = field_to_i64(field);
            } else if idx == i_type {
                if let Field::Str(s) = field {
                    kind = Some(s.as_str());
                }
            } else if idx == i_lmidx {
                lm_idx = field_to_i64(field).and_then(|v| usize::try_from(v).ok());
            } else if idx == i_x {
                x = field_to_f32(field);
            } else if idx == i_y {
                y = field_to_f32(field);
            } else if idx == i_z {
                z = field_to_f32(field);
            }
        }

        let (Some(fid), Some(k), Some(li)) = (frame_id, kind, lm_idx) else {
            continue;
        };

        // Ensure every frame present in the file gets an entry even if hands are NaN.
        let entry = frames.entry(fid).or_default();

        let (Some(xv), Some(yv)) = (x, y) else {
            continue;
        };
        if !xv.is_finite() || !yv.is_finite() {
            continue;
        }
        // Keep finite (x, y) if depth z is missing/NaN.
        let zv = z.filter(|v| v.is_finite()).unwrap_or(0.0);
        let pt = [xv, yv, zv];

        match k {
            "pose" if li < POSE_UPPER_COUNT => entry.pose[li] = pt,
            "left_hand" if li < HAND_COUNT => entry.left_hand[li] = pt,
            "right_hand" if li < HAND_COUNT => entry.right_hand[li] = pt,
            _ => {}
        }
    }

    Ok(frames.into_values().collect())
}

fn hash_signer(signer_id: i64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in signer_id.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Partition rows strictly by `signer_id` so no signer appears in more than one split.
pub fn split_by_signer(rows: &[GislrRow], val_ratio: f32, test_ratio: f32) -> SignerSplits {
    let mut signers: Vec<i64> = rows
        .iter()
        .map(|r| r.signer_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Deterministic permutation independent of CSV row ordering.
    signers.sort_by_key(|&s| (hash_signer(s), s));

    let n = signers.len();
    let mut n_test = if test_ratio > 0.0 && n >= 3 {
        ((n as f32) * test_ratio).round().max(1.0) as usize
    } else {
        0
    };
    let mut n_val = if val_ratio > 0.0 && n >= 2 {
        ((n as f32) * val_ratio).round().max(1.0) as usize
    } else {
        0
    };
    while n_val + n_test >= n && (n_val > 0 || n_test > 0) {
        if n_test >= n_val && n_test > 0 {
            n_test -= 1;
        } else {
            n_val = n_val.saturating_sub(1);
        }
    }

    let mut split_map: HashMap<i64, u8> = HashMap::with_capacity(n);
    for (i, &s) in signers.iter().enumerate() {
        let bucket = if i < n_test {
            2 // test
        } else if i < n_test + n_val {
            1 // val
        } else {
            0 // train
        };
        split_map.insert(s, bucket);
    }

    let mut out = SignerSplits {
        train: Vec::new(),
        val: Vec::new(),
        test: Vec::new(),
    };
    for r in rows {
        match split_map[&r.signer_id] {
            2 => out.test.push(r.clone()),
            1 => out.val.push(r.clone()),
            _ => out.train.push(r.clone()),
        }
    }
    out
}

/// Synthesize `NO_SIGN` (label 0) samples strictly from `real_samples` within
/// the same split, preserving signer-level isolation.
/// Alternates hands-down pose-only clips and static edge-frame holds.
pub fn synthesize_idle_samples(real_samples: &[Sample], seq_len: usize, count: usize) -> Vec<Sample> {
    if real_samples.is_empty() || seq_len == 0 || count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let src = &real_samples[i % real_samples.len()];
        let frames = if i % 2 == 0 {
            // Hands-down resting pose: keep signer's real pose motion, zero out both hands.
            src.frames
                .iter()
                .map(|f| {
                    let mut idle = [0.0f32; POS_DIM];
                    idle[..POSE_DIM].copy_from_slice(&f[..POSE_DIM]);
                    idle
                })
                .collect()
        } else {
            // Static hold on boundary frame (zero velocity throughout sequence).
            let edge = if (i / 2) % 2 == 0 {
                src.frames[0]
            } else {
                *src.frames.last().unwrap()
            };
            vec![edge; seq_len]
        };
        out.push(Sample {
            label: 0,
            signer_id: src.signer_id,
            frames,
        });
    }
    out
}

/// Ingest a GISLR directory (`train.csv` + parquet files) into `train.sltd`,
/// `val.sltd`, and `test.sltd`. Class 0 is always `NO_SIGN`.
pub fn ingest_gislr(
    gislr_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    cfg: &IngestConfig,
) -> Result<IngestSummary, DataError> {
    let gislr_dir = gislr_dir.as_ref();
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;

    let all_rows = read_train_csv(gislr_dir.join("train.csv"))?;
    if all_rows.is_empty() {
        return Err(DataError::Format("train.csv has no rows".into()));
    }

    // Build vocabulary with NO_SIGN pinned at index 0.
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for r in &all_rows {
        if r.sign != NO_SIGN_LABEL {
            *counts.entry(r.sign.as_str()).or_default() += 1;
        }
    }
    let mut sign_list: Vec<(&str, usize)> = counts.into_iter().collect();
    sign_list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    if let Some(k) = cfg.top_k_classes {
        sign_list.truncate(k);
    }

    let mut classes = Vec::with_capacity(sign_list.len() + 1);
    classes.push(NO_SIGN_LABEL.to_string());
    let mut label_map: HashMap<String, u32> = HashMap::with_capacity(sign_list.len() + 1);
    label_map.insert(NO_SIGN_LABEL.to_string(), 0);
    for (sign, _) in sign_list {
        let id = classes.len() as u32;
        classes.push(sign.to_string());
        label_map.insert(sign.to_string(), id);
    }

    let filtered: Vec<GislrRow> = all_rows
        .into_iter()
        .filter(|r| label_map.contains_key(&r.sign))
        .collect();

    let splits = split_by_signer(&filtered, cfg.val_ratio, cfg.test_ratio);
    let mut skipped_files = 0usize;

    let mut build_split = |rows: &[GislrRow], filename: &str| -> Result<usize, DataError> {
        let limit = cfg.max_samples_per_split.unwrap_or(rows.len());
        let mut samples = Vec::new();
        for r in rows.iter().take(limit) {
            let pq_path = gislr_dir.join(&r.path);
            let raw_frames = match read_parquet_sequence(&pq_path) {
                Ok(f) if !f.is_empty() => f,
                _ => {
                    skipped_files += 1;
                    continue;
                }
            };
            let norm_frames: Vec<[f32; POS_DIM]> = raw_frames.iter().map(normalize_frame).collect();
            let resampled = resample_nearest(&norm_frames, cfg.seq_len);
            samples.push(Sample {
                label: label_map[&r.sign],
                signer_id: r.signer_id,
                frames: resampled,
            });
        }

        let n_sign_classes = (classes.len().saturating_sub(1)).max(1);
        let idle_count = (samples.len() / n_sign_classes).max(usize::from(!samples.is_empty()));
        let idle = synthesize_idle_samples(&samples, cfg.seq_len, idle_count);
        samples.extend(idle);

        let split = DatasetSplit {
            seq_len: cfg.seq_len,
            classes: classes.clone(),
            samples,
        };
        split.save(out_dir.join(filename))?;
        Ok(split.samples.len())
    };

    let train_samples = build_split(&splits.train, "train.sltd")?;
    let val_samples = build_split(&splits.val, "val.sltd")?;
    let test_samples = build_split(&splits.test, "test.sltd")?;

    Ok(IngestSummary {
        classes: classes.len(),
        train_samples,
        val_samples,
        test_samples,
        skipped_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use parquet::basic::Compression;
    use parquet::column::writer::ColumnWriter;
    use parquet::data_type::ByteArray;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    fn write_test_parquet(path: &Path) {
        let schema = Arc::new(
            parse_message_type(
                "message gislr {
                    REQUIRED INT32 frame;
                    REQUIRED BYTE_ARRAY type (UTF8);
                    REQUIRED INT32 landmark_index;
                    OPTIONAL FLOAT x;
                    OPTIONAL FLOAT y;
                    OPTIONAL FLOAT z;
                }",
            )
            .unwrap(),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_compression(Compression::SNAPPY)
                .build(),
        );
        let file = File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, props).unwrap();
        let mut rg = writer.next_row_group().unwrap();

        // 2 frames: shoulders (11,12), nose (0), leg (25 - must be dropped), face (must be dropped),
        // left_hand wrist (0) + index tip (8), right_hand NaN (missing).
        let frames = [0i32, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        let types = [
            "pose",
            "pose",
            "pose",
            "pose",
            "face",
            "left_hand",
            "left_hand",
            "right_hand",
            "pose",
            "pose",
            "pose",
            "left_hand",
            "left_hand",
        ];
        let lm_idx = [11i32, 12, 0, 25, 0, 0, 8, 0, 11, 12, 0, 0, 8];
        let xs = [4.0f32, 6.0, 5.0, 5.0, 5.0, 1.0, 1.0, f32::NAN, 4.0, 6.0, 5.0, 1.0, 3.0];
        let ys = [0.0f32, 0.0, 2.0, -5.0, 2.0, 2.0, 6.0, f32::NAN, 0.0, 0.0, 2.0, 2.0, 2.0];
        let zs = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, f32::NAN, 0.0, 0.0];
        let defs = [1i16; 13];

        {
            let mut col = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::Int32ColumnWriter(w) = col.untyped() {
                w.write_batch(&frames, None, None).unwrap();
            }
            col.close().unwrap();
        }
        {
            let mut col = rg.next_column().unwrap().unwrap();
            let vals: Vec<ByteArray> = types.iter().map(|s| ByteArray::from(*s)).collect();
            if let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() {
                w.write_batch(&vals, None, None).unwrap();
            }
            col.close().unwrap();
        }
        {
            let mut col = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::Int32ColumnWriter(w) = col.untyped() {
                w.write_batch(&lm_idx, None, None).unwrap();
            }
            col.close().unwrap();
        }
        for vals in [&xs, &ys, &zs] {
            let mut col = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::FloatColumnWriter(w) = col.untyped() {
                w.write_batch(vals, Some(&defs), None).unwrap();
            }
            col.close().unwrap();
        }

        rg.close().unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn ingest_gislr_enforces_strict_signer_splits_and_idle_class() {
        let base = std::env::temp_dir().join("slt_data_gislr_test");
        let _ = fs::remove_dir_all(&base);
        let pq_dir = base.join("train_landmark_files");
        let out_dir = base.join("out");
        fs::create_dir_all(&pq_dir).unwrap();

        let mut csv = String::from("path,participant_id,sequence_id,sign\n");
        let signs = ["hello", "water", "book"];
        for signer in 1..=6i64 {
            for (j, sign) in signs.iter().enumerate() {
                let rel = format!("train_landmark_files/{signer}_{j}.parquet");
                write_test_parquet(&base.join(&rel));
                csv.push_str(&format!("{rel},{signer},{},{sign}\n", signer * 100 + j as i64));
            }
        }
        fs::write(base.join("train.csv"), csv).unwrap();

        let cfg = IngestConfig {
            seq_len: 4,
            top_k_classes: None,
            val_ratio: 0.17,
            test_ratio: 0.17,
            max_samples_per_split: None,
        };
        let summary = ingest_gislr(&base, &out_dir, &cfg).unwrap();
        assert_eq!(summary.classes, 4); // NO_SIGN + 3 signs
        assert_eq!(summary.skipped_files, 0);

        let train = DatasetSplit::load(out_dir.join("train.sltd")).unwrap();
        let val = DatasetSplit::load(out_dir.join("val.sltd")).unwrap();
        let test = DatasetSplit::load(out_dir.join("test.sltd")).unwrap();

        assert_eq!(train.classes[0], NO_SIGN_LABEL);
        assert!(train.samples.iter().any(|s| s.label == 0));
        assert!(val.samples.iter().any(|s| s.label == 0));
        assert!(test.samples.iter().any(|s| s.label == 0));

        // Verify strict signer disjointness across all splits (including synthesized NO_SIGN).
        let signers = |ds: &DatasetSplit| -> BTreeSet<i64> {
            ds.samples.iter().map(|s| s.signer_id).collect()
        };
        let s_tr = signers(&train);
        let s_va = signers(&val);
        let s_te = signers(&test);
        assert!(!s_tr.is_empty() && !s_va.is_empty() && !s_te.is_empty());
        assert!(s_tr.is_disjoint(&s_va));
        assert!(s_tr.is_disjoint(&s_te));
        assert!(s_va.is_disjoint(&s_te));

        // Verify all frame values are finite and missing right hand stays 0.
        for s in &train.samples {
            assert_eq!(s.frames.len(), 4);
            for f in &s.frames {
                assert!(f.iter().all(|v| v.is_finite()));
                assert!(f[POSE_DIM + HAND_COUNT * 3..].iter().all(|&v| v == 0.0));
            }
        }

        let _ = fs::remove_dir_all(&base);
    }
}
