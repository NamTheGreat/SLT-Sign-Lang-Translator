//! Compact binary container (`.sltd`) for normalized `[T, POS_DIM]` sign sequences.
//!
//! Stores normalized positions (195 floats/frame) rather than pre-computed velocity
//! so training augmentations can perturb positions and mask missing hands before
//! calling `append_velocity`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::norm::POS_DIM;

const MAGIC: &[u8; 4] = b"SLTD";
const VERSION: u32 = 1;
const MAX_CLASSES: usize = 10_000;
const MAX_SEQ_LEN: usize = 4_096;
const MAX_SAMPLES: usize = 5_000_000;

#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub label: u32,
    pub signer_id: i64,
    pub frames: Vec<[f32; POS_DIM]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetSplit {
    pub seq_len: usize,
    pub classes: Vec<String>,
    pub samples: Vec<Sample>,
}

/// Resample a frame sequence to `target_len` using nearest-neighbor indexing.
/// Nearest-neighbor avoids blending zeroed missing hands into ghost hands.
pub fn resample_nearest(frames: &[[f32; POS_DIM]], target_len: usize) -> Vec<[f32; POS_DIM]> {
    if target_len == 0 {
        return Vec::new();
    }
    if frames.is_empty() {
        return vec![[0.0f32; POS_DIM]; target_len];
    }
    if frames.len() == 1 || target_len == 1 {
        return vec![frames[0]; target_len];
    }
    let last = frames.len() - 1;
    let denom = target_len - 1;
    (0..target_len)
        .map(|i| {
            let idx = (i * last + denom / 2) / denom;
            frames[idx.min(last)]
        })
        .collect()
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i64(r: &mut impl Read) -> io::Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

impl DatasetSplit {
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        if self.seq_len == 0 || self.seq_len > MAX_SEQ_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid seq_len: {}", self.seq_len),
            ));
        }
        for (i, s) in self.samples.iter().enumerate() {
            if s.frames.len() != self.seq_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sample {i} has {} frames, expected {}", s.frames.len(), self.seq_len),
                ));
            }
            if (s.label as usize) >= self.classes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sample {i} label {} out of range ({})", s.label, self.classes.len()),
                ));
            }
        }

        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(self.seq_len as u32).to_le_bytes())?;
        w.write_all(&(POS_DIM as u32).to_le_bytes())?;
        w.write_all(&(self.classes.len() as u32).to_le_bytes())?;
        for c in &self.classes {
            let b = c.as_bytes();
            w.write_all(&(b.len() as u32).to_le_bytes())?;
            w.write_all(b)?;
        }
        w.write_all(&(self.samples.len() as u32).to_le_bytes())?;
        for s in &self.samples {
            w.write_all(&s.label.to_le_bytes())?;
            w.write_all(&s.signer_id.to_le_bytes())?;
            for frame in &s.frames {
                for &v in frame {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid SLTD magic"));
        }
        let version = read_u32(&mut r)?;
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported SLTD version: {version}"),
            ));
        }

        let seq_len = read_u32(&mut r)? as usize;
        let pos_dim = read_u32(&mut r)? as usize;
        if seq_len == 0 || seq_len > MAX_SEQ_LEN || pos_dim != POS_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("incompatible geometry: seq_len={seq_len}, pos_dim={pos_dim}"),
            ));
        }

        let n_classes = read_u32(&mut r)? as usize;
        if n_classes > MAX_CLASSES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "too many classes"));
        }
        let mut classes = Vec::with_capacity(n_classes);
        for _ in 0..n_classes {
            let len = read_u32(&mut r)? as usize;
            if len > 1024 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "class name too long"));
            }
            let mut bytes = vec![0u8; len];
            r.read_exact(&mut bytes)?;
            let name = String::from_utf8(bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            classes.push(name);
        }

        let n_samples = read_u32(&mut r)? as usize;
        if n_samples > MAX_SAMPLES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "too many samples"));
        }
        let mut samples = Vec::with_capacity(n_samples);
        let mut fbuf = [0u8; POS_DIM * 4];
        for _ in 0..n_samples {
            let label = read_u32(&mut r)?;
            if (label as usize) >= n_classes {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "label out of range"));
            }
            let signer_id = read_i64(&mut r)?;
            let mut frames = Vec::with_capacity(seq_len);
            for _ in 0..seq_len {
                r.read_exact(&mut fbuf)?;
                let mut frame = [0.0f32; POS_DIM];
                let (chunks, _) = fbuf.as_chunks::<4>();
                for (dst, chunk) in frame.iter_mut().zip(chunks) {
                    let val = f32::from_le_bytes(*chunk);
                    if !val.is_finite() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "non-finite landmark value in SLTD",
                        ));
                    }
                    *dst = val;
                }
                frames.push(frame);
            }
            samples.push(Sample {
                label,
                signer_id,
                frames,
            });
        }

        Ok(Self {
            seq_len,
            classes,
            samples,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm::NO_SIGN_LABEL;

    #[test]
    fn resample_nearest_handles_empty_single_up_and_down() {
        assert_eq!(resample_nearest(&[], 4).len(), 4);

        let mut a = [0.0f32; POS_DIM];
        let mut b = [0.0f32; POS_DIM];
        let mut c = [0.0f32; POS_DIM];
        a[0] = 1.0;
        b[0] = 2.0;
        c[0] = 3.0;

        let single = resample_nearest(&[a], 3);
        assert!(single.iter().all(|f| f[0] == 1.0));

        let down = resample_nearest(&[a, b, c], 2);
        assert_eq!([down[0][0], down[1][0]], [1.0, 3.0]);

        let up = resample_nearest(&[a, c], 3);
        assert_eq!(up.len(), 3);
        assert_eq!(up[0][0], 1.0);
        assert_eq!(up[2][0], 3.0);
    }

    #[test]
    fn sltd_round_trip_and_corrupt_rejection() {
        let mut f = [0.0f32; POS_DIM];
        f[0] = 0.42;
        f[POS_DIM - 1] = -0.75;

        let ds = DatasetSplit {
            seq_len: 2,
            classes: vec![NO_SIGN_LABEL.into(), "hello".into()],
            samples: vec![Sample {
                label: 1,
                signer_id: 99,
                frames: vec![f, [0.0; POS_DIM]],
            }],
        };

        let path = std::env::temp_dir().join("slt_core_roundtrip_test.sltd");
        ds.save(&path).unwrap();
        let loaded = DatasetSplit::load(&path).unwrap();
        assert_eq!(loaded, ds);

        std::fs::write(&path, b"BAD!").unwrap();
        assert!(DatasetSplit::load(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
