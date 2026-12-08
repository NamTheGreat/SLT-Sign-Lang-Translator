use std::env;
use std::path::PathBuf;
use std::process;

use slt_data::{IngestConfig, ingest_gislr};

fn usage() -> ! {
    eprintln!(
        "usage: slt-ingest <gislr_dir> <out_dir> [--seq-len 30] [--top-k N] [--val 0.15] [--test 0.15]"
    );
    process::exit(2);
}

fn main() {
    let mut args = env::args().skip(1);
    let gislr_dir = PathBuf::from(args.next().unwrap_or_else(|| usage()));
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| usage()));

    let mut cfg = IngestConfig::default();
    while let Some(flag) = args.next() {
        let val = args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--seq-len" => cfg.seq_len = val.parse().unwrap_or_else(|_| usage()),
            "--top-k" => cfg.top_k_classes = Some(val.parse().unwrap_or_else(|_| usage())),
            "--val" => cfg.val_ratio = val.parse().unwrap_or_else(|_| usage()),
            "--test" => cfg.test_ratio = val.parse().unwrap_or_else(|_| usage()),
            "--max-per-split" => {
                cfg.max_samples_per_split = Some(val.parse().unwrap_or_else(|_| usage()));
            }
            _ => usage(),
        }
    }

    match ingest_gislr(&gislr_dir, &out_dir, &cfg) {
        Ok(s) => {
            println!(
                "ingested {} classes | train={} val={} test={} | skipped={}",
                s.classes, s.train_samples, s.val_samples, s.test_samples, s.skipped_files
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    }
}
