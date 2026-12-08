use std::env;
use std::path::PathBuf;
use std::process;

use burn::prelude::Device;
use slt_core::DatasetSplit;
use slt_model::{SignModelConfig, TrainConfig, train_model};

fn usage() -> ! {
    eprintln!(
        "usage: slt-train <data_dir> <out_dir> [--epochs 25] [--batch-size 32] [--lr 3e-4] [--d-model 128] [--layers 2] [--heads 4] [--cpu]"
    );
    process::exit(2);
}

fn main() {
    let mut args = env::args().skip(1);
    let data_dir = PathBuf::from(args.next().unwrap_or_else(|| usage()));
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| usage()));

    let mut train_cfg = TrainConfig::default();
    let mut d_model = 128usize;
    let mut n_layers = 2usize;
    let mut n_heads = 4usize;
    let mut use_cpu = false;

    while let Some(flag) = args.next() {
        if flag == "--cpu" {
            use_cpu = true;
            continue;
        }
        let val = args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--epochs" => train_cfg.epochs = val.parse().unwrap_or_else(|_| usage()),
            "--batch-size" => train_cfg.batch_size = val.parse().unwrap_or_else(|_| usage()),
            "--lr" => train_cfg.lr = val.parse().unwrap_or_else(|_| usage()),
            "--d-model" => d_model = val.parse().unwrap_or_else(|_| usage()),
            "--layers" => n_layers = val.parse().unwrap_or_else(|_| usage()),
            "--heads" => n_heads = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }

    let train_split = DatasetSplit::load(data_dir.join("train.sltd")).unwrap_or_else(|e| {
        eprintln!("failed to load train.sltd: {e}");
        process::exit(1);
    });
    let val_split = DatasetSplit::load(data_dir.join("val.sltd")).unwrap_or_else(|e| {
        eprintln!("failed to load val.sltd: {e}");
        process::exit(1);
    });
    let test_split = DatasetSplit::load(data_dir.join("test.sltd")).ok();

    let model_cfg = SignModelConfig::new(train_split.classes.len())
        .with_d_model(d_model)
        .with_d_ff(d_model * 2)
        .with_n_heads(n_heads)
        .with_n_layers(n_layers);

    let device = if use_cpu {
        Device::flex()
    } else {
        Device::metal(Default::default())
    };

    match train_model(
        model_cfg,
        &train_cfg,
        &train_split,
        &val_split,
        test_split.as_ref(),
        &out_dir,
        &device,
    ) {
        Ok((_, r)) => {
            println!(
                "done | best_val_acc={:.2}% best_val_loss={:.4} test_acc={}",
                r.best_val_acc * 100.0,
                r.best_val_loss,
                r.test
                    .map(|t| format!("{:.2}%", t.accuracy * 100.0))
                    .unwrap_or_else(|| "n/a".into())
            );
        }
        Err(e) => {
            eprintln!("training error: {e}");
            process::exit(1);
        }
    }
}
