pub mod gislr;

pub use gislr::{
    DataError, GislrRow, IngestConfig, IngestSummary, SignerSplits, ingest_gislr,
    read_parquet_sequence, read_train_csv, split_by_signer, synthesize_idle_samples,
};
