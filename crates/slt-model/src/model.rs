//! Lightweight 1D-CNN + Transformer + Attention Pooling sign classifier in Burn 0.22.

use burn::{
    nn::{
        Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
    tensor::activation,
};
use slt_core::FEATURE_DIM;

#[derive(Config, Debug)]
pub struct SignModelConfig {
    #[config(default = "FEATURE_DIM")]
    pub input_dim: usize,
    pub num_classes: usize,
    #[config(default = 128)]
    pub d_model: usize,
    #[config(default = 256)]
    pub d_ff: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 2)]
    pub n_layers: usize,
    #[config(default = 0.15)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct SignModel {
    conv1: Conv1d,
    conv2: Conv1d,
    in_norm: LayerNorm,
    encoder: TransformerEncoder,
    attn_pool: Linear,
    out_norm: LayerNorm,
    dropout: Dropout,
    classifier: Linear,
    #[module(skip)]
    d_model: usize,
}

impl SignModelConfig {
    pub fn init(&self, device: &Device) -> SignModel {
        let conv1 = Conv1dConfig::new(self.input_dim, self.d_model, 3)
            .with_padding(PaddingConfig1d::Same)
            .init(device);
        let conv2 = Conv1dConfig::new(self.d_model, self.d_model, 3)
            .with_padding(PaddingConfig1d::Same)
            .init(device);
        let in_norm = LayerNormConfig::new(self.d_model).init(device);
        let encoder =
            TransformerEncoderConfig::new(self.d_model, self.d_ff, self.n_heads, self.n_layers)
                .with_dropout(self.dropout)
                .with_norm_first(true)
                .init(device);
        let attn_pool = LinearConfig::new(self.d_model, 1).init(device);
        let out_norm = LayerNormConfig::new(self.d_model).init(device);
        let dropout = DropoutConfig::new(self.dropout).init();
        let classifier = LinearConfig::new(self.d_model, self.num_classes).init(device);

        SignModel {
            conv1,
            conv2,
            in_norm,
            encoder,
            attn_pool,
            out_norm,
            dropout,
            classifier,
            d_model: self.d_model,
        }
    }
}

fn sinusoidal_pe(seq_len: usize, d_model: usize, device: &Device) -> Tensor<3> {
    let mut pe = vec![0.0f32; seq_len * d_model];
    for pos in 0..seq_len {
        let row = &mut pe[pos * d_model..(pos + 1) * d_model];
        let mut i = 0;
        while i < d_model {
            let angle = (pos as f32) / 10_000.0f32.powf((i as f32) / (d_model as f32));
            row[i] = angle.sin();
            if i + 1 < d_model {
                row[i + 1] = angle.cos();
            }
            i += 2;
        }
    }
    Tensor::<1>::from_floats(pe.as_slice(), device).reshape([1, seq_len, d_model])
}

impl SignModel {
    /// Forward pass on `[batch, seq_len, input_dim]` returning logits `[batch, num_classes]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<2> {
        let [batch, seq_len, _feat] = x.dims();
        let device = x.device();

        // Local temporal conv stem: [B, F, T] -> [B, D, T] -> [B, T, D]
        let h = x.swap_dims(1, 2);
        let h = activation::gelu(self.conv1.forward(h));
        let h = activation::gelu(self.conv2.forward(h));
        let h = h.swap_dims(1, 2);

        // Pre-norm + sinusoidal positional encoding + Transformer encoder
        let pe = sinusoidal_pe(seq_len, self.d_model, &device);
        let h = self.in_norm.forward(h) + pe;
        let h = self.encoder.forward(TransformerEncoderInput::new(h));

        // Learned attention pooling over the time axis
        let scores = self.attn_pool.forward(h.clone()); // [B, T, 1]
        let weights = activation::softmax(scores, 1);
        let pooled = (h * weights).sum_dim(1).reshape([batch, self.d_model]);

        let pooled = self.dropout.forward(self.out_norm.forward(pooled));
        self.classifier.forward(pooled)
    }
}
