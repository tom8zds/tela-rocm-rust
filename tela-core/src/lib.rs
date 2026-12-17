//! Core of the tela -> Rust port: checkpoint reading, quantization semantics, model pieces.
//!
//! Verified so far, each against a reference built from the same checkpoint:
//!   * `convrot`     - ConvRot INT8 dequant + quantized GEMM (bit-exact vs numpy);
//!   * `adaln`       - the image model's curve-based AdaLN (bit-exact vs numpy);
//!   * `norm`        - AdaNorm (RMSNorm + AdaLN affine), SiLU and SwiGLU (bit-exact);
//!   * `block`       - one full DiT block (rel-L2 0.5% vs torch on real block-0 weights);
//!   * `refiner`     - the two-block token refiner (rel-L2 0.4% vs torch);
//!   * `vae`         - the image VAE decoder (single tile);
//!   * `safetensors` - owned and memory-mapped readers (the mmap one backs the
//!                     "host RAM is the weight tier" streaming design).
//!
//! Next: the Qwen3-VL text encoder and the sampling loop.

pub mod adaln;
pub mod block;
pub mod convrot;
pub mod image_model;
pub mod inpaint;
pub mod latent_upscaler;
pub mod linear_bf16;
pub mod model;
pub mod noise;
pub mod norm;
pub mod refiner;
pub mod reference;
pub mod refmod;
pub mod safetensors;
pub mod schedule;
pub mod text_encoder;
pub mod tokenizer;
pub mod vae;
pub mod video;
pub mod video_encoder;
pub mod video_condition;
pub mod video_inpaint;
pub mod remake;
pub mod ref2va;
pub mod video_upscale;
pub mod video_extend;

pub use adaln::{project_adaln, sample_curve, CURVE_POINTS, CURVE_WIDTH};
pub use block::{
    dit_block_forward, rope_angles, rotate_half_split, BlockStages, BlockWeights, Modulation,
    SegmentKind, ANGLE_DIM, HEAD_DIM, HEADS, HIDDEN, ROT_DIM,
};
pub use convrot::{
    hadamard256, hadamard256_cached, quantize_rows, rotate_activations, ConvRotInt8Linear, GROUP,
};
pub use linear_bf16::LinearBf16;
pub use norm::{ada_rms_norm, round_bf16_slice, silu, swiglu, to_bf16};
pub use refiner::{refiner_forward, text_rope_angles, RefinerBlockWeights, RefinerWeights};
pub use safetensors::{Dtype, MappedSafeTensors, SafeTensors, SafetensorsError, TensorMeta};
pub use vae::{vae_decode, vae_rope2d, VaeDecoderWeights, VaeLayerWeights};




