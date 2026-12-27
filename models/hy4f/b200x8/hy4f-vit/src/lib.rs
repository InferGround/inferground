//! Hy4f's vision tower (P6), BF16, one image per forward.
//!
//! Host side (pure Rust, testable on the CPU):
//! - [`safetensors`]: the 649 `vit.*` tensors read by name;
//! - [`layout`]: their device layouts (head padding 96 -> 128, packed QKV, the merger
//!   convolution's K order, F32 LayerNorm parameters);
//! - [`posemb`]: the interpolated position embedding, cached by grid;
//! - the worker-side normalization and patching is `hy4f_image::patches_bf16`.
//!
//! Device side ([`native`], [`engine`]): `libhy4f_vit.so` (hy4f-serve/tools/build-vit.py), opened with
//! `dlopen` at run time and never linked, so that nothing in a CPU-only process maps a CUDA
//! library; [`guard::refuse_hidden_gpus`] runs before it is opened. The forward:
//!
//! | step | kernel |
//! | -- | -- |
//! | patch embedding + bias + position (beta = 1) | cuBLASLt BF16 GEMM, bias epilogue |
//! | LayerNorm x 80 | FlashInfer `norm::LayerNorm` (F32 gamma, beta) |
//! | q, k, v (+ bias), packed and head-padded | cuBLASLt |
//! | attention, non-causal, scale 96^-0.5 | trtllm-gen `fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext` |
//! | o_proj + bias + residual (in place) | cuBLASLt |
//! | fc1 + bias into [P, 12288] whose second half is BF16 1.0 | cuBLASLt |
//! | exact GELU (times 1.0) | FlashInfer `gelu_and_mul` |
//! | fc2 + bias + residual | cuBLASLt |
//! | merger RMSNorm | FlashInfer `norm::RMSNorm` |
//! | merger 2x2 conv: two strided-batched GEMMs (ky = 0, then ky = 1 with beta = 1) | cuBLASLt |
//! | GELU, 1x1 conv batched by merged row, leaving the newline column | FlashInfer, cuBLASLt |
//! | newline column | `cudaMemcpy2DAsync` |
//!
//! One image per forward and fixed shapes per image: every kernel is the Static variant or a
//! fixed cuBLASLt algorithm without split-K, so the same image gives the same bits.
//!
//! For the serve wiring later: [`engine::VitEngine::encode`] takes the patches of one image and
//! returns the merger output on the device (rows x cols tokens of 6144); the workspace is sized
//! once for the largest image ([`engine::Workspace::bytes`]).

pub mod arm;
pub mod config;
pub mod engine;
pub mod guard;
pub mod layout;
pub mod native;
pub mod posemb;
pub mod safetensors;
pub mod weights;

/// Stage names of the dumps (the CPU oracle's names, `native/p6/README.md`).
pub mod stages {
    /// Blocks whose intermediates are dumped.
    pub const INTERMEDIATE_BLOCKS: [usize; 4] = [0, 1, 13, 26];
    /// Intermediate stages of those blocks, in order.
    pub const BLOCK_STAGES: [&str; 11] =
        ["ln1", "q", "k", "v", "attn", "o_proj", "resid1", "ln2", "fc1", "gelu", "fc2"];
    pub const MERGER_STAGES: [&str; 5] =
        ["merger.rmsnorm", "merger.conv1", "merger.gelu", "merger.conv2", "merger.out"];
}
