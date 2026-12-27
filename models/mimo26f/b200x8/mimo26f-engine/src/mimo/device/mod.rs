//! The device side of the layer-0 path: the competitor's kernels behind one small device interface.
//!
//! Every launch goes through [`Device`]: TVM-FFI calls into the competitor's artifacts ([`Entry`]), the
//! line's own `v * 0.707` kernel, the cuBLAS o_proj replica and plain copies. Two implementations:
//! - [`cuda::CudaDevice`]: one GPU, the artifacts of a kit (`kit.json`, every file sha256-checked before it
//!   is loaded) and cuBLAS from the reference torch install;
//! - [`fake::FakeDevice`]: host memory. It decodes each marshalled call frame exactly as the callee would,
//!   checks it against the competitor's signature (arity, kinds, dtypes, ranks, strides, alignment,
//!   bounds, aliasing) and runs a host stand-in, so a CPU run drives the device path end to end.
//!
//! [`backend::DeviceLayer0`] implements the layer-0 ops over any [`Device`].

pub mod accept;
pub mod backend;
pub mod cuda;
pub mod delayer;
mod cuda_s2;
pub use cuda_s2::{cubin_dir, cubins_served};
mod cuda_s3;
mod cuda_s4;
pub mod fa4;
pub mod fake;
pub mod ffi;
pub mod host_tier;
pub mod kit;
pub mod mtp;
pub mod prefix;
pub mod rdv;
pub mod s2;
pub mod s3;
pub mod s4;
pub mod s5;
pub mod serve;
pub mod step_pool;
pub mod streams;

use crate::Result;
use fa4::{CombineKey, FwdKey};
use ffi::Frame;

/// A device address.
pub type DevPtr = u64;

/// A competitor function layer 0 calls through TVM-FFI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Entry {
    /// FlashInfer 0.7.2 CuTe DSL RMSNorm, H 4096 (`x, w, y, M, eps`).
    RmsNorm,
    /// FlashInfer 0.7.2 CuTe DSL fused add + RMSNorm, H 4096 (`x, residual, w, M, eps`).
    FusedAddRmsNorm,
    /// SGLang JIT `per_token_group_quant` 1x128, UE8M0 scales packed int32, MN-major, TMA aligned.
    ActQuant,
    /// DeepGEMM `fp8_fp4_gemm_nt` (TVM-FFI runtime).
    Fp8Gemm,
    /// SGLang JIT `rotary_embedding` (NeoX, the head-192 fallback).
    Rope,
    /// SGLang JIT `store_cache`, K row 1536 B, V row 1024 B (full-attention layers).
    KvStore,
    /// SGLang JIT `store_cache`, K row 3072 B, V row 2048 B (sliding-window layers).
    KvStoreSwa,
    /// FlashInfer 0.7.2 CuTe DSL MXFP8 quantization, H 4096, linear scale layout (4 or 2 threads per scale).
    Mxfp8Quant(Mxfp8Variant),
    /// FlashInfer 0.7.2 `trtllm_fp4_block_scale_moe` (routing, both expert GEMMs, finalize).
    FusedMoe,
    /// SGLang JIT `register_communicator` (registers the PushPlane / PullPlane / Communicator types).
    RegisterCommunicator,
    /// SGLang JIT custom all-reduce v2, bf16, world 8, PDL (`all_reduce(comm, input, algo, graph, mc)`).
    AllReduce,
    /// SGLang JIT `run_activation` (`silu`), fast math.
    SiluAndMul,
    /// FA4 forward object of the competitor's cute_aot cache.
    Fa4Fwd(FwdKey),
    /// FA4 split-KV combine object.
    Fa4Combine(CombineKey),
    /// SGLang JIT `bf16_rope_scale_store` (`BF16RopeScaleStoreKernel::run`): NeoX RoPE on the packed qkv's q and
    /// k, `v * value_scale`, k and v written to the paged caches, q written contiguous (TARGET_VERIFY).
    RopeScaleStore,
    /// SGLang JIT `verify_tree_greedy` (`speculative/tree.cuh`): the greedy accept walk of the draft chain
    /// against the target's argmax (`predicts, accept_index, accept_token_num, candidates, retrive_index,
    /// retrive_next_token, retrive_next_sibling, target_predict`).
    VerifyTreeGreedy,
    /// SGLang JIT `tree_speculative_sampling_target_only<4, true>` (`speculative/sampling.cuh`, the module's
    /// `sample`): the sampled accept walk and the final draw from the target's probabilities.
    TreeSampling,
    /// FlashInfer 0.7.2 JIT `sampling` module's `top_k_renorm_probs` (`probs, renorm_probs, maybe_top_k_arr,
    /// top_k_val, is_deterministic, row_states_buffer`), as the competitor's sampled verify calls it.
    FiTopKRenorm,
    /// The same module's `top_p_renorm_probs` (`probs, renorm_probs, maybe_top_p_arr, top_p_val,
    /// is_deterministic, workspace`).
    FiTopPRenorm,
}

impl Entry {
    /// The exported symbol of the entry in its library.
    pub fn symbol(self) -> &'static [u8] {
        match self {
            Entry::RmsNorm => b"__tvm_ffi_rmsnorm_4096\0",
            Entry::FusedAddRmsNorm => b"__tvm_ffi_fused_add_rmsnorm_4096\0",
            Entry::ActQuant => b"__tvm_ffi_per_token_group_quant\0",
            Entry::Fp8Gemm => b"__tvm_ffi_fp8_fp4_gemm_nt\0",
            Entry::Rope => b"__tvm_ffi_rotary_embedding\0",
            Entry::KvStore | Entry::KvStoreSwa => b"__tvm_ffi_store_cache\0",
            Entry::Mxfp8Quant(Mxfp8Variant::T4) => b"__tvm_ffi_mxfp8_linear_4096_4t\0",
            Entry::Mxfp8Quant(Mxfp8Variant::T2) => b"__tvm_ffi_mxfp8_linear_4096_2t\0",
            Entry::FusedMoe => b"__tvm_ffi_trtllm_fp4_block_scale_moe\0",
            Entry::RegisterCommunicator => b"__tvm_ffi_register_communicator\0",
            Entry::AllReduce => b"__tvm_ffi_all_reduce\0",
            Entry::SiluAndMul => b"__tvm_ffi_run_activation\0",
            Entry::Fa4Fwd(_) | Entry::Fa4Combine(_) => b"__tvm_ffi_func\0",
            Entry::RopeScaleStore => b"__tvm_ffi_run\0",
            Entry::VerifyTreeGreedy => b"__tvm_ffi_verify_tree_greedy\0",
            Entry::TreeSampling => b"__tvm_ffi_sample\0",
            Entry::FiTopKRenorm => b"__tvm_ffi_top_k_renorm_probs\0",
            Entry::FiTopPRenorm => b"__tvm_ffi_top_p_renorm_probs\0",
        }
    }

    /// The kit role of the library that holds the entry.
    pub fn role(self) -> String {
        match self {
            Entry::RmsNorm => "rmsnorm".into(),
            Entry::FusedAddRmsNorm => "fused_add_rmsnorm".into(),
            Entry::ActQuant => "act_quant".into(),
            Entry::Fp8Gemm => "deepgemm".into(),
            Entry::Rope => "rope".into(),
            Entry::KvStore => "kv_store_ga".into(),
            Entry::KvStoreSwa => "kv_store_swa".into(),
            Entry::Mxfp8Quant(Mxfp8Variant::T4) => "mxfp8_4t".into(),
            Entry::Mxfp8Quant(Mxfp8Variant::T2) => "mxfp8_2t".into(),
            Entry::FusedMoe => "fused_moe".into(),
            Entry::RegisterCommunicator => "communicator".into(),
            Entry::AllReduce => "custom_all_reduce".into(),
            Entry::SiluAndMul => "silu_and_mul".into(),
            Entry::Fa4Fwd(k) => format!("fa4_fwd_{}", &k.file()[..8]),
            Entry::Fa4Combine(k) => format!("fa4_combine_{}", &k.file()[..8]),
            Entry::RopeScaleStore => "rope_scale_store".into(),
            Entry::VerifyTreeGreedy => "speculative_tree".into(),
            Entry::TreeSampling => "speculative_sampling".into(),
            Entry::FiTopKRenorm | Entry::FiTopPRenorm => "flashinfer_sampling".into(),
        }
    }

    /// Entries a kit may hold beyond its stage's: loaded when the kit lists their library, refused at the
    /// call otherwise (the MTP verify's fused RoPE and KV write, the accept kernels, the competitor's
    /// renormalizations).
    pub fn optional() -> Vec<Entry> {
        vec![Entry::RopeScaleStore, Entry::VerifyTreeGreedy, Entry::TreeSampling, Entry::FiTopKRenorm, Entry::FiTopPRenorm]
    }

    /// The entries a run of `stage` loads: layer 0's for S1, layer 0's plus the MoE layers' for S2, and for
    /// S3 also the sliding-window decode object.
    pub fn of_stage(stage: Stage) -> Vec<Entry> {
        let mut v = Entry::all();
        if stage != Stage::S1 {
            v.extend([
                Entry::KvStoreSwa,
                Entry::Fa4Fwd(FwdKey::Swa262c3e50),
                Entry::Mxfp8Quant(Mxfp8Variant::T4),
                Entry::Mxfp8Quant(Mxfp8Variant::T2),
                Entry::FusedMoe,
                Entry::RegisterCommunicator,
                Entry::AllReduce,
            ]);
        }
        if stage.decodes() {
            v.push(Entry::Fa4Fwd(FwdKey::SwaE91f90fd));
        }
        v
    }

    /// Every entry layer 0 can call.
    pub fn all() -> Vec<Entry> {
        let mut v = vec![
            Entry::RmsNorm,
            Entry::FusedAddRmsNorm,
            Entry::ActQuant,
            Entry::Fp8Gemm,
            Entry::Rope,
            Entry::KvStore,
            Entry::SiluAndMul,
        ];
        v.extend([FwdKey::Ga9f634a1d, FwdKey::Ga7e752f2e, FwdKey::Ga5b891df4, FwdKey::Ga3a0449aa].map(Entry::Fa4Fwd));
        v.extend([CombineKey::C354c4977, CombineKey::C7094b0ad].map(Entry::Fa4Combine));
        v
    }
}

/// Which P3 stage a kit and a run serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Layer 0 on one GPU.
    S1,
    /// All 48 layers, the final norm and the logits on 8 GPUs (DP 8 attention, EP 8 MoE).
    S2,
    /// S2's prefill, then decode steps replayed from a CUDA graph of batch size 1 on every rank.
    S3,
    /// The oracle's prompts end to end: chunked prefill, greedy decode from the S3 graph, SGLang's sampler.
    S4,
    /// The prompts at concurrency 64: SGLang's scheduler per rank, batched prefill, decode graphs of batch
    /// sizes 1, 2, 4 and 8, the batch sampler.
    S5,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::S1 => "s1",
            Stage::S2 => "s2",
            Stage::S3 => "s3",
            Stage::S4 => "s4",
            Stage::S5 => "s5",
        }
    }

    /// True for the stages that run decode steps from the CUDA graph (S3, S4 and S5).
    pub fn decodes(self) -> bool {
        matches!(self, Stage::S3 | Stage::S4 | Stage::S5)
    }

    /// True for the stages that run the torch sampler shim and the symmetric communicator (S4 and S5).
    pub fn samples(self) -> bool {
        matches!(self, Stage::S4 | Stage::S5)
    }

    /// True for the stages that run the S2 runtime (NCCL, the custom all-reduce, the MoE).
    pub fn multi_rank(self) -> bool {
        self != Stage::S1
    }
}

/// The two CuTe DSL MXFP8 quantization kernels FlashInfer compiles for H 4096: 4 threads per scale factor
/// below 512 rows, 2 at 512 rows and above (`use_2t = m * 128 >= 65536`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mxfp8Variant {
    T4,
    T2,
}

impl Mxfp8Variant {
    pub fn for_rows(m: usize) -> Mxfp8Variant {
        if m * 128 >= 65_536 {
            Mxfp8Variant::T2
        } else {
            Mxfp8Variant::T4
        }
    }

    /// `SF_BLOCKS_PER_TB` of the kernel.
    pub fn sf_blocks_per_tb(self) -> usize {
        match self {
            Mxfp8Variant::T4 => 128,
            Mxfp8Variant::T2 => 256,
        }
    }
}

/// How the o_proj GEMM reaches cuBLAS: the two paths torch's `at::cuda::blas::gemm<at::BFloat16>` can take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlasPath {
    /// `cublasGemmEx` (torch's cuBLAS backend, `gemm_internal_cublas`).
    GemmEx,
    /// `cublasLtMatmul` with one heuristic result (torch's cuBLASLt backend, `gemm_internal_cublaslt`).
    Lt,
}

impl BlasPath {
    pub fn parse(s: &str) -> Option<BlasPath> {
        match s {
            "gemmex" => Some(BlasPath::GemmEx),
            "lt" => Some(BlasPath::Lt),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            BlasPath::GemmEx => "gemmex",
            BlasPath::Lt => "lt",
        }
    }
}

/// The element type of a GEMM's output: bf16 (`F.linear`, `matmul` in bf16) or fp32 (`torch.mm(...,
/// out_dtype=torch.float32)`, the MoE router gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlasOut {
    Bf16,
    F32,
}

impl BlasOut {
    pub fn bytes(self) -> usize {
        match self {
            BlasOut::Bf16 => 2,
            BlasOut::F32 => 4,
        }
    }
}

/// One bf16 GEMM in cuBLAS's column-major terms, as torch issues `F.linear(x, W)` (or `mm(x, W.t())`) for
/// row-major `x [M, K]` and `W [N, K]`: `C[N, M] = op_T(A = W) * op_N(B = x)`, all leading dimensions the
/// row pitches, alpha 1, beta 0, fp32 compute; C in `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlasGemm {
    pub path: BlasPath,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub a: DevPtr,
    pub lda: i32,
    pub b: DevPtr,
    pub ldb: i32,
    pub c: DevPtr,
    pub ldc: i32,
    /// The workspace torch hands cuBLAS (and the Lt heuristic's maximum).
    pub workspace_bytes: usize,
    pub out: BlasOut,
}

/// One launch of SGLang's Triton MoE router (`_router_triton_kernel`, the generic-M variant of the
/// competitor's cache): sigmoid scores plus the fp32 correction bias, top 8 of 256, renormalized, routed
/// scaling 1.0, one warp per row, PDL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterLaunch {
    /// fp32 `[m, 256]` router logits.
    pub scores: DevPtr,
    /// fp32 `[256]` `e_score_correction_bias`.
    pub bias: DevPtr,
    /// fp32 `[m, 8]` output weights.
    pub weights: DevPtr,
    /// int32 `[m, 8]` output expert ids.
    pub ids: DevPtr,
    /// The int32 scratch SGLang passes for the unused packed output.
    pub packed: DevPtr,
    pub m: usize,
}

/// SGLang 0.5.23's Triton `rotate_input_ids_kernel` with a `select_index` (the draft-extend graph's rotation
/// between two heads, `kernels/ops/speculative/multi_layer_eagle.py`): for each of `bs` requests, the
/// `extend_seq_lens[r] - 1` ids after `extend_start_loc[r]` move one row left, then `topk_index[r]` is written at
/// `select_index[r]`. One program per request, 4 warps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotateLaunch {
    /// int64 `[rows]`.
    pub input_ids: DevPtr,
    /// int32 `[bs]`.
    pub extend_start_loc: DevPtr,
    pub extend_seq_lens: DevPtr,
    /// int64 `[bs]`.
    pub topk_index: DevPtr,
    pub select_index: DevPtr,
    pub bs: usize,
}

/// SGLang 0.5.23's Triton `fill_draft_extend_prepare_buffers_kernel` (the draft-extend graph's `prepare()` of
/// the single-graph runner, `kernels/ops/speculative/multi_layer_eagle.py`) as the competitor launches it for
/// a DP draft extend: no temperatures (`temperatures` and `src_temperatures` are `seq_lens`), the hidden rows
/// copied, the gathered-buffer counts filled. Token rows below `num_tokens` take the sources, the rest up to
/// `max_num_token` are zeroed; request rows below `raw_bs` take the sources, rows up to `bs` the padding
/// sentinels; `select_index[i] = i * num_tokens_per_bs + num_front_tokens + num_correct_drafts[i]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillLaunch {
    /// int64 `[max_num_token]` each: the graph's input ids, positions and KV slots.
    pub input_ids: DevPtr,
    pub positions: DevPtr,
    pub out_cache_loc: DevPtr,
    /// int32 `[num_tokens]` (the accept step's predict), int64 `[num_tokens]`, int64 `[num_tokens]`.
    pub src_input_ids: DevPtr,
    pub src_positions: DevPtr,
    pub src_out_cache_loc: DevPtr,
    /// int32, int64, int32, int32, int64, each `[max_bs]`.
    pub seq_lens: DevPtr,
    pub req_pool_indices: DevPtr,
    pub num_correct_drafts: DevPtr,
    pub num_accept_tokens: DevPtr,
    pub select_index: DevPtr,
    /// int64, int64, int32, int32, each `[raw_bs]`.
    pub src_seq_lens: DevPtr,
    pub src_req_pool_indices: DevPtr,
    pub src_num_correct_drafts: DevPtr,
    pub src_num_accept_tokens: DevPtr,
    /// bf16 `[max_num_token, hidden]` and `[num_tokens, hidden]`.
    pub hidden_states: DevPtr,
    pub src_hidden_states: DevPtr,
    /// int32 `[num_global]` each.
    pub global_num_tokens: DevPtr,
    pub global_num_tokens_for_logprob: DevPtr,
    pub num_tokens: usize,
    pub max_num_token: usize,
    pub raw_bs: usize,
    pub bs: usize,
    pub max_bs: usize,
    pub num_tokens_per_bs: usize,
    pub num_front_tokens: usize,
    pub seq_len_fill_value: usize,
    pub hidden: usize,
    pub num_global: usize,
}

/// Triton's specialization of an integer launch argument: `1` (equal to one, a constant of the cubin), `d` (a
/// multiple of 16) or `n` (neither).
pub fn triton_class(x: usize) -> char {
    if x == 1 {
        '1'
    } else if x.is_multiple_of(16) {
        'd'
    } else {
        'n'
    }
}

impl FillLaunch {
    /// The engine's fixed launch values (the draft graph's buffers: 32 requests of 4 rows).
    pub const MAX_BS: usize = 32;
    pub const ROWS_PER_REQUEST: usize = 4;
    pub const NUM_GLOBAL: usize = 8;
    /// `BLOCK_TOK` and `BLOCK_HIDDEN` of the competitor's launch.
    pub const BLOCK_TOK: usize = 1024;
    pub const BLOCK_HIDDEN: usize = 2048;

    /// The cubin variant of this launch, `t<c>r<c>b<c>` for (num_tokens, raw_bs, bs) (see [`triton_class`]);
    /// the other integers must have the values the cubins were built for.
    pub fn variant(&self) -> crate::Result<String> {
        let fixed = self.max_num_token == Self::MAX_BS * Self::ROWS_PER_REQUEST
            && self.max_bs == Self::MAX_BS
            && self.num_tokens_per_bs == Self::ROWS_PER_REQUEST
            && self.num_front_tokens == 0
            && self.seq_len_fill_value == 1
            && self.num_global == Self::NUM_GLOBAL
            && self.num_tokens == self.raw_bs * Self::ROWS_PER_REQUEST
            && self.raw_bs <= self.bs
            && self.bs <= self.max_bs
            && self.hidden.is_multiple_of(16);
        if !fixed {
            return Err(crate::Error::new(format!("draft prepare: a launch the cubins were not built for: {self:?}")));
        }
        Ok(format!("t{}r{}b{}", triton_class(self.num_tokens), triton_class(self.raw_bs), triton_class(self.bs)))
    }

    /// `num_token_programs + max_bs + 1 + num_hidden_programs` programs, as the competitor's launcher.
    pub fn grid(&self) -> usize {
        self.max_num_token.div_ceil(Self::BLOCK_TOK) + self.max_bs + 1 + (self.num_tokens * self.hidden).div_ceil(Self::BLOCK_HIDDEN)
    }
}

/// The collectives of a DP 8 / EP 8 run, in the competitor's order.
pub trait Comm {
    /// Joins the 8-rank group: NCCL communicator (rank 0's unique id through the rendezvous), the custom
    /// all-reduce push plane (every rank's zeroed workspace exchanged), the warm-up all-reduce.
    fn comm_init(&mut self, rdv: &rdv::Rendezvous) -> Result<()>;
    /// The custom all-reduce of `elems` bf16 values at `input`, result into `out`, with the algorithm the
    /// competitor picks for that size ([`backend::custom_all_reduce_algo`]: `1shot_push` up to 256 KiB,
    /// `2shot_push` up to 8 MiB).
    fn all_reduce(&mut self, input: DevPtr, out: DevPtr, elems: usize) -> Result<()>;
    /// pynccl's `reduce_scatter(..., sizes)`: one group, one `ncclReduce` (sum, bf16) per root `r` over rows
    /// `[offset_r, offset_r + sizes[r])` of `input` (`cols` per row), received into `out` on the root.
    fn reduce_scatterv(&mut self, input: DevPtr, out: DevPtr, sizes: &[usize], cols: usize) -> Result<()>;
    /// The gather of a buffer the custom all-reduce does not take (above its 16 MiB): torch.distributed's
    /// `all_reduce(buf)` on the NCCL group, in place: one `ncclAllReduce` (sum, bf16) of `elems` values at `buf`.
    fn nccl_all_reduce(&mut self, buf: DevPtr, elems: usize) -> Result<()>;
}

/// What a cuBLAS call reported (the Lt path's chosen algorithm; zeros for GemmEx, whose algorithm cuBLAS
/// picks internally).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlasReport {
    pub algo_id: i32,
    pub tile_id: i32,
    pub splitk: i32,
    pub stages_id: i32,
    pub workspace_needed: u64,
}

/// Torch's `_getAlignment`: the largest power of two up to 256 that divides the address.
pub fn torch_alignment(address: DevPtr) -> u32 {
    let mut alignment = 256u32;
    while !address.is_multiple_of(alignment as u64) {
        alignment /= 2;
    }
    alignment
}

/// A device layer 0 runs on.
pub trait Device {
    /// Short name for reports.
    fn name(&self) -> &'static str;
    /// `bytes` of device memory, 256-byte aligned, contents unspecified.
    fn alloc(&mut self, bytes: usize) -> Result<DevPtr>;
    /// Host to device, completed on return.
    fn upload(&mut self, dst: DevPtr, data: &[u8]) -> Result<()>;
    /// Device to host, completed on return (orders after every earlier launch).
    fn download(&mut self, src: DevPtr, out: &mut [u8]) -> Result<()>;
    /// `rows` rows of `width` bytes, device to device, stream ordered.
    fn copy_2d(&mut self, dst: DevPtr, dst_pitch: usize, src: DevPtr, src_pitch: usize, width: usize, rows: usize) -> Result<()>;
    /// One TVM-FFI call of a competitor function.
    fn call(&mut self, entry: Entry, frame: &mut Frame) -> Result<()>;
    /// The line's own `v * 0.707` kernel: `dst[r, c] = bf16(f32(src[r * src_stride + c]) * f32(0.707))`,
    /// `dst` contiguous `[rows, cols]` bf16.
    fn v_scale(&mut self, src: DevPtr, src_stride: usize, dst: DevPtr, rows: usize, cols: usize) -> Result<()>;
    /// The o_proj GEMM through cuBLAS.
    fn gemm_bf16(&mut self, g: &BlasGemm) -> Result<BlasReport>;
    /// Wait for every launch.
    fn sync(&mut self) -> Result<()>;
    /// Memory for a weight (never read by host stand-ins; the fake device may keep no bytes for it).
    fn alloc_weight(&mut self, bytes: usize) -> Result<DevPtr> {
        self.alloc(bytes)
    }
    /// Memory for a KV pool: as a weight, except that the fake device keeps the bytes of a pool small enough
    /// to be read back (the KV rows of a verify step).
    fn alloc_pool(&mut self, bytes: usize) -> Result<DevPtr> {
        self.alloc_weight(bytes)
    }
    /// Zero `bytes` at `dst`, stream ordered (`torch.zeros`, `Tensor.zero_`).
    fn memset_zero(&mut self, dst: DevPtr, bytes: usize) -> Result<()>;
    /// The Triton MoE router.
    fn router_topk(&mut self, r: &RouterLaunch) -> Result<()>;
    /// The CuTe DSL TGV GEMM SGLang runs for o_proj at 1..=16 rows (tactic 18, PDL):
    /// `c [m, 4096] = a [m, 8192] * w [4096, 8192]^T`, bf16, row-major contiguous operands.
    fn tgv_oproj(&mut self, _a: DevPtr, _w: DevPtr, _c: DevPtr, _m: usize) -> Result<()> {
        Err(crate::Error::new(format!("{}: the TGV o_proj is not bound", self.name())))
    }
    /// Starts recording this device's one graph: from here to [`Device::end_capture`] launches are recorded,
    /// not run; [`Device::alloc`] hands out memory that stays valid for every replay; uploads, downloads,
    /// host reads and syncs are refused.
    fn begin_capture(&mut self) -> Result<()> {
        Err(crate::Error::new(format!("{}: graph capture is not bound", self.name())))
    }
    /// Asks for a capture arena of at least `bytes` (the memory every graph's allocations come from), before
    /// the first capture; a device without an arena takes no action.
    fn reserve_capture_arena(&mut self, _bytes: usize) -> Result<()> {
        Ok(())
    }
    /// Ends the recording and instantiates the graph.
    fn end_capture(&mut self) -> Result<()> {
        Err(crate::Error::new(format!("{}: graph capture is not bound", self.name())))
    }
    /// Runs the recorded graph once, stream ordered (it reads its input buffers as they are at run time).
    fn replay(&mut self) -> Result<()> {
        Err(crate::Error::new(format!("{}: graph capture is not bound", self.name())))
    }
    /// The launches this device ran, described without addresses, when it keeps such a log (the fake
    /// device with its call log on); None otherwise.
    fn call_log(&self) -> Option<&[serde_json::Value]> {
        None
    }
    /// The graph's statistics for the run report.
    fn graph_report(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
    /// The device's streams as set up (see [`streams`]): whether its stream is non-blocking and whether
    /// TVM-FFI's environment stream and torch's current stream are it.
    fn streams_report(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
    /// A mark of the eager allocations made so far (see [`Device::release_to`]).
    fn alloc_mark(&self) -> u64 {
        0
    }
    /// Frees every eager allocation made after `mark`, once every launch before has finished: the scratch of
    /// one forward. Memory a captured graph holds is not touched.
    fn release_to(&mut self, _mark: u64) -> Result<()> {
        Ok(())
    }
    /// Frees the eager allocations made after `mark` except `keep`, in the middle of a forward: no launch still
    /// to come uses them. The launches issued so far may still be running: the memory is handed out again only
    /// to launches behind them on the stream. A device without a step pool leaves them to
    /// [`Device::release_to`]; a capture's allocations are never freed.
    fn recycle(&mut self, _mark: u64, _keep: &[DevPtr]) -> Result<()> {
        Ok(())
    }
    /// From here on the eager allocations come from a [`step_pool::StepPool`]. `fill` overwrites every block
    /// with 0xff bytes (a NaN in every float format here, -1 as an integer) when it is handed out, so that a
    /// launch reading memory no launch has written shows. Returns the bytes taken for the pool.
    fn use_step_pool(&mut self, _fill: bool) -> Result<usize> {
        Err(crate::Error::new(format!("{}: no step pool", self.name())))
    }
    /// The step pool's report (null without one).
    fn step_pool_report(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
    /// SGLang's greedy sampler with logprobs on one bf16 logits row `[1, vocab]` (see [`Sampled`]).
    fn sample_greedy(&mut self, _logits: DevPtr, _vocab: usize) -> Result<Sampled> {
        Err(crate::Error::new(format!("{}: the sampler is not bound", self.name())))
    }
    /// SGLang's greedy sampler on `rows` bf16 logits rows `[rows, vocab]` at once (a batch).
    fn sample_greedy_rows(&mut self, _logits: DevPtr, _rows: usize, _vocab: usize) -> Result<Vec<Sampled>> {
        Err(crate::Error::new(format!("{}: the batch sampler is not bound", self.name())))
    }
    /// The competitor's rotary table of `rows` positions at `theta`: bf16 `[rows, dim]`, each row its `dim / 2`
    /// cosines, then its `dim / 2` sines.
    fn rope_table(&mut self, _rows: usize, _dim: usize, _theta: f64) -> Result<Vec<u16>> {
        Err(crate::Error::new(format!("{}: no rotary table", self.name())))
    }
    /// Allocates the row sampler of [`Device::sample_rows`] for up to `rows` sampled rows per step and `slots`
    /// penalized requests at a time; returns the device bytes it holds. Called once, before the service is
    /// ready. On the device it needs the kit's `flashinfer_sampling` (the `min_p` rows' top-p
    /// renormalization, [`crate::mimo::sampler::TopPRenorm`]).
    fn bind_row_sampler(&mut self, _rows: usize, _slots: u32) -> Result<usize> {
        Err(crate::Error::new(format!("{}: no row sampler", self.name())))
    }
    /// The row sampler (sampled requests, greedy requests with logit edits; see [`crate::mimo::sampler`]) on
    /// the requests' rows of the `rows` bf16 logits rows `[rows, VOCAB]` at `logits`: one decision per
    /// request, in order.
    fn sample_rows(&mut self, _logits: DevPtr, _rows: usize, _requests: &[crate::mimo::sampler::RowRequest]) -> Result<Vec<crate::mimo::sampler::RowDecision>> {
        Err(crate::Error::new(format!("{}: the row sampler is not bound", self.name())))
    }
    /// The MTP verify's logit edits, in place on the `rows` fp32 logits rows `[rows, VOCAB]` at `logits`: the
    /// row sampler's edits of `requests` (penalties from its penalty slots, stop masks, grammar masks, logit
    /// bias) and the draft rows' penalties of `chains`, with no sampling (see
    /// [`crate::mimo::sampler::DeviceSampler::edit`]). On the device's stream, no synchronization.
    fn edit_rows_f32(
        &mut self,
        _logits: DevPtr,
        _rows: usize,
        _requests: &[crate::mimo::sampler::RowRequest],
        _chains: &[crate::mimo::sampler::DraftPenalties],
    ) -> Result<()> {
        Err(crate::Error::new(format!("{}: no verify logit edits", self.name())))
    }
    /// The MTP verify's logprobs ([`SpecLogprobs`]). On the device's stream, no synchronization.
    fn spec_logprobs(&mut self, _l: &SpecLogprobs) -> Result<()> {
        Err(crate::Error::new(format!("{}: no verify logprobs", self.name())))
    }
    /// The row sampler's penalty state of `slot` (frequency, presence and repetition rows). The caller has
    /// synchronized the device's stream: the verify edit check reads the slots before and after the edits.
    fn read_penalty_slot(&mut self, _slot: u32) -> Result<crate::mimo::sampler::HostState> {
        Err(crate::Error::new(format!("{}: no penalty slots to read", self.name())))
    }
    /// `elems` bf16 values at `src` widened to fp32 at `dst` (exact: the logits processor's `.float()`). On the
    /// device's stream, no synchronization.
    fn widen_bf16(&mut self, _src: DevPtr, _dst: DevPtr, _elems: usize) -> Result<()> {
        Err(crate::Error::new(format!("{}: no widening", self.name())))
    }
    /// The draft token of an MTP head as the competitor takes it on `rows` fp32 logits rows `[rows, vocab]`:
    /// `probs = torch.softmax(logits, -1)` (fp32 `[rows, vocab]` at `probs`), then
    /// `p, index = torch.max(probs, -1, keepdim=True)` (fp32 `[rows]` at `p`, int64 `[rows]` at `index`). On
    /// the device, no synchronization.
    fn draft_top1(&mut self, _logits: DevPtr, _rows: usize, _vocab: usize, _probs: DevPtr, _p: DevPtr, _index: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no draft sampler", self.name())))
    }
    /// The greedy verify's target on `rows` fp32 logits rows `[rows, vocab]`: `torch.argmax(logits, -1)` into
    /// `index` (int64 `[rows]`). On the device, no synchronization.
    fn argmax_f32(&mut self, _logits: DevPtr, _rows: usize, _vocab: usize, _index: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no argmax", self.name())))
    }
    /// `torch.softmax(logits / temperatures, -1)` on `rows` fp32 logits rows `[rows, vocab]` with one fp32
    /// temperature per row (`temperatures` `[rows]`), into `probs` (fp32 `[rows, vocab]`): the competitor's
    /// sampler and its sampled verify on a B200. On the device, no synchronization.
    fn temperature_softmax(&mut self, _logits: DevPtr, _temperatures: DevPtr, _rows: usize, _vocab: usize, _probs: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no temperature softmax", self.name())))
    }
    /// FlashInfer's `top_k_renorm_probs` (radix multi-CTA, deterministic) on `rows` fp32 probability rows
    /// `[rows, vocab]` with int32 `top_k` `[rows]`, into `out`. On the device, no synchronization.
    fn top_k_renorm(&mut self, _probs: DevPtr, _rows: usize, _vocab: usize, _top_k: DevPtr, _out: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no top-k renormalization", self.name())))
    }
    /// The sampling crate's `top_p_renorm_probs` (FlashInfer 0.7.1's ternary search) on `rows` fp32
    /// probability rows `[rows, vocab]` with fp32 `top_p` `[rows]`, into `out`; not the default of any path
    /// (see [`accept::Renorm`]). On the device, no synchronization.
    fn top_p_renorm(&mut self, _probs: DevPtr, _rows: usize, _vocab: usize, _top_p: DevPtr, _out: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no top-p renormalization", self.name())))
    }
    /// The sampling crate's `min_p_renorm_probs`, in place on `rows` fp32 probability rows `[rows, vocab]` with
    /// fp32 `min_p` `[rows]`: the tokens below `min_p` times the row's largest probability get 0 and the rest
    /// are renormalized; a row with `min_p` 0 is not written. On the device, no synchronization.
    fn min_p_renorm(&mut self, _probs: DevPtr, _rows: usize, _vocab: usize, _min_p: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no min-p renormalization", self.name())))
    }
    /// Timing: enqueues on the device's stream a device-side pad of about `cycles` clock cycles, so that the
    /// events around the work queued after it time the device's work rather than the host's launch: torch's
    /// `at::cuda::sleep` (the kernel of `torch.cuda._sleep`, from the kit's libtorch_cuda, on torch's current
    /// stream, which is the device's), or a run of large memsets when that symbol is missing. Returns which ran.
    fn timing_pad(&mut self, _cycles: i64) -> Result<&'static str> {
        Err(crate::Error::new(format!("{}: no timing pad", self.name())))
    }
    /// Timing: records an event on the device's stream; returns its index among the marks.
    fn timing_mark(&mut self) -> Result<usize> {
        Err(crate::Error::new(format!("{}: no timing events", self.name())))
    }
    /// Timing: synchronizes the device's stream, then the milliseconds from mark `from` to mark `to` (None on a
    /// device that measures nothing).
    fn timing_elapsed_ms(&mut self, _from: usize, _to: usize) -> Result<Option<f64>> {
        Err(crate::Error::new(format!("{}: no timing events", self.name())))
    }
    /// Timing: drops every mark.
    fn timing_clear(&mut self) {}
    /// The draft-extend embedding of the competitor's MTP head on device ids:
    /// `F.embedding(ids.clamp(0, vocab - 1), table)` for `rows` int64 ids at `ids`, the clamped ids into `clamped`
    /// (int64 `[rows]`), the rows of the bf16 table `[vocab, 4096]` they name into `out` (bf16 `[rows, 4096]`).
    /// Torch ops on the device's stream, no synchronization; may be captured.
    fn embed_rows(&mut self, _table: DevPtr, _vocab: usize, _ids: DevPtr, _rows: usize, _clamped: DevPtr, _out: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no draft embedding", self.name())))
    }
    /// The draft token of `n` requests in the competitor's draft-extend graph: the rows `select` names (int64
    /// `[n]`) of the `rows` fp32 logits rows `[rows, vocab]` gathered into `picked` (fp32 `[n, vocab]`), then
    /// `torch.softmax` into `probs` and `torch.max(probs, -1, keepdim=True)` into `p` (fp32 `[n]`) and `index`
    /// (int64 `[n]`). Torch ops on the device's stream, no synchronization; may be captured.
    #[allow(clippy::too_many_arguments)]
    fn draft_top1_rows(&mut self, _logits: DevPtr, _rows: usize, _vocab: usize, _select: DevPtr, _n: usize, _picked: DevPtr, _probs: DevPtr, _p: DevPtr, _index: DevPtr) -> Result<()> {
        Err(crate::Error::new(format!("{}: no draft sampler", self.name())))
    }
    /// While capturing: `begin` routes torch's allocations on the device's stream to the device's private
    /// capture pool (made on first use, kept for the process), `!begin` ends the routing. The torch ops of a
    /// captured graph then keep their memory for every replay.
    fn torch_capture_pool(&mut self, _begin: bool) -> Result<()> {
        Err(crate::Error::new(format!("{}: no torch capture pool", self.name())))
    }
    /// Whether the device runs the draft-extend graph's launches: the Triton prepare and rotation, the torch ops
    /// and the torch capture pool.
    fn draft_graph_kernels(&self) -> bool {
        false
    }
    /// The competitor's Triton draft rotation (see [`RotateLaunch`]). On the device's stream; may be captured.
    fn mtp_rotate(&mut self, _r: &RotateLaunch) -> Result<()> {
        Err(crate::Error::new(format!("{}: no draft rotation", self.name())))
    }
    /// The competitor's Triton draft-extend prepare (see [`FillLaunch`]). On the device's stream.
    fn mtp_fill(&mut self, _f: &FillLaunch) -> Result<()> {
        Err(crate::Error::new(format!("{}: no draft-extend prepare", self.name())))
    }
    /// Makes graph `key` (a decode batch size) the one [`Device::begin_capture`], [`Device::end_capture`] and
    /// [`Device::replay`] act on. Key 1 is the default graph.
    fn select_graph(&mut self, key: usize) -> Result<()> {
        if key == 1 {
            Ok(())
        } else {
            Err(crate::Error::new(format!("{}: one graph only", self.name())))
        }
    }
    /// The copier of the prefix cache's host tier ([`host_tier`]) over the rank's KV pools `regions`
    /// ([`s5::S5Rank::host_regions`]): `ga_pages` full-attention host pages and `swa_units` sliding-window host
    /// units (with the draft heads' pages when `mtp`), pinned now. A device without host-tier copies answers
    /// [`host_tier::CopierError::Unsupported`] and the rank runs the device tier alone;
    /// [`host_tier::CopierError::Pin`] asks for a smaller tier ([`host_tier::pin_host_tier`]).
    fn host_copier(&mut self, _regions: &host_tier::HostRegions, _ga_pages: u32, _swa_units: u32, _mtp: bool) -> std::result::Result<host_tier::AnyCopier, host_tier::CopierError> {
        Err(host_tier::CopierError::Unsupported(format!("{}: no host tier copies", self.name())))
    }
}

/// The sampler's result for one row: the greedy id, the f32 bits of its logprob, and the top 20 of the
/// clamped logprobs as (id, f32 bits), in torch's `topk` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sampled {
    pub id: i64,
    pub chosen_bits: u32,
    pub top: Vec<(i64, u32)>,
}

/// The number of top logprobs the oracle's requests asked for (`top_logprobs_num`).
pub const TOP_LOGPROBS: usize = 20;

/// The MTP verify's logprobs, as the competitor computes them (`compute_spec_logprobs`): the rows `index` (int64
/// `[m]`) of the fp32 logits `[rows, vocab]` at `logits` (after the verify's logit edits), each divided by its
/// temperature (fp32 `temps` `[m]`), log-softmaxed and clamped below at the lowest finite fp32; the logprob of
/// each row's token in `predict` (int32 `[rows]`, the accept step's) into `chosen` (fp32 `[m]`), and the `top`
/// largest into `values` (fp32 `[m, top]`) and `ids` (int64 `[m, top]`), largest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecLogprobs {
    pub logits: DevPtr,
    pub rows: usize,
    pub vocab: usize,
    pub index: DevPtr,
    pub m: usize,
    pub temps: DevPtr,
    pub predict: DevPtr,
    pub top: usize,
    pub chosen: DevPtr,
    pub values: DevPtr,
    pub ids: DevPtr,
}

/// The ATen calls of the sampler shim on one bf16 logits row, in order, with their arguments (the host
/// check holds each against the shim's source and SGLang's sampler).
pub const SAMPLER_OPS: [&str; 6] = [
    "to(dtype=float32)",
    "argmax(dim=-1)",
    "log_softmax(dim=-1)",
    "clamp_(min=finfo(float32).min)",
    "topk(k=20, dim=-1, largest=True, sorted=True)",
    "index(arange(1), next_id)",
];

/// The same ops on a batch of `rows` logits rows (the shim's rows entry): only the gather's arange differs.
pub const SAMPLER_ROWS_OPS: [&str; 6] = [
    "to(dtype=float32)",
    "argmax(dim=-1)",
    "log_softmax(dim=-1)",
    "clamp_(min=finfo(float32).min)",
    "topk(k=20, dim=-1, largest=True, sorted=True)",
    "index(arange(rows), next_id)",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_alignment_caps_at_256() {
        assert_eq!(torch_alignment(0x7f00_0000_0000), 256);
        assert_eq!(torch_alignment(0x1000 + 128), 128);
        assert_eq!(torch_alignment(0x1000 + 2), 2);
        assert_eq!(torch_alignment(0x1001), 1);
    }

    #[test]
    fn s3_adds_the_sliding_window_decode_object() {
        let s3 = Entry::of_stage(Stage::S3);
        assert_eq!(s3.len(), Entry::of_stage(Stage::S2).len() + 1);
        assert!(s3.contains(&Entry::Fa4Fwd(FwdKey::SwaE91f90fd)) && !Entry::of_stage(Stage::S2).contains(&Entry::Fa4Fwd(FwdKey::SwaE91f90fd)));
        assert_eq!(Entry::Fa4Fwd(FwdKey::SwaE91f90fd).role(), "fa4_fwd_e91f90fd");
        assert!(Stage::S3.multi_rank() && Stage::S2.multi_rank() && !Stage::S1.multi_rank());
    }

    #[test]
    fn s2_entries_extend_layer_0_with_distinct_roles() {
        let s2 = Entry::of_stage(Stage::S2);
        let roles: std::collections::BTreeSet<String> = s2.iter().map(|e| e.role()).collect();
        assert_eq!(roles.len(), s2.len());
        assert_eq!(Entry::of_stage(Stage::S1), Entry::all());
        assert!(roles.contains("fa4_fwd_262c3e50") && roles.contains("mxfp8_2t") && roles.contains("custom_all_reduce"));
        assert_eq!(Mxfp8Variant::for_rows(511), Mxfp8Variant::T4);
        assert_eq!(Mxfp8Variant::for_rows(512), Mxfp8Variant::T2);
    }

    #[test]
    fn every_entry_has_a_distinct_role() {
        let roles: std::collections::BTreeSet<String> = Entry::all().into_iter().map(Entry::role).collect();
        assert_eq!(roles.len(), Entry::all().len());
        assert!(roles.contains("fa4_fwd_5b891df4") && roles.contains("fa4_combine_354c4977"));
    }
}
