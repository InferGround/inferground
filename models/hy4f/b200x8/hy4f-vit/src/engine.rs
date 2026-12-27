//! The device forward of the vision tower over `libhy4f_vit.so` (see the crate docs for the
//! kernel of each step).
//!
//! Memory: the weights in one 256-byte-aligned arena ([`crate::weights::device_weight_bytes`]),
//! and a workspace sized once for the largest image ([`Workspace::bytes`]):
//!
//! | buffer | elements | holds |
//! | -- | -- | -- |
//! | x | P x 1536 | the residual stream |
//! | h | P x 1536 | LayerNorm / RMSNorm output, dump scratch |
//! | qkv | P x 6144 | the patches and the position embedding (embedding), packed QKV (attention), GELU output |
//! | attn | P x 2048 | the attention output (16 heads of 128) |
//! | f1 | P x 12288 | fc1 / merger conv1 output in the first half, BF16 1.0 in the second (set once) |
//! | out | tokens x 6144 | the merger output with the newline column |
//!
//! All BF16. Every buffer and every weight starts on a 256-byte boundary, and every offset used
//! below is a multiple of 256 bytes (cuBLASLt's alignment preference).

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use crate::config::{
    softmax_scale, ATTN_PAD, EPS, HEADS, HIDDEN, LAYERS, MAX_MERGED_ROWS, MERGE, MERGER_HIDDEN, MLP, OUT_HIDDEN,
    PATCH_ELEMS, QKV_PAD,
};
use crate::layout::{padding_is_zero, unpad_heads};
use crate::native::{c_array_text, c_text, DeviceInfo, FmhaFuncAttrs, FmhaInfo, FmhaProblem, GemmAlgoInfo, GemmDesc, Lib};
use crate::posemb::PosTable;
use crate::safetensors::VitIndex;
use crate::stages::INTERMEDIATE_BLOCKS;
use crate::weights::{HostBlock, HostOuter};

type Ptr = *mut c_void;

/// BF16 elements to a device pointer offset (never dereferenced on the host).
fn off(p: Ptr, elems: usize) -> Ptr {
    (p as *mut u16).wrapping_add(elems) as Ptr
}

const ALIGN: usize = 256;
// Block MLP (4304) and merger conv1 (4608) have distinct widths; each gets its own
// pre-filled [rows, 2 * width] buffer with BF16 1.0 in the second half.
const ONE_BF16: u16 = 0x3f80;
/// cuBLASLt workspace shared by every plan.
pub const GEMM_WORKSPACE_BYTES: usize = 32 << 20;

fn round_up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// One device allocation, freed on drop.
pub struct DevBuf {
    lib: Arc<Lib>,
    ptr: Ptr,
    bytes: usize,
}

impl DevBuf {
    pub fn alloc(lib: &Arc<Lib>, bytes: usize) -> Result<Self> {
        let mut ptr: Ptr = std::ptr::null_mut();
        // SAFETY: a plain C entry writing one pointer.
        lib.check(unsafe { (lib.rt_malloc)(bytes, &mut ptr) }, &format!("cudaMalloc of {bytes} bytes"))?;
        Ok(Self { lib: lib.clone(), ptr, bytes })
    }
    pub fn ptr(&self) -> Ptr {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        // SAFETY: ptr came from rt_malloc and is freed once.
        unsafe { (self.lib.rt_free)(self.ptr) };
    }
}

/// Sizes of the image-dependent buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacity {
    /// Most patches of one image (P).
    pub patches: usize,
    /// Most merged rows (H / 32) of one image.
    pub merged_rows: usize,
    /// Most output tokens, rows x cols with the newline column.
    pub tokens: usize,
}

impl Capacity {
    /// The bound for every image of at most `patches` patches: merged rows <= min(905, P / 4)
    /// (the patch grid has at least 2 columns) and tokens = P / 4 + merged rows.
    pub fn for_patches(patches: usize) -> Self {
        let merged_rows = MAX_MERGED_ROWS.min(patches / 4).max(1);
        Self { patches, merged_rows, tokens: patches / 4 + merged_rows }
    }
}

/// The workspace buffers.
pub struct Workspace {
    pub cap: Capacity,
    x: DevBuf,
    h: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    f1: DevBuf,
    merger_f1: DevBuf,
    out: DevBuf,
    /// int32: cu_seqlens {0, P} then seq_lens {P}.
    cu: DevBuf,
    /// The newline vector repeated for every merged row.
    newline_rep: DevBuf,
    gemm_ws: DevBuf,
}

impl Workspace {
    /// Bytes of each buffer for a capacity, in the order of the table in the module docs (plus
    /// the sequence lengths, the newline rows and the cuBLASLt workspace).
    pub fn sizes(cap: Capacity) -> Vec<(&'static str, usize)> {
        let p = cap.patches;
        vec![
            ("x", round_up(2 * p * HIDDEN)),
            ("h", round_up(2 * p * HIDDEN)),
            ("qkv", round_up(2 * p * QKV_PAD)),
            ("attn", round_up(2 * p * ATTN_PAD)),
            ("f1", round_up(2 * p * 2 * MLP)),
            ("merger_f1", round_up(2 * (p / (MERGE * MERGE)).max(1) * 2 * MERGER_HIDDEN)),
            ("out", round_up(2 * cap.tokens * OUT_HIDDEN)),
            ("cu", ALIGN),
            ("newline_rep", round_up(2 * cap.merged_rows * OUT_HIDDEN)),
            ("gemm_workspace", GEMM_WORKSPACE_BYTES),
        ]
    }

    pub fn bytes(cap: Capacity) -> usize {
        Self::sizes(cap).iter().map(|(_, b)| b).sum()
    }
}

struct DevBlock {
    ln1_w: Ptr,
    ln1_b: Ptr,
    wqkv: Ptr,
    bqkv: Ptr,
    wo: Ptr,
    bo: Ptr,
    ln2_w: Ptr,
    ln2_b: Ptr,
    w1: Ptr,
    b1: Ptr,
    w2: Ptr,
    b2: Ptr,
}

struct DevOuter {
    patch_w: Ptr,
    patch_b: Ptr,
    norm_w: Ptr,
    c1_w: Ptr,
    c1_b: Ptr,
    c2_w: Ptr,
    c2_b: Ptr,
}

/// Receives the dumped stages (BF16 bits, row-major `rows x cols`).
pub trait StageSink {
    fn wants(&self, stage: &str) -> bool;
    fn put(&mut self, stage: &str, rows: usize, cols: usize, data: Vec<u16>) -> Result<()>;
}

/// Dumps nothing.
pub struct NoSink;

/// A block's view of the sink: its intermediates only when `keep`, its output always.
struct BlockSink<'a> {
    inner: &'a mut dyn StageSink,
    keep: bool,
    out: String,
}

impl StageSink for BlockSink<'_> {
    fn wants(&self, stage: &str) -> bool {
        (self.keep || stage == self.out) && self.inner.wants(stage)
    }
    fn put(&mut self, stage: &str, rows: usize, cols: usize, data: Vec<u16>) -> Result<()> {
        self.inner.put(stage, rows, cols, data)
    }
}

impl StageSink for NoSink {
    fn wants(&self, _: &str) -> bool {
        false
    }
    fn put(&mut self, _: &str, _: usize, _: usize, _: Vec<u16>) -> Result<()> {
        Ok(())
    }
}

/// The patch grid of one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub gh: usize,
    pub gw: usize,
}

impl Grid {
    pub fn patches(&self) -> usize {
        self.gh * self.gw
    }
    pub fn merged_rows(&self) -> usize {
        self.gh / MERGE
    }
    pub fn merged_cols(&self) -> usize {
        self.gw / MERGE
    }
    /// Output tokens: rows x (cols + 1).
    pub fn tokens(&self) -> usize {
        self.merged_rows() * (self.merged_cols() + 1)
    }
}

/// What the engine ran (for run logs).
#[derive(Debug, Default, Clone)]
pub struct RunLog {
    /// Every cuBLASLt plan created: use, descriptor, chosen algorithm.
    pub gemm: Vec<(String, GemmDesc, GemmAlgoInfo)>,
    /// Padded attention columns found non-zero in the dumps (expected 0).
    pub padding_violations: usize,
    /// Rows checked for that.
    pub padding_rows_checked: usize,
}

/// The vision tower on one device.
pub struct VitEngine {
    lib: Arc<Lib>,
    pub info: DeviceInfo,
    stream: Ptr,
    gemm: Ptr,
    fmha: Ptr,
    blocks: Vec<DevBlock>,
    outer: DevOuter,
    pos: PosTable,
    ws: Workspace,
    plans: HashMap<GemmDesc, Ptr>,
    pub log: RunLog,
    uploaded: Option<Grid>,
    /// Allocations of this engine: (what, bytes).
    pub allocations: Vec<(String, usize)>,
    /// cudaMemGetInfo total - free right after the context was created, before any allocation.
    pub baseline_used: usize,
    _arena: DevBuf,
}

/// A plain (unbatched) GEMM: `(rows, n, k)` and the row strides `(ldx, ldw, ldd)` (ldc = ldd).
fn gemm_desc((rows, n, k): (usize, usize, usize), (ldx, ldw, ldd): (usize, usize, usize), beta_one: bool, bias: bool) -> GemmDesc {
    GemmDesc {
        rows: rows as i32,
        n: n as i32,
        cols_k: k as i32,
        batch: 1,
        ldx: ldx as i64,
        ldw: ldw as i64,
        ldc: ldd as i64,
        ldd: ldd as i64,
        beta_one: beta_one as i32,
        bias: bias as i32,
        ..GemmDesc::default()
    }
}

impl VitEngine {
    /// Sets the device, uploads the weights in device layout, allocates the workspace for `cap`
    /// and loads the attention cubin (its sha256 must be the kernel's pinned one).
    pub fn load(lib: Arc<Lib>, device: i32, index: &VitIndex, cubin: &[u8], cap: Capacity) -> Result<Self> {
        ensure!(cap.patches >= 4 && cap.patches <= crate::config::MAX_PATCHES, "capacity of {} patches", cap.patches);
        let mut info = DeviceInfo::default();
        // SAFETY: C entry writing the struct.
        lib.check(unsafe { (lib.rt_init)(device, &mut info) }, &format!("selecting CUDA device {device}"))?;
        ensure!(info.cc_major == 10 && info.cc_minor == 0, "device {device} is sm_{}{}, the kernels are sm_100a", info.cc_major, info.cc_minor);
        // Device memory in use with the context alone, before this engine allocates anything.
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: C entry writing two numbers.
        lib.check(unsafe { (lib.rt_mem_info)(&mut free, &mut total) }, "cudaMemGetInfo")?;
        let baseline_used = total - free;
        let mut stream: Ptr = std::ptr::null_mut();
        // SAFETY: as above.
        lib.check(unsafe { (lib.rt_stream_create)(&mut stream) }, "cudaStreamCreate")?;

        let mut fi = FmhaInfo { kernel: std::ptr::null(), cubin_sha256: std::ptr::null(), shared_bytes: 0, threads: 0, step_q: 0, params_bytes: 0 };
        // SAFETY: C entry writing static strings and numbers.
        unsafe { (lib.fmha_describe)(&mut fi) };
        let want_sha = c_text(fi.cubin_sha256);
        let got_sha = sha256_hex(cubin);
        ensure!(got_sha == want_sha, "the attention cubin has sha256 {got_sha}, the library drives {want_sha}");
        let mut fmha: Ptr = std::ptr::null_mut();
        // SAFETY: cubin outlives the call (the driver copies the image).
        let rc = unsafe { (lib.fmha_open)(cubin.as_ptr() as *const c_void, cubin.len(), device, &mut fmha) };
        lib.check_raw(rc, &format!("loading {}", c_text(fi.kernel)))?;

        let mut allocations = Vec::new();
        let tensors = LAYERS * 12 + 7;
        let arena_bytes = crate::weights::device_weight_bytes() + ALIGN * tensors;
        let arena = DevBuf::alloc(&lib, arena_bytes)?;
        allocations.push(("weights".to_owned(), arena_bytes));
        let mut used = 0usize;
        let mut put = |bytes: &[u8]| -> Result<Ptr> {
            ensure!(used + bytes.len() <= arena_bytes, "weight arena overflow");
            let dst = (arena.ptr() as *mut u8).wrapping_add(used) as Ptr;
            // SAFETY: dst lies inside the arena, the host slice is valid for the copy.
            lib.check(unsafe { (lib.rt_h2d)(dst, bytes.as_ptr() as *const c_void, bytes.len(), stream) }, "weight upload")?;
            used += round_up(bytes.len());
            Ok(dst)
        };
        let b16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let b32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let mut blocks = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let hb = HostBlock::load(index, layer)?;
            blocks.push(DevBlock {
                ln1_w: put(&b32(&hb.ln1_w))?,
                ln1_b: put(&b32(&hb.ln1_b))?,
                wqkv: put(&b16(&hb.wqkv))?,
                bqkv: put(&b16(&hb.bqkv))?,
                wo: put(&b16(&hb.wo))?,
                bo: put(&b16(&hb.bo))?,
                ln2_w: put(&b32(&hb.ln2_w))?,
                ln2_b: put(&b32(&hb.ln2_b))?,
                w1: put(&b16(&hb.w1))?,
                b1: put(&b16(&hb.b1))?,
                w2: put(&b16(&hb.w2))?,
                b2: put(&b16(&hb.b2))?,
            });
        }
        let ho = HostOuter::load(index)?;
        let outer = DevOuter {
            patch_w: put(&b16(&ho.patch_w))?,
            patch_b: put(&b16(&ho.patch_b))?,
            norm_w: put(&b16(&ho.norm_w))?,
            c1_w: put(&b16(&ho.c1_w))?,
            c1_b: put(&b16(&ho.c1_b))?,
            c2_w: put(&b16(&ho.c2_w))?,
            c2_b: put(&b16(&ho.c2_b))?,
        };
        let pos = PosTable::new(&ho.pos_table, 4);

        let sizes = Workspace::sizes(cap);
        let mut bufs = Vec::new();
        for (what, bytes) in &sizes {
            bufs.push(DevBuf::alloc(&lib, *bytes)?);
            allocations.push(((*what).to_owned(), *bytes));
        }
        let mut it = bufs.into_iter();
        let mut next = || it.next().context("workspace buffers");
        let ws = Workspace {
            cap,
            x: next()?,
            h: next()?,
            qkv: next()?,
            attn: next()?,
            f1: next()?,
            merger_f1: next()?,
            out: next()?,
            cu: next()?,
            newline_rep: next()?,
            gemm_ws: next()?,
        };
        // The second half of every f1 / merger_f1 row is BF16 1.0 for the lifetime of the
        // workspace (gelu_and_mul then gives gelu(x) * 1.0, exact).
        // SAFETY: inside f1: P rows of 2 * MLP elements, the last MLP of each.
        lib.check(
            unsafe { (lib.rt_memset_d16_2d)(off(ws.f1.ptr(), MLP), 2 * 2 * MLP, ONE_BF16, MLP, cap.patches, stream) },
            "filling the block GELU multiplier with 1.0",
        )?;
        let max_merged = (cap.patches / (MERGE * MERGE)).max(1);
        // SAFETY: inside merger_f1: max_merged rows of 2 * MERGER_HIDDEN elements, the last MERGER_HIDDEN of each.
        lib.check(
            unsafe {
                (lib.rt_memset_d16_2d)(
                    off(ws.merger_f1.ptr(), MERGER_HIDDEN),
                    2 * 2 * MERGER_HIDDEN,
                    ONE_BF16,
                    MERGER_HIDDEN,
                    max_merged,
                    stream,
                )
            },
            "filling the merger GELU multiplier with 1.0",
        )?;
        let rep: Vec<u8> = (0..cap.merged_rows).flat_map(|_| ho.newline.iter().flat_map(|x| x.to_le_bytes())).collect();
        // SAFETY: rep has exactly the newline_rep allocation's used size.
        lib.check(unsafe { (lib.rt_h2d)(ws.newline_rep.ptr(), rep.as_ptr() as *const c_void, rep.len(), stream) }, "newline rows")?;
        let mut gemm: Ptr = std::ptr::null_mut();
        // SAFETY: the workspace outlives the handle (both owned by the engine).
        lib.check(unsafe { (lib.gemm_open)(ws.gemm_ws.ptr(), ws.gemm_ws.bytes(), &mut gemm) }, "cublasLtCreate")?;
        // SAFETY: stream is live.
        lib.check(unsafe { (lib.rt_stream_sync)(stream) }, "weight upload")?;
        Ok(Self {
            lib,
            info,
            stream,
            gemm,
            fmha,
            blocks,
            outer,
            pos,
            ws,
            plans: HashMap::new(),
            log: RunLog::default(),
            uploaded: None,
            allocations,
            baseline_used,
            _arena: arena,
        })
    }

    pub fn lib(&self) -> &Arc<Lib> {
        &self.lib
    }

    pub fn pos_table(&self) -> &PosTable {
        &self.pos
    }

    /// Free and total device bytes now (cudaMemGetInfo).
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: C entry writing two numbers.
        self.lib.check(unsafe { (self.lib.rt_mem_info)(&mut free, &mut total) }, "cudaMemGetInfo")?;
        Ok((free, total))
    }

    fn sync(&self, what: &str) -> Result<()> {
        // SAFETY: stream is live.
        self.lib.check(unsafe { (self.lib.rt_stream_sync)(self.stream) }, what)?;
        // SAFETY: plain C entry.
        self.lib.check(unsafe { (self.lib.rt_last_error)() }, what)
    }

    fn h2d(&self, dst: Ptr, data: &[u16]) -> Result<()> {
        // SAFETY: callers pass a destination inside a workspace buffer sized for the data.
        self.lib.check(unsafe { (self.lib.rt_h2d)(dst, data.as_ptr() as *const c_void, 2 * data.len(), self.stream) }, "upload")
    }

    /// Reads rows x cols BF16 values with `pitch` elements per device row.
    fn fetch(&self, src: Ptr, rows: usize, cols: usize, pitch: usize) -> Result<Vec<u16>> {
        let mut host = vec![0u16; rows * cols];
        let rc = if pitch == cols {
            // SAFETY: host holds rows * cols values; src is inside a device buffer.
            unsafe { (self.lib.rt_d2h)(host.as_mut_ptr() as Ptr, src, 2 * rows * cols, self.stream) }
        } else {
            // SAFETY: as above, with the device pitch.
            unsafe { (self.lib.rt_d2h_2d)(host.as_mut_ptr() as Ptr, 2 * cols, src, 2 * pitch, 2 * cols, rows, self.stream) }
        };
        self.lib.check(rc, "download")?;
        // SAFETY: plain C entry.
        self.lib.check(unsafe { (self.lib.rt_last_error)() }, "download")?;
        Ok(host)
    }

    fn dump(&self, sink: &mut dyn StageSink, stage: &str, src: Ptr, rows: usize, cols: usize, pitch: usize) -> Result<()> {
        if sink.wants(stage) {
            let data = self.fetch(src, rows, cols, pitch)?;
            sink.put(stage, rows, cols, data)?;
        }
        Ok(())
    }

    /// Dumps the unpadded heads (column h * 96 + d) of rows with `stride` elements, checking that
    /// the padded columns are zero.
    fn dump_heads(&mut self, sink: &mut dyn StageSink, stage: &str, src: Ptr, rows: usize, stride: usize, offset: usize) -> Result<()> {
        if sink.wants(stage) {
            let raw = self.fetch(off(src, offset), rows, ATTN_PAD, stride)?;
            self.log.padding_rows_checked += rows;
            if !padding_is_zero(&raw, rows, ATTN_PAD, 0) {
                self.log.padding_violations += 1;
            }
            sink.put(stage, rows, HIDDEN, unpad_heads(&raw, rows, ATTN_PAD, 0))?;
        }
        Ok(())
    }

    fn plan(&mut self, what: &str, d: GemmDesc, bias: Ptr) -> Result<Ptr> {
        if let Some(p) = self.plans.get(&d) {
            return Ok(*p);
        }
        let mut plan: Ptr = std::ptr::null_mut();
        let mut info = GemmAlgoInfo::default();
        // SAFETY: C entry; bias is a 256-aligned device pointer of the arena (or null).
        let rc = unsafe { (self.lib.gemm_plan_create)(self.gemm, &d, bias, &mut plan, &mut info) };
        if rc != 0 {
            bail!("cuBLASLt plan for {what} {d:?}: code {rc}");
        }
        self.plans.insert(d, plan);
        self.log.gemm.push((what.to_owned(), d, info));
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, what: &str, d: GemmDesc, x: Ptr, w: Ptr, c: Ptr, out: Ptr, bias: Ptr) -> Result<()> {
        let plan = self.plan(what, d, bias)?;
        // SAFETY: all pointers are device buffers sized for the descriptor.
        let rc = unsafe { (self.lib.gemm_run)(self.gemm, plan, x, w, c, out, bias, self.stream) };
        if rc != 0 {
            bail!("cuBLASLt {what}: code {rc}");
        }
        Ok(())
    }

    fn layernorm(&self, input: Ptr, gamma: Ptr, beta: Ptr, output: Ptr, rows: usize) -> Result<()> {
        // SAFETY: device buffers of rows x 1536 BF16 and 1536 F32 parameters.
        let rc = unsafe {
            (self.lib.layernorm)(input, gamma as *const f32, beta as *const f32, output, rows as u32, HIDDEN as u32, HIDDEN as i64, HIDDEN as i64, EPS, self.stream)
        };
        self.lib.check(rc, "FlashInfer layernorm")
    }

    fn gelu(&self, output: Ptr, input: Ptr, rows: usize, width: usize) -> Result<()> {
        // SAFETY: input rows x (2 * width), output rows x width, both device buffers.
        let rc = unsafe { (self.lib.gelu_and_mul)(output, input, rows as i64, width as i32, self.info.sm_count, 0, self.stream) };
        self.lib.check(rc, "FlashInfer gelu_and_mul")
    }

    /// Uploads one image: its patches [P, 768] (BF16 bits) and the position embedding of its
    /// grid (computed on the host and cached).
    pub fn upload(&mut self, patches: &[u16], grid: Grid) -> Result<()> {
        let p = grid.patches();
        ensure!(grid.gh >= MERGE && grid.gw >= MERGE && grid.gh.is_multiple_of(MERGE) && grid.gw.is_multiple_of(MERGE), "grid {}x{} is not a positive multiple of 2", grid.gh, grid.gw);
        ensure!(p <= self.ws.cap.patches && grid.merged_rows() <= self.ws.cap.merged_rows && grid.tokens() <= self.ws.cap.tokens, "grid {}x{} exceeds the workspace capacity {:?}", grid.gh, grid.gw, self.ws.cap);
        ensure!(patches.len() == p * PATCH_ELEMS, "{} patch values for a {}x{} grid", patches.len(), grid.gh, grid.gw);
        let pos = self.pos.grid_bf16(grid.gh, grid.gw);
        self.h2d(self.ws.qkv.ptr(), patches)?;
        self.h2d(off(self.ws.qkv.ptr(), p * PATCH_ELEMS), &pos)?;
        let cu: [i32; 3] = [0, p as i32, p as i32];
        // SAFETY: 12 bytes into the 256-byte cu buffer.
        self.lib.check(unsafe { (self.lib.rt_h2d)(self.ws.cu.ptr(), cu.as_ptr() as *const c_void, 12, self.stream) }, "sequence lengths")?;
        self.uploaded = Some(grid);
        Ok(())
    }

    /// The full forward of the uploaded image (dumps to `sink`); the merger output stays in the
    /// workspace ([`Self::output`]).
    pub fn run(&mut self, sink: &mut dyn StageSink) -> Result<Grid> {
        let grid = self.enqueue(sink)?;
        self.sync("vision tower forward")?;
        Ok(grid)
    }

    /// The forward's device work, enqueued on the stream without waiting for it.
    fn enqueue(&mut self, sink: &mut dyn StageSink) -> Result<Grid> {
        let grid = self.uploaded.take().context("run without an uploaded image")?;
        self.embed(grid, sink)?;
        for layer in 0..LAYERS {
            self.block(layer, grid.patches(), sink)?;
        }
        self.merger(grid, sink)?;
        Ok(grid)
    }

    /// [`Self::upload`] then [`Self::run`].
    pub fn encode(&mut self, patches: &[u16], grid: Grid, sink: &mut dyn StageSink) -> Result<Grid> {
        self.upload(patches, grid)?;
        self.run(sink)
    }

    /// The merger output of the last run: device pointer and [tokens, 6144].
    pub fn output(&self, grid: Grid) -> (Ptr, usize, usize) {
        (self.ws.out.ptr(), grid.tokens(), OUT_HIDDEN)
    }

    pub fn read_output(&self, grid: Grid) -> Result<Vec<u16>> {
        self.fetch(self.ws.out.ptr(), grid.tokens(), OUT_HIDDEN, OUT_HIDDEN)
    }

    fn embed(&mut self, grid: Grid, sink: &mut dyn StageSink) -> Result<()> {
        let p = grid.patches();
        let patches = self.ws.qkv.ptr();
        let pos = off(patches, p * PATCH_ELEMS);
        let (x, h) = (self.ws.x.ptr(), self.ws.h.ptr());
        let (w, b) = (self.outer.patch_w, self.outer.patch_b);
        self.dump(sink, "embed.pos_bf16", pos, p, HIDDEN, HIDDEN)?;
        if sink.wants("embed.patch") {
            self.gemm("patch_embed_dump", gemm_desc((p, HIDDEN, PATCH_ELEMS), (PATCH_ELEMS, PATCH_ELEMS, HIDDEN), false, true), patches, w, std::ptr::null_mut(), h, b)?;
            self.dump(sink, "embed.patch", h, p, HIDDEN, HIDDEN)?;
        }
        // x = patches W^T + bias + position (one epilogue, one rounding).
        self.gemm("patch_embed", gemm_desc((p, HIDDEN, PATCH_ELEMS), (PATCH_ELEMS, PATCH_ELEMS, HIDDEN), true, true), patches, w, pos, x, b)?;
        self.dump(sink, "embed.out", x, p, HIDDEN, HIDDEN)
    }

    fn block(&mut self, layer: usize, p: usize, sink: &mut dyn StageSink) -> Result<()> {
        let tag = |s: &str| format!("block.{layer:02}.{s}");
        // Intermediates only for the blocks the oracle keeps; every block's output.
        let s = &mut BlockSink { inner: sink, keep: INTERMEDIATE_BLOCKS.contains(&layer), out: tag("out") };
        let (x, h, qkv, attn, f1) = (self.ws.x.ptr(), self.ws.h.ptr(), self.ws.qkv.ptr(), self.ws.attn.ptr(), self.ws.f1.ptr());
        let b = &self.blocks[layer];
        let (ln1_w, ln1_b, wqkv, bqkv, wo, bo) = (b.ln1_w, b.ln1_b, b.wqkv, b.bqkv, b.wo, b.bo);
        let (ln2_w, ln2_b, w1, b1, w2, b2) = (b.ln2_w, b.ln2_b, b.w1, b.b1, b.w2, b.b2);

        self.layernorm(x, ln1_w, ln1_b, h, p)?;
        self.dump(s, &tag("ln1"), h, p, HIDDEN, HIDDEN)?;
        self.gemm("qkv", gemm_desc((p, QKV_PAD, HIDDEN), (HIDDEN, HIDDEN, QKV_PAD), false, true), h, wqkv, std::ptr::null_mut(), qkv, bqkv)?;
        for (i, part) in ["q", "k", "v"].into_iter().enumerate() {
            self.dump_heads(s, &tag(part), qkv, p, QKV_PAD, i * ATTN_PAD)?;
        }
        self.attention(p)?;
        self.dump_heads(s, &tag("attn"), attn, p, ATTN_PAD, 0)?;
        if s.wants(&tag("o_proj")) {
            self.gemm("o_proj_dump", gemm_desc((p, HIDDEN, ATTN_PAD), (ATTN_PAD, ATTN_PAD, HIDDEN), false, true), attn, wo, std::ptr::null_mut(), h, bo)?;
            self.dump(s, &tag("o_proj"), h, p, HIDDEN, HIDDEN)?;
        }
        // x = attn Wo^T + bias + x, in place.
        self.gemm("o_proj_residual", gemm_desc((p, HIDDEN, ATTN_PAD), (ATTN_PAD, ATTN_PAD, HIDDEN), true, true), attn, wo, x, x, bo)?;
        self.dump(s, &tag("resid1"), x, p, HIDDEN, HIDDEN)?;
        self.layernorm(x, ln2_w, ln2_b, h, p)?;
        self.dump(s, &tag("ln2"), h, p, HIDDEN, HIDDEN)?;
        self.gemm("fc1", gemm_desc((p, MLP, HIDDEN), (HIDDEN, HIDDEN, 2 * MLP), false, true), h, w1, std::ptr::null_mut(), f1, b1)?;
        self.dump(s, &tag("fc1"), f1, p, MLP, 2 * MLP)?;
        let g = qkv;
        self.gelu(g, f1, p, MLP)?;
        self.dump(s, &tag("gelu"), g, p, MLP, MLP)?;
        if s.wants(&tag("fc2")) {
            self.gemm("fc2_dump", gemm_desc((p, HIDDEN, MLP), (MLP, MLP, HIDDEN), false, true), g, w2, std::ptr::null_mut(), h, b2)?;
            self.dump(s, &tag("fc2"), h, p, HIDDEN, HIDDEN)?;
        }
        // x = g W2^T + bias + x, in place.
        self.gemm("fc2_residual", gemm_desc((p, HIDDEN, MLP), (MLP, MLP, HIDDEN), true, true), g, w2, x, x, b2)?;
        self.dump(s, &tag("out"), x, p, HIDDEN, HIDDEN)
    }

    fn attention(&mut self, p: usize) -> Result<()> {
        let cu = self.ws.cu.ptr() as *const i32;
        let problem = FmhaProblem {
            qkv: self.ws.qkv.ptr(),
            o: self.ws.attn.ptr(),
            cu_seqlens_q: cu,
            cu_seqlens_kv: cu,
            seq_lens_kv: cu.wrapping_add(2),
            batch: 1,
            max_seq_len: p as i32,
            sum_seq_len: p as i32,
            heads_q: HEADS as i32,
            heads_kv: HEADS as i32,
            softmax_scale: softmax_scale(),
            sm_count: self.info.sm_count,
            enable_pdl: 0,
            scratch: std::ptr::null_mut(),
        };
        // SAFETY: the problem's buffers are workspace buffers sized for p tokens.
        let rc = unsafe { (self.lib.fmha_run)(self.fmha, &problem, self.stream) };
        self.lib.check_raw(rc, "trtllm-gen context attention")
    }

    fn merger(&mut self, grid: Grid, sink: &mut dyn StageSink) -> Result<()> {
        let p = grid.patches();
        let (rows, cols0) = (grid.merged_rows(), grid.merged_cols());
        let merged = rows * cols0;
        let (x, h, f1, g, out) = (self.ws.x.ptr(), self.ws.h.ptr(), self.ws.merger_f1.ptr(), self.ws.qkv.ptr(), self.ws.out.ptr());
        let (norm_w, c1_w, c1_b, c2_w, c2_b) = (self.outer.norm_w, self.outer.c1_w, self.outer.c1_b, self.outer.c2_w, self.outer.c2_b);
        // SAFETY: device buffers of p x HIDDEN.
        let rc = unsafe { (self.lib.rmsnorm)(x, norm_w, h, p as u32, HIDDEN as u32, HIDDEN as u32, HIDDEN as u32, EPS, 0, self.stream) };
        self.lib.check(rc, "FlashInfer rmsnorm")?;
        self.dump(sink, "merger.rmsnorm", h, p, HIDDEN, HIDDEN)?;
        // 2x2 conv: the input of merged token (i, j) is, for each ky, the 2 x HIDDEN contiguous
        // values of patches (2i + ky, 2j) and (2i + ky, 2j + 1): a GEMM per ky, batched over i
        // (row stride 2*HIDDEN inside a batch, 2 patch rows between batches), against the weight's
        // (ky, kx, c) columns [ky * 2*HIDDEN, (ky + 1) * 2*HIDDEN). The second adds onto the first.
        let half = MERGE * HIDDEN;
        let conv1 = |beta_one: bool, bias: bool| GemmDesc {
            rows: cols0 as i32,
            n: MERGER_HIDDEN as i32,
            cols_k: half as i32,
            batch: rows as i32,
            ldx: half as i64,
            ldw: (MERGE * half) as i64,
            ldc: (2 * MERGER_HIDDEN) as i64,
            ldd: (2 * MERGER_HIDDEN) as i64,
            stride_x: (MERGE * grid.gw * HIDDEN) as i64,
            stride_w: 0,
            stride_c: (cols0 * 2 * MERGER_HIDDEN) as i64,
            stride_d: (cols0 * 2 * MERGER_HIDDEN) as i64,
            beta_one: beta_one as i32,
            bias: bias as i32,
        };
        self.gemm("merger_conv1_ky0", conv1(false, true), h, c1_w, std::ptr::null_mut(), f1, c1_b)?;
        self.gemm("merger_conv1_ky1", conv1(true, false), off(h, grid.gw * HIDDEN), off(c1_w, half), f1, f1, std::ptr::null_mut())?;
        self.dump(sink, "merger.conv1", f1, merged, MERGER_HIDDEN, 2 * MERGER_HIDDEN)?;
        self.gelu(g, f1, merged, MERGER_HIDDEN)?;
        self.dump(sink, "merger.gelu", g, merged, MERGER_HIDDEN, MERGER_HIDDEN)?;
        // 1x1 conv batched over merged rows into rows of cols0 + 1 tokens, the last left free.
        let conv2 = GemmDesc {
            rows: cols0 as i32,
            n: OUT_HIDDEN as i32,
            cols_k: MERGER_HIDDEN as i32,
            batch: rows as i32,
            ldx: MERGER_HIDDEN as i64,
            ldw: MERGER_HIDDEN as i64,
            ldc: OUT_HIDDEN as i64,
            ldd: OUT_HIDDEN as i64,
            stride_x: (cols0 * MERGER_HIDDEN) as i64,
            stride_w: 0,
            stride_c: ((cols0 + 1) * OUT_HIDDEN) as i64,
            stride_d: ((cols0 + 1) * OUT_HIDDEN) as i64,
            beta_one: 0,
            bias: 1,
        };
        self.gemm("merger_conv2", conv2, g, c2_w, std::ptr::null_mut(), out, c2_b)?;
        if sink.wants("merger.conv2") {
            let d = self.fetch(out, rows, cols0 * OUT_HIDDEN, (cols0 + 1) * OUT_HIDDEN)?;
            sink.put("merger.conv2", merged, OUT_HIDDEN, d)?;
        }
        // The newline column: one 2D copy of the repeated newline rows into the free slots.
        // SAFETY: rows slots of 6144 values inside out; newline_rep holds >= rows copies.
        let rc = unsafe {
            (self.lib.rt_d2d_2d)(
                off(out, cols0 * OUT_HIDDEN),
                2 * (cols0 + 1) * OUT_HIDDEN,
                self.ws.newline_rep.ptr(),
                2 * OUT_HIDDEN,
                2 * OUT_HIDDEN,
                rows,
                self.stream,
            )
        };
        self.lib.check(rc, "newline column copy")?;
        self.dump(sink, "merger.out", out, grid.tokens(), OUT_HIDDEN, OUT_HIDDEN)
    }

    /// Arm K: one block alone, from a given input [p, 1536] (BF16 bits).
    pub fn run_block_from(&mut self, layer: usize, input: &[u16], p: usize, sink: &mut dyn StageSink) -> Result<()> {
        ensure!(layer < LAYERS && p >= 1 && p <= self.ws.cap.patches && input.len() == p * HIDDEN, "block input of {} values for {p} rows", input.len());
        let cu: [i32; 3] = [0, p as i32, p as i32];
        // SAFETY: 12 bytes into the cu buffer.
        self.lib.check(unsafe { (self.lib.rt_h2d)(self.ws.cu.ptr(), cu.as_ptr() as *const c_void, 12, self.stream) }, "sequence lengths")?;
        self.h2d(self.ws.x.ptr(), input)?;
        self.block(layer, p, sink)?;
        self.sync("block")
    }

    /// Arm K: the merger alone, from a given tower output [gh * gw, 1536].
    pub fn run_merger_from(&mut self, input: &[u16], grid: Grid, sink: &mut dyn StageSink) -> Result<()> {
        ensure!(grid.patches() <= self.ws.cap.patches && grid.tokens() <= self.ws.cap.tokens && grid.merged_rows() <= self.ws.cap.merged_rows, "grid exceeds the capacity");
        ensure!(input.len() == grid.patches() * HIDDEN, "merger input of {} values", input.len());
        self.h2d(self.ws.x.ptr(), input)?;
        self.merger(grid, sink)?;
        self.sync("merger")
    }

    /// Arm K: the blocks' LayerNorm kernel (FlashInfer's) on rows of 1536 with block `layer`'s
    /// input_layernorm weight and bias (F32, as the forward uses them) and the config's eps.
    pub fn layernorm_unit(&mut self, input: &[u16], layer: usize) -> Result<Vec<u16>> {
        ensure!(!input.is_empty() && input.len().is_multiple_of(HIDDEN), "LayerNorm input of {} values", input.len());
        ensure!(layer < LAYERS, "no block {layer}");
        let rows = input.len() / HIDDEN;
        ensure!(rows <= self.ws.cap.patches, "{rows} rows exceed the capacity");
        let (gamma, beta) = (self.blocks[layer].ln1_w, self.blocks[layer].ln1_b);
        self.h2d(self.ws.x.ptr(), input)?;
        self.layernorm(self.ws.x.ptr(), gamma, beta, self.ws.h.ptr(), rows)?;
        self.sync("LayerNorm unit")?;
        self.fetch(self.ws.h.ptr(), rows, HIDDEN, HIDDEN)
    }

    /// Device time of `runs` forwards of one image, each timed with CUDA events around the
    /// device work only (the upload of patches and positions precedes each start event).
    pub fn time_forwards(&mut self, patches: &[u16], grid: Grid, runs: usize) -> Result<Vec<f32>> {
        let mut start: Ptr = std::ptr::null_mut();
        let mut end: Ptr = std::ptr::null_mut();
        // SAFETY: C entries creating two events.
        self.lib.check(unsafe { (self.lib.rt_event_create)(&mut start) }, "cudaEventCreate")?;
        self.lib.check(unsafe { (self.lib.rt_event_create)(&mut end) }, "cudaEventCreate")?;
        let mut out = Vec::with_capacity(runs);
        let mut result = Ok(());
        for _ in 0..runs {
            if let Err(e) = (|| -> Result<()> {
                self.upload(patches, grid)?;
                self.sync("upload")?;
                // SAFETY: events and stream are live.
                self.lib.check(unsafe { (self.lib.rt_event_record)(start, self.stream) }, "cudaEventRecord")?;
                self.enqueue(&mut NoSink)?;
                self.lib.check(unsafe { (self.lib.rt_event_record)(end, self.stream) }, "cudaEventRecord")?;
                self.lib.check(unsafe { (self.lib.rt_event_sync)(end) }, "cudaEventSynchronize")?;
                self.sync("timed forward")?;
                let mut ms = 0f32;
                self.lib.check(unsafe { (self.lib.rt_event_elapsed)(&mut ms, start, end) }, "cudaEventElapsedTime")?;
                out.push(ms);
                Ok(())
            })() {
                result = Err(e);
                break;
            }
        }
        // SAFETY: the events are destroyed once.
        unsafe {
            (self.lib.rt_event_destroy)(start);
            (self.lib.rt_event_destroy)(end);
        }
        result.map(|_| out)
    }

    /// What the run logs record about the loaded kernels and libraries.
    pub fn describe(&self) -> Value {
        let mut fi = FmhaInfo { kernel: std::ptr::null(), cubin_sha256: std::ptr::null(), shared_bytes: 0, threads: 0, step_q: 0, params_bytes: 0 };
        let mut fa = FmhaFuncAttrs::default();
        // SAFETY: C entries writing plain values.
        unsafe { (self.lib.fmha_describe)(&mut fi) };
        let qrc = unsafe { (self.lib.fmha_query)(self.fmha, &mut fa) };
        let (mut lt, mut lt_cudart) = (0u64, 0u64);
        // SAFETY: as above.
        unsafe { (self.lib.gemm_versions)(&mut lt, &mut lt_cudart) };
        let gemm: Vec<Value> = self
            .log
            .gemm
            .iter()
            .map(|(what, d, a)| {
                json!({
                    "use": what,
                    "shape": {"rows": d.rows, "n": d.n, "k": d.cols_k, "batch": d.batch, "ldx": d.ldx, "ldw": d.ldw, "ldd": d.ldd,
                              "stride_x": d.stride_x, "stride_d": d.stride_d, "beta_one": d.beta_one, "bias": d.bias},
                    "algo": {"id": a.algo_id, "tile": a.tile_id, "splitk": a.splitk_num, "reduction_scheme": a.reduction_scheme,
                             "cta_swizzling": a.cta_swizzling, "custom_option": a.custom_option, "stages": a.stages_id,
                             "inner_shape": a.inner_shape_id, "cluster_shape": a.cluster_shape_id,
                             "heuristic_results": a.heuristic_results, "workspace_bytes": a.workspace_bytes, "waves": a.waves_count},
                })
            })
            .collect();
        json!({
            "device": {
                "index": self.info.device, "name": c_array_text(&self.info.name), "pci_bus_id": c_array_text(&self.info.pci_bus_id),
                "sm_count": self.info.sm_count, "cc": format!("{}.{}", self.info.cc_major, self.info.cc_minor),
                "total_bytes": self.info.total_bytes, "shared_optin_bytes": self.info.shared_optin_bytes,
            },
            "versions": {"cuda_runtime": self.info.runtime_version, "cuda_driver": self.info.driver_version,
                         "cublaslt": lt, "cublaslt_cudart": lt_cudart, "flashinfer_glue": self.lib.norm_act_identity()},
            "attention": {"kernel": c_text(fi.kernel), "cubin_sha256": c_text(fi.cubin_sha256), "dynamic_shared_bytes": fi.shared_bytes,
                          "threads": fi.threads, "step_q": fi.step_q, "params_bytes": fi.params_bytes, "query_rc": qrc,
                          "function": {"num_regs": fa.num_regs, "max_threads_per_block": fa.max_threads_per_block,
                                       "static_shared_bytes": fa.static_shared_bytes, "max_dynamic_shared_bytes": fa.max_dynamic_shared_bytes,
                                       "ptx_version": fa.ptx_version, "binary_version": fa.binary_version, "param_bytes": fa.param_bytes},
                          "softmax_scale": softmax_scale()},
            "norms": {"layernorm": "flashinfer::norm::LayerNorm<__nv_bfloat16, float>", "rmsnorm": "flashinfer::norm::RMSNorm<__nv_bfloat16>",
                      "activation": "flashinfer act_and_mul / act_and_mul_split with FlashInfer's generated gelu", "eps": EPS},
            "gemm": gemm,
            "padding": {"violations": self.log.padding_violations, "rows_checked": self.log.padding_rows_checked},
            "allocations": self.allocations.iter().map(|(w, b)| json!({"what": w, "bytes": b})).collect::<Vec<_>>(),
        })
    }
}

impl Drop for VitEngine {
    fn drop(&mut self) {
        // SAFETY: each handle is released once, after the stream has drained, before the buffers
        // it uses (dropped after).
        unsafe {
            (self.lib.rt_stream_sync)(self.stream);
            for (_, p) in self.plans.drain() {
                (self.lib.gemm_plan_destroy)(p);
            }
            (self.lib.gemm_close)(self.gemm);
            (self.lib.fmha_close)(self.fmha);
            (self.lib.rt_stream_destroy)(self.stream);
        }
    }
}

/// Lowercase hex sha256.
pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// The library's file name in a kernel directory.
pub const LIBRARY: &str = "libhy4f_vit.so";

/// A checked kernel directory: the library's path, the attention cubin's bytes, and the manifest
/// and build record as read.
pub struct KernelDir {
    pub lib: PathBuf,
    pub cubin: Vec<u8>,
    pub cubin_path: PathBuf,
    pub manifest: Value,
    pub record: Value,
}

fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The kernel directory the vit native build writes (models/hy4f/b200x8/hy4f-serve/tools/build-vit.py;
/// ./build.sh installs it as inferground-kernels/hy4f/vit/): `libhy4f_vit.so`, its build record
/// `libhy4f_vit.so.json` and `manifest.json`. The library is compiled on the host, so the manifest
/// pins its device code and not its bytes: `modules["libhy4f_vit.so"]` is
/// `{"built": "host", "device_digest": <pin>}`. Checked here, without computing any digest: the
/// library file against the record's `bytes` and `sha256`, then the record's `device_digest`
/// against the pin, as strings. The attention cubin is the manifest's `cubins` row (its `key` in
/// the flashinfer-cubin wheel, `bytes`, `sha256`), read from `cubins/<file name>` in the directory
/// when present, else from the flashinfer-cubin install next to it
/// (`../flashinfer-cubin/flashinfer_cubin/cubins/<key>`), and checked by whole-file sha256.
pub fn kernel_dir(dir: &Path) -> Result<KernelDir> {
    let read_json = |name: &str| -> Result<Value> {
        let raw = std::fs::read(dir.join(name)).with_context(|| format!("{} has no {name}", dir.display()))?;
        serde_json::from_slice(&raw).with_context(|| format!("{name} is not valid JSON"))
    };
    let manifest = read_json("manifest.json")?;
    let record = read_json(&format!("{LIBRARY}.json"))?;
    let module = &manifest["modules"][LIBRARY];
    ensure!(module["built"].as_str() == Some("host"), "manifest.json does not mark {LIBRARY} as built on the host");
    let pin = module["device_digest"]
        .as_str()
        .filter(|d| is_digest(d))
        .with_context(|| format!("manifest.json pins no device_digest for {LIBRARY}"))?;
    let lib = dir.join(LIBRARY);
    let lib_bytes = std::fs::read(&lib).with_context(|| format!("cannot read {}", lib.display()))?;
    ensure!(
        record["bytes"].as_u64() == Some(lib_bytes.len() as u64) && record["sha256"].as_str() == Some(sha256_hex(&lib_bytes).as_str()),
        "{LIBRARY} is not the library its record {LIBRARY}.json describes (bytes, sha256)"
    );
    let built = record["device_digest"].as_str().with_context(|| format!("{LIBRARY}.json names no device_digest"))?;
    ensure!(built == pin, "the device code of {LIBRARY} ({built}) is not the pinned build ({pin}): build it again with ./build.sh");

    let cubins = manifest["cubins"].as_array().context("manifest.json lists no cubins")?;
    let row = cubins
        .iter()
        .find(|r| r["key"].as_str().is_some_and(|k| k.ends_with("StaticContext.cubin")))
        .context("manifest.json lists no StaticContext cubin")?;
    let key = row["key"].as_str().context("cubin row without key")?;
    ensure!(key.split('/').all(|s| !s.is_empty() && s != "." && s != ".."), "cubin key {key:?} is not a plain relative path");
    let name = key.rsplit('/').next().unwrap_or(key);
    let candidates = [dir.join("cubins").join(name), dir.join("../flashinfer-cubin/flashinfer_cubin/cubins").join(key)];
    let cubin_path = candidates
        .iter()
        .find(|p| p.is_file())
        .with_context(|| format!("{name} is in neither {} nor {}", candidates[0].display(), candidates[1].display()))?
        .clone();
    let cubin = std::fs::read(&cubin_path).with_context(|| format!("cannot read {}", cubin_path.display()))?;
    ensure!(
        row["bytes"].as_u64() == Some(cubin.len() as u64) && row["sha256"].as_str() == Some(sha256_hex(&cubin).as_str()),
        "{} does not match manifest.json",
        cubin_path.display()
    );
    Ok(KernelDir { lib, cubin, cubin_path, manifest, record })
}
