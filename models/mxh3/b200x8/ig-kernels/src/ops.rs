//! Device primitives, the two GEMMs, the two boundary casts, the sub-buffer views and the
//! FMHA device-pointer entry: this line's own cuBLASLt / kernel surface.
//!
//! # What this module exposes
//!
//! * the norm family (`rms_norm_*`, `per_head_norm_*`), RoPE, the activation/modulation
//!   ops and the row ops, behind [`Ops`];
//! * [`Ops::gemm_bf16`] (the bf16 stream's TN GEMM, fp32 accumulate) and
//!   [`Ops::gemm_f32`] (the four fp32 islands: fp32 A/weights/out, fp32 accumulate);
//! * [`Ops::add_row_broadcast_bf16`] / [`Ops::add_row_broadcast_f32`], the rank-1 bias add
//!   upstream keeps as a separate op (`vt::Add(d.q, o, o, *bias)`, `LinearDev`);
//! * [`Ops::cast_f32_bf16`] / [`Ops::cast_bf16_f32`], the C4 dtype boundary;
//! * [`Ops::mem_info`], the device memory query the memory reconciliation needs;
//! * [`Ops::attention_packed_bf16`], the FMHA closure on device pointers;
//! * [`DeviceSlice`] / [`DeviceView`], the non-owning sub-range view the fused q/k/v buffer
//!   is driven through (no copy, never a second owner).
//!
//! Provenance, stated the way this line requires it. The upstream SHIPPED device forward
//! (`scripts/mxh3/upstream/cpp/minimax_h3_device.cpp:149-165`, `LinearDev`) computes every
//! linear as `vt::MatmulBT` plus a rank-1 row-broadcast `vt::Add`; `vt` is upstream's own
//! runtime and is not available here. The P6.0 GPU compute-path selection decision
//! therefore routes the GEMM to
//! **cuBLASLt**, a general-purpose library, and keeps the bias as a SEPARATE op so that
//! "the GEMM is wrong" and "the row broadcast is wrong" remain separable failures. This
//! module is the Rust face of `cuda/h3-ops-glue.cpp`, which is that mapping and nothing else.
//!
//! # What it is not
//!
//! * It holds no layout arithmetic and no model knowledge: rows/widths/pointers come from the
//!   caller, and the TN mapping lives entirely in the glue, where the host judgement
//!   (`mxh3_engine::dit::adaln::linear`) holds it to account.
//! * It never degrades silently: a host without a device gets a NAMED refusal, never zeros.
//! * It does not claim to be bit-identical to the host path. The upstream device path is not
//!   bit-identical to its own CPU reference either (`cpp/minimax_h3.h:1714-1721`), and the P6.1
//!   judgement is a measured bound, not equality.
//!
//! # Build modes
//!
//! `cuda-ops` is opt-in, exactly like the FMHA closure and the NCCL transport: with the
//! feature off -- or on a host where `build.rs` selected declarations-only -- the crate still
//! builds and tests, and [`Ops::open`] reports why it cannot run instead of failing to link.
//! The ABI below is declared whenever the feature is on, so a CUDA-free host still
//! type-checks this side of the boundary.

use std::ffi::c_void;

/// The reason a build cannot run the device ops. Named, never a bare "unsupported".
pub const NO_BACKEND_REASON: &str = "mxh3 device ops: this build has no CUDA backend \
     (the `cuda-ops` feature is off, or build.rs selected declarations-only because IG_NO_CUDA \
     is set / nvcc is unreachable)";

/// Which backend this build carries, for the caller's `BACKEND ...` log line.
pub fn backend_name() -> &'static str {
    if cfg!(all(feature = "cuda-ops", not(ig_no_cuda))) {
        "cuda"
    } else {
        "none(declarations-only)"
    }
}

/// Validate a GEMM's shape arguments. Pure, so it is testable on every host, and it is the
/// one place the safe wrapper's contract is stated.
pub fn checked_gemm_shape(rows: i64, in_features: i64, out_features: i64) -> Result<(), String> {
    if rows <= 0 || in_features <= 0 || out_features <= 0 {
        return Err(format!(
            "mxh3_ops_gemm_bf16: rows/in_features/out_features must be positive, got {rows}/{in_features}/{out_features}"
        ));
    }
    Ok(())
}

/// Validate a row-reduction's shape. Pure, so it is testable on every host.
pub fn checked_norm_shape(rows: i64, width: i64) -> Result<(), String> {
    if rows <= 0 || width <= 0 {
        return Err(format!(
            "mxh3_ops_rms_norm: rows/width must be positive, got {rows}/{width}"
        ));
    }
    Ok(())
}

/// Validate a LayerNorm's shape, the two affine widths and `eps`. Pure, so every refusal is
/// testable on a host with no device, and it is the one place the safe wrapper's contract is
/// stated.
///
/// The frozen op-surface contract lists the weight/bias byte bounds and the `eps` bound as the NAMED refusals
/// of this function, but its one-line signature sketch omits `eps` and spells the affine
/// bounds as element counts. `weight_len`/`bias_len` are therefore BYTE lengths (the affine
/// buffers are bf16, so the minimum is `width * 2`) and `eps` is an explicit argument; the
/// refusal strings are the contract's, verbatim.
pub fn checked_layer_norm_shape(
    rows: i64,
    width: i64,
    weight_len: usize,
    bias_len: usize,
    eps: f64,
) -> Result<(), String> {
    if rows <= 0 || width <= 0 {
        return Err(format!(
            "mxh3_ops_layer_norm: rows/width must be positive, got {rows}/{width}"
        ));
    }
    let need = (width as usize) * 2;
    if weight_len < need {
        return Err(format!(
            "mxh3_ops_layer_norm: weight holds {weight_len} bytes, need {need}"
        ));
    }
    if bias_len < need {
        return Err(format!(
            "mxh3_ops_layer_norm: bias holds {bias_len} bytes, need {need}"
        ));
    }
    // `!(eps >= 0.0)` written to keep the NaN refusal while staying clippy-clean
    // (`neg_cmp_op_on_partial_ord`).
    if eps < 0.0 || eps.is_nan() {
        return Err(format!(
            "mxh3_ops_layer_norm: eps must be a non-negative number, got {eps}"
        ));
    }
    Ok(())
}

/// The per-head q/k norm is ONE `RmsNormRows` call over `[rows*heads, head_dim]`
/// (`minimax_h3.cpp:256-261`, and the host `dit::norm::per_head_norm` states the same
/// flattening). Kept as a function so the "forgot the head grouping" defect is a one-line
/// mutation with a named test, rather than an implicit reshape inside the call.
pub fn per_head_flat(rows: i64, heads: i64, head_dim: i64) -> Result<(i64, i64), String> {
    if rows <= 0 || heads <= 0 || head_dim <= 0 {
        return Err(format!(
            "mxh3_ops_per_head_norm: rows/heads/head_dim must be positive, got {rows}/{heads}/{head_dim}"
        ));
    }
    Ok((rows * heads, head_dim))
}

/// Validate a RoPE's shape. `rot_dim` must be a positive even number that fits in `head_dim`
/// (rotate_half pairs), which is exactly the host `apply_rope` contract.
pub fn checked_rope_shape(
    rows: i64,
    heads: i64,
    head_dim: i64,
    rot_dim: i64,
) -> Result<(), String> {
    if rows <= 0 || heads <= 0 || head_dim <= 0 {
        return Err(format!(
            "mxh3_ops_rope: rows/heads/head_dim must be positive, got {rows}/{heads}/{head_dim}"
        ));
    }
    if rot_dim <= 0 || rot_dim > head_dim || rot_dim % 2 != 0 {
        return Err(format!(
            "mxh3_ops_rope: rot_dim must be a positive even number <= head_dim, got {rot_dim} (head_dim {head_dim})"
        ));
    }
    Ok(())
}

/// The shape / stride preconditions shared by the two STRIDED q/k variants, without the
/// buffer bound. Pure, so a bad shape is testable with no device.
///
/// `head_stride` is the element step between adjacent heads of the SAME packed row and
/// `row_stride` the element step between consecutive packed rows; element `d` of head `h` of
/// row `r` sits at `r*row_stride + h*head_stride + d` from the view's own start. The
/// contiguous operators are the `head_stride == head_dim && row_stride == heads * head_dim`
/// case, so their kernels and signatures are untouched.
fn checked_strided_dims(
    name: &str,
    rows: i64,
    heads: i64,
    head_dim: i64,
    head_stride: i64,
    row_stride: i64,
) -> Result<(), String> {
    if rows <= 0 || heads <= 0 || head_dim <= 0 {
        return Err(format!(
            "{name}: rows/heads/head_dim must be positive, got {rows}/{heads}/{head_dim}"
        ));
    }
    if head_stride <= 0 || row_stride <= 0 {
        return Err(format!(
            "{name}: head_stride/row_stride must be positive, got {head_stride}/{row_stride}"
        ));
    }
    if head_stride < head_dim {
        return Err(format!(
            "{name}: head_stride {head_stride} is smaller than head_dim {head_dim}, so adjacent \
             heads would overlap"
        ));
    }
    Ok(())
}

/// The buffer-bound half of the same contract: the LAST element the addressing touches,
/// `(rows-1)*row_stride + (heads-1)*head_stride + (head_dim-1)`, must lie inside an
/// `elements`-element view. The 6j defect was an addressing bug, so the point of `elements`
/// is to turn a stride that would run past the view into a NAMED refusal instead of an
/// out-of-bounds read. `i128` with checked arithmetic keeps a pathological stride from
/// wrapping (or overflowing) into a false "in range".
fn checked_strided_span(
    name: &str,
    rows: i64,
    heads: i64,
    head_dim: i64,
    head_stride: i64,
    row_stride: i64,
    elements: usize,
) -> Result<(), String> {
    let last = (rows as i128 - 1)
        .checked_mul(row_stride as i128)
        .and_then(|row_term| {
            (heads as i128 - 1)
                .checked_mul(head_stride as i128)
                .and_then(|head_term| row_term.checked_add(head_term))
        })
        .and_then(|sum| sum.checked_add(head_dim as i128 - 1));
    match last {
        Some(last) if last >= 0 && last < elements as i128 => Ok(()),
        Some(last) => Err(format!(
            "{name}: addr(row={}, head={}, d={}) = {last} is outside a {elements}-element view \
             (head_stride {head_stride}, row_stride {row_stride})",
            rows - 1,
            heads - 1,
            head_dim - 1
        )),
        None => Err(format!(
            "{name}: addressing overflows with rows {rows}, heads {heads}, head_dim {head_dim}, \
             head_stride {head_stride}, row_stride {row_stride}"
        )),
    }
}

/// Validate a STRIDED per-head norm's shape AND addressing. Pure, so
/// the addressing is testable with no device.
pub fn checked_per_head_norm_strided_shape(
    rows: i64,
    heads: i64,
    head_dim: i64,
    head_stride: i64,
    row_stride: i64,
    elements: usize,
) -> Result<(), String> {
    const NAME: &str = "mxh3_ops_per_head_norm_strided_bf16";
    checked_strided_dims(NAME, rows, heads, head_dim, head_stride, row_stride)?;
    checked_strided_span(
        NAME,
        rows,
        heads,
        head_dim,
        head_stride,
        row_stride,
        elements,
    )
}

/// Validate a STRIDED RoPE's shape AND addressing. Pure, so the
/// addressing is testable with no device. `rot_dim` keeps the contiguous op's contract
/// (positive, even, `<= head_dim`).
pub fn checked_rope_strided_shape(
    rows: i64,
    heads: i64,
    head_dim: i64,
    rot_dim: i64,
    head_stride: i64,
    row_stride: i64,
    elements: usize,
) -> Result<(), String> {
    const NAME: &str = "mxh3_ops_rope_strided_bf16";
    checked_strided_dims(NAME, rows, heads, head_dim, head_stride, row_stride)?;
    if rot_dim <= 0 || rot_dim > head_dim || rot_dim % 2 != 0 {
        return Err(format!(
            "{NAME}: rot_dim must be a positive even number <= head_dim, got {rot_dim} \
             (head_dim {head_dim})"
        ));
    }
    checked_strided_span(
        NAME,
        rows,
        heads,
        head_dim,
        head_stride,
        row_stride,
        elements,
    )
}

/// Validate an elementwise op's element count.
pub fn checked_element_count(count: i64) -> Result<(), String> {
    if count <= 0 {
        return Err(format!(
            "mxh3_ops_elementwise: count must be positive, got {count}"
        ));
    }
    Ok(())
}

/// Validate the fused gate/up MLP shape: `[rows, 2*ffn] -> [rows, ffn]`.
pub fn checked_mlp_shape(rows: i64, ffn: i64) -> Result<(), String> {
    if rows <= 0 || ffn <= 0 {
        return Err(format!(
            "mxh3_ops_silu_and_mul: rows/ffn must be positive, got {rows}/{ffn}"
        ));
    }
    Ok(())
}

/// Validate an AdaLN modulation shape: `rows x width` served from a `table_rows x width` table.
pub fn checked_modulate_shape(rows: i64, width: i64, table_rows: i64) -> Result<(), String> {
    if rows <= 0 || width <= 0 || table_rows <= 0 {
        return Err(format!(
            "mxh3_ops_modulate: rows/width/table_rows must be positive, got {rows}/{width}/{table_rows}"
        ));
    }
    Ok(())
}

/// The host-side validation the device kernels deliberately do NOT repeat per row.
///
/// The reference asserts `idx >= 0` and then slices, so an out-of-range index is a loud host
/// failure; the device equivalent must not be a silent read past the table. The `combined`
/// table is built on the host (from `inverse_indices` and `token_tags`) exactly once, so that
/// is where the check belongs -- and it is pure, so it is testable on every host.
pub fn checked_modulation_indices(indices: &[i64], table_rows: i64) -> Result<(), String> {
    if table_rows <= 0 {
        return Err(format!(
            "mxh3_ops_modulate: table_rows must be positive, got {table_rows}"
        ));
    }
    for (row, &idx) in indices.iter().enumerate() {
        if idx < 0 || idx >= table_rows {
            return Err(format!(
                "mxh3_ops_modulate: row {row} indexes {idx}, outside [0, {table_rows})"
            ));
        }
    }
    Ok(())
}

/// Validate a row-gather/scatter's row table and shape.
pub fn checked_row_op_shape(rows: i64, width: i64) -> Result<(), String> {
    if rows <= 0 || width <= 0 {
        return Err(format!(
            "mxh3_ops_row: rows/width must be positive, got {rows}/{width}"
        ));
    }
    Ok(())
}

/// Every gathered row must exist in the source buffer. Same contract as
/// [`checked_modulation_indices`]: the host builds the list, the device kernel reads it
/// without re-checking, so an out-of-range row must be caught before the upload.
pub fn checked_row_indices(indices: &[i64], rows: i64) -> Result<(), String> {
    if rows <= 0 {
        return Err(format!(
            "mxh3_ops_row_gather: row count must be positive, got {rows}"
        ));
    }
    for (slot, &row) in indices.iter().enumerate() {
        if row < 0 || row >= rows {
            return Err(format!(
                "mxh3_ops_row_gather: slot {slot} selects row {row}, outside [0, {rows})"
            ));
        }
    }
    Ok(())
}

/// Validate a rank-1 row-broadcast add's shape: `out[rows,width] += bias[width]`.
///
/// The semantics are pinned by the design (increment 2) and by upstream
/// `LinearDev`'s `vt::Add(d.q, o, o, *bias)`
/// (`scripts/mxh3/upstream/cpp/minimax_h3_device.cpp:181-183`): the bias is indexed by the
/// COLUMN (`bias[i]`), never by the row, so `width` is the bias length. Pure, so it is
/// testable on every host and is the one place the row/column axis is stated.
pub fn checked_row_broadcast_shape(rows: i64, width: i64) -> Result<(), String> {
    if rows <= 0 || width <= 0 {
        return Err(format!(
            "mxh3_ops_add_row_broadcast: rows/width must be positive, got {rows}/{width}"
        ));
    }
    Ok(())
}

/// Validate a packed (PackedQkv) attention geometry before any FFI call. Pure, so it is
/// testable on a host with no device -- which is where the refusal must be decided anyway.
///
/// This mirrors the glue's `fill_params` geometry rules
/// (`cuda/h3-fmha-glue.cpp:129-134`): every dimension positive and `heads_q` a multiple of
/// `heads_kv`. The glue remains the authority; this only keeps an obviously bad geometry
/// from crossing the ABI.
#[allow(clippy::too_many_arguments)]
pub fn checked_packed_attention_geometry(
    batch: i32,
    heads_q: i32,
    heads_kv: i32,
    head_dim_qk: i32,
    head_dim_v: i32,
    max_seq_q: i32,
    max_seq_kv: i32,
    sum_seq_q: i32,
    sum_seq_kv: i32,
) -> Result<(), String> {
    if batch <= 0
        || heads_q <= 0
        || heads_kv <= 0
        || head_dim_qk <= 0
        || head_dim_v <= 0
        || max_seq_q <= 0
        || max_seq_kv <= 0
        || sum_seq_q <= 0
        || sum_seq_kv <= 0
    {
        return Err(format!(
            "mxh3_ops_attention_packed_bf16: batch/heads/head_dim/max_seq/sum_seq must be \
             positive, got batch={batch} heads_q={heads_q} heads_kv={heads_kv} \
             head_dim_qk={head_dim_qk} head_dim_v={head_dim_v} max_seq_q={max_seq_q} \
             max_seq_kv={max_seq_kv} sum_seq_q={sum_seq_q} sum_seq_kv={sum_seq_kv}"
        ));
    }
    if heads_q % heads_kv != 0 {
        return Err(format!(
            "mxh3_ops_attention_packed_bf16: heads_q must be a multiple of heads_kv, got \
             {heads_q} % {heads_kv} != 0"
        ));
    }
    Ok(())
}

/// The pure sub-range check behind [`DeviceBuf::view`] and [`DeviceView`].
///
/// `offset_bytes + len_bytes` must not run past `parent_bytes`, and the addition itself must
/// not overflow `usize` (a wrapped end would otherwise test as "in range"). A zero-length
/// range is allowed as long as its offset is inside the parent, because an empty view is a
/// meaningful "no work" request rather than a bug.
pub fn checked_view_range(
    parent_bytes: usize,
    offset_bytes: usize,
    len_bytes: usize,
) -> Result<(), String> {
    let end = offset_bytes.checked_add(len_bytes).ok_or_else(|| {
        format!(
            "mxh3_ops_view: offset {offset_bytes} + len {len_bytes} overflows usize \
             (parent holds {parent_bytes})"
        )
    })?;
    if end > parent_bytes {
        return Err(format!(
            "mxh3_ops_view: view [{offset_bytes}, {end}) is outside a {parent_bytes}-byte buffer"
        ));
    }
    Ok(())
}

/// A non-owning device buffer: either an owned [`DeviceBuf`] or a [`DeviceView`] into one.
///
/// The `Ops` entry points take this instead of a concrete `DeviceBuf` so a sub-range of a
/// fused buffer can be passed without either copying it or threading an offset through every
/// operator. It is object-safe on purpose: the two implementors are the only ones, and the
/// existing `&DeviceBuf` call sites keep compiling through auto-coercion.
pub trait DeviceSlice {
    /// The device pointer of this slice's first byte.
    fn as_ptr(&self) -> *mut c_void;
    /// How many bytes this slice covers.
    fn bytes(&self) -> usize;
}

/// A device allocation owned by this line. Freed on drop; the glue's free ignores the context.
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf {
    /// The raw device pointer, for passing back into [`Ops`] (a scratch-arena buffer resolves to its place in the
    /// arena, see [`scratch`]).
    pub fn as_ptr(&self) -> *mut c_void {
        scratch::resolve(self.ptr)
    }

    /// Whether this buffer is tagged (carved out of the scratch arena or a slab, or an alias): it frees nothing
    /// on drop.
    pub fn is_scratch(&self) -> bool {
        scratch::is_tagged(self.ptr)
    }

    /// G8b: a non-owning handle to the same bytes (frees nothing on drop). A tagged buffer's alias is the same
    /// tagged pointer (it follows its region's base); a plain allocation's alias resolves to the same address and
    /// must not be used after the original is dropped (the caller keeps the original for at least as long).
    pub fn alias(&self) -> DeviceBuf {
        DeviceBuf { ptr: scratch::alias(self.ptr), bytes: self.bytes }
    }

    /// The allocation's size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// A non-owning view of `[offset_bytes, offset_bytes + len_bytes)` inside this buffer.
    ///
    /// The view NEVER frees anything: it is a separate type and holds only a borrow of the
    /// parent, so [`DeviceBuf`]'s existing `Drop` is unchanged and no ownership flag is
    /// needed (the `&'a` borrow makes a view past its parent's lifetime a compile error).
    /// An out-of-range request is refused by [`checked_view_range`], with the parent's size
    /// and the requested range in the message.
    pub fn view<'a>(
        &'a self,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> Result<DeviceView<'a>, String> {
        checked_view_range(self.bytes, offset_bytes, len_bytes)?;
        Ok(DeviceView {
            parent: self,
            offset_bytes,
            len_bytes,
        })
    }
}

impl DeviceSlice for DeviceBuf {
    fn as_ptr(&self) -> *mut c_void {
        scratch::resolve(self.ptr)
    }

    fn bytes(&self) -> usize {
        self.bytes
    }
}

/// A borrowed sub-range of a [`DeviceBuf`], created by [`DeviceBuf::view`].
///
/// It owns nothing and frees nothing; the lifetime parameter is the compile-time proof that
/// it cannot outlive its parent. Byte arithmetic uses `wrapping_add` so that the check in
/// [`DeviceBuf::view`] is the only thing that decides validity (and so a test can hold a
/// fabricated, pointer-less buffer without tripping stricter pointer arithmetic).
pub struct DeviceView<'a> {
    parent: &'a DeviceBuf,
    offset_bytes: usize,
    len_bytes: usize,
}

impl DeviceSlice for DeviceView<'_> {
    fn as_ptr(&self) -> *mut c_void {
        (scratch::resolve(self.parent.ptr) as *mut u8).wrapping_add(self.offset_bytes) as *mut c_void
    }

    fn bytes(&self) -> usize {
        self.len_bytes
    }
}

/// Declared whenever the feature is on, so a CUDA-free host still type-checks this side of
/// the boundary; unused exactly where the build compiled no glue (the declarations ARE the
/// point), hence the allow -- the same shape `a2a.rs` uses.
#[cfg(feature = "cuda-ops")]
#[allow(dead_code)]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub(super) fn mxh3_ops_device_count(info: *mut std::os::raw::c_char, info_len: i32) -> i32;
        pub(super) fn mxh3_ops_open(
            device: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> *mut c_void;
        pub(super) fn mxh3_ops_close(opaque: *mut c_void);
        pub(super) fn mxh3_ops_alloc(
            opaque: *mut c_void,
            bytes: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> *mut c_void;
        pub(super) fn mxh3_ops_free(opaque: *mut c_void, ptr: *mut c_void);
        pub(super) fn mxh3_ops_upload(
            opaque: *mut c_void,
            dst: *mut c_void,
            src: *const c_void,
            bytes: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_download(
            opaque: *mut c_void,
            dst: *mut c_void,
            src: *const c_void,
            bytes: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_sync(
            opaque: *mut c_void,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_rms_norm_f32(
            opaque: *mut c_void,
            x: *const f32,
            weight: *const f32,
            out: *mut f32,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_rms_norm_bf16(
            opaque: *mut c_void,
            x: *const c_void,
            weight: *const c_void,
            out: *mut c_void,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_layer_norm_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            weight: *const c_void,
            bias: *const c_void,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_rope_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const f32,
            cos_tab: *const f32,
            sin_tab: *const f32,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_rope_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            cos_tab: *const f32,
            sin_tab: *const f32,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_per_head_norm_strided_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            weight: *const c_void,
            rows: i64,
            heads: i64,
            head_dim: i64,
            head_stride: i64,
            row_stride: i64,
            eps: f64,
            fp64_accum: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_rope_strided_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            cos_tab: *const f32,
            sin_tab: *const f32,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
            head_stride: i64,
            row_stride: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_silu_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const f32,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_silu_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_silu_and_mul_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const f32,
            rows: i64,
            ffn: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_silu_and_mul_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            rows: i64,
            ffn: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_modulate_scale_shift_f32(
            opaque: *mut c_void,
            x: *mut f32,
            scale: *const f32,
            shift: *const f32,
            indices: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_modulate_scale_shift_bf16(
            opaque: *mut c_void,
            x: *mut c_void,
            scale: *const c_void,
            shift: *const c_void,
            indices: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_modulate_gate_f32(
            opaque: *mut c_void,
            residual: *mut f32,
            gate: *const f32,
            other: *const f32,
            indices: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_modulate_gate_bf16(
            opaque: *mut c_void,
            residual: *mut c_void,
            gate: *const c_void,
            other: *const c_void,
            indices: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_row_gather_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const f32,
            rows_idx: *const i64,
            count: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_row_gather_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            rows_idx: *const i64,
            count: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_row_mask_zero_f32(
            opaque: *mut c_void,
            x: *mut f32,
            keep: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_row_mask_zero_bf16(
            opaque: *mut c_void,
            x: *mut c_void,
            keep: *const i64,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_add_f32(
            opaque: *mut c_void,
            out: *mut f32,
            a: *const f32,
            b: *const f32,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_add_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            a: *const c_void,
            b: *const c_void,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_gemm_bf16(
            opaque: *mut c_void,
            a: *const c_void,
            b: *const c_void,
            c: *mut c_void,
            rows: i64,
            in_features: i64,
            out_features: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_add_row_broadcast_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const f32,
            bias: *const f32,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_add_row_broadcast_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const c_void,
            bias: *const c_void,
            rows: i64,
            width: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_gemm_f32(
            opaque: *mut c_void,
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            rows: i64,
            in_features: i64,
            out_features: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_cast_f32_bf16(
            opaque: *mut c_void,
            out: *mut c_void,
            x: *const f32,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_cast_bf16_f32(
            opaque: *mut c_void,
            out: *mut f32,
            x: *const c_void,
            count: i64,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_mem_info(
            opaque: *mut c_void,
            free_bytes: *mut usize,
            total_bytes: *mut usize,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_ops_stream(opaque: *mut c_void) -> *mut c_void;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn mxh3_fmha_attention_bf16_packed(
            stream: *mut c_void,
            qkv: *const c_void,
            o: *mut c_void,
            cum_seq_lens_q: *const i32,
            cum_seq_lens_kv: *const i32,
            seq_lens_kv: *const i32,
            batch: i32,
            heads_q: i32,
            heads_kv: i32,
            head_dim_qk: i32,
            head_dim_v: i32,
            max_seq_q: i32,
            max_seq_kv: i32,
            sum_seq_q: i32,
            sum_seq_kv: i32,
            scale_q: f32,
            mask_type: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
    }
}

#[cfg(all(feature = "cuda-ops", not(ig_no_cuda)))]
mod backend {
    use super::*;
    use std::ffi::c_void;
    use std::os::raw::c_char;

    /// The glue writes a NUL-terminated message here; it is the only error channel.
    const INFO_LEN: usize = 512;

    fn message(info: &[c_char; INFO_LEN]) -> String {
        let bytes: Vec<u8> = info
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| *byte as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// One device context: the chosen device, its stream and its cuBLASLt handle.
    pub struct Ops {
        ctx: *mut c_void,
    }

    impl Ops {
        /// How many devices the driver reports.
        pub fn device_count() -> Result<i32, String> {
            let mut info = [0 as c_char; INFO_LEN];
            let count =
                unsafe { super::ffi::mxh3_ops_device_count(info.as_mut_ptr(), INFO_LEN as i32) };
            if count < 0 {
                return Err(format!("mxh3_ops_device_count: {}", message(&info)));
            }
            Ok(count)
        }

        /// Open `device`. Every failure comes back with the glue's own message.
        pub fn open(device: i32) -> Result<Ops, String> {
            let mut info = [0 as c_char; INFO_LEN];
            let ctx =
                unsafe { super::ffi::mxh3_ops_open(device, info.as_mut_ptr(), INFO_LEN as i32) };
            if ctx.is_null() {
                return Err(format!("mxh3_ops_open: {}", message(&info)));
            }
            Ok(Ops { ctx })
        }

        /// The CUDA stream this context's ops run on, for device collectives that must share
        /// the same ordering (the Ulysses transport takes it as an opaque pointer).
        pub fn stream_ptr(&self) -> *mut c_void {
            unsafe { super::ffi::mxh3_ops_stream(self.ctx) }
        }

        /// Allocate `bytes`; the buffer frees itself on drop.
        pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
            let mut info = [0 as c_char; INFO_LEN];
            let ptr = unsafe {
                super::ffi::mxh3_ops_alloc(
                    self.ctx,
                    bytes as i64,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if ptr.is_null() {
                return Err(format!("mxh3_ops_alloc: {}", message(&info)));
            }
            Ok(DeviceBuf { ptr, bytes })
        }

        /// Host -> device, ordered on this context's stream.
        pub fn upload(&self, dst: &dyn DeviceSlice, src: &[u8]) -> Result<(), String> {
            if src.len() != dst.bytes() {
                return Err(format!(
                    "mxh3_ops_upload: source holds {} bytes but the buffer holds {}",
                    src.len(),
                    dst.bytes()
                ));
            }
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_upload(
                    self.ctx,
                    dst.as_ptr(),
                    src.as_ptr() as *const c_void,
                    src.len() as i64,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_upload: {}", message(&info)));
            }
            Ok(())
        }

        /// Device -> host, ordered on this context's stream. Sync before reading `dst`.
        pub fn download(&self, dst: &mut [u8], src: &dyn DeviceSlice) -> Result<(), String> {
            if dst.len() != src.bytes() {
                return Err(format!(
                    "mxh3_ops_download: destination holds {} bytes but the buffer holds {}",
                    dst.len(),
                    src.bytes()
                ));
            }
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_download(
                    self.ctx,
                    dst.as_mut_ptr() as *mut c_void,
                    src.as_ptr(),
                    dst.len() as i64,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_download: {}", message(&info)));
            }
            Ok(())
        }

        /// Wait for every operation queued on this context's stream.
        pub fn sync(&self) -> Result<(), String> {
            let mut info = [0 as c_char; INFO_LEN];
            let status =
                unsafe { super::ffi::mxh3_ops_sync(self.ctx, info.as_mut_ptr(), INFO_LEN as i32) };
            if status != 0 {
                return Err(format!("mxh3_ops_sync: {}", message(&info)));
            }
            Ok(())
        }

        /// `out[rows,width] = x * rsqrt(mean(x^2)+eps) * weight`, f32.
        ///
        /// `fp64_accum` selects the host reference's fp64 variance (`true`) or the upstream
        /// device path's f32 reduction (`false`); the two are reported separately, never merged.
        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            checked_norm_shape(rows, width)?;
            let elems = (rows * width) as usize;
            let want = elems * 4;
            if x.bytes() < want || out.bytes() < want {
                return Err(format!(
                    "mxh3_ops_rms_norm_f32: x/out hold {}//{} bytes, need {want}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            if weight.bytes() < (width as usize) * 4 {
                return Err(format!(
                    "mxh3_ops_rms_norm_f32: weight holds {} bytes, need {}",
                    weight.bytes(),
                    width * 4
                ));
            }
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_f32", "mxh3_rms_norm_launch_f32", rows)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_rms_norm_f32(
                    self.ctx,
                    x.as_ptr() as *const f32,
                    weight.as_ptr() as *const f32,
                    out.as_ptr() as *mut f32,
                    rows,
                    width,
                    eps,
                    i32::from(fp64_accum),
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_rms_norm_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// The bf16 production shape: bf16 in and out, f32 accumulation.
        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            checked_norm_shape(rows, width)?;
            let want = (rows * width) as usize * 2;
            if x.bytes() < want || out.bytes() < want {
                return Err(format!(
                    "mxh3_ops_rms_norm_bf16: x/out hold {}//{} bytes, need {want}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            if weight.bytes() < (width as usize) * 2 {
                return Err(format!(
                    "mxh3_ops_rms_norm_bf16: weight holds {} bytes, need {}",
                    weight.bytes(),
                    width * 2
                ));
            }
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_bf16", "mxh3_rms_norm_launch_bf16", rows)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_rms_norm_bf16(
                    self.ctx,
                    x.as_ptr(),
                    weight.as_ptr(),
                    out.as_ptr(),
                    rows,
                    width,
                    eps,
                    i32::from(fp64_accum),
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_rms_norm_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// `out[rows,width] = ((x - mean) * rsqrt(var + eps)) * weight + bias`, bf16 in and
        /// out. The mean and the BIASED variance (`/ width`, never `/ (width - 1)`) reduce
        /// in the accumulator `fp64_accum` selects, exactly as [`Ops::rms_norm_bf16`] does:
        /// `true` is the fp64 accumulation all three host `layer_norm_last_dim` baselines
        /// share, `false` is `encoder::vision`'s `f32_accumulate` band. The contract requires
        /// `true` at the assembly site; `false` is a separate recorded arm, never a pass.
        ///
        /// `bias` is mandatory (pass `width` zeros when the model has none), so there is no
        /// null-bias branch that could silently change the arithmetic. `out` may alias `x`:
        /// one block owns a row and reads the whole row before writing it.
        #[allow(clippy::too_many_arguments)]
        pub fn layer_norm_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            checked_layer_norm_shape(rows, width, weight.bytes(), bias.bytes(), eps)?;
            let want = (rows * width) as usize * 2;
            if x.bytes() < want || out.bytes() < want {
                return Err(format!(
                    "mxh3_ops_layer_norm: x/out hold {}//{} bytes, need {want}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::layer_norm("mxh3_ops_layer_norm_bf16", "mxh3_layer_norm_launch_bf16", rows)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_layer_norm_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    weight.as_ptr(),
                    bias.as_ptr(),
                    rows,
                    width,
                    eps,
                    i32::from(fp64_accum),
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_layer_norm_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// The per-head q/k norm: `[rows, heads, head_dim]` flattened to `[rows*heads, head_dim]`.
        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            let (flat_rows, width) = super::per_head_flat(rows, heads, head_dim)?;
            self.rms_norm_f32(out, x, weight, flat_rows, width, eps, fp64_accum)
        }

        /// The bf16 per-head q/k norm.
        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            let (flat_rows, width) = super::per_head_flat(rows, heads, head_dim)?;
            self.rms_norm_bf16(out, x, weight, flat_rows, width, eps, fp64_accum)
        }

        /// `out = rope_from_cache(x)`: NeoX `rotate_half` over a `[rows, rot_dim]` cos/sin cache.
        ///
        /// The cache is built on the host (see [`Ops::rope_f32`]'s caller) with the same f32
        /// libm the reference uses, so this op has no transcendentals of its own. `out` may
        /// alias `x`; dims `>= rot_dim` are copied through unchanged.
        #[allow(clippy::too_many_arguments)]
        pub fn rope_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            cos_tab: &dyn DeviceSlice,
            sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
        ) -> Result<(), String> {
            checked_rope_shape(rows, heads, head_dim, rot_dim)?;
            let values = (rows * heads * head_dim) as usize * 4;
            if x.bytes() < values || out.bytes() < values {
                return Err(format!(
                    "mxh3_ops_rope_f32: x/out hold {}//{} bytes, need {values}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            let cache = (rows * rot_dim) as usize * 4;
            if cos_tab.bytes() < cache || sin_tab.bytes() < cache {
                return Err(format!(
                    "mxh3_ops_rope_f32: cos/sin hold {}//{} bytes, need {cache}",
                    cos_tab.bytes(),
                    sin_tab.bytes()
                ));
            }
            crate::launch::ops::rope("mxh3_ops_rope_f32", "mxh3_rope_launch_f32", rows, heads, rot_dim)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_rope_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr() as *const f32,
                    cos_tab.as_ptr() as *const f32,
                    sin_tab.as_ptr() as *const f32,
                    rows,
                    heads,
                    head_dim,
                    rot_dim,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_rope_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// The bf16 shape of [`Ops::rope_f32`]: bf16 values, f32 cache and arithmetic.
        #[allow(clippy::too_many_arguments)]
        pub fn rope_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            cos_tab: &dyn DeviceSlice,
            sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
        ) -> Result<(), String> {
            checked_rope_shape(rows, heads, head_dim, rot_dim)?;
            let values = (rows * heads * head_dim) as usize * 2;
            if x.bytes() < values || out.bytes() < values {
                return Err(format!(
                    "mxh3_ops_rope_bf16: x/out hold {}//{} bytes, need {values}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            let cache = (rows * rot_dim) as usize * 4;
            if cos_tab.bytes() < cache || sin_tab.bytes() < cache {
                return Err(format!(
                    "mxh3_ops_rope_bf16: cos/sin hold {}//{} bytes, need {cache}",
                    cos_tab.bytes(),
                    sin_tab.bytes()
                ));
            }
            crate::launch::ops::rope("mxh3_ops_rope_bf16", "mxh3_rope_launch_bf16", rows, heads, rot_dim)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_rope_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    cos_tab.as_ptr() as *const f32,
                    sin_tab.as_ptr() as *const f32,
                    rows,
                    heads,
                    head_dim,
                    rot_dim,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_rope_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// The STRIDED per-head q/k norm.
        ///
        /// `head_stride` / `row_stride` are ELEMENT steps and address
        /// `base + r*row_stride + h*head_stride + d`, where `base` is `x`/`out`'s own start; the
        /// caller passes a view offset by the section base together with the stride pair from
        /// `device_tables::packed_qkv_view`. The contiguous [`Ops::per_head_norm_bf16`] is
        /// unchanged and is the `(head_dim, heads * head_dim)` case of this one.
        ///
        /// `out` may alias `x`. The validator refuses any addressing past the end of either
        /// view, so a wrong stride is a named error rather than an out-of-bounds read.
        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_strided_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            head_stride: i64,
            row_stride: i64,
            eps: f64,
            fp64_accum: bool,
        ) -> Result<(), String> {
            let elements = (x.bytes() / 2).min(out.bytes() / 2);
            checked_per_head_norm_strided_shape(
                rows,
                heads,
                head_dim,
                head_stride,
                row_stride,
                elements,
            )?;
            if weight.bytes() < (head_dim as usize) * 2 {
                return Err(format!(
                    "mxh3_ops_per_head_norm_strided_bf16: weight holds {} bytes, need {}",
                    weight.bytes(),
                    head_dim * 2
                ));
            }
            crate::launch::ops::per_head_norm_strided("mxh3_ops_per_head_norm_strided_bf16", "mxh3_per_head_norm_strided_launch_bf16", rows, heads)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_per_head_norm_strided_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    weight.as_ptr(),
                    rows,
                    heads,
                    head_dim,
                    head_stride,
                    row_stride,
                    eps,
                    i32::from(fp64_accum),
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!(
                    "mxh3_ops_per_head_norm_strided_bf16: {}",
                    message(&info)
                ));
            }
            Ok(())
        }

        /// The STRIDED bf16 RoPE: the same NeoX `rotate_half` over the
        /// same `[rows, rot_dim]` cos/sin cache as [`Ops::rope_bf16`], addressed as
        /// `base + r*row_stride + h*head_stride + d`. `out` may alias `x`; dims `>= rot_dim`
        /// are copied through unchanged. The contiguous [`Ops::rope_bf16`] is unchanged.
        #[allow(clippy::too_many_arguments)]
        pub fn rope_strided_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            cos_tab: &dyn DeviceSlice,
            sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
            head_stride: i64,
            row_stride: i64,
        ) -> Result<(), String> {
            let elements = (x.bytes() / 2).min(out.bytes() / 2);
            checked_rope_strided_shape(
                rows,
                heads,
                head_dim,
                rot_dim,
                head_stride,
                row_stride,
                elements,
            )?;
            let cache = (rows * rot_dim) as usize * 4;
            if cos_tab.bytes() < cache || sin_tab.bytes() < cache {
                return Err(format!(
                    "mxh3_ops_rope_strided_bf16: cos/sin hold {}//{} bytes, need {cache}",
                    cos_tab.bytes(),
                    sin_tab.bytes()
                ));
            }
            crate::launch::ops::rope("mxh3_ops_rope_strided_bf16", "mxh3_rope_strided_launch_bf16", rows, heads, rot_dim)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_rope_strided_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    cos_tab.as_ptr() as *const f32,
                    sin_tab.as_ptr() as *const f32,
                    rows,
                    heads,
                    head_dim,
                    rot_dim,
                    head_stride,
                    row_stride,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_rope_strided_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// Elementwise `Silu` (f32).
        #[allow(clippy::too_many_arguments)]
        pub fn silu_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let want = count as usize * 4;
            if x.bytes() < want || out.bytes() < want {
                return Err(format!(
                    "mxh3_ops_silu_f32: x/out hold {}//{} bytes, need {want}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_silu_f32", "mxh3_silu_launch_f32", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_silu_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr() as *const f32,
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_silu_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// Elementwise `Silu` (bf16).
        #[allow(clippy::too_many_arguments)]
        pub fn silu_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let want = count as usize * 2;
            if x.bytes() < want || out.bytes() < want {
                return Err(format!(
                    "mxh3_ops_silu_bf16: x/out hold {}//{} bytes, need {want}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_silu_bf16", "mxh3_silu_launch_bf16", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_silu_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_silu_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// `silu(gate) * up` over a fused `[rows, 2*ffn]` row (f32).
        #[allow(clippy::too_many_arguments)]
        pub fn silu_and_mul_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            rows: i64,
            ffn: i64,
        ) -> Result<(), String> {
            checked_mlp_shape(rows, ffn)?;
            let want_x = (rows * 2 * ffn) as usize * 4;
            let want_out = (rows * ffn) as usize * 4;
            if x.bytes() < want_x || out.bytes() < want_out {
                return Err(format!(
                    "mxh3_ops_silu_and_mul_f32: x/out hold {}//{} bytes, need {want_x}/{want_out}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_silu_and_mul_f32", "mxh3_silu_and_mul_launch_f32", rows.saturating_mul(ffn))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_silu_and_mul_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr() as *const f32,
                    rows,
                    ffn,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_silu_and_mul_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// `silu(gate) * up` over a fused `[rows, 2*ffn]` row (bf16).
        #[allow(clippy::too_many_arguments)]
        pub fn silu_and_mul_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            rows: i64,
            ffn: i64,
        ) -> Result<(), String> {
            checked_mlp_shape(rows, ffn)?;
            let want_x = (rows * 2 * ffn) as usize * 2;
            let want_out = (rows * ffn) as usize * 2;
            if x.bytes() < want_x || out.bytes() < want_out {
                return Err(format!(
                    "mxh3_ops_silu_and_mul_bf16: x/out hold {}//{} bytes, need {want_x}/{want_out}",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_silu_and_mul_bf16", "mxh3_silu_and_mul_launch_bf16", rows.saturating_mul(ffn))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_silu_and_mul_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    rows,
                    ffn,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_silu_and_mul_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// In-place AdaLN scale/shift (f32); `indices` must be pre-validated by `checked_modulation_indices`.
        #[allow(clippy::too_many_arguments)]
        pub fn modulate_scale_shift_f32(
            &self,
            x: &dyn DeviceSlice,
            scale: &dyn DeviceSlice,
            shift: &dyn DeviceSlice,
            indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            let inline_bytes = (rows * width) as usize * 4;
            let table_bytes = (table_rows * width) as usize * 4;
            let index_bytes = (rows as usize) * 8;
            if x.bytes() < inline_bytes
                || scale.bytes() < table_bytes
                || shift.bytes() < table_bytes
                || indices.bytes() < index_bytes
            {
                return Err(format!("mxh3_ops_modulate_scale_shift_f32: buffers too small (x {} scale {} shift {} indices {})", x.bytes(), scale.bytes(), shift.bytes(), indices.bytes()));
            }
            crate::launch::ops::elementwise("mxh3_ops_modulate_scale_shift_f32", "mxh3_modulate_scale_shift_launch_f32", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_modulate_scale_shift_f32(
                    self.ctx,
                    x.as_ptr() as *mut f32,
                    scale.as_ptr() as *const f32,
                    shift.as_ptr() as *const f32,
                    indices.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!(
                    "mxh3_ops_modulate_scale_shift_f32: {}",
                    message(&info)
                ));
            }
            Ok(())
        }

        /// In-place AdaLN scale/shift (bf16); `indices` must be pre-validated by `checked_modulation_indices`.
        #[allow(clippy::too_many_arguments)]
        pub fn modulate_scale_shift_bf16(
            &self,
            x: &dyn DeviceSlice,
            scale: &dyn DeviceSlice,
            shift: &dyn DeviceSlice,
            indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            let inline_bytes = (rows * width) as usize * 2;
            let table_bytes = (table_rows * width) as usize * 2;
            let index_bytes = (rows as usize) * 8;
            if x.bytes() < inline_bytes
                || scale.bytes() < table_bytes
                || shift.bytes() < table_bytes
                || indices.bytes() < index_bytes
            {
                return Err(format!("mxh3_ops_modulate_scale_shift_bf16: buffers too small (x {} scale {} shift {} indices {})", x.bytes(), scale.bytes(), shift.bytes(), indices.bytes()));
            }
            crate::launch::ops::elementwise("mxh3_ops_modulate_scale_shift_bf16", "mxh3_modulate_scale_shift_launch_bf16", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_modulate_scale_shift_bf16(
                    self.ctx,
                    x.as_ptr(),
                    scale.as_ptr(),
                    shift.as_ptr(),
                    indices.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!(
                    "mxh3_ops_modulate_scale_shift_bf16: {}",
                    message(&info)
                ));
            }
            Ok(())
        }

        /// In-place gated residual add (f32); `indices` must be pre-validated.
        #[allow(clippy::too_many_arguments)]
        pub fn modulate_gate_f32(
            &self,
            residual: &dyn DeviceSlice,
            gate: &dyn DeviceSlice,
            other: &dyn DeviceSlice,
            indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            let inline_bytes = (rows * width) as usize * 4;
            let table_bytes = (table_rows * width) as usize * 4;
            let index_bytes = (rows as usize) * 8;
            if residual.bytes() < inline_bytes
                || other.bytes() < inline_bytes
                || gate.bytes() < table_bytes
                || indices.bytes() < index_bytes
            {
                return Err(format!("mxh3_ops_modulate_gate_f32: buffers too small (residual {} other {} gate {} indices {})", residual.bytes(), other.bytes(), gate.bytes(), indices.bytes()));
            }
            crate::launch::ops::elementwise("mxh3_ops_modulate_gate_f32", "mxh3_modulate_gate_launch_f32", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_modulate_gate_f32(
                    self.ctx,
                    residual.as_ptr() as *mut f32,
                    gate.as_ptr() as *const f32,
                    other.as_ptr() as *const f32,
                    indices.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_modulate_gate_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// In-place gated residual add (bf16); `indices` must be pre-validated.
        #[allow(clippy::too_many_arguments)]
        pub fn modulate_gate_bf16(
            &self,
            residual: &dyn DeviceSlice,
            gate: &dyn DeviceSlice,
            other: &dyn DeviceSlice,
            indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            let inline_bytes = (rows * width) as usize * 2;
            let table_bytes = (table_rows * width) as usize * 2;
            let index_bytes = (rows as usize) * 8;
            if residual.bytes() < inline_bytes
                || other.bytes() < inline_bytes
                || gate.bytes() < table_bytes
                || indices.bytes() < index_bytes
            {
                return Err(format!("mxh3_ops_modulate_gate_bf16: buffers too small (residual {} other {} gate {} indices {})", residual.bytes(), other.bytes(), gate.bytes(), indices.bytes()));
            }
            crate::launch::ops::elementwise("mxh3_ops_modulate_gate_bf16", "mxh3_modulate_gate_launch_bf16", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_modulate_gate_bf16(
                    self.ctx,
                    residual.as_ptr(),
                    gate.as_ptr(),
                    other.as_ptr(),
                    indices.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_modulate_gate_bf16: {}", message(&info)));
            }
            Ok(())
        }
        /// Row gather (f32); `rows_idx` must be pre-validated by `checked_row_indices`.
        #[allow(clippy::too_many_arguments)]
        pub fn row_gather_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            rows_idx: &dyn DeviceSlice,
            count: i64,
            width: i64,
            rows: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(count, width)?;
            let out_bytes = (count * width) as usize * 4;
            let src_bytes = (rows * width) as usize * 4;
            let index_bytes = (count as usize) * 8;
            if out.bytes() < out_bytes || x.bytes() < src_bytes || rows_idx.bytes() < index_bytes {
                return Err(format!(
                    "mxh3_ops_row_gather_f32: buffers too small (out {} x {} rows_idx {})",
                    out.bytes(),
                    x.bytes(),
                    rows_idx.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_row_gather_f32", "mxh3_row_gather_launch_f32", count.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_row_gather_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr() as *const f32,
                    rows_idx.as_ptr() as *const i64,
                    count,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_row_gather_f32: {}", message(&info)));
            }
            Ok(())
        }
        /// Row gather (bf16); `rows_idx` must be pre-validated by `checked_row_indices`.
        #[allow(clippy::too_many_arguments)]
        pub fn row_gather_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            rows_idx: &dyn DeviceSlice,
            count: i64,
            width: i64,
            rows: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(count, width)?;
            let out_bytes = (count * width) as usize * 2;
            let src_bytes = (rows * width) as usize * 2;
            let index_bytes = (count as usize) * 8;
            if out.bytes() < out_bytes || x.bytes() < src_bytes || rows_idx.bytes() < index_bytes {
                return Err(format!(
                    "mxh3_ops_row_gather_bf16: buffers too small (out {} x {} rows_idx {})",
                    out.bytes(),
                    x.bytes(),
                    rows_idx.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_row_gather_bf16", "mxh3_row_gather_launch_bf16", count.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_row_gather_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    rows_idx.as_ptr() as *const i64,
                    count,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_row_gather_bf16: {}", message(&info)));
            }
            Ok(())
        }
        /// Final-layer mask zeroing (f32), in place.
        #[allow(clippy::too_many_arguments)]
        pub fn row_mask_zero_f32(
            &self,
            x: &dyn DeviceSlice,
            keep: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(rows, width)?;
            let bytes = (rows * width) as usize * 4;
            let mask_bytes = (rows as usize) * 8;
            if x.bytes() < bytes || keep.bytes() < mask_bytes {
                return Err(format!(
                    "mxh3_ops_row_mask_zero_f32: buffers too small (x {} keep {})",
                    x.bytes(),
                    keep.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_row_mask_zero_f32", "mxh3_row_mask_zero_launch_f32", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_row_mask_zero_f32(
                    self.ctx,
                    x.as_ptr() as *mut f32,
                    keep.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_row_mask_zero_f32: {}", message(&info)));
            }
            Ok(())
        }
        /// Final-layer mask zeroing (bf16), in place.
        #[allow(clippy::too_many_arguments)]
        pub fn row_mask_zero_bf16(
            &self,
            x: &dyn DeviceSlice,
            keep: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(rows, width)?;
            let bytes = (rows * width) as usize * 2;
            let mask_bytes = (rows as usize) * 8;
            if x.bytes() < bytes || keep.bytes() < mask_bytes {
                return Err(format!(
                    "mxh3_ops_row_mask_zero_bf16: buffers too small (x {} keep {})",
                    x.bytes(),
                    keep.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_row_mask_zero_bf16", "mxh3_row_mask_zero_launch_bf16", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_row_mask_zero_bf16(
                    self.ctx,
                    x.as_ptr(),
                    keep.as_ptr() as *const i64,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_row_mask_zero_bf16: {}", message(&info)));
            }
            Ok(())
        }
        /// Plain elementwise add (f32).
        #[allow(clippy::too_many_arguments)]
        pub fn add_f32(
            &self,
            out: &dyn DeviceSlice,
            a: &dyn DeviceSlice,
            b: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let bytes = (count as usize) * 4;
            if out.bytes() < bytes || a.bytes() < bytes || b.bytes() < bytes {
                return Err(format!(
                    "mxh3_ops_add_f32: buffers too small (out {} a {} b {})",
                    out.bytes(),
                    a.bytes(),
                    b.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_add_f32", "mxh3_add_launch_f32", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_add_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    a.as_ptr() as *const f32,
                    b.as_ptr() as *const f32,
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_add_f32: {}", message(&info)));
            }
            Ok(())
        }
        /// Plain elementwise add (bf16).
        #[allow(clippy::too_many_arguments)]
        pub fn add_bf16(
            &self,
            out: &dyn DeviceSlice,
            a: &dyn DeviceSlice,
            b: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let bytes = (count as usize) * 2;
            if out.bytes() < bytes || a.bytes() < bytes || b.bytes() < bytes {
                return Err(format!(
                    "mxh3_ops_add_bf16: buffers too small (out {} a {} b {})",
                    out.bytes(),
                    a.bytes(),
                    b.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_add_bf16", "mxh3_add_launch_bf16", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_add_bf16(
                    self.ctx,
                    out.as_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_add_bf16: {}", message(&info)));
            }
            Ok(())
        }
        /// `c[rows,out] = a[rows,in] * b[out,in]^T`, bf16 in and out, fp32 accumulate.
        pub fn gemm_bf16(
            &self,
            a: &dyn DeviceSlice,
            b: &dyn DeviceSlice,
            c: &dyn DeviceSlice,
            rows: i64,
            in_features: i64,
            out_features: i64,
        ) -> Result<(), String> {
            checked_gemm_shape(rows, in_features, out_features)?;
            let want_a = (rows * in_features) as usize * 2;
            let want_b = (out_features * in_features) as usize * 2;
            let want_c = (rows * out_features) as usize * 2;
            if a.bytes() < want_a || b.bytes() < want_b || c.bytes() < want_c {
                return Err(format!(
                    "mxh3_ops_gemm_bf16: buffers too small (a {}<{}, b {}<{}, c {}<{})",
                    a.bytes(),
                    want_a,
                    b.bytes(),
                    want_b,
                    c.bytes(),
                    want_c
                ));
            }
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_gemm_bf16(
                    self.ctx,
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_ptr(),
                    rows,
                    in_features,
                    out_features,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_gemm_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// `out[r,width+i] = x[r,width+i] + bias[i]` (f32), the rank-1 bias term.
        ///
        /// `out` MAY ALIAS `x`: upstream `LinearDev` computes `vt::Add(d.q, o, o, *bias)` in
        /// place (`scripts/mxh3/upstream/cpp/minimax_h3_device.cpp:181-183`), and this kernel
        /// follows that. The bias is indexed by the COLUMN, so its length is `width`.
        pub fn add_row_broadcast_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_broadcast_shape(rows, width)?;
            let values = (rows * width) as usize * 4;
            let bias_len = (width as usize) * 4;
            if x.bytes() < values || out.bytes() < values || bias.bytes() < bias_len {
                return Err(format!(
                    "mxh3_ops_add_row_broadcast_f32: buffers too small (out {} x {} bias {} < {values}/{values}/{bias_len})",
                    out.bytes(),
                    x.bytes(),
                    bias.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_add_row_broadcast_f32", "mxh3_add_row_broadcast_launch_f32", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_add_row_broadcast_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr() as *const f32,
                    bias.as_ptr() as *const f32,
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!(
                    "mxh3_ops_add_row_broadcast_f32: {}",
                    message(&info)
                ));
            }
            Ok(())
        }

        /// The bf16 production shape of [`Ops::add_row_broadcast_f32`]; `out` may alias `x`.
        pub fn add_row_broadcast_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_broadcast_shape(rows, width)?;
            let values = (rows * width) as usize * 2;
            let bias_len = (width as usize) * 2;
            if x.bytes() < values || out.bytes() < values || bias.bytes() < bias_len {
                return Err(format!(
                    "mxh3_ops_add_row_broadcast_bf16: buffers too small (out {} x {} bias {} < {values}/{values}/{bias_len})",
                    out.bytes(),
                    x.bytes(),
                    bias.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_add_row_broadcast_bf16", "mxh3_add_row_broadcast_launch_bf16", rows.saturating_mul(width))?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_add_row_broadcast_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr(),
                    bias.as_ptr(),
                    rows,
                    width,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!(
                    "mxh3_ops_add_row_broadcast_bf16: {}",
                    message(&info)
                ));
            }
            Ok(())
        }

        /// `c[rows,out] = a[rows,in] * b[out,in]^T`, f32 in and out, fp32 accumulate.
        ///
        /// The four fp32 islands (`video_patch_proj` / `audio_patch_proj` / `video_out` /
        /// `audio_out`) do not enter `round_stored_bf16`, so rounding their weights to bf16
        /// would be a silent precision loss, which is forbidden. Same TN mapping and
        /// same shape contract as [`Ops::gemm_bf16`]; the only difference is `CUDA_R_32F` on
        /// every operand.
        pub fn gemm_f32(
            &self,
            a: &dyn DeviceSlice,
            b: &dyn DeviceSlice,
            c: &dyn DeviceSlice,
            rows: i64,
            in_features: i64,
            out_features: i64,
        ) -> Result<(), String> {
            checked_gemm_shape(rows, in_features, out_features)?;
            let want_a = (rows * in_features) as usize * 4;
            let want_b = (out_features * in_features) as usize * 4;
            let want_c = (rows * out_features) as usize * 4;
            if a.bytes() < want_a || b.bytes() < want_b || c.bytes() < want_c {
                return Err(format!(
                    "mxh3_ops_gemm_f32: buffers too small (a {}<{}, b {}<{}, c {}<{})",
                    a.bytes(),
                    want_a,
                    b.bytes(),
                    want_b,
                    c.bytes(),
                    want_c
                ));
            }
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_gemm_f32(
                    self.ctx,
                    a.as_ptr() as *const f32,
                    b.as_ptr() as *const f32,
                    c.as_ptr() as *mut f32,
                    rows,
                    in_features,
                    out_features,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_gemm_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// Narrow `count` f32 values to bf16 with round-to-nearest-even, the C4 boundary
        /// cast out of an fp32 island.
        ///
        /// The device narrowing is `__float2bfloat16_rn`. For every FINITE value and for
        /// +/-inf it is bit-identical to the host baseline
        /// [`mxh3_engine::dit::dtype::round_bf16`], which is the same RNE bias on the f32
        /// bit pattern. The two deliberately differ on NaN: `round_bf16` masks the low 16
        /// bits (`bits &= 0xFFFF0000`, source read in `model/src/dit/dtype.rs:123-133`), so
        /// it keeps the input's sign/payload top bits and can even demote a low-payload
        /// signalling NaN to infinity, while the SM80+ `cvt.rn.bf16.f32` path is documented
        /// only as "NaN returns NaN" (`cuda_bf16.h:224`) and the portable fallback
        /// canonicalises it to `0x7fff` (`cuda_bf16.hpp:404-418`). The numeric gate compares
        /// finite values, where the correspondence is exact.
        pub fn cast_f32_bf16(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let src = count as usize * 4;
            let dst = count as usize * 2;
            if x.bytes() < src || out.bytes() < dst {
                return Err(format!(
                    "mxh3_ops_cast_f32_bf16: buffers too small (x {}<{src}, out {}<{dst})",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_cast_f32_bf16", "mxh3_cast_f32_bf16_launch", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_cast_f32_bf16(
                    self.ctx,
                    out.as_ptr(),
                    x.as_ptr() as *const f32,
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_cast_f32_bf16: {}", message(&info)));
            }
            Ok(())
        }

        /// Widen `count` bf16 values to f32 exactly (`__bfloat162float`), the C4 boundary
        /// cast into an fp32 island. Unlike [`Ops::cast_f32_bf16`] this direction is exact
        /// for every input, NaN and inf included.
        pub fn cast_bf16_f32(
            &self,
            out: &dyn DeviceSlice,
            x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            let src = count as usize * 2;
            let dst = count as usize * 4;
            if x.bytes() < src || out.bytes() < dst {
                return Err(format!(
                    "mxh3_ops_cast_bf16_f32: buffers too small (x {}<{src}, out {}<{dst})",
                    x.bytes(),
                    out.bytes()
                ));
            }
            crate::launch::ops::elementwise("mxh3_ops_cast_bf16_f32", "mxh3_cast_bf16_f32_launch", count)?;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_cast_bf16_f32(
                    self.ctx,
                    out.as_ptr() as *mut f32,
                    x.as_ptr(),
                    count,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_cast_bf16_f32: {}", message(&info)));
            }
            Ok(())
        }

        /// `(free_bytes, total_bytes)` from `cudaMemGetInfo`, for the
        /// three-way memory reconciliation (before/after plus the resident weight byte count).
        pub fn mem_info(&self) -> Result<(usize, usize), String> {
            let mut free_bytes: usize = 0;
            let mut total_bytes: usize = 0;
            let mut info = [0 as c_char; INFO_LEN];
            let status = unsafe {
                super::ffi::mxh3_ops_mem_info(
                    self.ctx,
                    &mut free_bytes,
                    &mut total_bytes,
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            if status != 0 {
                return Err(format!("mxh3_ops_mem_info: {}", message(&info)));
            }
            Ok((free_bytes, total_bytes))
        }

        /// Drive the FMHA closure on DEVICE pointers, on this context's stream.
        ///
        /// `qkv` is already in the closure's PackedQkv layout (`[sum_seq_q,
        /// heads_q + 2*heads_kv, head_dim_qk]` bf16), so nothing is packed or copied here;
        /// the glue's new `mxh3_fmha_attention_bf16_packed` entry forwards these pointers
        /// verbatim. `mask` must be `FmhaMask::Dense` for the DiT and `scale_q` is the
        /// closure's DIVISOR multiplier (`1.0` for plain attention), exactly as in
        /// [`crate::fmha::attention_f32`]. `Ok(())` means the closure ran; `0` from the glue
        /// is an unsupported configuration and `-1` a device-boundary failure, both with the
        /// glue's own reason.
        #[allow(clippy::too_many_arguments)]
        pub fn attention_packed_bf16(
            &self,
            qkv: &dyn DeviceSlice,
            o: &dyn DeviceSlice,
            cum_seq_lens_q: &dyn DeviceSlice,
            cum_seq_lens_kv: &dyn DeviceSlice,
            seq_lens_kv: &dyn DeviceSlice,
            batch: i32,
            heads_q: i32,
            heads_kv: i32,
            head_dim_qk: i32,
            head_dim_v: i32,
            max_seq_q: i32,
            max_seq_kv: i32,
            sum_seq_q: i32,
            sum_seq_kv: i32,
            scale_q: f32,
            mask: crate::fmha::FmhaMask,
        ) -> Result<(), String> {
            checked_packed_attention_geometry(
                batch,
                heads_q,
                heads_kv,
                head_dim_qk,
                head_dim_v,
                max_seq_q,
                max_seq_kv,
                sum_seq_q,
                sum_seq_kv,
            )?;
            let qkv_elems = (sum_seq_q as i128)
                * (heads_q as i128 + 2 * heads_kv as i128)
                * (head_dim_qk as i128);
            let o_elems = (sum_seq_q as i128) * (heads_q as i128) * (head_dim_v as i128);
            let len_rows = batch as i128 + 1;
            if (qkv.bytes() as i128) < qkv_elems * 2
                || (o.bytes() as i128) < o_elems * 2
                || (cum_seq_lens_q.bytes() as i128) < len_rows * 4
                || (cum_seq_lens_kv.bytes() as i128) < len_rows * 4
                || (seq_lens_kv.bytes() as i128) < (batch as i128) * 4
            {
                return Err(format!(
                    "mxh3_ops_attention_packed_bf16: buffers too small (qkv {} o {} \
                     cum_q {} cum_kv {} lens_kv {})",
                    qkv.bytes(),
                    o.bytes(),
                    cum_seq_lens_q.bytes(),
                    cum_seq_lens_kv.bytes(),
                    seq_lens_kv.bytes()
                ));
            }
            let mut info = [0 as c_char; INFO_LEN];
            let stream = unsafe { super::ffi::mxh3_ops_stream(self.ctx) };
            let status = unsafe {
                super::ffi::mxh3_fmha_attention_bf16_packed(
                    stream,
                    qkv.as_ptr(),
                    o.as_ptr(),
                    cum_seq_lens_q.as_ptr() as *const i32,
                    cum_seq_lens_kv.as_ptr() as *const i32,
                    seq_lens_kv.as_ptr() as *const i32,
                    batch,
                    heads_q,
                    heads_kv,
                    head_dim_qk,
                    head_dim_v,
                    max_seq_q,
                    max_seq_kv,
                    sum_seq_q,
                    sum_seq_kv,
                    scale_q,
                    mask.code(),
                    info.as_mut_ptr(),
                    INFO_LEN as i32,
                )
            };
            match status {
                1 => Ok(()),
                0 => Err(format!(
                    "mxh3_ops_attention_packed_bf16: unsupported: {}",
                    message(&info)
                )),
                _ => Err(format!(
                    "mxh3_ops_attention_packed_bf16: {}",
                    message(&info)
                )),
            }
        }
    }

    impl Drop for Ops {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe { super::ffi::mxh3_ops_close(self.ctx) };
                self.ctx = std::ptr::null_mut();
            }
        }
    }

    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() && !super::scratch::is_tagged(self.ptr) {
                unsafe { super::ffi::mxh3_ops_free(std::ptr::null_mut(), self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    #[allow(dead_code)]
    fn reason_is_named(reason: &str) -> bool {
        reason == NO_BACKEND_REASON
    }
}

#[cfg(not(all(feature = "cuda-ops", not(ig_no_cuda))))]
mod backend {
    use super::*;

    /// A kernel launch of the refusal stand-in: on the fake device (`crate::fake`, no-CUDA rehearsals) it is
    /// counted and succeeds without running, like a glue call through `sgl::call` (arguments not inspected);
    /// otherwise the refusal.
    fn fake_kernel() -> Result<(), String> {
        if crate::fake::enabled() {
            crate::fake::count_launch();
            return Ok(());
        }
        Err(NO_BACKEND_REASON.to_string())
    }

    /// The refusal stand-in: same API, every call reports why it cannot run.
    pub struct Ops {
        _private: (),
    }

    /// Fake-device mode only (`crate::fake`): released back to the registry.
    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if crate::fake::enabled() && !self.ptr.is_null() && !super::scratch::is_tagged(self.ptr) {
                crate::fake::free(self.ptr);
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    impl Ops {
        pub fn device_count() -> Result<i32, String> {
            if crate::fake::enabled() {
                return Ok(8);
            }
            Err(NO_BACKEND_REASON.to_string())
        }

        /// Refuses, unless the fake device is on (`crate::fake`, no-CUDA rehearsals).
        pub fn open(_device: i32) -> Result<Ops, String> {
            if crate::fake::enabled() {
                return Ok(Ops { _private: () });
            }
            Err(NO_BACKEND_REASON.to_string())
        }

        pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
            if crate::fake::enabled() {
                // the real glue's refusal (h3-ops-glue.cpp mxh3_ops_alloc; FAKE-SKIP-CHECKS A45 / B03)
                if bytes == 0 {
                    return Err("mxh3_ops_alloc: byte count must be positive".to_string());
                }
                return Ok(DeviceBuf { ptr: crate::fake::alloc(bytes), bytes });
            }
            Err(NO_BACKEND_REASON.to_string())
        }

        /// Fake device: the real backend's exact byte-count check, then the range must lie in one live allocation.
        pub fn upload(&self, dst: &dyn DeviceSlice, src: &[u8]) -> Result<(), String> {
            if crate::fake::enabled() {
                if src.len() != dst.bytes() {
                    return Err(format!(
                        "mxh3_ops_upload: source holds {} bytes but the buffer holds {}",
                        src.len(),
                        dst.bytes()
                    ));
                }
                crate::fake::check(dst.as_ptr(), dst.bytes(), "upload")?;
                crate::fake::count_upload();
                return Ok(());
            }
            fake_kernel()
        }

        /// Fake device: as [`Ops::upload`]; the destination is filled with zeros.
        pub fn download(&self, dst: &mut [u8], src: &dyn DeviceSlice) -> Result<(), String> {
            if crate::fake::enabled() {
                if dst.len() != src.bytes() {
                    return Err(format!(
                        "mxh3_ops_download: destination holds {} bytes but the buffer holds {}",
                        dst.len(),
                        src.bytes()
                    ));
                }
                crate::fake::check(src.as_ptr(), src.bytes(), "download")?;
                crate::fake::count_download();
                dst.fill(0);
                return Ok(());
            }
            fake_kernel()
        }

        pub fn sync(&self) -> Result<(), String> {
            if crate::fake::enabled() {
                return Ok(());
            }
            fake_kernel()
        }

        /// Same signature as the CUDA backend. Without the fake device no `Ops` exists (`open`
        /// refuses); null keeps declarations-only `cuda-exec` builds compiling. The fake device
        /// gets a fixed non-null token (never dereferenced).
        pub fn stream_ptr(&self) -> *mut std::ffi::c_void {
            if crate::fake::enabled() {
                return 0x5_7000 as *mut std::ffi::c_void;
            }
            std::ptr::null_mut()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _weight: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            _eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            checked_norm_shape(rows, width)?;
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_f32", "mxh3_rms_norm_launch_f32", rows)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _weight: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            _eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            checked_norm_shape(rows, width)?;
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_bf16", "mxh3_rms_norm_launch_bf16", rows)?;
            fake_kernel()
        }

        /// Refusal stand-in for `layer_norm_bf16`: the pure shape/affine/eps preconditions
        /// still refuse by their own names (a device-less build owns no buffer, so the x/out
        /// bound cannot be checked), then the missing backend is named.
        #[allow(clippy::too_many_arguments)]
        pub fn layer_norm_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            weight: &dyn DeviceSlice,
            bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            checked_layer_norm_shape(rows, width, weight.bytes(), bias.bytes(), eps)?;
            crate::launch::ops::layer_norm("mxh3_ops_layer_norm_bf16", "mxh3_layer_norm_launch_bf16", rows)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            _eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            let (flat_rows, _) = super::per_head_flat(rows, heads, head_dim)?;
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_f32", "mxh3_rms_norm_launch_f32", flat_rows)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            _eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            let (flat_rows, _) = super::per_head_flat(rows, heads, head_dim)?;
            crate::launch::ops::rms_norm("mxh3_ops_rms_norm_bf16", "mxh3_rms_norm_launch_bf16", flat_rows)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rope_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _cos_tab: &dyn DeviceSlice,
            _sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
        ) -> Result<(), String> {
            checked_rope_shape(rows, heads, head_dim, rot_dim)?;
            crate::launch::ops::rope("mxh3_ops_rope_f32", "mxh3_rope_launch_f32", rows, heads, rot_dim)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rope_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _cos_tab: &dyn DeviceSlice,
            _sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
        ) -> Result<(), String> {
            checked_rope_shape(rows, heads, head_dim, rot_dim)?;
            crate::launch::ops::rope("mxh3_ops_rope_bf16", "mxh3_rope_launch_bf16", rows, heads, rot_dim)?;
            fake_kernel()
        }

        /// Refusal stand-in for the STRIDED per-head norm: the shape / stride preconditions
        /// are still checked by name (a device-less build owns no buffer, so the addressing
        /// bound cannot be), then the missing backend is named.
        #[allow(clippy::too_many_arguments)]
        pub fn per_head_norm_strided_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _weight: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            head_stride: i64,
            row_stride: i64,
            _eps: f64,
            _fp64_accum: bool,
        ) -> Result<(), String> {
            checked_strided_dims(
                "mxh3_ops_per_head_norm_strided_bf16",
                rows,
                heads,
                head_dim,
                head_stride,
                row_stride,
            )?;
            crate::launch::ops::per_head_norm_strided("mxh3_ops_per_head_norm_strided_bf16", "mxh3_per_head_norm_strided_launch_bf16", rows, heads)?;
            fake_kernel()
        }

        /// Refusal stand-in for the STRIDED RoPE (same split as above).
        #[allow(clippy::too_many_arguments)]
        pub fn rope_strided_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _cos_tab: &dyn DeviceSlice,
            _sin_tab: &dyn DeviceSlice,
            rows: i64,
            heads: i64,
            head_dim: i64,
            rot_dim: i64,
            head_stride: i64,
            row_stride: i64,
        ) -> Result<(), String> {
            checked_strided_dims(
                "mxh3_ops_rope_strided_bf16",
                rows,
                heads,
                head_dim,
                head_stride,
                row_stride,
            )?;
            if rot_dim <= 0 || rot_dim > head_dim || rot_dim % 2 != 0 {
                return Err(format!(
                    "mxh3_ops_rope_strided_bf16: rot_dim must be a positive even number <= \
                     head_dim, got {rot_dim} (head_dim {head_dim})"
                ));
            }
            crate::launch::ops::rope("mxh3_ops_rope_strided_bf16", "mxh3_rope_strided_launch_bf16", rows, heads, rot_dim)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn silu_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_silu_f32", "mxh3_silu_launch_f32", count)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn silu_and_mul_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            rows: i64,
            ffn: i64,
        ) -> Result<(), String> {
            checked_mlp_shape(rows, ffn)?;
            crate::launch::ops::elementwise("mxh3_ops_silu_and_mul_f32", "mxh3_silu_and_mul_launch_f32", rows.saturating_mul(ffn))?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn modulate_scale_shift_f32(
            &self,
            _x: &dyn DeviceSlice,
            _scale: &dyn DeviceSlice,
            _shift: &dyn DeviceSlice,
            _indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            crate::launch::ops::elementwise("mxh3_ops_modulate_scale_shift_f32", "mxh3_modulate_scale_shift_launch_f32", rows.saturating_mul(width))?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn modulate_gate_f32(
            &self,
            _residual: &dyn DeviceSlice,
            _gate: &dyn DeviceSlice,
            _other: &dyn DeviceSlice,
            _indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            crate::launch::ops::elementwise("mxh3_ops_modulate_gate_f32", "mxh3_modulate_gate_launch_f32", rows.saturating_mul(width))?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn silu_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_silu_bf16", "mxh3_silu_launch_bf16", count)?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn silu_and_mul_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            rows: i64,
            ffn: i64,
        ) -> Result<(), String> {
            checked_mlp_shape(rows, ffn)?;
            crate::launch::ops::elementwise("mxh3_ops_silu_and_mul_bf16", "mxh3_silu_and_mul_launch_bf16", rows.saturating_mul(ffn))?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn modulate_scale_shift_bf16(
            &self,
            _x: &dyn DeviceSlice,
            _scale: &dyn DeviceSlice,
            _shift: &dyn DeviceSlice,
            _indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            crate::launch::ops::elementwise("mxh3_ops_modulate_scale_shift_bf16", "mxh3_modulate_scale_shift_launch_bf16", rows.saturating_mul(width))?;
            fake_kernel()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn modulate_gate_bf16(
            &self,
            _residual: &dyn DeviceSlice,
            _gate: &dyn DeviceSlice,
            _other: &dyn DeviceSlice,
            _indices: &dyn DeviceSlice,
            rows: i64,
            width: i64,
            table_rows: i64,
        ) -> Result<(), String> {
            checked_modulate_shape(rows, width, table_rows)?;
            crate::launch::ops::elementwise("mxh3_ops_modulate_gate_bf16", "mxh3_modulate_gate_launch_bf16", rows.saturating_mul(width))?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn row_gather_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _rows_idx: &dyn DeviceSlice,
            count: i64,
            width: i64,
            rows: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(count, width)?;
            let _ = rows;
            crate::launch::ops::elementwise("mxh3_ops_row_gather_f32", "mxh3_row_gather_launch_f32", count.saturating_mul(width))?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn row_mask_zero_f32(
            &self,
            _x: &dyn DeviceSlice,
            _keep: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(rows, width)?;
            crate::launch::ops::elementwise("mxh3_ops_row_mask_zero_f32", "mxh3_row_mask_zero_launch_f32", rows.saturating_mul(width))?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn add_f32(
            &self,
            _out: &dyn DeviceSlice,
            _a: &dyn DeviceSlice,
            _b: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_add_f32", "mxh3_add_launch_f32", count)?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn row_gather_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _rows_idx: &dyn DeviceSlice,
            count: i64,
            width: i64,
            rows: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(count, width)?;
            let _ = rows;
            crate::launch::ops::elementwise("mxh3_ops_row_gather_bf16", "mxh3_row_gather_launch_bf16", count.saturating_mul(width))?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn row_mask_zero_bf16(
            &self,
            _x: &dyn DeviceSlice,
            _keep: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_op_shape(rows, width)?;
            crate::launch::ops::elementwise("mxh3_ops_row_mask_zero_bf16", "mxh3_row_mask_zero_launch_bf16", rows.saturating_mul(width))?;
            fake_kernel()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn add_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _a: &dyn DeviceSlice,
            _b: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_add_bf16", "mxh3_add_launch_bf16", count)?;
            fake_kernel()
        }
        pub fn gemm_bf16(
            &self,
            _a: &dyn DeviceSlice,
            _b: &dyn DeviceSlice,
            _c: &dyn DeviceSlice,
            rows: i64,
            in_features: i64,
            out_features: i64,
        ) -> Result<(), String> {
            checked_gemm_shape(rows, in_features, out_features)?;
            fake_kernel()
        }

        pub fn add_row_broadcast_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_broadcast_shape(rows, width)?;
            crate::launch::ops::elementwise("mxh3_ops_add_row_broadcast_f32", "mxh3_add_row_broadcast_launch_f32", rows.saturating_mul(width))?;
            fake_kernel()
        }

        pub fn add_row_broadcast_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            _bias: &dyn DeviceSlice,
            rows: i64,
            width: i64,
        ) -> Result<(), String> {
            checked_row_broadcast_shape(rows, width)?;
            crate::launch::ops::elementwise("mxh3_ops_add_row_broadcast_bf16", "mxh3_add_row_broadcast_launch_bf16", rows.saturating_mul(width))?;
            fake_kernel()
        }

        pub fn gemm_f32(
            &self,
            _a: &dyn DeviceSlice,
            _b: &dyn DeviceSlice,
            _c: &dyn DeviceSlice,
            rows: i64,
            in_features: i64,
            out_features: i64,
        ) -> Result<(), String> {
            checked_gemm_shape(rows, in_features, out_features)?;
            fake_kernel()
        }

        pub fn cast_f32_bf16(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_cast_f32_bf16", "mxh3_cast_f32_bf16_launch", count)?;
            fake_kernel()
        }

        pub fn cast_bf16_f32(
            &self,
            _out: &dyn DeviceSlice,
            _x: &dyn DeviceSlice,
            count: i64,
        ) -> Result<(), String> {
            checked_element_count(count)?;
            crate::launch::ops::elementwise("mxh3_ops_cast_bf16_f32", "mxh3_cast_bf16_f32_launch", count)?;
            fake_kernel()
        }

        pub fn mem_info(&self) -> Result<(usize, usize), String> {
            if crate::fake::enabled() {
                let t = crate::fake::NOMINAL_TOTAL;
                return Ok((t.saturating_sub(crate::fake::live_bytes()), t));
            }
            Err(NO_BACKEND_REASON.to_string())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn attention_packed_bf16(
            &self,
            _qkv: &dyn DeviceSlice,
            _o: &dyn DeviceSlice,
            _cum_seq_lens_q: &dyn DeviceSlice,
            _cum_seq_lens_kv: &dyn DeviceSlice,
            _seq_lens_kv: &dyn DeviceSlice,
            batch: i32,
            heads_q: i32,
            heads_kv: i32,
            head_dim_qk: i32,
            head_dim_v: i32,
            max_seq_q: i32,
            max_seq_kv: i32,
            sum_seq_q: i32,
            sum_seq_kv: i32,
            _scale_q: f32,
            _mask: crate::fmha::FmhaMask,
        ) -> Result<(), String> {
            checked_packed_attention_geometry(
                batch,
                heads_q,
                heads_kv,
                head_dim_qk,
                head_dim_v,
                max_seq_q,
                max_seq_kv,
                sum_seq_q,
                sum_seq_kv,
            )?;
            fake_kernel()
        }

        /// Test-only: the refusal backend owns no device, so constructing one is the only
        /// way to exercise its named refusals on a CUDA-free host.
        #[cfg(test)]
        pub(crate) fn refusal_backend_for_tests() -> Ops {
            Ops { _private: () }
        }
    }
}

pub use backend::Ops;

/// R3 G8a: the scratch arena. A server that runs a request in phases that never overlap on the device (the
/// encoders before the DiT, the refiner, ...) carves each phase's working buffers -- buffers that carry nothing
/// from one call to the next and are written before they are read in every call -- out of ONE device allocation
/// sized to the largest phase: buffer reuse only, the kernels and their arguments are unchanged apart from the
/// addresses. Process-wide (one device per process). Off unless a phase is set: [`Ops::alloc_scratch`] is then
/// [`Ops::alloc`]. Protocol: `set_phase(Some(p))` around the loads whose working buffers belong to phase `p`,
/// then [`Ops::commit_scratch`] once, after every load and before any buffer of the arena is used (a tagged
/// buffer used earlier panics with a message). The caller orders the phases on the device (one stream, or a
/// sync at each phase boundary).
pub mod scratch {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Phases a server can name (indices 0..PHASES).
    pub const PHASES: usize = 4;
    /// Sub-allocation alignment inside the arena (the allocator's own granularity is coarser; 256 B keeps
    /// every vectorized access aligned as with a fresh allocation).
    pub const ALIGN: usize = 256;
    /// Bit set in a not-yet-resolved pointer; device and fake addresses stay below 2^48.
    const TAG: usize = 1 << 62;
    /// G8b: the region of a tagged pointer (bits 56..62) and its offset (bits 0..56). Region 0 is the scratch
    /// arena (the tag before G8b: region bits zero), region [`ALIAS`] resolves to the offset itself (a plain
    /// address held without ownership), regions [`SLAB0`].. are slabs ([`super::Slab`]).
    const REGION_SHIFT: usize = 56;
    const REGION_MASK: usize = 0x3f << REGION_SHIFT;
    const OFFSET_MASK: usize = (1 << REGION_SHIFT) - 1;
    /// G8b: tagged pointers resolving to their own offset (non-owning handles to plain allocations).
    pub const ALIAS: usize = 1;
    /// G8b: the first slab region; slabs are numbered SLAB0..REGIONS.
    pub const SLAB0: usize = 2;
    pub const REGIONS: usize = 6;

    static PHASE: AtomicUsize = AtomicUsize::new(0); // 0: off, else phase index + 1
    static BUMP: [AtomicUsize; PHASES] = [const { AtomicUsize::new(0) }; PHASES];
    /// the arena's layout is frozen (committed once; G8b: it may be released and committed again since)
    static FROZEN: AtomicBool = AtomicBool::new(false);
    /// per region: the current base (0: not resident)
    static BASES: [AtomicUsize; REGIONS] = [const { AtomicUsize::new(0) }; REGIONS];
    /// per slab region: claimed by a live `Slab`
    static CLAIMED: [AtomicBool; REGIONS] = [const { AtomicBool::new(false) }; REGIONS];

    /// Route the following [`super::Ops::alloc_scratch`] calls to phase `p` (None: plain allocations).
    pub fn set_phase(p: Option<usize>) -> Result<(), String> {
        if FROZEN.load(Ordering::SeqCst) {
            return Err("scratch arena: already committed".into());
        }
        match p {
            Some(i) if i >= PHASES => Err(format!("scratch arena: phase {i} (0..{PHASES})")),
            Some(i) => {
                PHASE.store(i + 1, Ordering::SeqCst);
                Ok(())
            }
            None => {
                PHASE.store(0, Ordering::SeqCst);
                Ok(())
            }
        }
    }

    /// The bytes each phase has claimed so far.
    pub fn sizes() -> [usize; PHASES] {
        std::array::from_fn(|i| BUMP[i].load(Ordering::SeqCst))
    }

    /// The arena's size: the largest phase.
    pub fn bytes() -> usize {
        sizes().into_iter().max().unwrap_or(0)
    }

    /// Whether the arena's layout is frozen (committed at least once).
    pub fn committed() -> bool {
        FROZEN.load(Ordering::SeqCst)
    }

    /// G8b: whether the arena is on the device now (committed and not released).
    pub fn resident() -> bool {
        BASES[0].load(Ordering::SeqCst) != 0
    }

    /// A tagged pointer for `bytes` in the current phase, or None when no phase is set.
    pub(crate) fn reserve(bytes: usize) -> Option<*mut c_void> {
        let p = PHASE.load(Ordering::SeqCst);
        if p == 0 {
            return None;
        }
        let at = BUMP[p - 1].fetch_add(bytes.max(1).div_ceil(ALIGN) * ALIGN, Ordering::SeqCst);
        Some((TAG | at) as *mut c_void)
    }

    pub(crate) fn commit(base: *mut c_void) {
        PHASE.store(0, Ordering::SeqCst);
        FROZEN.store(true, Ordering::SeqCst);
        BASES[0].store(base as usize, Ordering::SeqCst);
    }

    /// G8b: the layout is frozen with the arena off the device.
    pub(crate) fn freeze() {
        PHASE.store(0, Ordering::SeqCst);
        FROZEN.store(true, Ordering::SeqCst);
    }

    /// G8b: the arena leaves the device (its buffers panic when used until the next commit).
    pub(crate) fn uncommit() {
        BASES[0].store(0, Ordering::SeqCst);
    }

    pub(crate) fn is_tagged(p: *mut c_void) -> bool {
        (p as usize) & TAG != 0
    }

    /// A non-owning pointer to the same bytes: a tagged pointer as is, a plain address tagged [`ALIAS`].
    pub(crate) fn alias(p: *mut c_void) -> *mut c_void {
        let v = p as usize;
        if v & TAG != 0 || v == 0 {
            return p;
        }
        assert!(v & !OFFSET_MASK == 0, "scratch: address {v:#x} does not fit an alias");
        (TAG | (ALIAS << REGION_SHIFT) | v) as *mut c_void
    }

    /// A tagged pointer at `offset` of slab `region`.
    pub(crate) fn slab_ptr(region: usize, offset: usize) -> *mut c_void {
        debug_assert!((SLAB0..REGIONS).contains(&region) && offset & !OFFSET_MASK == 0);
        (TAG | (region << REGION_SHIFT) | offset) as *mut c_void
    }

    pub(crate) fn claim(region: usize) -> Result<(), String> {
        if !(SLAB0..REGIONS).contains(&region) {
            return Err(format!("slab: region {region} ({SLAB0}..{REGIONS})"));
        }
        if CLAIMED[region].swap(true, Ordering::SeqCst) {
            return Err(format!("slab: region {region} already has a slab"));
        }
        Ok(())
    }

    pub(crate) fn unclaim(region: usize) {
        BASES[region].store(0, Ordering::SeqCst);
        CLAIMED[region].store(false, Ordering::SeqCst);
    }

    pub(crate) fn base(region: usize) -> *mut c_void {
        BASES[region].load(Ordering::SeqCst) as *mut c_void
    }

    pub(crate) fn set_base(region: usize, base: *mut c_void) {
        BASES[region].store(base as usize, Ordering::SeqCst);
    }

    /// The device address of a (possibly tagged) pointer.
    pub(crate) fn resolve(p: *mut c_void) -> *mut c_void {
        let v = p as usize;
        if v & TAG == 0 {
            return p;
        }
        let region = (v & REGION_MASK) >> REGION_SHIFT;
        let off = v & OFFSET_MASK;
        if region == ALIAS {
            return off as *mut c_void;
        }
        let base = BASES[region].load(Ordering::SeqCst);
        if region == 0 {
            assert!(base != 0, "scratch arena: a buffer of the arena was used while it is not committed \
                                (before Ops::commit_scratch, or after Ops::release_scratch)");
        } else {
            assert!(base != 0, "slab {region}: a buffer of the slab was used while the slab is evicted");
        }
        (base + off) as *mut c_void
    }
}

/// G8b: one device allocation whose buffers are tagged with its region, so it can leave the device (evict) and
/// come back at another address (restore) without touching the buffers carved out of it: every use resolves
/// against the slab's current base. Carving is a bump allocator (256 B alignment) up to the capacity fixed at
/// creation; the bytes are the caller's (an eviction keeps nothing).
pub struct Slab {
    region: usize,
    cap: usize,
    used: usize,
    buf: Option<DeviceBuf>,
}

impl Slab {
    /// Allocates `cap` bytes for `region` (one of scratch::SLAB0..scratch::REGIONS, one live slab per region).
    pub fn new(ops: &Ops, region: usize, cap: usize) -> Result<Slab, String> {
        scratch::claim(region)?;
        let buf = match ops.alloc(cap.max(1)) {
            Ok(b) => b,
            Err(e) => {
                scratch::unclaim(region);
                return Err(e);
            }
        };
        scratch::set_base(region, buf.ptr);
        Ok(Slab { region, cap, used: 0, buf: Some(buf) })
    }

    /// The next `bytes` (256 B aligned), as a tagged buffer that frees nothing on drop.
    pub fn carve(&mut self, bytes: usize) -> Result<DeviceBuf, String> {
        let at = self.used.div_ceil(scratch::ALIGN) * scratch::ALIGN;
        let end = at + bytes.max(1);
        if end > self.cap {
            return Err(format!("slab {}: {bytes} bytes at {at} exceed the capacity of {} bytes", self.region,
                               self.cap));
        }
        self.used = end;
        Ok(DeviceBuf { ptr: scratch::slab_ptr(self.region, at), bytes })
    }

    pub fn region(&self) -> usize {
        self.region
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Bytes carved so far (with alignment).
    pub fn used(&self) -> usize {
        self.used
    }

    pub fn resident(&self) -> bool {
        self.buf.is_some()
    }

    /// The whole allocation (None while evicted), e.g. for the swap-in copy and all-gather.
    pub fn whole(&self) -> Option<&DeviceBuf> {
        self.buf.as_ref()
    }

    /// Frees the device memory; the carved buffers panic when used until [`Slab::restore`].
    pub fn evict(&mut self) {
        scratch::set_base(self.region, std::ptr::null_mut());
        self.buf = None;
    }

    /// Allocates the capacity again (content undefined: the caller refills it) and points the region at it.
    pub fn restore(&mut self, ops: &Ops) -> Result<(), String> {
        if self.buf.is_some() {
            return Err(format!("slab {}: already resident", self.region));
        }
        let buf = ops.alloc(self.cap.max(1))?;
        scratch::set_base(self.region, buf.ptr);
        self.buf = Some(buf);
        Ok(())
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        self.buf = None;
        scratch::unclaim(self.region);
    }
}

impl Ops {
    /// A working buffer of the current scratch phase ([`scratch`]); a plain [`Ops::alloc`] when no phase is set.
    pub fn alloc_scratch(&self, bytes: usize) -> Result<DeviceBuf, String> {
        if bytes == 0 || scratch::committed() {
            return self.alloc(bytes);
        }
        match scratch::reserve(bytes) {
            Some(ptr) => Ok(DeviceBuf { ptr, bytes }),
            None => self.alloc(bytes),
        }
    }

    /// Allocate the arena (the largest phase) and resolve every scratch buffer into it. Returns the arena, which
    /// the caller keeps for the process lifetime, or None when no phase claimed anything.
    pub fn commit_scratch(&self) -> Result<Option<DeviceBuf>, String> {
        if scratch::committed() {
            return Err("scratch arena: already committed".into());
        }
        let n = scratch::bytes();
        if n == 0 {
            scratch::set_phase(None)?;
            return Ok(None);
        }
        let arena = self.alloc(n)?;
        scratch::commit(arena.ptr);
        Ok(Some(arena))
    }

    /// G8b: freezes the arena's layout without allocating it (a combined server starts with the arena off the
    /// device); [`Ops::recommit_scratch`] puts it on the device. Returns its size (0: no phase claimed anything,
    /// nothing frozen).
    pub fn freeze_scratch(&self) -> Result<usize, String> {
        if scratch::committed() {
            return Err("scratch arena: already committed".into());
        }
        let n = scratch::bytes();
        if n == 0 {
            scratch::set_phase(None)?;
            return Ok(0);
        }
        scratch::freeze();
        Ok(n)
    }

    /// G8b: the arena leaves the device (the caller drops the buffer `commit_scratch` / `recommit_scratch`
    /// returned, after this). Its buffers panic when used until [`Ops::recommit_scratch`].
    pub fn release_scratch(&self, arena: DeviceBuf) -> Result<(), String> {
        if !scratch::resident() {
            return Err("scratch arena: not on the device".into());
        }
        if arena.ptr != scratch::base(0) || arena.bytes != scratch::bytes() {
            return Err("scratch arena: release of a buffer that is not the arena".into());
        }
        scratch::uncommit();
        drop(arena);
        Ok(())
    }

    /// G8b: allocates the arena again (same layout, possibly another address; content undefined, as every
    /// buffer of the arena is written before it is read).
    pub fn recommit_scratch(&self) -> Result<DeviceBuf, String> {
        if !scratch::committed() || scratch::resident() {
            return Err("scratch arena: recommit needs a released arena".into());
        }
        let arena = self.alloc(scratch::bytes())?;
        scratch::commit(arena.ptr);
        Ok(arena)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_shaped_gemm_is_rejected_before_any_device_call() {
        let error = checked_gemm_shape(0, 8, 8).expect_err("rows=0 must be rejected");
        assert!(error.contains("must be positive"), "{error}");
        assert!(checked_gemm_shape(4, 0, 8).is_err());
        assert!(checked_gemm_shape(4, 8, 0).is_err());
        assert!(checked_gemm_shape(-1, 8, 8).is_err());
        assert!(checked_gemm_shape(4, 8, 8).is_ok());
    }

    #[test]
    fn a_zero_shaped_norm_is_rejected_before_any_device_call() {
        assert!(checked_norm_shape(0, 64).is_err());
        assert!(checked_norm_shape(4, 0).is_err());
        assert!(checked_norm_shape(-2, 64).is_err());
        assert!(checked_norm_shape(4, 64).is_ok());
    }

    /// The LayerNorm validator is pure, so every NAMED refusal the op-surface contract
    /// pins is asserted by its exact string
    /// here, with no device. `[rows, width] = [3, 4]` bf16 needs `4*2 = 8` bytes of weight
    /// and of bias.
    #[test]
    fn a_layer_norm_shape_affine_or_eps_is_refused_by_name() {
        assert!(checked_layer_norm_shape(3, 4, 8, 8, 1e-5).is_ok());
        assert!(
            checked_layer_norm_shape(3, 4, 64, 64, 0.0).is_ok(),
            "eps == 0 is a legal (if degenerate) LayerNorm"
        );
        assert!(
            checked_layer_norm_shape(3, 4, 64, 64, 1e-5).is_ok(),
            "buffers longer than the width are legal"
        );
        let error = checked_layer_norm_shape(0, 4, 8, 8, 1e-5).expect_err("rows = 0");
        assert_eq!(
            error,
            "mxh3_ops_layer_norm: rows/width must be positive, got 0/4"
        );
        let error = checked_layer_norm_shape(3, 0, 8, 8, 1e-5).expect_err("width = 0");
        assert_eq!(
            error,
            "mxh3_ops_layer_norm: rows/width must be positive, got 3/0"
        );
        assert!(checked_layer_norm_shape(-2, 4, 8, 8, 1e-5).is_err());
        assert!(checked_layer_norm_shape(3, -4, 8, 8, 1e-5).is_err());
        let error = checked_layer_norm_shape(3, 4, 7, 8, 1e-5).expect_err("weight short");
        assert_eq!(error, "mxh3_ops_layer_norm: weight holds 7 bytes, need 8");
        let error = checked_layer_norm_shape(3, 4, 8, 7, 1e-5).expect_err("bias short");
        assert_eq!(error, "mxh3_ops_layer_norm: bias holds 7 bytes, need 8");
        let error = checked_layer_norm_shape(3, 4, 8, 8, -1e-5).expect_err("negative eps");
        assert_eq!(
            error,
            format!(
                "mxh3_ops_layer_norm: eps must be a non-negative number, got {}",
                -1e-5f64
            )
        );
        let error = checked_layer_norm_shape(3, 4, 8, 8, f64::NAN).expect_err("NaN eps");
        assert!(
            error.contains("eps must be a non-negative number"),
            "NaN eps must be refused, got: {error}"
        );
        // The bound scales with the width: 8 elements need 16 bytes.
        assert!(checked_layer_norm_shape(2, 8, 16, 16, 1e-5).is_ok());
        assert!(checked_layer_norm_shape(2, 8, 15, 16, 1e-5).is_err());
        assert!(checked_layer_norm_shape(2, 8, 16, 15, 1e-5).is_err());
    }

    #[test]
    fn the_per_head_norm_flattens_to_rows_times_heads() {
        assert_eq!(per_head_flat(4, 56, 128).unwrap(), (224, 128));
        assert_eq!(per_head_flat(1, 1, 1).unwrap(), (1, 1));
        assert!(per_head_flat(4, 0, 128).is_err());
        assert!(per_head_flat(4, 56, 0).is_err());
        assert!(per_head_flat(0, 56, 128).is_err());
    }

    #[test]
    fn an_odd_or_oversized_rotation_is_rejected() {
        assert!(checked_rope_shape(4, 56, 128, 96).is_ok());
        assert!(checked_rope_shape(4, 56, 128, 95).is_err(), "odd rot_dim");
        assert!(
            checked_rope_shape(4, 56, 128, 130).is_err(),
            "rot_dim > head_dim"
        );
        assert!(checked_rope_shape(4, 56, 128, 0).is_err());
        assert!(checked_rope_shape(0, 56, 128, 96).is_err());
        assert!(checked_rope_shape(4, 56, 128, -2).is_err());
    }

    /// The STRIDED q/k validator is the check step 6j's defect did not have: the packed
    /// layout's `(head_stride, row_stride)` addressing must stay inside the view, and a
    /// stride that would run past the end must be a NAMED refusal, not an out-of-bounds read.
    ///
    /// Geometry: the shipped DiT (`rows = 64`, `heads = 56`, `head_dim = 128`,
    /// `inner = 7168`, packed row `3*inner = 21504`). q's view is the whole buffer; k's view
    /// is the tail that starts `inner` elements in.
    #[test]
    fn a_strided_per_head_norm_outside_the_view_is_refused_by_name() {
        let (rows, heads, head_dim) = (64i64, 56i64, 128i64);
        let inner = heads * head_dim;
        let row_stride = 3 * inner;
        let packed_elements = (rows * row_stride) as usize;
        // The last element index the packed addressing touches, relative to the view start.
        let span = ((rows - 1) * row_stride + (heads - 1) * head_dim + (head_dim - 1)) as usize;
        assert!(
            checked_per_head_norm_strided_shape(
                rows,
                heads,
                head_dim,
                head_dim,
                row_stride,
                packed_elements
            )
            .is_ok(),
            "q addressing must fit the whole packed buffer"
        );
        let k_elements = packed_elements - inner as usize;
        assert!(
            checked_per_head_norm_strided_shape(
                rows, heads, head_dim, head_dim, row_stride, k_elements
            )
            .is_ok(),
            "k addressing must fit the tail view"
        );
        // The exact bound: an `elements`-element view holds indices `0..elements`, so it must
        // have at least `span + 1` elements. `span` alone is the out-of-bounds boundary.
        assert!(checked_per_head_norm_strided_shape(
            rows,
            heads,
            head_dim,
            head_dim,
            row_stride,
            span + 1
        )
        .is_ok());
        let error =
            checked_per_head_norm_strided_shape(rows, heads, head_dim, head_dim, row_stride, span)
                .expect_err("the last element index == elements is out of range");
        assert!(error.contains("outside a"), "{error}");
        assert!(error.contains("row_stride"), "{error}");
        assert!(
            error.contains("mxh3_ops_per_head_norm_strided_bf16"),
            "{error}"
        );
        // The contiguous view step 6j actually used (`rows*inner` elements) is FAR too small
        // for the packed addressing; that overrun is exactly what the missing check let pass.
        let buggy_view = (rows * inner) as usize;
        let error = checked_per_head_norm_strided_shape(
            rows, heads, head_dim, head_dim, row_stride, buggy_view,
        )
        .expect_err("the contiguous rows*inner view cannot hold the packed q addressing");
        assert!(error.contains("outside a"), "{error}");
        assert!(
            error.contains(&format!("{buggy_view}-element view")),
            "{error}"
        );
        // The contiguous op's shape is exactly (head_stride, row_stride) = (head_dim, inner)
        // over a `rows*inner` buffer, and it must still validate.
        let contiguous_elements = (rows * inner) as usize;
        assert!(checked_per_head_norm_strided_shape(
            rows,
            heads,
            head_dim,
            head_dim,
            inner,
            contiguous_elements
        )
        .is_ok());
        // A `head_stride` smaller than `head_dim` would make adjacent heads overlap.
        let error = checked_per_head_norm_strided_shape(
            rows,
            heads,
            head_dim,
            head_dim / 2,
            row_stride,
            packed_elements,
        )
        .expect_err("head_stride < head_dim");
        assert!(error.contains("smaller than head_dim"), "{error}");
        // Every non-positive dimension / stride is a named refusal.
        for bad in [
            checked_per_head_norm_strided_shape(0, heads, head_dim, head_dim, row_stride, 4096),
            checked_per_head_norm_strided_shape(rows, 0, head_dim, head_dim, row_stride, 4096),
            checked_per_head_norm_strided_shape(rows, heads, 0, head_dim, row_stride, 4096),
            checked_per_head_norm_strided_shape(rows, heads, head_dim, 0, row_stride, 4096),
            checked_per_head_norm_strided_shape(rows, heads, head_dim, head_dim, 0, 4096),
            checked_per_head_norm_strided_shape(rows, heads, head_dim, -head_dim, row_stride, 4096),
            checked_per_head_norm_strided_shape(rows, heads, head_dim, head_dim, -row_stride, 4096),
        ] {
            let error = bad.expect_err("a non-positive shape must be refused");
            assert!(
                error.contains("mxh3_ops_per_head_norm_strided_bf16"),
                "{error}"
            );
        }
    }

    /// The STRIDED RoPE validator: same addressing bound as the norm, plus the contiguous
    /// RoPE's own `rot_dim` domain (positive, even, `<= head_dim`).
    #[test]
    fn a_strided_rope_outside_the_view_is_refused_by_name() {
        let (rows, heads, head_dim, rot_dim) = (64i64, 56i64, 128i64, 96i64);
        let inner = heads * head_dim;
        let row_stride = 3 * inner;
        let packed_elements = (rows * row_stride) as usize;
        let span = ((rows - 1) * row_stride + (heads - 1) * head_dim + (head_dim - 1)) as usize;
        assert!(checked_rope_strided_shape(
            rows,
            heads,
            head_dim,
            rot_dim,
            head_dim,
            row_stride,
            packed_elements
        )
        .is_ok());
        let k_elements = packed_elements - inner as usize;
        assert!(
            checked_rope_strided_shape(
                rows, heads, head_dim, rot_dim, head_dim, row_stride, k_elements
            )
            .is_ok(),
            "k's rotated pairs must fit the tail view"
        );
        // The exact bound, and the buggy contiguous view from step 6j.
        assert!(checked_rope_strided_shape(
            rows,
            heads,
            head_dim,
            rot_dim,
            head_dim,
            row_stride,
            span + 1
        )
        .is_ok());
        let error =
            checked_rope_strided_shape(rows, heads, head_dim, rot_dim, head_dim, row_stride, span)
                .expect_err("the last element index == elements is out of range");
        assert!(error.contains("outside a"), "{error}");
        assert!(error.contains("mxh3_ops_rope_strided_bf16"), "{error}");
        let buggy_view = (rows * inner) as usize;
        let error = checked_rope_strided_shape(
            rows, heads, head_dim, rot_dim, head_dim, row_stride, buggy_view,
        )
        .expect_err("the contiguous rows*inner view cannot hold the packed q addressing");
        assert!(error.contains("outside a"), "{error}");
        // The contiguous shape is exactly (head_stride, row_stride) = (head_dim, inner) over a
        // `rows*inner` buffer, and it must still validate.
        let contiguous_elements = (rows * inner) as usize;
        assert!(checked_rope_strided_shape(
            rows,
            heads,
            head_dim,
            rot_dim,
            head_dim,
            inner,
            contiguous_elements
        )
        .is_ok());
        // rot_dim's domain: odd / oversized / non-positive are all refused.
        for bad_rot in [95i64, 130, 0, -2] {
            let error = checked_rope_strided_shape(
                rows,
                heads,
                head_dim,
                bad_rot,
                head_dim,
                row_stride,
                packed_elements,
            )
            .expect_err("a bad rot_dim must be refused");
            assert!(error.contains("rot_dim"), "{error}");
        }
        let error = checked_rope_strided_shape(
            rows,
            heads,
            head_dim,
            rot_dim,
            head_dim / 2,
            row_stride,
            packed_elements,
        )
        .expect_err("head_stride < head_dim");
        assert!(error.contains("smaller than head_dim"), "{error}");
        for bad in [
            checked_rope_strided_shape(0, heads, head_dim, rot_dim, head_dim, row_stride, 4096),
            checked_rope_strided_shape(rows, 0, head_dim, rot_dim, head_dim, row_stride, 4096),
            checked_rope_strided_shape(rows, heads, 0, rot_dim, head_dim, row_stride, 4096),
            checked_rope_strided_shape(rows, heads, head_dim, rot_dim, 0, row_stride, 4096),
            checked_rope_strided_shape(rows, heads, head_dim, rot_dim, head_dim, 0, 4096),
        ] {
            let error = bad.expect_err("a non-positive shape must be refused");
            assert!(error.contains("mxh3_ops_rope_strided_bf16"), "{error}");
        }
    }

    #[test]
    fn a_zero_or_negative_elementwise_count_is_rejected() {
        assert!(checked_element_count(1).is_ok());
        assert!(checked_element_count(0).is_err());
        assert!(checked_element_count(-3).is_err());
    }

    #[test]
    fn a_degenerate_mlp_shape_is_rejected() {
        assert!(checked_mlp_shape(8, 14336).is_ok());
        assert!(checked_mlp_shape(0, 14336).is_err());
        assert!(checked_mlp_shape(8, 0).is_err());
    }

    #[test]
    fn a_degenerate_modulation_shape_is_rejected() {
        assert!(checked_modulate_shape(8, 5376, 6).is_ok());
        assert!(checked_modulate_shape(0, 5376, 6).is_err());
        assert!(checked_modulate_shape(8, 0, 6).is_err());
        assert!(checked_modulate_shape(8, 5376, 0).is_err());
    }

    /// The index table is built once on the host; an out-of-range row would otherwise be a
    /// silent read past the modulation table on the device.
    #[test]
    fn an_out_of_range_modulation_index_is_rejected_by_name() {
        assert!(checked_modulation_indices(&[0, 1, 5], 6).is_ok());
        let error = checked_modulation_indices(&[0, 6], 6).expect_err("idx 6 is outside [0, 6)");
        assert!(error.contains("row 1 indexes 6"), "{error}");
        assert!(checked_modulation_indices(&[-1], 6).is_err());
        assert!(checked_modulation_indices(&[], 0).is_err());
    }

    #[test]
    fn a_degenerate_row_op_shape_is_rejected() {
        assert!(checked_row_op_shape(4, 32).is_ok());
        assert!(checked_row_op_shape(0, 32).is_err());
        assert!(checked_row_op_shape(4, 0).is_err());
    }

    /// The gathered rows index the SOURCE buffer; the same host-side contract as the
    /// modulation table, and the same reason: the device kernel reads without re-checking.
    #[test]
    fn a_gathered_row_outside_the_source_is_rejected_by_name() {
        assert!(checked_row_indices(&[0, 3, 7], 8).is_ok());
        let error = checked_row_indices(&[0, 8], 8).expect_err("row 8 is outside [0, 8)");
        assert!(error.contains("slot 1 selects row 8"), "{error}");
        assert!(checked_row_indices(&[-1], 8).is_err());
        assert!(checked_row_indices(&[], 0).is_err());
    }

    #[test]
    fn the_backend_name_states_which_mode_this_build_carries() {
        let name = backend_name();
        assert!(
            name == "cuda" || name == "none(declarations-only)",
            "{name}"
        );
    }

    #[test]
    fn the_refusal_reason_is_named_and_not_empty() {
        assert!(
            NO_BACKEND_REASON.contains("cuda-ops"),
            "{NO_BACKEND_REASON}"
        );
        assert!(
            NO_BACKEND_REASON.contains("declarations-only"),
            "{NO_BACKEND_REASON}"
        );
        assert!(
            NO_BACKEND_REASON.contains("IG_NO_CUDA"),
            "{NO_BACKEND_REASON}"
        );
    }

    /// Whether or not this build carries the device backend, opening a device is never a
    /// silent success: it either opens for real or says why it cannot.
    #[test]
    fn opening_a_device_is_never_a_silent_success() {
        match Ops::open(0) {
            Ok(_ops) => {
                assert_eq!(
                    backend_name(),
                    "cuda",
                    "only a CUDA build may open a device"
                );
            }
            Err(reason) => {
                assert!(!reason.is_empty(), "a refusal must carry a message");
            }
        }
    }

    /// The sub-range check is pure, so the boundary that decides whether a view exists is
    /// testable without a device.
    #[test]
    fn a_view_past_the_end_of_its_parent_is_refused_by_name() {
        assert!(checked_view_range(64, 0, 64).is_ok(), "the whole buffer");
        assert!(checked_view_range(64, 16, 48).is_ok(), "the tail");
        assert!(
            checked_view_range(64, 16, 49).is_err(),
            "one byte past the end"
        );
        assert!(checked_view_range(64, 65, 0).is_err(), "empty past the end");
        // A zero-length view inside the parent is a legal "no work" request.
        assert!(checked_view_range(64, 0, 0).is_ok());
        assert!(checked_view_range(64, 64, 0).is_ok());
        assert!(
            checked_view_range(0, 0, 0).is_ok(),
            "an empty parent allows an empty view"
        );
        let error = checked_view_range(64, 48, 32).expect_err("48 + 32 > 64");
        assert!(
            error.contains("[48, 80) is outside a 64-byte buffer"),
            "{error}"
        );
        // Overflow-safe: a wrapped end must not read as "in range".
        let error = checked_view_range(usize::MAX, usize::MAX, 1).expect_err("overflow");
        assert!(error.contains("overflows usize"), "{error}");
    }

    /// A fabricated, pointer-less buffer (there is no device here) is enough to exercise
    /// `view`: it computes a pointer and a length, and the range decision happens before any
    /// dereference.
    #[test]
    fn a_device_view_is_a_non_owning_sub_range() {
        let parent = DeviceBuf {
            ptr: std::ptr::null_mut(),
            bytes: 128,
        };
        let tail = parent.view(64, 64).expect("the tail fits");
        assert_eq!(tail.bytes(), 64);
        let empty = parent.view(128, 0).expect("an empty view at the end fits");
        assert_eq!(empty.bytes(), 0);
        let error = parent.view(96, 64).err().expect("96 + 64 > 128");
        assert!(error.contains("outside a 128-byte buffer"), "{error}");
    }

    #[test]
    fn a_degenerate_row_broadcast_shape_is_rejected() {
        assert!(
            checked_row_broadcast_shape(3, 4).is_ok(),
            "DESIGN 11.2's small shape"
        );
        assert!(checked_row_broadcast_shape(0, 4).is_err());
        assert!(checked_row_broadcast_shape(3, 0).is_err());
        assert!(checked_row_broadcast_shape(-1, 4).is_err());
        assert!(checked_row_broadcast_shape(3, -4).is_err());
        let error = checked_row_broadcast_shape(0, 4).expect_err("rows=0");
        assert!(error.contains("must be positive"), "{error}");
    }

    #[test]
    fn a_bad_packed_attention_geometry_is_rejected_before_any_ffi_call() {
        // The H3 DiT shape: batch 2, 56 heads (MHA), head_dim 128, docs 128 and 64.
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 128, 128, 128, 192, 192).is_ok());
        // GQA is representable only when heads_q is a whole multiple of heads_kv.
        assert!(checked_packed_attention_geometry(2, 56, 8, 128, 128, 128, 128, 192, 192).is_ok());
        let error = checked_packed_attention_geometry(2, 56, 3, 128, 128, 128, 128, 192, 192)
            .expect_err("56 % 3 != 0");
        assert!(error.contains("multiple of heads_kv"), "{error}");
        assert!(
            checked_packed_attention_geometry(0, 56, 56, 128, 128, 128, 128, 192, 192).is_err()
        );
        assert!(checked_packed_attention_geometry(2, 0, 56, 128, 128, 128, 128, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 0, 128, 128, 128, 128, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 0, 128, 128, 128, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 0, 128, 128, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 128, 0, 128, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 128, 128, 0, 192, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 128, 128, 128, 0, 192).is_err());
        assert!(checked_packed_attention_geometry(2, 56, 56, 128, 128, 128, 128, 192, 0).is_err());
    }

    /// Every new entry point refuses with the SAME named reason on a host that carries no
    /// device backend. The test only exists where the refusal backend does, so the CUDA
    /// build never fabricates an `Ops`.
    #[cfg(not(all(feature = "cuda-ops", not(ig_no_cuda))))]
    #[test]
    fn every_new_refusal_method_names_the_missing_backend() {
        let ops = Ops::refusal_backend_for_tests();
        let buffer = || DeviceBuf {
            ptr: std::ptr::null_mut(),
            bytes: 0,
        };
        // `layer_norm_bf16` also checks the affine byte bounds, so its fixture has to be a
        // legal width (4 bf16 = 8 bytes) for the refusal to reach the backend.
        let affine = || DeviceBuf {
            ptr: std::ptr::null_mut(),
            bytes: 8,
        };
        let mask = crate::fmha::FmhaMask::Dense;
        let cases = [
            ops.add_row_broadcast_f32(&buffer(), &buffer(), &buffer(), 3, 4),
            ops.add_row_broadcast_bf16(&buffer(), &buffer(), &buffer(), 3, 4),
            ops.gemm_f32(&buffer(), &buffer(), &buffer(), 4, 8, 8),
            ops.cast_f32_bf16(&buffer(), &buffer(), 4),
            ops.cast_bf16_f32(&buffer(), &buffer(), 4),
            ops.layer_norm_bf16(&buffer(), &buffer(), &affine(), &affine(), 3, 4, 1e-5, true),
            ops.per_head_norm_strided_bf16(
                &buffer(),
                &buffer(),
                &buffer(),
                64,
                56,
                128,
                128,
                21504,
                1e-5,
                true,
            ),
            ops.rope_strided_bf16(
                &buffer(),
                &buffer(),
                &buffer(),
                &buffer(),
                64,
                56,
                128,
                96,
                128,
                21504,
            ),
            ops.attention_packed_bf16(
                &buffer(),
                &buffer(),
                &buffer(),
                &buffer(),
                &buffer(),
                2,
                56,
                56,
                128,
                128,
                128,
                128,
                192,
                192,
                1.0,
                mask,
            ),
        ];
        for (index, case) in cases.iter().enumerate() {
            let reason = case.as_ref().expect_err("a device-less build must refuse");
            assert!(!reason.is_empty(), "case {index} has an empty refusal");
            assert_eq!(reason.as_str(), NO_BACKEND_REASON, "case {index}");
        }
        let reason = ops.mem_info().expect_err("a device-less build must refuse");
        assert_eq!(reason.as_str(), NO_BACKEND_REASON);
    }
}
