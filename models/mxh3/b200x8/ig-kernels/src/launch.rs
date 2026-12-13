//! CUDA launch-configuration limits, checked on the host before every glue launch (R3 G8a).
//!
//! The fake device (`crate::fake`, no-CUDA rehearsals) never runs the glue, so a launch the B200 would refuse with
//! cudaErrorInvalidConfiguration / CUDA_ERROR_INVALID_VALUE (the G8a E1 rerun: `rope_table` with 67,160 rows on
//! gridDim.y) passed every rehearsal. Each Rust wrapper of a glue entry therefore recomputes the glue's launch
//! geometry from its arguments -- the same formula, the same clamps, the same early returns -- and calls [`check`]
//! before `call(...)`, so the real device and the fake device refuse the same launches with the same text.
//! Where a glue or its kernel relies on 32-bit index math for an argument-dependent quantity, the matching bound is
//! checked as well ([`bound`]); each such check cites the line that needs it.
//!
//! [`SITES`] lists every launch point of the H3-authored sources under `cuda/` (the 90 `<<<...>>>` launches, the
//! driver-API launches of the prebuilt cubins and their shared launch helpers, and the one runtime copy audit C
//! counts); a test counts the launch tokens of every source and fails until a new launch is added to the registry.
//! Not covered (see reports/mxh3/r3/g8a/LAUNCH-AUDIT.md): register / occupancy limits, runtime memory, launches
//! inside libraries (cuBLAS / cuBLASLt / cuDNN / FA4 objects / the vendored FMHA closure), kernel-internal
//! correctness assumptions.
//! English-only code.

/// gridDim.x limit (compute capability >= 3.0).
pub const GRID_X_MAX: i64 = 2_147_483_647;
/// gridDim.y / gridDim.z limit.
pub const GRID_YZ_MAX: i64 = 65_535;
/// Threads per block.
pub const BLOCK_THREADS_MAX: i64 = 1024;
/// blockDim.x / blockDim.y limit.
pub const BLOCK_XY_MAX: i64 = 1024;
/// blockDim.z limit.
pub const BLOCK_Z_MAX: i64 = 64;
/// Dynamic shared memory per block without cudaFuncAttributeMaxDynamicSharedMemorySize.
pub const SMEM_MAX: i64 = 48 * 1024;
/// Dynamic shared memory per block with the opt-in (B200, sm_100: 227 KiB).
pub const SMEM_OPTIN_MAX: i64 = 232_448;
pub const I32_MAX: i64 = i32::MAX as i64;
pub const U32_MAX: i64 = u32::MAX as i64;
/// Upper bound of `occupancy * SM count` for the persistent grids (B200: 148 SMs, at most 32 resident blocks per
/// SM). The glue launches min(needed, occupancy * SMs): any cap >= 1 gives the same pass / fail as the device's
/// own cap, because the minimum is valid exactly when `needed` >= 1.
pub const PERSISTENT_CAP: i64 = 148 * 32;

/// One launch: grid and block in (x, y, z), dynamic shared memory in bytes, and whether the kernel opted in to
/// more than 48 KiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [i64; 3],
    pub block: [i64; 3],
    pub smem: i64,
    pub optin: bool,
}

impl Launch {
    /// A one-dimensional grid and block.
    pub const fn x(grid: i64, block: i64, smem: i64) -> Launch {
        Launch { grid: [grid, 1, 1], block: [block, 1, 1], smem, optin: false }
    }
    /// Any grid and block, no opt-in.
    pub const fn new(grid: [i64; 3], block: [i64; 3], smem: i64) -> Launch {
        Launch { grid, block, smem, optin: false }
    }
}

/// Refuse a launch the device would refuse: any dimension below 1 or above its limit, more than 1024 threads, or
/// dynamic shared memory outside 0..=48 KiB (0..=227 KiB with the opt-in). The text is
/// "<what>: <glue>: invalid argument (<limit, values>)", the way `call` words a glue's launch error.
pub fn check(what: &str, glue: &str, l: &Launch) -> Result<(), String> {
    let bad = |why: String| Err(format!("{what}: {glue}: invalid argument ({why})"));
    let [gx, gy, gz] = l.grid;
    if !(1..=GRID_X_MAX).contains(&gx) {
        return bad(format!("gridDim.x {gx} outside 1..{GRID_X_MAX}"));
    }
    if !(1..=GRID_YZ_MAX).contains(&gy) || !(1..=GRID_YZ_MAX).contains(&gz) {
        return bad(format!("gridDim.y {gy}, gridDim.z {gz} outside 1..{GRID_YZ_MAX}"));
    }
    let [bx, by, bz] = l.block;
    if !(1..=BLOCK_XY_MAX).contains(&bx) || !(1..=BLOCK_XY_MAX).contains(&by) {
        return bad(format!("blockDim.x {bx}, blockDim.y {by} outside 1..{BLOCK_XY_MAX}"));
    }
    if !(1..=BLOCK_Z_MAX).contains(&bz) {
        return bad(format!("blockDim.z {bz} outside 1..{BLOCK_Z_MAX}"));
    }
    if bx * by * bz > BLOCK_THREADS_MAX {
        return bad(format!("blockDim ({bx}, {by}, {bz}) = {} threads above {BLOCK_THREADS_MAX}", bx * by * bz));
    }
    let cap = if l.optin { SMEM_OPTIN_MAX } else { SMEM_MAX };
    if !(0..=cap).contains(&l.smem) {
        let how = if l.optin { "with" } else { "without" };
        return bad(format!("dynamic shared memory {} B outside 0..{cap} ({how} opt-in)", l.smem));
    }
    Ok(())
}

/// [`check`] on each launch, in order; returns them for the caller's tests.
pub fn check_all(what: &str, glue: &str, launches: Vec<Launch>) -> Result<Vec<Launch>, String> {
    for l in &launches {
        check(what, glue, l)?;
    }
    Ok(launches)
}

/// A 32-bit index bound the glue or its kernel relies on: `value` must lie in 0..=max.
pub fn bound(what: &str, glue: &str, name: &str, value: i64, max: i64) -> Result<(), String> {
    if !(0..=max).contains(&value) {
        return Err(format!("{what}: {glue}: {name} {value} outside 0..{max} (32-bit index math)"));
    }
    Ok(())
}

/// ceil(a / b) the way the glue writes it in int64: (a + b - 1) / b, truncating toward zero; products saturate.
pub fn cdiv(a: i64, b: i64) -> i64 {
    a.saturating_add(b - 1) / b
}

/// Saturating product (a shape product never wraps into a valid-looking value).
pub fn prod(v: &[i64]) -> i64 {
    v.iter().fold(1i64, |a, &b| a.saturating_mul(b))
}

/// `h3_grid_for` (h3-ops-kernels.cu:835): ceil(work / 256), clamped to 1..=2^31-1.
pub fn grid_ops(work: i64) -> i64 {
    cdiv(work, 256).clamp(1, GRID_X_MAX)
}

/// `grid_for` of h3-aten-kernels.cu:201, h3-aten-decode.cu:42 and h3-aten-audio-enc.cu:78 (identical):
/// ceil(n / threads), at least 1, at most 65535 * 16 (the kernels are grid-stride loops).
pub fn grid_aten(n: i64, threads: i64) -> i64 {
    let b = cdiv(n, threads);
    if b < 65535 * 16 { b.max(1) } else { 65535 * 16 }
}

/// `grid_for` of h3-aten-vision.cu:72: ceil(n / threads), at least 1, then static_cast<unsigned> (modulo 2^32,
/// mirrored exactly: the callers clamp the result again, and a count that wraps to 0 fails the launch).
pub fn grid_vision(n: i64, threads: i64) -> i64 {
    cdiv(n, threads).max(1) as u32 as i64
}

/// `grid_for` of h3-aten-encoder.cu:188 is ceil(n / threads) cast to unsigned without a clamp; its kernels are
/// not grid-stride, so the count is kept in int64 here (a count a 32-bit cast would wrap is above gridDim.x's
/// limit and refused, instead of launching a grid that silently skips elements).
pub fn grid_encoder(n: i64, threads: i64) -> i64 {
    cdiv(n, threads)
}

/// h3-ops-kernels.cu (Rust: `ops::Ops`; every launcher uses 256 threads and no dynamic shared memory).
pub mod ops {
    use super::*;

    /// rms_norm_rows_kernel (:541/:543/:572/:574): grid.x = static_cast<unsigned>(rows). The glue has no
    /// rows <= 2^31-1 check (the layer norm has one); a rows count a 32-bit cast would wrap is refused here.
    pub fn rms_norm(what: &str, glue: &str, rows: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(rows, 256, 0)])
    }
    /// layer_norm_rows_kernel (:621/:623): grid.x = rows (the glue refuses rows > 2^31-1 itself, :610).
    pub fn layer_norm(what: &str, glue: &str, rows: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(rows, 256, 0)])
    }
    /// per_head_norm_strided_kernel (:693/:696): grid.x = rows * heads (glue :683 refuses > 2^31-1).
    pub fn per_head_norm_strided(what: &str, glue: &str, rows: i64, heads: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(rows.saturating_mul(heads), 256, 0)])
    }
    /// rope_from_cache_kernel / rope_strided_kernel (:731/:764/:813): grid.x = static_cast<int>(ceil(rows * heads *
    /// (rot_dim / 2) / 256)), not clamped (the kernels are grid-stride; the int cast overflows past (2^31-1) * 256).
    pub fn rope(what: &str, glue: &str, rows: i64, heads: i64, rot_dim: i64) -> Result<Vec<Launch>, String> {
        let work = prod(&[rows, heads, rot_dim / 2]);
        check_all(what, glue, vec![Launch::x(cdiv(work, 256), 256, 0)])
    }
    /// The elementwise launchers (:861..:1204): `h3_grid_for(work)`, 256 threads.
    pub fn elementwise(what: &str, glue: &str, work: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(grid_ops(work), 256, 0)])
    }
}

/// h3-aten-kernels.cu (Rust: `sgl::aten`).
pub mod aten {
    use super::*;

    /// rms_norm_bf16_kernel (:226): grid rows (static_cast<unsigned>), block (32, 4), shared 4 * 3 / 2 * 4 = 24 B.
    /// The kernel takes n as int (:228).
    pub fn rms_norm_bf16(what: &str, rows: i64, n: i64) -> Result<Vec<Launch>, String> {
        bound(what, "rms_norm", "n", n, I32_MAX)?;
        check_all(what, "rms_norm", vec![Launch::new([rows, 1, 1], [32, 4, 1], 24)])
    }
    /// cast / silu / add / euler (:233..:284): `grid_for(n, 256)`, 256 threads.
    pub fn elementwise(what: &str, glue: &str, n: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(grid_aten(n, 256), 256, 0)])
    }
    /// time_freqs_kernel (:255): grid (half + 127) / 128, 128 threads.
    pub fn time_freqs(what: &str, half: i32) -> Result<Vec<Launch>, String> {
        check_all(what, "time_freqs", vec![Launch::x(cdiv(half as i64, 128), 128, 0)])
    }
    /// rope_table_kernel (:269): grid ((3 nf + 127) / 128, rows), 128 threads; one launch of `rows` rows.
    pub fn rope_table(what: &str, rows: i32, nf: i32) -> Result<Vec<Launch>, String> {
        check_all(what, "rope_table", vec![Launch::new([cdiv(3 * nf as i64, 128), rows as i64, 1], [128, 1, 1], 0)])
    }
    /// time_sincos_kernel (:277): grid ((half + 127) / 128, m), 128 threads.
    pub fn time_sincos(what: &str, m: i32, half: i32) -> Result<Vec<Launch>, String> {
        check_all(what, "time_sincos", vec![Launch::new([cdiv(half as i64, 128), m as i64, 1], [128, 1, 1], 0)])
    }
    /// copy_rows_kernel (:299/:302): nothing when rows or width is 0; elem_bytes 2 or 4; `grid_for(rows * width)`.
    pub fn copy_rows(what: &str, elem_bytes: i32, rows: i64, width: i64) -> Result<Vec<Launch>, String> {
        if rows == 0 || width == 0 {
            return Ok(vec![]);
        }
        if elem_bytes != 2 && elem_bytes != 4 {
            return Err(format!("{what}: copy_rows: elem_bytes {elem_bytes}"));
        }
        check_all(what, "copy_rows", vec![Launch::x(grid_aten(rows.saturating_mul(width), 256), 256, 0)])
    }
}

/// h3-aten-encoder.cu (Rust: `sgl::aten`, the text encoder). Not grid-stride: one thread per element.
pub mod enc {
    use super::*;

    /// rmsnorm_native_bf16_kernel (:237): block (bw, bh) from Reduce.cuh's config, grid ceil(rows / bh), shared
    /// 4 * bw * bh when bw > 32. The glue refuses rows <= 0 and configs it does not replicate; the kernel's row
    /// index (blockIdx.x * blockDim.y + threadIdx.y, :56) and its rows / n arguments (:241) are int.
    pub fn rmsnorm_native(what: &str, rows: i64, n: i64) -> Result<Vec<Launch>, String> {
        let cfg = if rows <= 0 { None } else { crate::sgl::aten::mean_lastdim_config_host(rows, n) };
        let Some((bw, bh)) = cfg else {
            return Err(format!("{what}: rmsnorm_native: unsupported shape rows={rows} n={n}"));
        };
        let (bw, bh) = (bw as i64, bh as i64);
        bound(what, "rmsnorm_native", "rows", rows, I32_MAX)?;
        bound(what, "rmsnorm_native", "n", n, I32_MAX)?;
        let smem = if bw > 32 { 4 * bw * bh } else { 0 };
        check_all(what, "rmsnorm_native", vec![Launch::new([cdiv(rows, bh), 1, 1], [bw, bh, 1], smem)])
    }
    /// mrope_table_kernel (:245): grid ceil(rows * 64 / 256).
    pub fn mrope_table(what: &str, rows: i32) -> Result<Vec<Launch>, String> {
        check_all(what, "mrope_table", vec![Launch::x(grid_encoder(rows as i64 * 64, 256), 256, 0)])
    }
    /// mrope_neox_bf16_kernel (:253): grid ceil(tokens * heads * 64 / 256).
    pub fn mrope_neox(what: &str, tokens: i32, heads: i32) -> Result<Vec<Launch>, String> {
        check_all(what, "mrope_neox", vec![Launch::x(grid_encoder(prod(&[tokens as i64, heads as i64, 64]), 256), 256, 0)])
    }
    /// silu_mul_bf16_kernel (:260) / embedding_bf16_kernel (:268): grid ceil(rows * width / 256).
    pub fn rows_width(what: &str, glue: &str, rows: i64, width: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(grid_encoder(rows.saturating_mul(width), 256), 256, 0)])
    }
}

/// h3-aten-decode.cu (Rust: `sgl::dec`).
pub mod dec {
    use super::*;

    /// weight_norm_first_dim_kernel (:421): grid rows (unsigned), 256 threads, shared 256 * 4 = 1024 B; the
    /// kernel's row_start = row * row_size is int (:76) and row_size is passed as int (:424).
    pub fn weight_norm(what: &str, rows: i64, row_size: i64) -> Result<Vec<Launch>, String> {
        bound(what, "weight_norm", "rows * row_size", rows.saturating_mul(row_size), I32_MAX)?;
        check_all(what, "weight_norm", vec![Launch::x(rows, 256, 1024)])
    }
    /// The grid-stride launchers with `grid_for(n, 256)` (add_channel, mul_channel, frames_u8, add_channel_f16,
    /// mul_scalar, add, clamp, exp, the casts, cos_sin_f16, permute_copy, tile_assemble, replication_pad1d).
    pub fn elementwise(what: &str, glue: &str, n: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(grid_aten(n, 256), 256, 0)])
    }
    /// depthwise_conv1d_kernel (:439): `grid_for(total, 512)`, 512 threads; channels, in_w, out_w, k and stride are
    /// passed as int (:441-442).
    pub fn depthwise_conv1d(what: &str, batch: i64, channels: i64, in_w: i64, k: i64, stride: i64)
                            -> Result<Vec<Launch>, String> {
        if stride < 1 {
            return Err(format!("{what}: depthwise_conv1d: stride {stride} below 1"));
        }
        let out_w = (in_w - k) / stride + 1;
        for (name, v) in [("channels", channels), ("in_w", in_w), ("out_w", out_w), ("k", k), ("stride", stride)] {
            bound(what, "depthwise_conv1d", name, v, I32_MAX)?;
        }
        check_all(what, "depthwise_conv1d", vec![Launch::x(grid_aten(prod(&[batch, channels, out_w]), 512), 512, 0)])
    }
    /// permute_copy_f32_kernel (:525): the glue refuses ndim outside 1..8, then `grid_for(prod(sizes), 256)`.
    pub fn permute_copy(what: &str, sizes: &[i64]) -> Result<Vec<Launch>, String> {
        if sizes.is_empty() || sizes.len() > 8 {
            return Err(format!("{what}: permute_copy: ndim {} not in 1..8", sizes.len()));
        }
        elementwise(what, "permute_copy", prod(sizes))
    }
    /// layer_norm_f32_kernel (:586): grid rows (unsigned), block (32, 4), shared 24 B; n passed as int (:589).
    pub fn layer_norm(what: &str, rows: i64, n: i64) -> Result<Vec<Launch>, String> {
        bound(what, "layer_norm", "n", n, I32_MAX)?;
        check_all(what, "layer_norm", vec![Launch::new([rows, 1, 1], [32, 4, 1], 24)])
    }
}

/// h3-aten-vae-enc.cu (Rust: `sgl::dec::group_norm_f32`, `sgl::dec::reflection_pad3d_f32`).
pub mod vae_enc {
    use super::*;

    /// The three launches of mxh3_aten_group_norm_f32 after its shape checks (`sgl::dec::group_norm_check`, which
    /// holds numel and n * groups to INT32_MAX: GroupNormApplyKernel takes numel as int, :388):
    /// RowwiseMoments (:377) grid n * groups, block D * HxW < 512 ? 32 : 512; ComputeFusedParams (:382) grid
    /// ceil(n * c / 256), 256; GroupNormApply<128, 2> (:388) grid ceil(numel / 256), 128.
    pub fn group_norm(what: &str, n: i64, c: i64, hxw: i64, groups: i64) -> Result<Vec<Launch>, String> {
        crate::sgl::dec::group_norm_check(n, c, hxw, groups)?;
        let d = c / groups;
        let moments = if d * hxw < 512 { 32 } else { 512 };
        let numel = prod(&[n, c, hxw]);
        check_all(what, "group_norm_f32", vec![
            Launch::x(n * groups, moments, 0),
            Launch::x(cdiv(n * c, 256), 256, 0),
            Launch::x(cdiv(numel, 256), 128, 0),
        ])
    }
    /// reflection_pad3d_out_kernel (:430) after the glue's checks (shape > 0, pads >= 0 and < the axis, input
    /// numel <= INT32_MAX: canUse32BitIndexMath, :409): grid (ceil(plane / 256), min(c - y, 65535), min(n - z,
    /// 65535)) over 65,535-row chunks of c (y) and n (z), block min(plane, 256).
    pub fn reflection_pad3d(what: &str, n: i64, c: i64, d: i64, h: i64, w: i64, pads: [i64; 6])
                            -> Result<Vec<Launch>, String> {
        let fail = |t: &str| Err(format!("{what}: reflection_pad3d_f32: {t}"));
        if n <= 0 || c <= 0 || d <= 0 || h <= 0 || w <= 0 {
            return fail("bad shape");
        }
        if pads.iter().any(|&p| p < 0) {
            return fail("negative padding is not replicated");
        }
        let [l, r, t, b, f, k] = pads;
        if !(l < w && r < w) || !(t < h && b < h) || !(f < d && k < d) {
            return fail("padding size should be less than the corresponding input dimension");
        }
        if prod(&[n, c, d, h, w]) > I32_MAX {
            return fail("input must fit into 32-bit index math");
        }
        let plane = prod(&[d + f + k, h + t + b, w + l + r]);
        let mut v = Vec::new();
        let mut y = 0;
        while y < c {
            let mut z = 0;
            while z < n {
                v.push(Launch::new([cdiv(plane, 256), (c - y).min(65535), (n - z).min(65535)], [plane.min(256), 1, 1], 0));
                z += 65535;
            }
            y += 65535;
        }
        check_all(what, "reflection_pad3d_f32", v)
    }
}

/// h3-aten-audio-enc.cu (Rust: `sgl::aenc`).
pub mod aenc {
    use super::*;

    /// The grid-stride launchers with `grid_for(n, 256)` (bias_fill, add_scalar, reciprocal, sin, square, mul,
    /// gelu_tanh, add_mask, mean_heads).
    pub fn elementwise(what: &str, glue: &str, n: i64) -> Result<Vec<Launch>, String> {
        check_all(what, glue, vec![Launch::x(grid_aten(n, 256), 256, 0)])
    }
    /// im2col_kernel (:474): grid (num_kernels - 1) / 1024 + 1, 1024 threads; the glue refuses num_kernels <= 0
    /// and more than 0x7fffffff blocks with "im2col: bad size".
    pub fn im2col(what: &str, channels: i64, width_col: i64) -> Result<Vec<Launch>, String> {
        let nk = channels.saturating_mul(width_col);
        let blocks = (nk - 1) / 1024 + 1;
        if nk <= 0 || blocks > I32_MAX {
            return Err(format!("{what}: im2col: bad size"));
        }
        check_all(what, "im2col", vec![Launch::x(blocks, 1024, 0)])
    }
    /// mxh3_aenc_safe_softmax_f32: the glue's checks (cols 1..1024, rows 1..INT32_MAX), then
    /// softmax_warp_forward (:364, dispatch_softmax_forward: block (min(next_pow2(cols), 32), 128 / that),
    /// grid ceil(rows / (warps_per_block * batches_per_warp))) and safe_fixup_kernel (:543, `grid_for(rows,
    /// 256)`). The kernel's first_batch * stride and idx_offset are int (:214, :220): rows * cols <= INT32_MAX.
    pub fn safe_softmax(what: &str, rows: i64, cols: i64) -> Result<Vec<Launch>, String> {
        if !(1..=1024).contains(&cols) || !(1..=I32_MAX).contains(&rows) {
            return Err(format!("{what}: safe_softmax: cols outside 1..1024 (persistent softmax only)"));
        }
        bound(what, "softmax_warp_forward", "rows * cols", rows * cols, I32_MAX)?;
        let npow2 = (cols as u64).next_power_of_two() as i64;
        let warp = npow2.min(32);
        let batches_per_warp = if npow2 <= 128 { 2 } else { 1 };
        let warps_per_block = 128 / warp;
        let blocks = cdiv(rows, warps_per_block * batches_per_warp);
        let mut v = check_all(what, "softmax_warp_forward", vec![Launch::new([blocks, 1, 1], [warp, warps_per_block, 1], 0)])?;
        v.extend(check_all(what, "safe_softmax fixup", vec![Launch::x(grid_aten(rows, 256), 256, 0)])?);
        Ok(v)
    }
    /// adaptive_avg_pool1d_kernel (:563): the glue refuses sizes outside 1..INT32_MAX (they are passed as int),
    /// then `grid_for(planes * osize, 256)`.
    pub fn adaptive_avg_pool1d(what: &str, planes: i64, isize: i64, osize: i64) -> Result<Vec<Launch>, String> {
        if !(1..=I32_MAX).contains(&isize) || !(1..=I32_MAX).contains(&osize) {
            return Err(format!("{what}: adaptive_avg_pool1d: bad sizes"));
        }
        elementwise(what, "adaptive_avg_pool1d", planes.saturating_mul(osize))
    }
}

/// h3-aten-vision.cu (Rust: `sgl::aten`, the vision tower).
pub mod vision {
    use super::*;

    /// layer_norm_bf16_kernel (:334): the glue refuses rows outside 1..2^31-1; grid rows, block (32, 4), 24 B.
    pub fn layer_norm_bf16(what: &str, rows: i64) -> Result<Vec<Launch>, String> {
        check_all(what, "layer_norm_bf16", vec![Launch::new([rows, 1, 1], [32, 4, 1], 24)])
    }
    /// gelu_tanh / gelu_erf (:343/:351): nothing for n <= 0, else min(grid_for(n, 256), 65535 * 16).
    pub fn gelu(what: &str, glue: &str, n: i64) -> Result<Vec<Launch>, String> {
        if n <= 0 {
            return Ok(vec![]);
        }
        check_all(what, glue, vec![Launch::x(grid_vision(n, 256).min(65535 * 16), 256, 0)])
    }
    /// vision_rotary_bf16_kernel (:370): the glue's shape check, nothing for 0 tokens, then
    /// min(grid_for(tokens * heads * d, 256), 65535 * 16).
    pub fn rotary(what: &str, tokens: i64, heads: i32, d: i32, x_row_stride: i64) -> Result<Vec<Launch>, String> {
        if tokens < 0 || heads <= 0 || d <= 0 || d % 2 != 0 || x_row_stride < heads as i64 * d as i64 {
            return Err(format!("{what}: vision_rotary_bf16: bad shape (d even, row stride >= heads * d)"));
        }
        if tokens == 0 {
            return Ok(vec![]);
        }
        let n = prod(&[tokens, heads as i64, d as i64]);
        check_all(what, "vision_rotary_bf16", vec![Launch::x(grid_vision(n, 256).min(65535 * 16), 256, 0)])
    }
    /// vision_rope_table_kernel (:382): the glue refuses rows <= 0 / odd dim; grid ceil(rows * dim / 2 / 256)
    /// unclamped and the kernel is not grid-stride (kept in int64, see [`grid_encoder`]).
    pub fn rope_table(what: &str, rows: i32, dim: i32) -> Result<Vec<Launch>, String> {
        if rows <= 0 || dim <= 0 || dim % 2 != 0 {
            return Err(format!("{what}: vision_rope_table: bad shape"));
        }
        check_all(what, "vision_rope_table", vec![Launch::x(cdiv(rows as i64 * (dim as i64 / 2), 256), 256, 0)])
    }
}

/// h3-sgl-glue.cpp (Rust: `sgl::Sgl`): cuLaunchKernelEx through `launch()` (:157), grid (gx, gy, 1), block (b, 1, 1).
pub mod sgl {
    use super::*;

    /// _rmsnorm_indexed_scale_shift_kernel (:279): the glue refuses rows outside int (fits_i32, :265) and launches
    /// nothing for 0 rows; grid rows, 8 warps, shared 32 B.
    pub fn rmsnorm_indexed_scale_shift(what: &str, rows: i64) -> Result<Vec<Launch>, String> {
        bound(what, "rmsnorm", "rows", rows, I32_MAX)?;
        if rows == 0 {
            return Ok(vec![]);
        }
        check_all(what, "rmsnorm", vec![Launch::x(rows, 256, 32)])
    }
    /// _indexed_gate_bf16_kernel (:304) / _indexed_scale_shift_bf16_kernel (:329): rows and hidden fit int (glue
    /// :291 / :316), nothing for 0 rows; grid (rows, ceil(hidden / 2048)), 4 warps. hidden above 65,535 * 2048
    /// would put more than 65,535 tiles on gridDim.y.
    pub fn indexed_rows_tiles(what: &str, glue: &str, rows: i64, hidden: i64) -> Result<Vec<Launch>, String> {
        bound(what, glue, "rows", rows, I32_MAX)?;
        bound(what, glue, "hidden", hidden, I32_MAX)?;
        if rows == 0 {
            return Ok(vec![]);
        }
        check_all(what, glue, vec![Launch::new([rows, cdiv(hidden, 2048), 1], [128, 1, 1], 0)])
    }
    /// _pack_qkv_destination_major_kernel (:372), vendored with IDX64 = False: the glue requires
    /// max(out_numel, max input offset) <= INT32_MAX (:343-350, ulysses_qkv_triton.py:115-121) and launches
    /// nothing for total 0; grid ceil(rows * heads * head_size / 1024), 8 warps.
    /// `s` = [q_row, q_head, k_row, k_head, v_row, v_head].
    pub fn pack_qkv(what: &str, rows: i64, heads: i64, head_size: i64, world: i64, s: [i64; 6])
                    -> Result<Vec<Launch>, String> {
        if world <= 0 || heads % world != 0 {
            return Err(format!("{what}: pack_qkv: heads must divide by world"));
        }
        let local_heads = heads / world;
        let total = prod(&[rows, heads, head_size]);
        let out_numel = prod(&[world, rows, local_heads, 3, head_size]);
        let max_in = (0..3).map(|i| (rows - 1).saturating_mul(s[2 * i]).saturating_add((heads - 1).saturating_mul(s[2 * i + 1]))
            .saturating_add(head_size)).max().unwrap_or(0).max(0);
        bound(what, "pack_qkv", "max(out_numel, max input offset)", out_numel.max(max_in), I32_MAX)?;
        bound(what, "pack_qkv", "rows", rows, I32_MAX)?;
        if total == 0 {
            return Ok(vec![]);
        }
        check_all(what, "pack_qkv", vec![Launch::x(cdiv(total, 1024), 256, 0)])
    }
    /// fused_qknorm_rope_half_warp (:402): nothing for 0 tokens or 0 heads; the kernel's work count
    /// (qo + kv) * tokens and num_tokens are uint32 (SGLang 0.5.23 qknorm_rope.cuh:255, glue :390-394);
    /// grid min(occupancy * SMs, ceil(ceil(rows / 2) / 8)), 256 threads.
    pub fn qknorm_rope(what: &str, tokens: i64, qo_heads: i64, kv_heads: i64) -> Result<Vec<Launch>, String> {
        if tokens == 0 || (qo_heads == 0 && kv_heads == 0) {
            return Ok(vec![]);
        }
        let rows = (qo_heads + kv_heads).saturating_mul(tokens);
        bound(what, "qknorm_rope", "(qo_heads + kv_heads) * tokens", rows, U32_MAX)?;
        let needed = cdiv(cdiv(rows, 2), 8);
        check_all(what, "qknorm_rope", vec![Launch::x(needed.min(PERSISTENT_CAP), 256, 0)])
    }
    /// fused_qknorm_half_warp (:436): num_rows = (qo + kv) * tokens is cast to uint32 by the glue (:423; the
    /// kernel's work index is uint32, qknorm.cuh:48/:91); nothing when that count is 0 (grid 0 returns early);
    /// grid min(SMs * occupancy, ceil(ceil(rows / 2) / 4)), 128 threads.
    pub fn qknorm(what: &str, tokens: i64, qo_heads: i64, kv_heads: i64) -> Result<Vec<Launch>, String> {
        let rows = (qo_heads + kv_heads).saturating_mul(tokens);
        bound(what, "qknorm", "(qo_heads + kv_heads) * tokens", rows, U32_MAX)?;
        if rows == 0 {
            return Ok(vec![]);
        }
        check_all(what, "qknorm", vec![Launch::x(cdiv(cdiv(rows, 2), 4).min(PERSISTENT_CAP), 128, 0)])
    }
    /// usp_merge_heads_vec_kernel (:453): nothing for numel 0; grid min(ceil(numel / 8 / 256), 65535), 256.
    pub fn usp_merge_heads(what: &str, world: i64, seq: i64, batch: i64, local_heads: i64, head_dim: i64)
                           -> Result<Vec<Launch>, String> {
        let numel = prod(&[world, seq, batch, local_heads, head_dim]);
        if numel == 0 {
            return Ok(vec![]);
        }
        check_all(what, "usp_merge_heads", vec![Launch::x(cdiv(numel / 8, 256).min(65535), 256, 0)])
    }
    /// act_and_mul_kernel (:480, and h3-sgl-vae-glue.cpp:350): nothing for 0 tokens; items = tokens * hidden / 16,
    /// grid ceil(items / 256), 256. The glue checks items <= UINT32_MAX, but the kernel's uint32 input offset
    /// token_id * (2 * num_vecs) + offset (+ num_vecs for `up`) reaches 2 * items (SGLang 0.5.23
    /// activation.cuh:96, :100), so 2 * items <= UINT32_MAX is required.
    pub fn act_and_mul(what: &str, glue: &str, tokens: i64, hidden: i64) -> Result<Vec<Launch>, String> {
        if tokens == 0 {
            return Ok(vec![]);
        }
        let items = tokens.saturating_mul(hidden / 16);
        bound(what, glue, "2 * items", items.saturating_mul(2), U32_MAX)?;
        check_all(what, glue, vec![Launch::x(cdiv(items, 256), 256, 0)])
    }
}

/// h3-sgl-vae-glue.cpp (Rust: `sgl::vae::Vae`): cuLaunchKernelEx through `launch()` (:148), grid (gx, 1, 1).
pub mod vae {
    use super::*;

    /// _rmsnorm_kernel (:235, shared 32 B) / _scale_add_rmsnorm_kernel (:255, shared 8192 B): rows in 0..INT32_MAX
    /// (glue :226 / :245), nothing for 0 rows; grid rows, 8 warps.
    pub fn rmsnorm(what: &str, glue: &str, rows: i64, smem: i64) -> Result<Vec<Launch>, String> {
        bound(what, glue, "rows", rows, I32_MAX)?;
        if rows == 0 {
            return Ok(vec![]);
        }
        check_all(what, glue, vec![Launch::x(rows, 256, smem)])
    }
    /// _fused_scaled_residual_add_exact_kernel (:290): numel must be b * 1797 * 2048 for a vendored b in 1..=6
    /// (the glue refuses any other); grid ceil(numel / 1024), 4 warps, shared 4096 B.
    pub fn scaled_residual_add(what: &str, numel: i64) -> Result<Vec<Launch>, String> {
        if !(1..=6).any(|b| numel == b * 1797 * 2048) {
            return Err(format!("{what}: vae scaled_residual_add: numel {numel} has no vendored cubin"));
        }
        check_all(what, "vae scaled_residual_add", vec![Launch::x(cdiv(numel, 1024), 128, 4096)])
    }
    /// fused_qknorm_rope_warp (:323): nothing for 0 tokens or 0 heads; work count (qo + kv) * tokens uint32
    /// (qknorm_rope.cuh:255, glue :312); grid min(occupancy * SMs, ceil(works / 8)), 256 threads.
    pub fn qknorm_rope(what: &str, tokens: i64, qo_heads: i64, kv_heads: i64) -> Result<Vec<Launch>, String> {
        if tokens == 0 || (qo_heads == 0 && kv_heads == 0) {
            return Ok(vec![]);
        }
        let works = (qo_heads + kv_heads).saturating_mul(tokens);
        bound(what, "vae qknorm_rope", "(qo_heads + kv_heads) * tokens", works, U32_MAX)?;
        check_all(what, "vae qknorm_rope", vec![Launch::x(cdiv(works, 8).min(PERSISTENT_CAP), 256, 0)])
    }
    /// temporal_blend_write_kernel (:390): the glue's range check, then total = B * C * count * H * W / 4, nothing
    /// for 0, refused above UINT32_MAX (:382); grid ceil(total / 256), 256.
    pub fn temporal_blend_write(what: &str, part: &[i64; 5], overlap: &[i64; 5], out: &[i64; 5], start: i64,
                                count: i64, extent: i64) -> Result<Vec<Launch>, String> {
        if start < 0 || count < 0 || extent < 0 || count > part[2] || start + count > out[2] || extent > overlap[2]
            || extent > part[2] {
            return Err(format!("{what}: vae temporal_blend_write: start / count / extent out of range"));
        }
        let total = prod(&[part[0], part[1], count, part[3], part[4]]) / 4;
        if total == 0 {
            return Ok(vec![]);
        }
        if total > U32_MAX {
            return Err(format!("{what}: vae temporal_blend_write: work items exceed uint32 indexing"));
        }
        check_all(what, "vae temporal_blend_write", vec![Launch::x(cdiv(total, 256), 256, 0)])
    }
    /// denorm_clamp_kernel (:419): 3 channels; total = B * 3 * T * H * W / 4, nothing for 0, refused above
    /// UINT32_MAX (:410); grid ceil(total / 256), 256.
    pub fn denorm_clamp(what: &str, sizes: &[i64; 5]) -> Result<Vec<Launch>, String> {
        if sizes[1] != 3 {
            return Err(format!("{what}: vae denorm_clamp: expected 3 channels"));
        }
        let total = prod(&[sizes[0], 3, sizes[2], sizes[3], sizes[4]]) / 4;
        if total == 0 {
            return Ok(vec![]);
        }
        if total > U32_MAX {
            return Err(format!("{what}: vae denorm_clamp: work items exceed uint32 indexing"));
        }
        check_all(what, "vae denorm_clamp", vec![Launch::x(cdiv(total, 256), 256, 0)])
    }
}

/// h3-nnc-glue.cpp (Rust: `sgl::dec::snakebeta`).
pub mod nnc {
    use super::*;

    /// fused_add_reciprocal_mul_sin_pow_mul_add (:76): grid static_cast<unsigned>(ceil(batch * channels * len /
    /// 512)), 512 threads, not clamped (a total of 0 is a grid of 0).
    pub fn snakebeta(what: &str, batch: i64, channels: i64, len: i64) -> Result<Vec<Launch>, String> {
        check_all(what, "snakebeta", vec![Launch::x(cdiv(prod(&[batch, channels, len]), 512), 512, 0)])
    }
}

/// h3-sgl-mxfp8-glue.cpp (Rust: `sgl::Mx`): cuLaunchKernelEx through `launch()` (:130), grid (gx, gy, 1), block
/// warps * 32 and shared bytes from the variant table (kVariants).
pub mod mx {
    use super::*;

    /// _mxfp8_quant_kernel (:237): k % 32 and rows >= 0 (glue :221), nothing for 0 rows, every int argument fits
    /// int (:226); grid (ceil(rows / 32), ceil((k / 32) / 8)), 4 warps, shared 256 B.
    pub fn quant(what: &str, rows: i64, k: i64, stride_x: i64) -> Result<Vec<Launch>, String> {
        if k % 32 != 0 || rows < 0 {
            return Err(format!("{what}: mx_quant: k must be a multiple of 32"));
        }
        if rows == 0 {
            return Ok(vec![]);
        }
        for (name, v) in [("rows", rows), ("k", k), ("stride_x", stride_x)] {
            bound(what, "mx_quant", name, v, I32_MAX)?;
        }
        check_all(what, "mx_quant", vec![Launch::new([cdiv(rows, 32), cdiv(k / 32, 8), 1], [128, 1, 1], 256)])
    }
    /// _indexed_scale_shift_mxfp8_kernel (:266): rows fit int (:257), nothing for 0 rows; grid (rows, 1), 8 warps,
    /// shared 8192 B (keep_bf16, JIDMAEEPXF) or 256 B (O7MM5NWWS7).
    pub fn scale_shift(what: &str, rows: i64, keep_bf16: bool) -> Result<Vec<Launch>, String> {
        if rows < 0 {
            return Err(format!("{what}: mx_scale_shift: hidden must be a multiple of 32 with next_power_of_2(hidden) = 8192"));
        }
        if rows == 0 {
            return Ok(vec![]);
        }
        bound(what, "mx_scale_shift", "rows", rows, I32_MAX)?;
        check_all(what, "mx_scale_shift", vec![Launch::new([rows, 1, 1], [256, 1, 1], if keep_bf16 { 8192 } else { 256 })])
    }
    /// _silu_mul_mxfp8_kernel (:293): n % 32 and rows >= 0 (glue :276), nothing for 0 rows, ints fit int (:284);
    /// block_r = rows <= 1024 ? 4 : 16, grid (ceil(pad128(rows) / block_r), ceil((n / 32) / 8)), 4 warps, shared
    /// 32 B (block_r 4) or 128 B (block_r 16).
    pub fn silu_mul(what: &str, rows: i64, n: i64, stride_row: i64) -> Result<Vec<Launch>, String> {
        if n % 32 != 0 || rows < 0 {
            return Err(format!("{what}: mx_silu_mul: n must be a multiple of 32"));
        }
        if rows == 0 {
            return Ok(vec![]);
        }
        for (name, v) in [("rows", rows), ("n", n), ("stride_row", stride_row)] {
            bound(what, "mx_silu_mul", name, v, I32_MAX)?;
        }
        let block_r = if rows <= 1024 { 4 } else { 16 };
        let padded = cdiv(rows, 128) * 128;
        let smem = if block_r == 4 { 32 } else { 128 };
        check_all(what, "mx_silu_mul", vec![Launch::new([cdiv(padded, block_r), cdiv(n / 32, 8), 1], [128, 1, 1], smem)])
    }
}

/// h3-sgl-fp8attn-glue.cpp (Rust: `sgl::Fa8`): constant persistent grid (148 programs, 4 warps, 16 B).
pub mod fa8 {
    use super::*;

    /// _per_tensor_quant_fp8_kernel (:175): the glue requires n in 1..=INT32_MAX, n % 16 == 0 (:124: n is passed as
    /// int32); the grid itself is constant.
    pub fn quant(what: &str, n: i64) -> Result<Vec<Launch>, String> {
        if n <= 0 || n % 16 != 0 || n > I32_MAX {
            return Err(format!("{what}: fa8_quant: n_elements {n} outside the vendored key (div16, i32)"));
        }
        check_all(what, "fa8_quant", vec![Launch::x(148, 128, 16)])
    }
}

/// h3-aten-loops.cu (R3 G8b C-2; Rust: `sgl::loops`): ATen's launch_vectorized_kernel and launch_legacy_kernel.
pub mod loops {
    use super::*;

    /// memory::can_vectorize_up_to<float> over the operands (MemoryAccess.cuh:520-575): 8 / 4 / 2 / 1 by 32 / 16 /
    /// 8-byte alignment, the minimum over all pointers.
    pub fn max_vec_f32(ptrs: &[crate::sgl::DevPtr]) -> i64 {
        ptrs.iter().map(|&p| {
            let a = p as usize as u64;
            if a % 32 == 0 { 8 } else if a % 16 == 0 { 4 } else if a % 8 == 0 { 2 } else { 1 }
        }).min().unwrap_or(1)
    }

    /// launch_vectorized_kernel (CUDALoops.cuh:324-438) for float functors on sm_100: N in (0, INT32_MAX] (:327);
    /// vec_size = min(16 / 4, max_vec); vec 8 / 4 / 2: grid ceil(N / (8 * 128)) (tws = elems_per_thread<io> = 8 for
    /// io > 1 B), block 128; vec 1: unrolled_elementwise_kernel, grid ceil(N / (4 * 128)), block 128.
    pub fn vectorized(what: &str, glue: &str, n: i64, ptrs: &[crate::sgl::DevPtr]) -> Result<Vec<Launch>, String> {
        if n <= 0 {
            return Err(format!("{what}: {glue}: N {n} outside (0, INT32_MAX]"));
        }
        bound(what, glue, "N", n, I32_MAX)?;
        let vec = max_vec_f32(ptrs).min(4);
        let bws = if vec > 1 { 8 * 128 } else { 4 * 128 };
        check_all(what, glue, vec![Launch::x(cdiv(n, bws), 128, 0)])
    }

    /// launch_legacy_kernel<128, 2> (CUDALoops.cuh:600-611, float: unroll_factor 2): N in [0, INT32_MAX], no launch
    /// for N = 0, grid ceil(N / 256), block 128.
    pub fn legacy(what: &str, glue: &str, n: i64) -> Result<Vec<Launch>, String> {
        if n < 0 {
            return Err(format!("{what}: {glue}: N {n} outside [0, INT32_MAX]"));
        }
        bound(what, glue, "N", n, I32_MAX)?;
        if n == 0 {
            return Ok(vec![]);
        }
        check_all(what, glue, vec![Launch::x(cdiv(n, 256), 128, 0)])
    }
}

/// How a launch site is covered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Geometry does not depend on the wrapper's arguments (a constant or a shape the glue pins); no runtime check.
    Const,
    /// The wrapper recomputes the glue's geometry from its arguments and calls [`check`] before the glue call.
    Checked,
    /// A shared driver-API launch helper (its geometry comes from the Checked call sites that use it).
    Helper,
    /// A runtime copy audit C counts with the launches (cudaMemcpy2DAsync); not a kernel launch.
    Copy,
}

/// One launch point of the H3-authored sources under `cuda/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub file: &'static str,
    pub kernel: &'static str,
    pub wrapper: &'static str,
    pub class: Class,
}

const fn s(file: &'static str, kernel: &'static str, wrapper: &'static str, class: Class) -> Site {
    Site { file, kernel, wrapper, class }
}

use Class::{Checked as K, Const as C, Copy as Y, Helper as H};

const OPS: &str = "h3-ops-kernels.cu";
const ATN: &str = "h3-aten-kernels.cu";
const ENC: &str = "h3-aten-encoder.cu";
const DEC: &str = "h3-aten-decode.cu";
const AEN: &str = "h3-aten-audio-enc.cu";
const VEN: &str = "h3-aten-vae-enc.cu";
const VIS: &str = "h3-aten-vision.cu";
const SGL: &str = "h3-sgl-glue.cpp";
const NNC: &str = "h3-nnc-glue.cpp";
const VAE: &str = "h3-sgl-vae-glue.cpp";
const FA8: &str = "h3-sgl-fp8attn-glue.cpp";
const MXG: &str = "h3-sgl-mxfp8-glue.cpp";
const LPS: &str = "h3-aten-loops.cu";

/// Every launch point, in source order per file (115: 90 `<<<...>>>`, 21 driver-API launches, 3 launch helpers,
/// 1 runtime copy).
pub const SITES: &[Site] = &[
    // h3-ops-kernels.cu (29)
    s(OPS, "rms_norm_rows_kernel<float, double>", "ops::Ops::rms_norm_f32 / per_head_norm_f32", K),
    s(OPS, "rms_norm_rows_kernel<float, float>", "ops::Ops::rms_norm_f32 / per_head_norm_f32", K),
    s(OPS, "rms_norm_rows_kernel<bf16, double>", "ops::Ops::rms_norm_bf16 / per_head_norm_bf16", K),
    s(OPS, "rms_norm_rows_kernel<bf16, float>", "ops::Ops::rms_norm_bf16 / per_head_norm_bf16", K),
    s(OPS, "layer_norm_rows_kernel<bf16, double>", "ops::Ops::layer_norm_bf16", K),
    s(OPS, "layer_norm_rows_kernel<bf16, float>", "ops::Ops::layer_norm_bf16", K),
    s(OPS, "per_head_norm_strided_kernel<bf16, double>", "ops::Ops::per_head_norm_strided_bf16", K),
    s(OPS, "per_head_norm_strided_kernel<bf16, float>", "ops::Ops::per_head_norm_strided_bf16", K),
    s(OPS, "rope_from_cache_kernel<float>", "ops::Ops::rope_f32", K),
    s(OPS, "rope_from_cache_kernel<bf16>", "ops::Ops::rope_bf16", K),
    s(OPS, "rope_strided_kernel<bf16>", "ops::Ops::rope_strided_bf16", K),
    s(OPS, "silu_kernel<float>", "ops::Ops::silu_f32", K),
    s(OPS, "silu_kernel<bf16>", "ops::Ops::silu_bf16", K),
    s(OPS, "silu_and_mul_kernel<float>", "ops::Ops::silu_and_mul_f32", K),
    s(OPS, "silu_and_mul_kernel<bf16>", "ops::Ops::silu_and_mul_bf16", K),
    s(OPS, "modulate_scale_shift_kernel<float>", "ops::Ops::modulate_scale_shift_f32", K),
    s(OPS, "modulate_scale_shift_kernel<bf16>", "ops::Ops::modulate_scale_shift_bf16", K),
    s(OPS, "modulate_gate_kernel<float>", "ops::Ops::modulate_gate_f32", K),
    s(OPS, "modulate_gate_kernel<bf16>", "ops::Ops::modulate_gate_bf16", K),
    s(OPS, "row_gather_kernel<float>", "ops::Ops::row_gather_f32", K),
    s(OPS, "row_gather_kernel<bf16>", "ops::Ops::row_gather_bf16", K),
    s(OPS, "row_mask_zero_kernel<float>", "ops::Ops::row_mask_zero_f32", K),
    s(OPS, "row_mask_zero_kernel<bf16>", "ops::Ops::row_mask_zero_bf16", K),
    s(OPS, "add_kernel<float>", "ops::Ops::add_f32", K),
    s(OPS, "add_kernel<bf16>", "ops::Ops::add_bf16", K),
    s(OPS, "add_row_broadcast_kernel<float>", "ops::Ops::add_row_broadcast_f32", K),
    s(OPS, "add_row_broadcast_kernel<bf16>", "ops::Ops::add_row_broadcast_bf16", K),
    s(OPS, "cast_f32_bf16_kernel", "ops::Ops::cast_f32_bf16", K),
    s(OPS, "cast_bf16_f32_kernel", "ops::Ops::cast_bf16_f32", K),
    // h3-aten-kernels.cu (12)
    s(ATN, "rms_norm_bf16_kernel", "sgl::aten::rms_norm_bf16", K),
    s(ATN, "cast_bf16_f32_kernel", "sgl::aten::cast_bf16_f32", K),
    s(ATN, "cast_f32_bf16_kernel", "sgl::aten::cast_f32_bf16", K),
    s(ATN, "silu_f32_kernel<true>", "sgl::aten::silu_f32", K),
    s(ATN, "silu_f32_kernel<false>", "sgl::aten::silu_f32", K),
    s(ATN, "time_freqs_kernel", "sgl::aten::time_freqs", K),
    s(ATN, "add_bf16_kernel", "sgl::aten::add_bf16", K),
    s(ATN, "rope_table_kernel", "sgl::aten::rope_table (65,535-row chunks)", K),
    s(ATN, "time_sincos_kernel", "sgl::aten::time_sincos", K),
    s(ATN, "euler_f32_kernel", "sgl::aten::euler_f32", K),
    s(ATN, "copy_rows_kernel<float>", "sgl::aten::copy_rows", K),
    s(ATN, "copy_rows_kernel<uint16_t>", "sgl::aten::copy_rows", K),
    // h3-aten-encoder.cu (5)
    s(ENC, "rmsnorm_native_bf16_kernel", "sgl::aten::rmsnorm_native_bf16", K),
    s(ENC, "mrope_table_kernel", "sgl::aten::mrope_table", K),
    s(ENC, "mrope_neox_bf16_kernel", "sgl::aten::mrope_neox_bf16", K),
    s(ENC, "silu_mul_bf16_kernel", "sgl::aten::silu_mul_bf16", K),
    s(ENC, "embedding_bf16_kernel", "sgl::aten::embedding_bf16", K),
    // h3-aten-decode.cu (17)
    s(DEC, "weight_norm_first_dim_kernel", "sgl::dec::weight_norm", K),
    s(DEC, "replication_pad1d_kernel", "sgl::dec::replication_pad1d", K),
    s(DEC, "depthwise_conv1d_kernel", "sgl::dec::depthwise_conv1d", K),
    s(DEC, "add_channel_kernel", "sgl::dec::add_channel", K),
    s(DEC, "mul_channel_kernel", "sgl::dec::mul_channel", K),
    s(DEC, "frames_u8_kernel", "sgl::dec::frames_u8", K),
    s(DEC, "add_channel_f16_kernel", "sgl::dec::add_channel_f16", K),
    s(DEC, "mul_scalar_kernel", "sgl::dec::mul_scalar", K),
    s(DEC, "add_kernel", "sgl::dec::add", K),
    s(DEC, "clamp_kernel", "sgl::dec::clamp", K),
    s(DEC, "exp_kernel", "sgl::dec::exp", K),
    s(DEC, "cast_f32_f16_kernel", "sgl::dec::cast_f32_f16", K),
    s(DEC, "cast_f16_f32_kernel", "sgl::dec::cast_f16_f32", K),
    s(DEC, "cos_sin_f16_kernel", "sgl::dec::cos_sin_f16", K),
    s(DEC, "permute_copy_f32_kernel", "sgl::dec::permute_copy_f32", K),
    s(DEC, "tile_assemble_f32_kernel", "sgl::dec::tile_assemble_f32 (and _blocked_f32)", K),
    s(DEC, "layer_norm_f32_kernel", "sgl::dec::layer_norm", K),
    // h3-aten-audio-enc.cu (13)
    s(AEN, "softmax_warp_forward<.., L2E 0..10> (one macro text)", "sgl::aenc::safe_softmax", K),
    s(AEN, "im2col_kernel", "sgl::aenc::im2col", K),
    s(AEN, "bias_fill_kernel", "sgl::aenc::bias_fill", K),
    s(AEN, "add_scalar_kernel", "sgl::aenc::add_scalar", K),
    s(AEN, "reciprocal_kernel", "sgl::aenc::reciprocal", K),
    s(AEN, "sin_kernel", "sgl::aenc::sin", K),
    s(AEN, "square_kernel", "sgl::aenc::square", K),
    s(AEN, "mul_kernel", "sgl::aenc::mul", K),
    s(AEN, "gelu_tanh_kernel", "sgl::aenc::gelu_tanh", K),
    s(AEN, "add_mask_kernel", "sgl::aenc::add_mask", K),
    s(AEN, "safe_fixup_kernel", "sgl::aenc::safe_softmax", K),
    s(AEN, "mean_heads_kernel", "sgl::aenc::mean_heads", K),
    s(AEN, "adaptive_avg_pool1d_kernel", "sgl::aenc::adaptive_avg_pool1d", K),
    // h3-aten-vae-enc.cu (4)
    s(VEN, "RowwiseMomentsCUDAKernel<float, float>", "sgl::dec::group_norm_f32", K),
    s(VEN, "ComputeFusedParamsCUDAKernel<float, float>", "sgl::dec::group_norm_f32", K),
    s(VEN, "GroupNormApplyKernel<128, 2>", "sgl::dec::group_norm_f32", K),
    s(VEN, "reflection_pad3d_out_kernel<float> (65,535 chunks of y / z)", "sgl::dec::reflection_pad3d_f32", K),
    // h3-aten-loops.cu (5; R3 G8b C-2: ATen's launch templates)
    s(LPS, "vectorized_elementwise_kernel<8, ..> (launch_vectorized_kernel)", "sgl::loops::{add_f32, silu_f32}", K),
    s(LPS, "vectorized_elementwise_kernel<4, ..> (launch_vectorized_kernel)", "sgl::loops::{add_f32, silu_f32}", K),
    s(LPS, "vectorized_elementwise_kernel<2, ..> (launch_vectorized_kernel)", "sgl::loops::{add_f32, silu_f32}", K),
    s(LPS, "unrolled_elementwise_kernel<.., 4, ..> (launch_vectorized_kernel, vec 1)", "sgl::loops::{add_f32, silu_f32}", K),
    s(LPS, "elementwise_kernel<128, 2> (launch_legacy_kernel)", "sgl::loops::{copy_f32, add_f32, silu_f32}", K),
    // h3-aten-vision.cu (5)
    s(VIS, "layer_norm_bf16_kernel", "sgl::aten::layer_norm_bf16", K),
    s(VIS, "gelu_tanh_bf16_kernel", "sgl::aten::gelu_tanh_bf16", K),
    s(VIS, "gelu_erf_bf16_kernel", "sgl::aten::gelu_erf_bf16", K),
    s(VIS, "vision_rotary_bf16_kernel", "sgl::aten::vision_rotary_bf16", K),
    s(VIS, "vision_rope_table_kernel", "sgl::aten::vision_rope_table", K),
    // h3-sgl-glue.cpp (1 helper + 8)
    s(SGL, "launch() helper: cuLaunchKernelEx", "-", H),
    s(SGL, "_rmsnorm_indexed_scale_shift_kernel", "sgl::Sgl::rmsnorm_indexed_scale_shift", K),
    s(SGL, "_indexed_gate_bf16_kernel", "sgl::Sgl::indexed_gate_bf16", K),
    s(SGL, "_indexed_scale_shift_bf16_kernel", "sgl::Sgl::indexed_scale_shift_bf16", K),
    s(SGL, "_pack_qkv_destination_major_kernel (IDX64=False)", "sgl::Sgl::pack_qkv", K),
    s(SGL, "fused_qknorm_rope_half_warp<96, ..>", "sgl::Sgl::qknorm_rope", K),
    s(SGL, "fused_qknorm_half_warp<true, bf16>", "sgl::Sgl::qknorm", K),
    s(SGL, "usp_merge_heads_vec_kernel<bf16, 8>", "sgl::Sgl::usp_merge_heads", K),
    s(SGL, "act_and_mul_kernel<bf16, SiLU, .., Reuse>", "sgl::Sgl::silu_and_mul_inplace", K),
    // h3-nnc-glue.cpp (2)
    s(NNC, "fused_add_reciprocal_mul_sin_pow_mul_add (NNC snakebeta)", "sgl::dec::snakebeta", K),
    s(NNC, "_bmm_outer_product_kernel (AOT T = 1 only: grid 32)", "sgl::aenc::bmm_outer", C),
    // h3-sgl-vae-glue.cpp (1 helper + 7)
    s(VAE, "launch() helper: cuLaunchKernelEx", "-", H),
    s(VAE, "_rmsnorm_kernel", "sgl::vae::Vae::rmsnorm", K),
    s(VAE, "_scale_add_rmsnorm_kernel", "sgl::vae::Vae::scale_add_rmsnorm", K),
    s(VAE, "_fused_scaled_residual_add_exact_kernel b1..b6", "sgl::vae::Vae::scaled_residual_add", K),
    s(VAE, "fused_qknorm_rope_warp<64, 48, .., fp16>", "sgl::vae::Vae::qknorm_rope", K),
    s(VAE, "act_and_mul_kernel<half, SiLU, ..>", "sgl::vae::Vae::silu_and_mul", K),
    s(VAE, "temporal_blend_write_kernel<true>", "sgl::vae::Vae::temporal_blend_write", K),
    s(VAE, "denorm_clamp_kernel<true>", "sgl::vae::Vae::denorm_clamp", K),
    // h3-sgl-fp8attn-glue.cpp (1 launch + 1 copy; default off)
    s(FA8, "_per_tensor_quant_fp8_kernel (148 persistent programs)", "sgl::Fa8::quant", C),
    s(FA8, "cudaMemcpy2DAsync (gather, not a kernel)", "sgl::Fa8::gather", Y),
    // h3-sgl-mxfp8-glue.cpp (1 helper + 3; default off)
    s(MXG, "launch() helper: cuLaunchKernelEx", "-", H),
    s(MXG, "_mxfp8_quant_kernel", "sgl::Mx::quant", K),
    s(MXG, "_indexed_scale_shift_mxfp8_kernel", "sgl::Mx::scale_shift", K),
    s(MXG, "_silu_mul_mxfp8_kernel", "sgl::Mx::silu_mul", K),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// (file name, source) of every H3-authored source directly under cuda/ (the vendored FMHA closure under
    /// cuda/fmha-kernels/ is a library, see the module doc).
    const SOURCES: &[(&str, &str)] = &[
        ("h3-a2a-glue.cpp", include_str!("../cuda/h3-a2a-glue.cpp")),
        ("h3-aten-audio-enc.cu", include_str!("../cuda/h3-aten-audio-enc.cu")),
        ("h3-aten-decode.cu", include_str!("../cuda/h3-aten-decode.cu")),
        ("h3-aten-encoder.cu", include_str!("../cuda/h3-aten-encoder.cu")),
        ("h3-aten-kernels.cu", include_str!("../cuda/h3-aten-kernels.cu")),
        ("h3-aten-loops.cu", include_str!("../cuda/h3-aten-loops.cu")),
        ("h3-aten-vae-enc.cu", include_str!("../cuda/h3-aten-vae-enc.cu")),
        ("h3-aten-vision.cu", include_str!("../cuda/h3-aten-vision.cu")),
        ("h3-cudnn-conv.cpp", include_str!("../cuda/h3-cudnn-conv.cpp")),
        ("h3-fmha-glue.cpp", include_str!("../cuda/h3-fmha-glue.cpp")),
        ("h3-fmha-glue.h", include_str!("../cuda/h3-fmha-glue.h")),
        ("h3-nnc-glue.cpp", include_str!("../cuda/h3-nnc-glue.cpp")),
        ("h3-ops-glue.cpp", include_str!("../cuda/h3-ops-glue.cpp")),
        ("h3-ops-kernels.cu", include_str!("../cuda/h3-ops-kernels.cu")),
        ("h3-sgl-fa4-glue.cpp", include_str!("../cuda/h3-sgl-fa4-glue.cpp")),
        ("h3-sgl-fp8attn-glue.cpp", include_str!("../cuda/h3-sgl-fp8attn-glue.cpp")),
        ("h3-sgl-glue.cpp", include_str!("../cuda/h3-sgl-glue.cpp")),
        ("h3-sgl-mxfp8-glue.cpp", include_str!("../cuda/h3-sgl-mxfp8-glue.cpp")),
        ("h3-sgl-sdpa.cpp", include_str!("../cuda/h3-sgl-sdpa.cpp")),
        ("h3-sgl-vae-glue.cpp", include_str!("../cuda/h3-sgl-vae-glue.cpp")),
    ];

    /// Kernel launch tokens of one source: `<<<`, the driver / runtime launch calls, and the call sites of the
    /// shared driver-API helpers (`launch(c, ...)`, audit C).
    fn launch_tokens(src: &str) -> usize {
        ["<<<", "cuLaunchKernel(", "cuLaunchKernelEx(", "cudaLaunchKernel", "LaunchCooperativeKernel", "launch(c, "]
            .iter().map(|t| src.matches(t).count()).sum()
    }

    #[test]
    fn registry_counts_every_launch_in_the_sources() {
        // the source list is the whole directory (a new file must be added here, then counted)
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/cuda");
        let mut on_disk: Vec<String> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
            let p = e.unwrap().path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_string();
            (p.is_file() && ["cu", "cpp", "h", "cuh", "hpp", "c", "cc"].contains(&ext.as_str()))
                .then(|| p.file_name().unwrap().to_str().unwrap().to_string())
        }).collect();
        on_disk.sort();
        let listed: Vec<String> = SOURCES.iter().map(|(n, _)| n.to_string()).collect();
        assert_eq!(on_disk, listed, "cuda/ sources vs the audited list");
        for (name, src) in SOURCES {
            let reg = SITES.iter().filter(|x| x.file == *name && x.class != Class::Copy).count();
            assert_eq!(launch_tokens(src), reg, "{name}: launch tokens vs registry (audit and register a new launch)");
            let copies = SITES.iter().filter(|x| x.file == *name && x.class == Class::Copy).count();
            if copies > 0 {
                assert_eq!(src.matches("cudaMemcpy2DAsync(").count(), copies, "{name}: copies");
            }
        }
        assert!(SITES.iter().all(|x| SOURCES.iter().any(|(n, _)| *n == x.file)), "registry file names");
        // the audit's totals: 46 (A) + 39 (B) + 25 (C)
        let in_files = |fs: &[&str]| SITES.iter().filter(|x| fs.contains(&x.file)).count();
        assert_eq!(in_files(&[OPS, ATN, ENC]), 46);
        assert_eq!(in_files(&[DEC, AEN, VEN, VIS]), 39);
        assert_eq!(in_files(&[LPS]), 5);
        assert_eq!(in_files(&[SGL, NNC, VAE, FA8, MXG]), 25);
        assert_eq!(SITES.len(), 115);
        assert_eq!(SITES.iter().filter(|x| x.class == Class::Helper).count(), 3);
        assert_eq!(SITES.iter().filter(|x| x.class == Class::Const).count(), 2);
        // the three helpers are the only driver-API launch calls besides nnc's two and the fp8 quantizer
        for f in [SGL, VAE, MXG] {
            let src = SOURCES.iter().find(|(n, _)| *n == f).unwrap().1;
            assert_eq!(src.matches("cuLaunchKernelEx(").count(), 1, "{f}");
            assert!(src.contains("int launch(Ctx* c,"), "{f}");
        }
    }

    #[test]
    fn check_boundaries() {
        let ok = |l: Launch| check("w", "g", &l);
        let err = |l: Launch| check("w", "g", &l).unwrap_err();
        // gridDim.x
        ok(Launch::x(GRID_X_MAX, 256, 0)).unwrap();
        assert_eq!(err(Launch::x(GRID_X_MAX + 1, 256, 0)), "w: g: invalid argument (gridDim.x 2147483648 outside 1..2147483647)");
        assert_eq!(err(Launch::x(0, 256, 0)), "w: g: invalid argument (gridDim.x 0 outside 1..2147483647)");
        assert_eq!(err(Launch::x(-3, 256, 0)), "w: g: invalid argument (gridDim.x -3 outside 1..2147483647)");
        // gridDim.y / z
        ok(Launch::new([1, 65535, 1], [128, 1, 1], 0)).unwrap();
        ok(Launch::new([1, 1, 65535], [128, 1, 1], 0)).unwrap();
        ok(Launch::new([7, 65535, 65535], [128, 1, 1], 0)).unwrap();
        assert_eq!(err(Launch::new([1, 65536, 1], [128, 1, 1], 0)),
                   "w: g: invalid argument (gridDim.y 65536, gridDim.z 1 outside 1..65535)");
        assert_eq!(err(Launch::new([1, 1, 65536], [128, 1, 1], 0)),
                   "w: g: invalid argument (gridDim.y 1, gridDim.z 65536 outside 1..65535)");
        assert_eq!(err(Launch::new([1, 0, 1], [128, 1, 1], 0)),
                   "w: g: invalid argument (gridDim.y 0, gridDim.z 1 outside 1..65535)");
        assert_eq!(err(Launch::new([1, 1, 0], [128, 1, 1], 0)),
                   "w: g: invalid argument (gridDim.y 1, gridDim.z 0 outside 1..65535)");
        // block
        ok(Launch::x(1, 1024, 0)).unwrap();
        ok(Launch::new([1, 1, 1], [32, 32, 1], 0)).unwrap();
        ok(Launch::new([1, 1, 1], [1, 16, 64], 0)).unwrap();
        assert_eq!(err(Launch::x(1, 1025, 0)), "w: g: invalid argument (blockDim.x 1025, blockDim.y 1 outside 1..1024)");
        assert_eq!(err(Launch::new([1, 1, 1], [32, 33, 1], 0)),
                   "w: g: invalid argument (blockDim (32, 33, 1) = 1056 threads above 1024)");
        assert_eq!(err(Launch::new([1, 1, 1], [1, 1, 65], 0)), "w: g: invalid argument (blockDim.z 65 outside 1..64)");
        ok(Launch::new([1, 1, 1], [2, 8, 64], 0)).unwrap();
        assert_eq!(err(Launch::new([1, 1, 1], [4, 8, 64], 0)),
                   "w: g: invalid argument (blockDim (4, 8, 64) = 2048 threads above 1024)");
        assert_eq!(err(Launch::x(1, 0, 0)), "w: g: invalid argument (blockDim.x 0, blockDim.y 1 outside 1..1024)");
        assert_eq!(err(Launch::new([1, 1, 1], [1, 1, 0], 0)), "w: g: invalid argument (blockDim.z 0 outside 1..64)");
        // dynamic shared memory
        ok(Launch::x(1, 256, SMEM_MAX)).unwrap();
        assert_eq!(err(Launch::x(1, 256, SMEM_MAX + 1)),
                   "w: g: invalid argument (dynamic shared memory 49153 B outside 0..49152 (without opt-in))");
        assert_eq!(err(Launch::x(1, 256, -1)), "w: g: invalid argument (dynamic shared memory -1 B outside 0..49152 (without opt-in))");
        let mut l = Launch::x(1, 256, SMEM_OPTIN_MAX);
        l.optin = true;
        ok(l).unwrap();
        l.smem += 1;
        assert_eq!(err(l), "w: g: invalid argument (dynamic shared memory 232449 B outside 0..232448 (with opt-in))");
        // bound
        bound("w", "g", "n", I32_MAX, I32_MAX).unwrap();
        assert_eq!(bound("w", "g", "n", I32_MAX + 1, I32_MAX).unwrap_err(),
                   "w: g: n 2147483648 outside 0..2147483647 (32-bit index math)");
        assert_eq!(bound("w", "g", "n", -1, I32_MAX).unwrap_err(), "w: g: n -1 outside 0..2147483647 (32-bit index math)");
        // the grid helpers
        assert_eq!(grid_ops(0), 1);
        assert_eq!(grid_ops(i64::MAX), GRID_X_MAX);
        assert_eq!(grid_aten(0, 256), 1);
        assert_eq!(grid_aten(-5, 256), 1);
        assert_eq!(grid_aten(1_000_000_000_000, 256), 1_048_560);
        assert_eq!(grid_vision(1 << 40, 256), 0, "2^32 blocks wrap to 0 in static_cast<unsigned>");
        assert_eq!(grid_vision(0, 256), 1);
        assert_eq!(cdiv(i64::MAX, 256), i64::MAX / 256);
    }

    #[test]
    fn grid_helpers_and_constants_copy_the_glue() {
        let src = |f: &str| SOURCES.iter().find(|(n, _)| *n == f).unwrap().1;
        assert!(src(OPS).contains("static int h3_grid_for(long long work) {\n    const long long block = 256;"));
        assert!(src(OPS).contains("if (grid > 2147483647LL) {\n        grid = 2147483647LL;"));
        let aten_grid = "const int64_t blocks = (n + threads - 1) / threads;\n    return static_cast<int>(blocks < 65535 * 16 ? (blocks > 0 ? blocks : 1) : 65535 * 16);";
        for f in [ATN, DEC, AEN] {
            assert!(src(f).contains(aten_grid), "{f} grid_for");
        }
        assert!(src(ENC).contains("unsigned grid_for(int64_t n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }"));
        assert!(src(VIS).contains("return static_cast<unsigned>(blocks > 0 ? blocks : 1);"));
        assert!(src(OPS).matches("const int grid = static_cast<int>((work + block - 1) / block);").count() == 3);
        // driver-API launch constants
        let sgl = src(SGL);
        for c in ["kRmsNormThreads = 8 * 32, kRmsNormShared = 32;", "kGateThreads = 4 * 32, kGateBlockN = 2048;",
                  "kPackThreads = 8 * 32, kPackBlock = 1024;", "kJitThreads = 256;", "kQkWarpsPerBlock = 8;",
                  "kQknWarpsPerBlock = 4;", "kActVec = 16;", "kMergeVec = 8;", "kMergeMaxGrid = 65535;"] {
            assert!(sgl.contains(c), "sgl glue {c}");
        }
        let vae = src(VAE);
        for c in ["kNormThreads = 8 * 32, kNormShared = 32, kScaleAddShared = 8192;",
                  "kResThreads = 4 * 32, kResShared = 4096, kResBlock = 1024;", "kOutBlock = 256, kOutVec = 4;"] {
            assert!(vae.contains(c), "vae glue {c}");
        }
        let fa8 = src(FA8);
        assert!(fa8.contains("kNumPrograms = 148;") && fa8.contains("kWarps = 4;") && fa8.contains("kShared = 16;"));
        assert!(src(NNC).contains("cuLaunchKernel(fn, blocks, 1, 1, 512, 1, 1, 0,") && src(NNC).contains("(total + 511) / 512"));
        // mxfp8 variant table: (family, block_r, warps, shared) as mx::* assumes
        let mx = src(MXG);
        let rows: Vec<(String, i64, i64, i64)> = mx.lines().map(str::trim)
            .filter(|l| l.starts_with("{kQuant") || l.starts_with("{kScaleShift") || l.starts_with("{kSiluMul"))
            .map(|l| {
                let fam = l[1..l.find(',').unwrap()].to_string();
                let tail: Vec<i64> = l[l.find('}').unwrap() + 2..].trim_end_matches("},").split(',')
                    .map(|t| t.trim().parse().unwrap()).collect();
                (fam, tail[2], tail[3], tail[4]) // block_r, warps, shared (n_ints, store_bf16 before)
            }).collect();
        assert_eq!(rows.len(), crate::sgl::MX_IMAGES.len());
        for (fam, block_r, warps, shared) in &rows {
            match fam.as_str() {
                "kQuant" => assert_eq!((*warps, *shared), (4, 256)),
                "kScaleShift" => assert!(*warps == 8 && (*shared == 8192 || *shared == 256)),
                "kSiluMul" => assert_eq!((*warps, *shared), (4, if *block_r == 4 { 32 } else { 128 })),
                f => panic!("{f}"),
            }
        }
        assert!(mx.contains("{kScaleShift, \"JIDMAEEPXF\", {kDiv16, kAny, kAny, kDiv16, kDiv16, kDiv16, kOne}, 7, 1, 0, 8, 8192},"));
        assert!(mx.contains("constexpr int kQuantBlockR = 32, kQuantG = 8;") && mx.contains("constexpr int kSiluG = 8;"));
        // the aten / vision / decode block shapes
        assert!(src(ATN).contains("const dim3 threads(32, 128 / 32, 1);"));
        assert!(src(DEC).contains("const dim3 threads(32, 128 / 32, 1);") && src(DEC).contains("constexpr int kWnBlock = 256;"));
        assert!(src(VIS).contains("const dim3 threads(32, 128 / 32, 1);"));
        assert!(src(AEN).contains("constexpr int threads_per_block = 128;") && src(AEN).contains("<<<static_cast<unsigned>(blocks), 1024, 0,"));
        assert!(src(VEN).contains("constexpr int nt = 128, vt = 2;") && src(VEN).contains("kCUDABlockReduceNumThreads = 512;"));
    }

    /// Worst ref2va shapes (audit tables A / B / C): REF2VA_SEQ_CAP 537,280 -> 67,160 rows per rank, REF2VA_MAX_ROWS
    /// 170,000 text rows, REF2VA_MAX_PATCHES 590,080, MAX_T 604, VAE b <= 6 tiles (10,782 rows).
    const R: i64 = 67_160;
    const SEQ: i64 = 537_280;
    const T: i64 = 170_000;
    const V: i64 = 590_080;

    fn grids(r: Result<Vec<Launch>, String>) -> Vec<[i64; 3]> {
        r.unwrap().iter().map(|l| l.grid).collect()
    }

    #[test]
    fn ops_mirrors_at_the_worst_shapes() {
        let w = "mxh3_ops_x";
        assert_eq!(grids(ops::rms_norm(w, "g", SEQ * 56)), vec![[30_087_680, 1, 1]]);
        assert_eq!(ops::rms_norm(w, "mxh3_rms_norm_launch_bf16", 1 << 31).unwrap_err(),
                   "mxh3_ops_x: mxh3_rms_norm_launch_bf16: invalid argument (gridDim.x 2147483648 outside 1..2147483647)");
        assert_eq!(grids(ops::layer_norm(w, "g", SEQ)), vec![[SEQ, 1, 1]]);
        assert!(ops::layer_norm(w, "g", 1 << 31).is_err());
        assert_eq!(grids(ops::per_head_norm_strided(w, "g", R, 56)), vec![[3_760_960, 1, 1]]);
        assert!(ops::per_head_norm_strided(w, "g", 1 << 26, 64).unwrap_err().contains("gridDim.x 4294967296"));
        assert_eq!(grids(ops::rope(w, "g", SEQ, 56, 128)), vec![[7_521_920, 1, 1]]);
        assert_eq!(grids(ops::rope(w, "g", SEQ, 7, 128)), vec![[940_240, 1, 1]]);
        assert_eq!(ops::rope(w, "mxh3_rope_launch_bf16", 1 << 31, 1, 512).unwrap_err(),
                   "mxh3_ops_x: mxh3_rope_launch_bf16: invalid argument (gridDim.x 2147483648 outside 1..2147483647)");
        assert_eq!(grids(ops::elementwise(w, "g", SEQ * 14_336)), vec![[30_087_680, 1, 1]]);
        assert_eq!(grids(ops::elementwise(w, "g", V * 1152)), vec![[2_655_360, 1, 1]]);
        assert_eq!(grids(ops::elementwise(w, "g", i64::MAX)), vec![[GRID_X_MAX, 1, 1]], "clamped: never refused");
    }

    #[test]
    fn aten_encoder_vision_mirrors_at_the_worst_shapes() {
        let l = aten::rms_norm_bf16("aten rms_norm", T, 5376).unwrap();
        assert_eq!(l, vec![Launch::new([T, 1, 1], [32, 4, 1], 24)]);
        assert_eq!(aten::rms_norm_bf16("aten rms_norm", 0, 5376).unwrap_err(),
                   "aten rms_norm: rms_norm: invalid argument (gridDim.x 0 outside 1..2147483647)");
        assert_eq!(grids(aten::elementwise("a", "cast_bf16_f32", R * 5376)), vec![[1_048_560, 1, 1]]);
        assert_eq!(grids(aten::elementwise("a", "euler_f32", SEQ * 96)), vec![[201_480, 1, 1]]);
        assert_eq!(grids(aten::time_freqs("aten time freqs", 128)), vec![[1, 1, 1]]);
        assert_eq!(aten::time_freqs("aten time freqs", 0).unwrap_err(),
                   "aten time freqs: time_freqs: invalid argument (gridDim.x 0 outside 1..2147483647)");
        assert_eq!(grids(aten::rope_table("aten rope table", 65_535, 16)), vec![[1, 65_535, 1]]);
        assert_eq!(aten::rope_table("aten rope table", R as i32, 16).unwrap_err(),
                   "aten rope table: rope_table: invalid argument (gridDim.y 67160, gridDim.z 1 outside 1..65535)");
        assert_eq!(grids(aten::time_sincos("aten time sincos", 4, 128)), vec![[1, 4, 1]]);
        assert!(aten::time_sincos("aten time sincos", 65_536, 128).unwrap_err().contains("gridDim.y 65536"));
        assert_eq!(grids(aten::copy_rows("aten copy_rows", 2, T, 5120)), vec![[1_048_560, 1, 1]]);
        assert_eq!(aten::copy_rows("aten copy_rows", 2, 0, 5120).unwrap(), vec![]);
        assert_eq!(aten::copy_rows("aten copy_rows", 3, 1, 1).unwrap_err(), "aten copy_rows: copy_rows: elem_bytes 3");
        // encoder: q_norm 8 rows per token, in / post norm, k norm
        assert_eq!(enc::rmsnorm_native("aten rmsnorm_native", T * 8, 128).unwrap(),
                   vec![Launch::new([85_000, 1, 1], [32, 16, 1], 0)]);
        assert_eq!(grids(enc::rmsnorm_native("aten rmsnorm_native", T, 5120)), vec![[10_625, 1, 1]]);
        assert_eq!(enc::rmsnorm_native("aten rmsnorm_native", 0, 5120).unwrap_err(),
                   "aten rmsnorm_native: rmsnorm_native: unsupported shape rows=0 n=5120");
        assert_eq!(enc::rmsnorm_native("aten rmsnorm_native", 1 << 31, 128).unwrap_err(),
                   "aten rmsnorm_native: rmsnorm_native: rows 2147483648 outside 0..2147483647 (32-bit index math)");
        assert_eq!(grids(enc::mrope_table("aten mrope_table", T as i32)), vec![[42_500, 1, 1]]);
        assert!(enc::mrope_table("aten mrope_table", 0).unwrap_err().contains("gridDim.x 0"));
        assert_eq!(grids(enc::mrope_neox("aten mrope_neox", T as i32, 8)), vec![[340_000, 1, 1]]);
        assert_eq!(grids(enc::rows_width("aten silu_mul", "silu_mul", T, 3200)), vec![[2_125_000, 1, 1]]);
        assert_eq!(grids(enc::rows_width("aten embedding", "embedding", T, 5120)), vec![[3_400_000, 1, 1]]);
        assert_eq!(enc::rows_width("aten embedding", "embedding", 1 << 31, 256).unwrap_err(),
                   "aten embedding: embedding: invalid argument (gridDim.x 2147483648 outside 1..2147483647)");
        // vision
        assert_eq!(vision::layer_norm_bf16("aten layer_norm_bf16", V).unwrap(), vec![Launch::new([V, 1, 1], [32, 4, 1], 24)]);
        assert!(vision::layer_norm_bf16("aten layer_norm_bf16", 0).is_err());
        assert_eq!(grids(vision::gelu("a", "gelu_tanh_bf16", V * 538)), vec![[1_048_560, 1, 1]]);
        assert_eq!(grids(vision::gelu("a", "gelu_erf_bf16", 147_520 * 576)), vec![[331_920, 1, 1]]);
        assert_eq!(vision::gelu("a", "gelu_tanh_bf16", 0).unwrap(), vec![]);
        assert_eq!(vision::gelu("a", "gelu_tanh_bf16", 1 << 40).unwrap_err(),
                   "a: gelu_tanh_bf16: invalid argument (gridDim.x 0 outside 1..2147483647)", "the unsigned cast wraps");
        assert_eq!(grids(vision::rotary("a", V, 2, 72, 432)), vec![[331_920, 1, 1]]);
        assert_eq!(grids(vision::rope_table("a", 512, 36)), vec![[36, 1, 1]]);
        assert!(vision::rope_table("a", i32::MAX, 1 << 30).unwrap_err().contains("gridDim.x"));
    }

    #[test]
    fn decode_audio_vae_encoder_mirrors_at_the_worst_shapes() {
        assert_eq!(dec::weight_norm("weight_norm", 2048, 1024 * 3).unwrap(), vec![Launch::x(2048, 256, 1024)]);
        assert_eq!(dec::weight_norm("weight_norm", 2048, 1 << 20).unwrap_err(),
                   "weight_norm: weight_norm: rows * row_size 2147483648 outside 0..2147483647 (32-bit index math)");
        assert!(dec::weight_norm("weight_norm", 0, 1).unwrap_err().contains("gridDim.x 0"));
        assert_eq!(grids(dec::elementwise("add", "add", 128 * 17 * 65_536)), vec![[557_056, 1, 1]]);
        assert_eq!(grids(dec::elementwise("tile_assemble", "tile_assemble", 84 * 1_069_056)), vec![[350_784, 1, 1]]);
        assert_eq!(dec::depthwise_conv1d("depthwise_conv1d", 2, 8, 964_811, 12, 1).unwrap(),
                   vec![Launch::x(30_150, 512, 0)]);
        assert_eq!(dec::depthwise_conv1d("depthwise_conv1d", 1, 1, 1 << 31, 1, 1).unwrap_err(),
                   "depthwise_conv1d: depthwise_conv1d: in_w 2147483648 outside 0..2147483647 (32-bit index math)");
        assert_eq!(grids(dec::permute_copy("permute_copy", &[6, 3, 28, 256, 256])), vec![[129_024, 1, 1]]);
        assert_eq!(dec::permute_copy("permute_copy", &[1; 9]).unwrap_err(), "permute_copy: permute_copy: ndim 9 not in 1..8");
        assert_eq!(dec::layer_norm("layer_norm", 10_782, 2048).unwrap(), vec![Launch::new([10_782, 1, 1], [32, 4, 1], 24)]);
        assert!(dec::layer_norm("layer_norm", 0, 2048).unwrap_err().contains("gridDim.x 0"));
        // audio encoder, T = 604
        assert_eq!(aenc::safe_softmax("aenc safe_softmax", 16 * 604, 604).unwrap(),
                   vec![Launch::new([2_416, 1, 1], [32, 4, 1], 0), Launch::x(38, 256, 0)]);
        assert_eq!(aenc::safe_softmax("aenc safe_softmax", 4_000_000, 1024).unwrap_err(),
                   "aenc safe_softmax: softmax_warp_forward: rows * cols 4096000000 outside 0..2147483647 (32-bit index math)");
        assert_eq!(aenc::safe_softmax("aenc safe_softmax", 10, 1025).unwrap_err(),
                   "aenc safe_softmax: safe_softmax: cols outside 1..1024 (persistent softmax only)");
        assert_eq!(aenc::safe_softmax("s", 7, 3).unwrap()[0], Launch::new([1, 1, 1], [4, 32, 1], 0));
        assert_eq!(aenc::im2col("aenc im2col", 64, 800 * 604).unwrap(), vec![Launch::x(30_200, 1024, 0)]);
        assert_eq!(aenc::im2col("aenc im2col", 1 << 31, 1 << 30).unwrap_err(), "aenc im2col: im2col: bad size");
        assert_eq!(grids(aenc::elementwise("aenc add_mask", "add_mask", 16 * 604 * 604)), vec![[22_801, 1, 1]]);
        assert_eq!(grids(aenc::adaptive_avg_pool1d("aenc adaptive_avg_pool1d", 1208, 256, 32)), vec![[151, 1, 1]]);
        // video-VAE encoder: conv_in output of a 17-frame clip tile
        assert_eq!(vae_enc::group_norm("group_norm_f32", 17, 128, 65_536, 32).unwrap(),
                   vec![Launch::x(544, 512, 0), Launch::x(9, 256, 0), Launch::x(557_056, 128, 0)]);
        assert_eq!(vae_enc::group_norm("group_norm_f32", 1, 512, 4, 32).unwrap()[0], Launch::x(32, 32, 0));
        assert_eq!(vae_enc::group_norm("group_norm_f32", 5, 1024, 1 << 19, 32).unwrap_err(),
                   "group_norm_f32: group_norm_f32: tensor too large for the 32-bit iterator path");
        assert_eq!(vae_enc::reflection_pad3d("p", 1, 128, 17, 256, 256, [1, 1, 1, 1, 0, 0]).unwrap(),
                   vec![Launch::new([4_421, 128, 1], [256, 1, 1], 0)]);
        // more than 65,535 channels runs as chunks of gridDim.y, like the glue
        assert_eq!(grids(vae_enc::reflection_pad3d("p", 1, 70_000, 1, 4, 4, [1, 1, 1, 1, 0, 0])),
                   vec![[1, 65_535, 1], [1, 4_465, 1]]);
        assert_eq!(vae_enc::reflection_pad3d("p", 1, 1024, 17, 512, 512, [1, 1, 1, 1, 0, 0]).unwrap_err(),
                   "p: reflection_pad3d_f32: input must fit into 32-bit index math");
    }

    #[test]
    fn driver_api_mirrors_at_the_worst_shapes() {
        // h3-sgl-glue.cpp
        assert_eq!(sgl::rmsnorm_indexed_scale_shift("rmsnorm_indexed_scale_shift", R).unwrap(), vec![Launch::x(R, 256, 32)]);
        assert_eq!(sgl::rmsnorm_indexed_scale_shift("rmsnorm_indexed_scale_shift", 0).unwrap(), vec![]);
        assert_eq!(sgl::rmsnorm_indexed_scale_shift("rmsnorm_indexed_scale_shift", 1 << 31).unwrap_err(),
                   "rmsnorm_indexed_scale_shift: rmsnorm: rows 2147483648 outside 0..2147483647 (32-bit index math)");
        assert_eq!(grids(sgl::indexed_rows_tiles("indexed_gate_bf16", "indexed_gate", R, 5376)), vec![[R, 3, 1]]);
        assert_eq!(sgl::indexed_rows_tiles("indexed_gate_bf16", "indexed_gate", R, 65_536 * 2048).unwrap_err(),
                   "indexed_gate_bf16: indexed_gate: invalid argument (gridDim.y 65536, gridDim.z 1 outside 1..65535)");
        let qkv = [21_504, 128, 21_504, 128, 21_504, 128];
        assert_eq!(grids(sgl::pack_qkv("pack_qkv", R, 56, 128, 8, qkv)), vec![[470_120, 1, 1]]);
        assert_eq!(sgl::pack_qkv("pack_qkv", 100_000, 56, 128, 8, qkv).unwrap_err(),
                   "pack_qkv: pack_qkv: max(out_numel, max input offset) 2150400000 outside 0..2147483647 (32-bit index math)");
        assert_eq!(sgl::pack_qkv("pack_qkv", 0, 56, 128, 8, qkv).unwrap(), vec![]);
        assert_eq!(grids(sgl::qknorm_rope("qknorm_rope", R, 56, 56)), vec![[PERSISTENT_CAP, 1, 1]]);
        assert_eq!(grids(sgl::qknorm_rope("qknorm_rope", 1, 1, 0)), vec![[1, 1, 1]]);
        assert_eq!(sgl::qknorm_rope("qknorm_rope", 40_000_000, 56, 56).unwrap_err(),
                   "qknorm_rope: qknorm_rope: (qo_heads + kv_heads) * tokens 4480000000 outside 0..4294967295 (32-bit index math)");
        assert_eq!(grids(sgl::qknorm("qknorm", T, 56, 56)), vec![[PERSISTENT_CAP, 1, 1]]);
        assert_eq!(sgl::qknorm("qknorm", 0, 56, 56).unwrap(), vec![]);
        assert!(sgl::qknorm("qknorm", 40_000_000, 56, 56).is_err());
        assert_eq!(grids(sgl::usp_merge_heads("usp_merge_heads", 8, R, 1, 7, 128)), vec![[65_535, 1, 1]]);
        assert_eq!(grids(sgl::act_and_mul("silu_and_mul_inplace", "silu_and_mul", T, 14_336)), vec![[595_000, 1, 1]]);
        assert_eq!(grids(sgl::act_and_mul("silu_and_mul_inplace", "silu_and_mul", R, 14_336)), vec![[235_060, 1, 1]]);
        // the glue's items <= UINT32_MAX passes here, the kernel's 2 * items does not
        assert_eq!(sgl::act_and_mul("silu_and_mul_inplace", "silu_and_mul", 2_400_000, 14_336).unwrap_err(),
                   "silu_and_mul_inplace: silu_and_mul: 2 * items 4300800000 outside 0..4294967295 (32-bit index math)");
        // h3-sgl-vae-glue.cpp
        assert_eq!(vae::rmsnorm("vae rmsnorm", "vae rmsnorm", 10_782, 32).unwrap(), vec![Launch::x(10_782, 256, 32)]);
        assert!(vae::rmsnorm("vae rmsnorm", "vae rmsnorm", 1 << 31, 32).is_err());
        assert_eq!(vae::scaled_residual_add("vae scaled_residual_add", 6 * 1797 * 2048).unwrap(), vec![Launch::x(21_564, 128, 4096)]);
        assert_eq!(vae::scaled_residual_add("vae scaled_residual_add", 7 * 1797 * 2048).unwrap_err(),
                   "vae scaled_residual_add: vae scaled_residual_add: numel 25761792 has no vendored cubin");
        assert_eq!(grids(vae::qknorm_rope("vae qknorm_rope", 10_782, 32, 32)), vec![[PERSISTENT_CAP, 1, 1]]);
        assert_eq!(grids(sgl::act_and_mul("vae silu_and_mul", "vae silu_and_mul", 10_782, 8192)), vec![[21_564, 1, 1]]);
        let px = [1, 3, 28, 576, 1856];
        assert_eq!(grids(vae::temporal_blend_write("vae temporal_blend_write", &px, &px, &px, 0, 28, 4)), vec![[87_696, 1, 1]]);
        let long = [1, 3, 6000, 576, 1856];
        assert_eq!(vae::temporal_blend_write("w", &long, &long, &long, 0, 6000, 4).unwrap_err(),
                   "w: vae temporal_blend_write: work items exceed uint32 indexing");
        assert_eq!(grids(vae::denorm_clamp("vae denorm_clamp", &[1, 3, 362, 576, 1856])), vec![[1_133_784, 1, 1]]);
        assert_eq!(vae::denorm_clamp("d", &long).unwrap_err(), "d: vae denorm_clamp: work items exceed uint32 indexing");
        // h3-nnc-glue.cpp
        assert_eq!(nnc::snakebeta("nnc snakebeta", 2, 32, 241_200).unwrap(), vec![Launch::x(30_150, 512, 0)]);
        assert_eq!(nnc::snakebeta("nnc snakebeta", 2, 32, 0).unwrap_err(),
                   "nnc snakebeta: snakebeta: invalid argument (gridDim.x 0 outside 1..2147483647)");
        // h3-sgl-mxfp8-glue.cpp (default off)
        assert_eq!(mx::quant("mx_quant", T, 7168, 7168).unwrap(), vec![Launch::new([5_313, 28, 1], [128, 1, 1], 256)]);
        assert_eq!(grids(mx::quant("mx_quant", 96_768, 2688, 2688)), vec![[3_024, 11, 1]]);
        assert_eq!(mx::quant("mx_quant", 1, 16_777_472, 16_777_472).unwrap_err(),
                   "mx_quant: mx_quant: invalid argument (gridDim.y 65537, gridDim.z 1 outside 1..65535)");
        assert_eq!(mx::scale_shift("mx_scale_shift", R, true).unwrap(), vec![Launch::new([R, 1, 1], [256, 1, 1], 8192)]);
        assert!(mx::scale_shift("mx_scale_shift", 1 << 31, true).is_err());
        assert_eq!(mx::silu_mul("mx_silu_mul", T, 14_336, 28_672).unwrap(), vec![Launch::new([10_632, 56, 1], [128, 1, 1], 128)]);
        assert_eq!(grids(mx::silu_mul("mx_silu_mul", 512, 14_336, 28_672)), vec![[128, 56, 1]]);
        assert!(mx::silu_mul("mx_silu_mul", 1, 16_777_472, 16_777_472 * 2).unwrap_err().contains("gridDim.y 65537"));
        // h3-sgl-fp8attn-glue.cpp (default off)
        assert_eq!(fa8::quant("fa8_quant", 3 * SEQ * 7 * 128).unwrap(), vec![Launch::x(148, 128, 16)]);
        assert_eq!(fa8::quant("fa8_quant", 1 << 31).unwrap_err(),
                   "fa8_quant: fa8_quant: n_elements 2147483648 outside the vendored key (div16, i32)");
    }
}
