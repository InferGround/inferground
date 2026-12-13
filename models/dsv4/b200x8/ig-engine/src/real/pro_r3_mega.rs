//! R3 9.25 (`IG_PRO_R3_MEGA_ATTN=1`, default off): full prefill attention through FlashMLA's
//! fused Q norm + RoPE + attention + inverse RoPE + FP8 cast
//! (`flash_mla_legacy::fused_norm_rope_attn_rope_cast_fwd`, the verified legacy library),
//! followed by WoA as DeepGEMM `fp8_einsum` recipe (1,1,32), SGLang's mega attention path.
//!
//! The fused kernel reads Q in a permuted layout and writes O with the WoA columns
//! interleaved, so WQ_B rows and WoA columns are permuted. Both weights are shared with
//! decode, MTP verify and the variable prefill, and a second copy would cost ~9.8 GB per
//! rank; instead every main layer's WQ_B and WoA are permuted in place for steps in which
//! all eight ranks run the M8192 full prefill (the R3 hybrid's step predicate) and restored
//! before any other use: the eager step entry for other steps, and `ensure_natural` (from
//! `pro_megamoe_runtime::ensure_decode_layout`) before every decode / verify graph replay.
//! The per-32 WoA scales (the block-128 UE8M0 scales replicated, lossless), the int32
//! positions and the cos/sin tables are resident.

use super::{
    pro_megamoe_abi::{pt_stream, Tensor, BF16, FP8_E4M3, I32},
    pro_megamoe_weights::ProSharedOps,
    DeviceBuf, Result,
};
use super::pro_layout_switch::SwitchClock;
use ig_kernels::{pro_layout_switch as switch, pro_r3_mega_layout as layout};
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    rc::Rc,
};

pub(in crate::real) const FULL_ROWS: usize = 8192;
const Q_ROW_BYTES: usize = 1536;
const Q_SCALE_PLANES: usize = 3;
const WOA_GROUPS: usize = 16;
const WOA_RANK: usize = 1024;
const WOA_WIDTH: usize = 4096;
const WOA_ROWS: usize = WOA_GROUPS * WOA_RANK;
const WOA_SCALE128_WORDS: usize = WOA_GROUPS * (WOA_WIDTH / 128 / 4) * WOA_RANK;
const WOA_SCALE32_WORDS: usize = WOA_GROUPS * (WOA_WIDTH / 32 / 4) * WOA_RANK;
pub(in crate::real) const OUT_FP8_BYTES: usize = FULL_ROWS * WOA_GROUPS * WOA_WIDTH;
pub(in crate::real) const OUT_SF_BYTES: usize = WOA_GROUPS * (WOA_WIDTH / 128) * FULL_ROWS * 4;
pub(in crate::real) const WOA_OUT_BYTES: usize = FULL_ROWS * WOA_GROUPS * WOA_RANK * 2;

pub(in crate::real) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_R3_MEGA_ATTN").as_deref() == Ok("1"))
}

struct Layer {
    layer: usize,
    // WQ_B row bytes (1536 FP8, 768 MXFP4) and packed scale planes (3 per-128, 12 per-32).
    q_row_bytes: usize,
    q_planes: usize,
    q_weight: DeviceBuf,
    q_scales: DeviceBuf,
    woa_weight: DeviceBuf,
    woa32_scales: DeviceBuf,
}

pub(in crate::real) struct MegaLayout {
    layers: RefCell<Vec<Layer>>,
    // The legacy WQ_B permutation's source copy (`IG_PRO_LAYOUT_SWITCH_LEGACY=1` only; the
    // faster one permutes in place).
    scratch: RefCell<Option<DeviceBuf>>,
    mega: Cell<bool>,
    switches: Cell<u32>,
    switch_us: Cell<u64>,
    fast: bool,
    clock: SwitchClock,
    positions: DeviceBuf,
    // [main, compressed]: [rows][32 cos, 32 sin] FP32.
    cos_sin: [DeviceBuf; 2],
    cos_sin_rows: usize,
}

thread_local! {
    static MEGA: RefCell<Option<Rc<MegaLayout>>> = const { RefCell::new(None) };
    // Bound by the MegaMoE runtime, which opens before the layers load.
    static MEGA_OPS: RefCell<Option<(ProSharedOps, i32)>> = const { RefCell::new(None) };
}

fn ops_bound() -> bool {
    MEGA_OPS.with(|slot| slot.borrow().is_some())
}

fn current() -> Option<Rc<MegaLayout>> {
    MEGA.with(|slot| slot.borrow().clone())
}

/// Installs the registry on the worker thread (once, before the layers register).
/// `tables` are the main and compressed rotary prefixes, `[rows][32][cos, sin]` FP32.
pub(in crate::real) fn install(main: &[u8], compressed: &[u8], rows: usize) -> Result<()> {
    if !enabled() || current().is_some() {
        return Ok(());
    }
    if rows < FULL_ROWS || main.len() != rows * 256 || compressed.len() != rows * 256 {
        return Err("Pro R3 mega attention needs the 8192-row rotary prefixes".into());
    }
    let upload = |bytes: &[u8]| -> Result<DeviceBuf> {
        let mut buffer = DeviceBuf::alloc(bytes.len())?;
        buffer.write(0, bytes)?;
        Ok(buffer)
    };
    let transpose = |table: &[u8]| -> Vec<u8> {
        let mut out = vec![0u8; table.len()];
        for row in 0..rows {
            for pair in 0..32 {
                for (part, dst) in [(0, pair), (1, 32 + pair)] {
                    let src = row * 256 + (pair * 2 + part) * 4;
                    out[row * 256 + dst * 4..row * 256 + dst * 4 + 4].copy_from_slice(&table[src..src + 4]);
                }
            }
        }
        out
    };
    let positions: Vec<u8> = (0..FULL_ROWS as i32).flat_map(i32::to_le_bytes).collect();
    let fast = crate::real::pro_layout_switch::fast()?;
    let registry = MegaLayout {
        layers: RefCell::new(Vec::new()),
        scratch: RefCell::new(match fast {
            true => None,
            false => Some(DeviceBuf::alloc(layout::Q_ROWS * Q_ROW_BYTES)?),
        }),
        mega: Cell::new(false),
        switches: Cell::new(0),
        switch_us: Cell::new(0),
        fast,
        clock: SwitchClock::new()?,
        positions: upload(&positions)?,
        cos_sin: [upload(&transpose(main))?, upload(&transpose(compressed))?],
        cos_sin_rows: rows,
    };
    MEGA.with(|slot| *slot.borrow_mut() = Some(Rc::new(registry)));
    Ok(())
}

/// Per-32 interleaved WoA scales from the per-128 packed ones (`ProWoaFp8::pack_scales`:
/// `[16 groups][8 words][1024 rows]` u32, byte j of word p is K block 4p + j).
pub(in crate::real) fn woa32_from_woa128(words: &[u32]) -> Result<Vec<u32>> {
    if words.len() != WOA_SCALE128_WORDS {
        return Err("Pro R3 WoA per-128 scales have an unexpected extent".into());
    }
    let mut out = vec![0u32; WOA_SCALE32_WORDS];
    for group in 0..WOA_GROUPS {
        for row in 0..WOA_RANK {
            let block = |k: usize| (words[(group * 8 + k / 4) * WOA_RANK + row] >> (8 * (k % 4))) & 0xff;
            for word in 0..32 {
                let mut packed = 0u32;
                for lane in 0..4 {
                    // Interleaved per-32 index chunk * 8 + head <- natural head * 16 + chunk.
                    let index = word * 4 + lane;
                    let (chunk, head) = (index / 8, index % 8);
                    packed |= block(head * 4 + chunk / 4) << (8 * lane);
                }
                out[(group * 32 + word) * WOA_RANK + row] = packed;
            }
        }
    }
    Ok(out)
}

/// Registers one main layer's resident WQ_B (FP8 `[65536, 1536]`, MN-major packed scales
/// `[3][65536]` u32) and WoA (FP8 `[16384, 4096]`, per-128 scales `[16][8][1024]` u32).
pub(in crate::real) fn register(
    layer: usize, q_weight: &DeviceBuf, q_scales: &DeviceBuf, woa_weight: &DeviceBuf, woa_scales: &DeviceBuf,
) -> Result<()> {
    let Some(registry) = current() else { return Ok(()) };
    let (q_row_bytes, q_planes) = (q_weight.bytes() / layout::Q_ROWS, q_scales.bytes() / (layout::Q_ROWS * 4));
    // FP8 block-128 (1536 B rows, 3 scale planes) or MXFP4 (768 B rows, 12 planes; R3 FP4 stage A).
    if ![(Q_ROW_BYTES, Q_SCALE_PLANES), (Q_ROW_BYTES / 2, Q_SCALE_PLANES * 4)].contains(&(q_row_bytes, q_planes))
        || q_weight.bytes() != layout::Q_ROWS * q_row_bytes || q_scales.bytes() != q_planes * layout::Q_ROWS * 4
        || woa_weight.bytes() != WOA_ROWS * WOA_WIDTH || woa_scales.bytes() != WOA_SCALE128_WORDS * 4
        || registry.mega.get()
    {
        return Err("Pro R3 mega attention layer weights have unexpected extents".into());
    }
    let mut host = vec![0u8; woa_scales.bytes()];
    woa_scales.read(0, &mut host)?;
    let words: Vec<u32> = host.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let scales: Vec<u8> = woa32_from_woa128(&words)?.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut woa32_scales = DeviceBuf::alloc(scales.len())?;
    woa32_scales.write(0, &scales)?;
    let view = |b: &DeviceBuf| DeviceBuf::from_dev_ptr(b.ptr().cast_mut(), b.bytes());
    registry.layers.borrow_mut().push(Layer {
        layer,
        q_row_bytes,
        q_planes,
        q_weight: view(q_weight),
        q_scales: view(q_scales),
        woa_weight: view(woa_weight),
        woa32_scales,
    });
    Ok(())
}

/// Binds the MegaMoE bridge's WoA per-32 einsum (needs `ds_mm_woa32_einsum`).
pub(in crate::real) fn bind_ops(ops: &ProSharedOps, device: i32) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    if !ops.has_woa32() {
        return Err("IG_PRO_R3_MEGA_ATTN needs a MegaMoE bridge with ds_mm_woa32_einsum".into());
    }
    ops.configure_keep_pdl(device)?;
    MEGA_OPS.with(|slot| *slot.borrow_mut() = Some((ops.clone(), device)));
    Ok(())
}

/// Drops the registry and the bound einsum at teardown (after `report`).
pub(in crate::real) fn uninstall() {
    MEGA.with(|slot| slot.borrow_mut().take());
    MEGA_OPS.with(|slot| slot.borrow_mut().take());
}

impl MegaLayout {
    /// Drains the device before and after: the permutation is in place and decode graphs
    /// replay on other streams (startup captures happen before any prefill).
    fn set(&self, mega: bool) -> Result<()> {
        if self.mega.get() == mega {
            return Ok(());
        }
        let started = std::time::Instant::now();
        ig_kernels::sync()?;
        unsafe { self.enqueue(mega, self.fast)? };
        ig_kernels::sync()?;
        self.clock.account()?;
        self.switch_us.set(self.switch_us.get() + started.elapsed().as_micros() as u64);
        Ok(())
    }

    /// Enqueue the permutation of every layer to `mega` (no-op when already there) with the
    /// faster in-place kernels (`fast`) or the legacy scratch-copy ones, and take the new layout
    /// as current.
    ///
    /// # Safety
    /// The device is drained: nothing that reads WQ_B / WoA is pending on any stream. The
    /// caller drains again before any such work and then calls `clock.account`.
    unsafe fn enqueue(&self, mega: bool, fast: bool) -> Result<bool> {
        if self.mega.get() == mega {
            return Ok(false);
        }
        self.clock.begin()?;
        let stream = pt_stream();
        for entry in self.layers.borrow_mut().iter_mut() {
            let bytes = entry.q_weight.bytes();
            let scale_bytes = entry.q_scales.bytes();
            if fast {
                unsafe {
                    switch::enqueue_q_b_rows(&mut entry.q_weight, entry.q_row_bytes, 1, bytes, !mega, stream)?;
                    switch::enqueue_q_b_rows(&mut entry.q_scales, 4, entry.q_planes, layout::Q_ROWS * 4, !mega, stream)?;
                    switch::enqueue_woa_columns(&mut entry.woa_weight, WOA_ROWS, !mega, stream)?;
                }
                continue;
            }
            let mut scratch = self.scratch.borrow_mut();
            let scratch = scratch.as_mut().ok_or("Pro R3 legacy layout switch lost its scratch copy")?;
            ig_kernels::copy_d2d_async(scratch, 0, &entry.q_weight, 0, bytes)?;
            unsafe {
                layout::enqueue_q_b_rows(scratch, &mut entry.q_weight, entry.q_row_bytes, 1, bytes, !mega, stream)?;
            }
            ig_kernels::copy_d2d_async(scratch, 0, &entry.q_scales, 0, scale_bytes)?;
            unsafe {
                layout::enqueue_q_b_rows(
                    scratch, &mut entry.q_scales, 4, entry.q_planes, layout::Q_ROWS * 4, !mega, stream,
                )?;
                layout::enqueue_woa_columns(&mut entry.woa_weight, WOA_ROWS, !mega, stream)?;
            }
        }
        self.clock.finish()?;
        self.mega.set(mega);
        self.switches.set(self.switches.get() + 1);
        Ok(true)
    }

    fn registered(&self, layer: usize) -> bool {
        self.layers.borrow().iter().any(|entry| entry.layer == layer)
    }

    pub(in crate::real) fn positions(&self) -> &DeviceBuf {
        &self.positions
    }

    /// (cos/sin table, rows) for the attention ratio (0: main RoPE; 4 / 128: compressed).
    pub(in crate::real) fn cos_sin(&self, ratio: usize) -> (&DeviceBuf, usize) {
        (&self.cos_sin[usize::from(ratio != 0)], self.cos_sin_rows)
    }

    /// Enqueue WoA from the fused attention output (`fp8` `[8192, 16, 4096]`, `sf` the packed
    /// per-32 scales `[16][32][8192]`) into BF16 `out` `[8192, 16, 1024]` on `stream`.
    ///
    /// # Safety
    /// Every buffer stays live until `stream` has executed the launch; the layer is in the
    /// mega layout throughout.
    pub(in crate::real) unsafe fn enqueue_woa(
        &self, layer: usize, fp8: &DeviceBuf, sf: &DeviceBuf, out: &mut DeviceBuf, stream: *mut c_void,
    ) -> Result<()> {
        if !self.mega.get() || fp8.bytes() < OUT_FP8_BYTES || sf.bytes() < OUT_SF_BYTES || out.bytes() < WOA_OUT_BYTES {
            return Err("Pro R3 mega WoA operands or layout differ".into());
        }
        let layers = self.layers.borrow();
        let entry = layers.iter().find(|entry| entry.layer == layer).ok_or("Pro R3 mega WoA layer is absent")?;
        let bound = MEGA_OPS.with(|slot| slot.borrow().clone());
        let (ops, device) = bound.as_ref().ok_or("Pro R3 mega WoA einsum is not bound")?;
        let tensor = |buffer: &DeviceBuf, sizes: [i64; 3], strides: [i64; 3], dtype: i32| Tensor {
            data: buffer.ptr().cast_mut(),
            bytes: buffer.bytes() as u64,
            sizes,
            strides,
            ndim: 3,
            dtype,
        };
        let (m, g, r, k) = (FULL_ROWS as i64, WOA_GROUPS as i64, WOA_RANK as i64, WOA_WIDTH as i64);
        let operands = [
            tensor(fp8, [m, g, k], [g * k, k, 1], FP8_E4M3),
            tensor(sf, [m, g, k / 128], [1, k / 128 * m, m], I32),
            tensor(&entry.woa_weight, [g, r, k], [r * k, k, 1], FP8_E4M3),
            tensor(&entry.woa32_scales, [g, r, k / 128], [k / 128 * r, 1, r], I32),
            tensor(out, [m, g, r], [g * r, r, 1], BF16),
        ];
        unsafe { ops.enqueue_woa32(*device, &operands, stream) }
    }
}

/// The registry for a full prefill layer of this step, when the layer runs the fused path.
pub(in crate::real) fn active(layer: usize) -> Option<Rc<MegaLayout>> {
    current().filter(|registry| registry.mega.get() && registry.registered(layer) && ops_bound())
}

/// Eager step entry: the mega layout for steps in which every rank runs the M8192 full
/// prefill, the natural layout otherwise.
pub(in crate::real) fn set_step(all_full_prefill: bool) -> Result<()> {
    match current() {
        Some(registry) if ops_bound() => registry.set(all_full_prefill),
        Some(registry) => registry.set(false),
        None => Ok(()),
    }
}

/// The layout a step or replay asking for `mega` gets: mega only once the shared ops are bound.
fn effective(mega: bool) -> bool {
    mega && ops_bound()
}

/// Bring the registered layers to `mega` (the eager step entry's choice, see [`set_step`]),
/// draining before and after.
pub(in crate::real) fn set(mega: bool) -> Result<()> {
    match current() {
        Some(registry) => registry.set(effective(mega)),
        None => Ok(()),
    }
}

/// Whether [`enqueue_switch`] with `mega` has work.
pub(in crate::real) fn switch_due(mega: bool) -> bool {
    current().is_some_and(|registry| registry.mega.get() != effective(mega))
}

/// The faster switch's half of `pro_megamoe_runtime::switch_layouts`: enqueue the in-place
/// permutation to `mega` without draining.
///
/// # Safety
/// As [`MegaLayout::enqueue`]; the caller then drains and calls [`account`].
pub(in crate::real) unsafe fn enqueue_switch(mega: bool) -> Result<()> {
    match current() {
        Some(registry) => unsafe { registry.enqueue(effective(mega), true).map(drop) },
        None => Ok(()),
    }
}

/// After the drain that follows [`enqueue_switch`]: add its GPU time.
pub(in crate::real) fn account() -> Result<()> {
    current().map_or(Ok(()), |registry| registry.clock.account())
}

/// Restores the natural WQ_B / WoA layout (before decode / verify graph replays).
pub fn ensure_natural() -> Result<()> {
    match current() {
        Some(registry) => registry.set(false),
        None => Ok(()),
    }
}

/// `IG_PRO_LAYOUT_SWITCH_VERIFY=1`: every registered layer's WQ_B weight and scales and WoA
/// weight through the legacy and the faster switch, both directions, compared by a digest of
/// all bytes.
pub(in crate::real) fn verify_switch() -> Result<()> {
    let Some(registry) = current() else { return Ok(()) };
    if !crate::real::pro_layout_switch::verify()? {
        return Ok(());
    }
    use crate::real::pro_layout_switch::{require_same, Digest};
    if registry.mega.get() {
        return Err("Pro R3 layout-switch check needs the natural layout".into());
    }
    let digest = |registry: &MegaLayout| -> Result<Digest> {
        let mut digest = Digest::new();
        for entry in registry.layers.borrow().iter() {
            for buffer in [&entry.q_weight, &entry.q_scales, &entry.woa_weight] {
                let mut bytes = vec![0u8; buffer.bytes()];
                buffer.read(0, &mut bytes)?;
                digest = digest.add(&bytes);
            }
        }
        Ok(digest)
    };
    let switch = |registry: &MegaLayout, mega: bool, fast: bool| -> Result<Digest> {
        ig_kernels::sync()?;
        unsafe { registry.enqueue(mega, fast)? };
        ig_kernels::sync()?;
        registry.clock.account()?;
        digest(registry)
    };
    let own_scratch = registry.scratch.borrow().is_none();
    if own_scratch {
        *registry.scratch.borrow_mut() = Some(DeviceBuf::alloc(layout::Q_ROWS * Q_ROW_BYTES)?);
    }
    let (switches, gpu_ms) = (registry.switches.get(), registry.clock.gpu_ms());
    let started = std::time::Instant::now();
    let original = digest(&registry)?;
    let legacy = switch(&registry, true, false)?;
    let legacy_back = switch(&registry, false, false)?;
    let fast = switch(&registry, true, true)?;
    let fast_back = switch(&registry, false, true)?;
    if own_scratch {
        *registry.scratch.borrow_mut() = None;
    }
    // The check's switches are not serving switches.
    registry.switches.set(switches);
    registry.clock.restore(gpu_ms);
    require_same("Pro R3 WQ_B / WoA", original, legacy, legacy_back, fast, fast_back)?;
    eprintln!(
        "PRO_LAYOUT_SWITCH_CHECK {{\"part\":\"r3_attention\",\"layers\":{},\"legacy_vs_fast\":\"same\",\"round_trip\":\"same\",\"digest\":\"{:016x}\",\"ms\":{}}}",
        registry.layers.borrow().len(), fast.value(), started.elapsed().as_millis()
    );
    Ok(())
}

/// Startup self-check on one registered layer: permute to mega and back on the device and
/// compare with the CPU maps (WQ_B rows, WoA pieces) and the original bytes.
pub(in crate::real) fn self_check() -> Result<()> {
    let Some(registry) = current() else { return Ok(()) };
    let layers = registry.layers.borrow();
    let Some(entry) = layers.first() else { return Ok(()) };
    let (row_bytes, planes) = (entry.q_row_bytes, entry.q_planes);
    let read = |buffer: &DeviceBuf, offset: usize, bytes: usize| -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        buffer.read(offset, &mut out)?;
        Ok(out)
    };
    // Sample rows: WQ_B natural rows and WoA rows before the switch.
    let q_rows = [0usize, 17, 511, 512, 4097, 65535];
    let q_before: Vec<_> = q_rows.iter().map(|&r| read(&entry.q_weight, r * row_bytes, row_bytes)).collect::<Result<_>>()?;
    let s_before = read(&entry.q_scales, 0, entry.q_scales.bytes())?;
    let w_before = read(&entry.woa_weight, 5 * WOA_WIDTH, WOA_WIDTH)?;
    let full_before = read(&entry.woa_weight, 0, 64 * WOA_WIDTH)?;
    drop(layers);
    registry.set(true)?;
    let layers = registry.layers.borrow();
    let entry = &layers[0];
    for (row, before) in q_rows.iter().zip(&q_before) {
        let mega = layout::q_b_row(*row, false);
        if &read(&entry.q_weight, mega * row_bytes, row_bytes)? != before {
            return Err(format!("Pro R3 mega WQ_B row {row} differs after the switch").into());
        }
    }
    let s_mega = read(&entry.q_scales, 0, entry.q_scales.bytes())?;
    for plane in 0..planes {
        for row in [0usize, 31, 513, 65535] {
            let (a, b) = (plane * layout::Q_ROWS + row, plane * layout::Q_ROWS + layout::q_b_row(row, false));
            if s_before[a * 4..a * 4 + 4] != s_mega[b * 4..b * 4 + 4] {
                return Err(format!("Pro R3 mega WQ_B scale row {row} differs after the switch").into());
            }
        }
    }
    let w_mega = read(&entry.woa_weight, 5 * WOA_WIDTH, WOA_WIDTH)?;
    for piece in 0..WOA_WIDTH / 32 {
        let out = layout::woa_piece(piece, false);
        if w_before[piece * 32..piece * 32 + 32] != w_mega[out * 32..out * 32 + 32] {
            return Err(format!("Pro R3 mega WoA piece {piece} differs after the switch").into());
        }
    }
    drop(layers);
    registry.set(false)?;
    let layers = registry.layers.borrow();
    let entry = &layers[0];
    for (row, before) in q_rows.iter().zip(&q_before) {
        if &read(&entry.q_weight, row * row_bytes, row_bytes)? != before {
            return Err(format!("Pro R3 mega WQ_B row {row} differs after the round trip").into());
        }
    }
    if read(&entry.q_scales, 0, entry.q_scales.bytes())? != s_before
        || read(&entry.woa_weight, 0, 64 * WOA_WIDTH)? != full_before
    {
        return Err("Pro R3 mega layout round trip differs".into());
    }
    Ok(())
}

/// One line at teardown: switches and their total wall time.
pub(in crate::real) fn report() {
    if let Some(registry) = current() {
        eprintln!(
            "PRO_R3_MEGA_SWITCHES {{\"switches\":{},\"total_us\":{},\"gpu_us\":{:.0},\"layers\":{},\"fast\":{}}}",
            registry.switches.get(), registry.switch_us.get(), registry.clock.gpu_ms() * 1e3,
            registry.layers.borrow().len(), registry.fast
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woa32_scales_replicate_and_interleave_the_block_scales() {
        // Distinct exponent per (group, row, K block).
        let exp = |g: usize, m: usize, k: usize| ((g * 7 + m * 3 + k) % 200 + 20) as u32;
        let mut words = vec![0u32; WOA_SCALE128_WORDS];
        for g in 0..WOA_GROUPS {
            for m in 0..WOA_RANK {
                for k in 0..32 {
                    words[(g * 8 + k / 4) * WOA_RANK + m] |= exp(g, m, k) << (8 * (k % 4));
                }
            }
        }
        let out = woa32_from_woa128(&words).unwrap();
        for (g, m) in [(0, 0), (3, 17), (15, 1023)] {
            // Mega column c' = chunk * 256 + head * 32 + i holds natural column head * 512 + chunk * 32 + i.
            for mega_col in (0..WOA_WIDTH).step_by(32) {
                let (chunk, head) = (mega_col / 256, (mega_col % 256) / 32);
                let natural_block = (head * 512 + chunk * 32) / 128;
                let index = mega_col / 32;
                let byte = (out[(g * 32 + index / 4) * WOA_RANK + m] >> (8 * (index % 4))) & 0xff;
                assert_eq!(byte, exp(g, m, natural_block));
            }
        }
    }
}
