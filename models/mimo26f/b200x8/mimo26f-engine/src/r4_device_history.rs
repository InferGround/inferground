//! Lossless bounded-history payload updates over the existing typed KV and fixed role pool.
//! Scope, producer and history-commit fences remain unchanged in this first migration.
use super::*;
use crate::r3_workspace::Buffer;
use crate::r4_row_layout::{self, CopyPlan};
use mimo26f_kernels::mimo26f::r4_group_rows;

#[derive(Default)]
pub(super) struct State {
    pub(super) enabled: bool,
    mla_rows: Cell<u64>,
    indexer_history_rows: Cell<u64>,
    indexer_current_rows: Cell<u64>,
    scale_metadata_bytes: Cell<u64>,
}

fn requested(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_DEVICE_HISTORY must be 0 or 1")),
    }
}

fn geometry(pass: usize, scale: usize, rot: usize, capacity: u32) -> Result<()> {
    if (pass, scale, rot, capacity) != (1024, 0, 128, 128) {
        return Err(Error::new(
            "device history requires fixed BF16 MLA geometry and capacity",
        ));
    }
    Ok(())
}

fn positions(current: u32, past: &[u32]) -> Result<()> {
    if current >= 128 || past.iter().any(|&p| p >= current) || past.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(Error::new(
            "device history positions must be unique ascending past rows below capacity",
        ));
    }
    Ok(())
}

fn unit_scale(scale: [u8; 4]) -> Result<()> {
    // Reuse the original decoder's exact refusal. These zero payload values are
    // validation scratch only and are never written to the model's device rows.
    let mut row = [0u8; 260];
    row[256..].copy_from_slice(&scale);
    indexer_k::decode_row_bf16(&row, &mut [0.0f32; 128]).map_err(kernel)
}

fn bump(counter: &Cell<u64>, amount: u64) -> Result<()> {
    let next = counter
        .get()
        .checked_add(amount)
        .ok_or_else(|| Error::new("device history witness counter overflow"))?;
    counter.set(next);
    Ok(())
}

fn spans(items: &[(usize, usize, usize)]) -> Result<()> {
    if items.is_empty() {
        return Err(Error::new("device history payload has no buffers"));
    }
    let mut ranges = Vec::with_capacity(items.len());
    for &(pointer, capacity, needed) in items {
        if pointer == 0 || !pointer.is_multiple_of(16) || needed == 0 || needed > capacity {
            return Err(Error::new(
                "device history payload pointer, alignment or extent refused",
            ));
        }
        let end = pointer
            .checked_add(needed)
            .ok_or_else(|| Error::new("device history payload address overflow"))?;
        if ranges.iter().any(|&(lo, hi)| pointer < hi && lo < end) {
            return Err(Error::new("device history payload buffers overlap"));
        }
        ranges.push((pointer, end));
    }
    Ok(())
}

fn payload_admission<const N: usize>(
    stream: &Stream,
    buffers: [(&DeviceBuf, usize); N],
) -> Result<()> {
    let device = mimo26f_kernels::host::current_device_index();
    if buffers.iter().any(|(b, _)| b.device() != device) {
        return Err(Error::new(
            "device history payload device differs from its caller",
        ));
    }
    spans(
        &buffers
            .iter()
            .map(|(b, n)| (b.ptr() as usize, b.bytes(), *n))
            .collect::<Vec<_>>(),
    )?;
    r4_group_rows::validate_eager_stream(stream).map_err(host_error)
}

// The caller retains all typed buffers through its original final stream fence.
fn widen_mla_payload(
    stream: &Stream,
    pass: &DeviceBuf,
    rot: &DeviceBuf,
    latent: &mut DeviceBuf,
    roped: &mut DeviceBuf,
) -> Result<()> {
    payload_admission(
        stream,
        [(pass, 1024), (rot, 128), (latent, 2048), (roped, 256)],
    )?;
    r4_group_rows::widen(stream, pass, latent, 512).map_err(host_error)?;
    r4_group_rows::widen(stream, rot, roped, 64).map_err(host_error)
}

// The caller completes the original KV producer before this four-byte host read.
fn widen_indexer_payload(stream: &Stream, row: &DeviceBuf, target: &mut DeviceBuf) -> Result<()> {
    payload_admission(stream, [(row, 260), (target, 512)])?;
    let mut scale = [0u8; 4];
    if let Err(error) = row.read(256, &mut scale) {
        eprintln!("device history scale read completion unknown: {error}; aborting with host and device owners live");
        std::process::abort();
    }
    unit_scale(scale)?;
    r4_group_rows::widen(stream, row, target, 128).map_err(host_error)
}

fn copy_current_payload(
    stream: &Stream,
    current: &DeviceBuf,
    output: &mut DeviceBuf,
    position: u32,
    failure_event: &Event,
) -> Result<()> {
    if position >= 128 {
        return Err(Error::new("current device history position exceeds capacity"));
    }
    let offset = position as usize * 512;
    payload_admission(stream, [(current, 512), (output, offset + 512)])?;
    let plan = CopyPlan::new(current.bytes(), output.bytes(), 0, offset, 512, 512, 512, 1)?;
    r4_row_layout::enqueue(stream, current, output, &plan, failure_event)
}

impl EagerForwardDevice {
    /// Configure one fresh active owner before the first request. Default is off.
    pub fn configure_r4_device_history(&mut self) -> Result<()> {
        let value = std::env::var("IG_MIMO26F_R4_DEVICE_HISTORY");
        let enabled = match value {
            Ok(ref value) => requested(Some(value))?,
            Err(std::env::VarError::NotPresent) => false,
            Err(_) => return Err(Error::new("IG_MIMO26F_R4_DEVICE_HISTORY is not Unicode")),
        };
        if self.r4_history.enabled || self.forward_id != 0 {
            return Err(Error::new(
                "device history configuration requires a fresh immutable owner",
            ));
        }
        if !enabled {
            return Ok(());
        }
        if self.r2_poisoned.get()
            || self.cfg.layers != 78
            || self.cfg.mtp_head
            || self.r2_history_budget == 0
            || self.r3_workspace.borrow().is_none()
            || !self
                .dp8_moe
                .as_ref()
                .is_some_and(|peer| peer.uses_device_payload())
            || CaptureGuard::active()
            || mimo26f_kernels::is_stub_build()
        {
            return Err(Error::new("device history requires a fresh fixed-owner BF16 trunk with bounded history, resident workspace and device DP8"));
        }
        let device = self.r2_validate_device()?;
        let arena = self
            .kv
            .as_ref()
            .ok_or_else(|| Error::new("device history requires bound KV"))?;
        let g = arena.dev.geometry();
        geometry(
            g.pass_bytes as usize,
            g.scale_bytes as usize,
            g.rot_bytes as usize,
            arena.max_tokens,
        )?;
        if arena.dtype != KvDtype::Bf16
            || arena.dtype.indexer_row_bytes() != 260
            || arena.request != self.my_rank as u32
            || device != self.my_rank as i32
            || arena.full_layers.len() != 21
        {
            return Err(Error::new(
                "device history dtype, indexer, owner or request refused",
            ));
        }
        self.owned_device_kv()?;
        self.r4_history.enabled = true;
        Ok(())
    }

    pub fn r4_device_history_enabled(&self) -> bool {
        self.r4_history.enabled
    }

    pub fn r4_device_history_metrics(&self) -> serde_json::Value {
        let s = &self.r4_history;
        serde_json::json!({"enabled":s.enabled,"mla_past_rows":s.mla_rows.get(),
            "indexer_past_rows":s.indexer_history_rows.get(),
            "indexer_current_f32_rows":s.indexer_current_rows.get(),
            "scale_metadata_host_bytes":s.scale_metadata_bytes.get(),
            "new_standalone_device_bytes":0,
            "policy":"current F32 D2D; past BF16 original widen; original scale refusal and fences retained"})
    }

    fn r4_history_stream(&self, stream: &Stream) -> Result<()> {
        if !self.r4_history.enabled
            || self.r2_poisoned.get()
            || self.r2_validate_device()? != self.my_rank as i32
        {
            return Err(Error::new(
                "device history owner is disabled, foreign or poisoned",
            ));
        }
        r4_group_rows::validate_eager_stream(stream).map_err(host_error)
    }

    pub(super) fn r4_device_mla_rows<'s>(
        &self,
        stream: &'s Stream,
        layer: u16,
        past: &[u32],
    ) -> Result<Vec<(Buffer<'s>, Buffer<'s>)>> {
        if past.is_empty() {
            return Ok(Vec::new());
        }
        self.r4_history_stream(stream)?;
        let arena = self
            .kv
            .as_ref()
            .ok_or_else(|| Error::new("device MLA requires bound KV"))?;
        let g = *arena.dev.geometry();
        geometry(
            g.pass_bytes as usize,
            g.scale_bytes as usize,
            g.rot_bytes as usize,
            arena.max_tokens,
        )?;
        positions(arena.position, past)?;
        if layer >= 78 || arena.dtype != KvDtype::Bf16 {
            return Err(Error::new("device MLA layer or dtype refused"));
        }
        let mut out = Vec::with_capacity(past.len());
        for chunk in past.chunks(CACHED_MLA_STAGE_CHUNK) {
            let mut prepared = Vec::with_capacity(chunk.len());
            // Acquire every existing role before the first KV read in this chunk.
            for &p in chunk {
                prepared.push((
                    p,
                    self.r3_temp(stream, &format!("history-pass-{p}"), 1024)?,
                    self.r3_temp(stream, &format!("history-scale-{p}"), 4)?,
                    self.r3_temp(stream, &format!("history-rot-{p}"), 128)?,
                    self.r3_temp(stream, &format!("history-latent-{p}"), 512 * 4)?,
                    self.r3_temp(stream, &format!("history-roped-{p}"), 64 * 4)?,
                ));
            }
            for (p, pass, scale, rot, _, _) in &mut prepared {
                self.owned_device_kv()?
                    .read_mla(
                        stream,
                        self.attention_request(),
                        layer as u32,
                        *p,
                        pass,
                        scale,
                        rot,
                    )
                    .map_err(|e| Error::new(e.to_string()))?;
            }
            let fence = Event::new_disable_timing().map_err(host_error)?;
            fence_kernel_writes(stream, &fence, "cached MLA latent")?;
            for (_, pass, _, rot, latent, roped) in &mut prepared {
                widen_mla_payload(stream, pass, rot, latent, roped)?;
            }
            for (_, _pass, _scale, _rot, latent, roped) in prepared {
                out.push((latent, roped));
                // Original Buffer drop fences finish each source's last use.
            }
        }
        bump(&self.r4_history.mla_rows, past.len() as u64)?;
        Ok(out)
    }

    pub(super) fn r4_device_indexer_rows(
        &self,
        stream: &Stream,
        full_index: u32,
        key_len: u32,
        pos: u32,
        current: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.r4_history_stream(stream)?;
        let arena = self
            .kv
            .as_ref()
            .ok_or_else(|| Error::new("device indexer requires bound KV"))?;
        if arena.dtype != KvDtype::Bf16
            || arena.max_tokens != 128
            || full_index >= 21
            || current.device() != self.my_rank as i32
            || current.bytes() < 512
            || pos >= 128
            || key_len != pos + 1
        {
            return Err(Error::new(
                "device indexer owner, geometry or position refused",
            ));
        }
        let slot = crate::r2_history::Slot::Indexer(full_index);
        let (mut views, missing) = self.r2_history_begin(slot, pos, key_len)?;
        positions(pos, &missing)?;
        let mut out = views.remove(0);
        let failure_event = Event::new_disable_timing().map_err(host_error)?;
        for p in missing.iter().copied().chain(std::iter::once(pos)) {
            if p == pos {
                self.r2_history
                    .borrow()
                    .as_ref()
                    .expect("installed history pool")
                    .fence(stream, slot)?;
                copy_current_payload(stream, current, &mut out, p, &failure_event)?;
            } else {
                let mut row = self.r3_temp(stream, "indexer-cache-row", 260)?;
                self.owned_device_kv()?
                    .read_indexer_k(stream, self.attention_request(), full_index, p, &mut row)
                    .map_err(|e| Error::new(e.to_string()))?;
                self.r2_history
                    .borrow()
                    .as_ref()
                    .expect("installed history pool")
                    .fence(stream, slot)?;
                let mut target =
                    DeviceBuf::from_dev_ptr(out.ptr_at(p as usize * 512).cast_mut(), 512);
                widen_indexer_payload(stream, &row, &mut target)?;
            }
        }
        self.r2_history_commit(stream, slot, &missing)?;
        bump(&self.r4_history.indexer_history_rows, missing.len() as u64)?;
        bump(&self.r4_history.indexer_current_rows, 1)?;
        bump(
            &self.r4_history.scale_metadata_bytes,
            missing.len() as u64 * 4,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_mode_and_fixed_bf16_geometry_refuse_other_formats() {
        for value in [None, Some("0")] {
            assert!(!requested(value).unwrap());
        }
        assert!(requested(Some("1")).unwrap());
        for value in ["", "2", "true", " 1", "01"] {
            assert!(requested(Some(value)).is_err());
        }
        geometry(1024, 0, 128, 128).unwrap();
        for value in [
            (512, 0, 128, 128),
            (1024, 16, 128, 128),
            (1024, 0, 64, 128),
            (1024, 0, 128, 127),
        ] {
            assert!(geometry(value.0, value.1, value.2, value.3).is_err());
        }
    }
    #[test]
    fn past_rows_never_publish_current_or_repeat_an_identity() {
        positions(0, &[]).unwrap();
        positions(127, &(0..127).collect::<Vec<_>>()).unwrap();
        for (current, past) in [
            (0, vec![0]),
            (4, vec![4]),
            (4, vec![0, 0]),
            (4, vec![2, 1]),
            (128, vec![0]),
            (127, vec![128]),
        ] {
            assert!(positions(current, &past).is_err());
        }
    }
    #[test]
    fn scale_metadata_refusal_is_the_original_decoder_for_every_test_bit_pattern() {
        let values = [
            0x3f800000u32,
            0,
            0x80000000,
            0x3f800001,
            0x3f7fffff,
            0x40000000,
            0xbf800000,
            0x7f800000,
            0xff800000,
            0x7fc00001,
            1,
        ];
        for bits in values {
            let mut original = [0u8; 260];
            for (i, value) in original[..256].iter_mut().enumerate() {
                *value = (i * 71) as u8;
            }
            original[256..].copy_from_slice(&bits.to_le_bytes());
            assert_eq!(
                unit_scale(bits.to_le_bytes()).is_ok(),
                indexer_k::decode_row_bf16(&original, &mut [0.0; 128]).is_ok()
            );
            assert_eq!(unit_scale(bits.to_le_bytes()).is_ok(), bits == 0x3f800000);
        }
    }
    #[test]
    fn completed_payload_witness_never_wraps_or_counts_a_refused_increment() {
        let counter = Cell::new(u64::MAX - 1);
        bump(&counter, 1).unwrap();
        assert!(bump(&counter, 1).is_err());
        assert_eq!(counter.get(), u64::MAX);
        assert!(!State::default().enabled);
    }
}

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path = "r4_device_history_qualification.rs"]
mod qualification;

#[cfg(test)]
mod payload_admission_tests {
    use super::*;
    #[test]
    fn complete_fixed_payload_spans_refuse_cross_role_alias_and_actual_short_buffers() {
        spans(&[
            (0x10000, 1024, 1024),
            (0x11000, 128, 128),
            (0x12000, 2048, 2048),
            (0x13000, 256, 256),
        ])
        .unwrap();
        for bad in [
            vec![],
            vec![(0, 1024, 1024)],
            vec![(0x10001, 1024, 1024)],
            vec![(0x10000, 1023, 1024)],
            vec![(0x10000, 1024, 0)],
            vec![(usize::MAX - 15, 32, 32)],
            vec![(0x10000, 1024, 1024), (0x103f0, 128, 128)],
            vec![(0x10000, 260, 260), (0x10100, 512, 512)],
        ] {
            assert!(spans(&bad).is_err());
        }
        spans(&[(0x10000, 512, 512), (0x20000, 65536, 65536)]).unwrap();
        assert!(spans(&[(0x10000, 512, 512), (0x20000, 65535, 65536)]).is_err());
    }
}
