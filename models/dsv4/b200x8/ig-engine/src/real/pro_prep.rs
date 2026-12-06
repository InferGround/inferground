//! Pro BF16 preparation through the pinned SGLang scalar/warp closures.
//! Frequency rows are explicit caller data; production table generation is a
//! separate P3 responsibility, never inferred from a successful consumer test.
use super::pro_f32_ops::{big_packed_rows, PRO_LONG_PACKED_ATTENTION_ROWS, PRO_WIDE_PACKED_ATTENTION_ROWS, PRO_WIDE_PACKED_C4_KEY_ROWS};
use super::pro_ops::ProOperatorOwner;
use super::{DeviceBuf, ProBf16Activation, ProCheckpoint, ProRotaryCache, Result};
use ig_kernels::pro_prep_ops::{self, ProPrepGeometry};
use std::{rc::Rc, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub enum ProRopeRole {
    Query,
    Output,
    Kv,
    IndexQuery,
    IndexKv,
}
impl ProRopeRole {
    fn layout(self) -> (u32, u32, bool) {
        match self {
            Self::Query => (128, 512, false),
            Self::Output => (128, 512, true),
            Self::Kv => (1, 512, false),
            Self::IndexQuery => (64, 128, false),
            Self::IndexKv => (1, 128, false),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum ProIndexPrepRole {
    Query,
    Key,
}
impl ProIndexPrepRole {
    fn heads(self) -> u32 {
        match self {
            Self::Query => 64,
            Self::Key => 1,
        }
    }
}

fn coefficient_contract(positions: &[u32], bytes: &[u8], max_position: u32, wide: bool) -> Result<()> {
    coefficient_rows_contract(positions, bytes, max_position, wide, true)
}

/// The consumer contract of uploaded coefficient rows: an admitted row count,
/// bounded positions, one 256-byte row per position and, with `scan_finite`,
/// finite F32 pairs. Rows gathered from the load-validated frequency tables
/// skip only the finite scan (`table_rotary_rows`).
fn coefficient_rows_contract(
    positions: &[u32], bytes: &[u8], max_position: u32, wide: bool, scan_finite: bool,
) -> Result<()> {
    let rows = positions.len();
    let valid_rows = (1..=128).contains(&rows) || (wide
        && (matches!(rows, 512 | PRO_WIDE_PACKED_ATTENTION_ROWS | PRO_WIDE_PACKED_C4_KEY_ROWS) || big_packed_rows(rows)));
    if !valid_rows
        || positions.iter().any(|&p| p >= max_position)
        || bytes.len() != positions.len() * 64 * 4
        || (scan_finite && bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000))
    {
        return Err(
            "Pro rotary rows require an admitted batch, bounded positions and finite F32 complex pairs"
                .into(),
        );
    }
    Ok(())
}

/// H1: a prefill step's device rotary rows, one per table role and exact
/// positions, shared by every layer of the step (`step_rotary_rows`).
pub(crate) type ProStepRotaryRows = super::pro_rotary_cache::StepRotaryMemo<ProRotaryRows>;

pub struct ProRotaryRows {
    data: Rc<DeviceBuf>,
    positions: Vec<u32>,
    source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
    /// The coefficients a row view reads (`slice_rotary_rows`).
    parent: Option<Rc<DeviceBuf>>,
}
impl Clone for ProRotaryRows {
    fn clone(&self) -> Self {
        Self {
            data: Rc::clone(&self.data),
            positions: self.positions.clone(),
            source: Arc::clone(&self.source),
            owner: self.owner.child(),
            parent: self.parent.clone(),
        }
    }
}

impl ProRotaryRows {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
}

pub struct ProQatBf16 {
    activation: ProBf16Activation,
    scales: DeviceBuf,
}
impl ProQatBf16 {
    pub fn activation(&self) -> &ProBf16Activation {
        &self.activation
    }
    pub fn scales(&self) -> &DeviceBuf {
        &self.scales
    }
    pub fn read_scales(&self) -> Result<Vec<u8>> {
        self.activation.owner.check()?;
        let mut bytes = vec![0; self.scales.bytes()];
        self.scales.read(0, &mut bytes)?;
        Ok(bytes)
    }
    pub fn into_activation(self) -> ProBf16Activation {
        self.activation
    }
}

pub struct ProPreparationContext {
    source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
    max_position: u32,
}
impl ProPreparationContext {
    pub fn new(source: Arc<ProCheckpoint>, device: i32, reserve: u64) -> Result<Self> {
        if source.config.raw["qk_rope_head_dim"].as_u64() != Some(64)
            || source.config.raw["max_position_embeddings"].as_u64() != Some(1048576)
            || !pro_prep_ops::available()
        {
            return Err(
                "Pro preparation requires its official geometry and real CUDA backend".into(),
            );
        }
        Ok(Self {
            source,
            owner: ProOperatorOwner::new(device, reserve)?,
            max_position: 1048576,
        })
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }

    /// Upload preselected coefficient rows with explicit positions and source.
    /// The caller proves their formula/identity; this API checks the consumer
    /// shape and ownership contract, not native frequency generation.
    pub fn rotary_rows(&self, positions: &[u32], bytes: &[u8]) -> Result<ProRotaryRows> {
        self.upload_rotary_rows(positions, bytes, false)
    }
    pub(super) fn packed_attention_rotary_rows(&self, positions: &[u32], bytes: &[u8]) -> Result<ProRotaryRows> {
        self.upload_rotary_rows(positions, bytes, true)
    }
    fn upload_rotary_rows(&self, positions: &[u32], bytes: &[u8], wide: bool) -> Result<ProRotaryRows> {
        self.owner.check()?;
        coefficient_contract(positions, bytes, self.max_position, wide)?;
        self.upload_admitted_rows(positions, bytes)
    }

    /// H1: the rows of `positions` gathered from `table`'s load-validated
    /// frequency table for `ratio` (`wide`: the packed admission) and uploaded,
    /// as `packed_attention_rotary_rows` / `rotary_rows` would over the same
    /// gather. Every table was scanned for non-finite values when it was admitted
    /// (`ProRotaryCache::load`), so only that scan is skipped here; the row-count,
    /// position and extent checks stay.
    pub(super) fn table_rotary_rows(
        &self, table: &ProRotaryCache, ratio: usize, positions: &[u32], wide: bool,
    ) -> Result<ProRotaryRows> {
        let bytes = table.table_rows(ratio, positions, wide)?;
        self.owner.check()?;
        coefficient_rows_contract(positions, &bytes, self.max_position, wide, false)?;
        self.upload_admitted_rows(positions, &bytes)
    }

    /// H1: [`table_rotary_rows`](Self::table_rotary_rows) once per prefill step:
    /// the step's device rows for the same table, role, admission and positions
    /// when this context's device and source own them, else a fresh gather and
    /// upload kept in `step` for the step's later layers.
    pub(super) fn step_rotary_rows(
        &self, step: &mut ProStepRotaryRows, table: &Arc<ProRotaryCache>, ratio: usize, positions: &[u32], wide: bool,
    ) -> Result<ProRotaryRows> {
        self.owner.check()?;
        step.get_or_make(
            table, ratio, positions, wide,
            |rows| rows.owner.device == self.owner.device && Arc::ptr_eq(&rows.source, &self.source),
            || self.table_rotary_rows(table, ratio, positions, wide),
        )
    }

    fn upload_admitted_rows(&self, positions: &[u32], bytes: &[u8]) -> Result<ProRotaryRows> {
        self.owner.budget(bytes.len() as u64)?;
        let mut data = DeviceBuf::alloc(bytes.len())?;
        data.write(0, bytes)?;
        Ok(ProRotaryRows {
            data: Rc::new(data),
            positions: positions.to_vec(),
            source: Arc::clone(&self.source),
            owner: self.owner.child(),
            parent: None,
        })
    }

    /// Rows `offset..offset + count` of a packed span aggregate's
    /// coefficients as one span's rows (up to the aggregate's 1024, or varlen 2048's
    /// 2048), reading the aggregate's device coefficients, which the view keeps alive.
    pub(super) fn slice_rotary_rows(&self, rows: &ProRotaryRows, offset: usize, count: usize) -> Result<ProRotaryRows> {
        self.owner.check()?;
        rows.owner.check()?;
        const ROW_BYTES: usize = 64 * 4;
        let end = offset.checked_add(count).ok_or("Pro rotary row view extent overflows")?;
        if !(1..=PRO_LONG_PACKED_ATTENTION_ROWS).contains(&count)
            || end > rows.positions.len()
            || rows.data.bytes() != rows.positions.len() * ROW_BYTES
            || rows.owner.device != self.owner.device
            || !Arc::ptr_eq(&rows.source, &self.source)
            || rows.data.is_pinned()
        {
            return Err("Pro rotary row view extent or owner differs".into());
        }
        let parent = Rc::clone(rows.parent.as_ref().unwrap_or(&rows.data));
        // SAFETY: in bounds of the aggregate's allocation, which `parent` keeps alive.
        let ptr = unsafe { rows.data.ptr().cast::<u8>().add(offset * ROW_BYTES) };
        Ok(ProRotaryRows {
            data: Rc::new(DeviceBuf::from_dev_ptr(ptr.cast_mut().cast(), count * ROW_BYTES)),
            positions: rows.positions[offset..end].to_vec(),
            source: Arc::clone(&self.source),
            owner: self.owner.child(),
            parent: Some(parent),
        })
    }
    pub(super) fn rewrite_rotary_rows(
        &self,
        rows: &mut ProRotaryRows,
        positions: &[u32],
        bytes: &[u8],
    ) -> Result<()> {
        self.owner.check()?;
        rows.owner.check()?;
        coefficient_contract(positions, bytes, self.max_position, false)?;
        if rows.owner.device != self.owner.device
            || !Arc::ptr_eq(&rows.source, &self.source)
            || rows.positions.len() != positions.len()
            || rows.data.is_pinned()
            || rows.parent.is_some()
        {
            return Err("Pro resident rotary row geometry or owner differs".into());
        }
        let data = Rc::get_mut(&mut rows.data).ok_or("Pro resident rotary rows still have active consumers")?;
        if data.bytes() != bytes.len() {
            return Err("Pro resident rotary coefficient extent differs".into());
        }
        data.write(0, bytes)?;
        rows.positions.copy_from_slice(positions);
        Ok(())
    }

    fn check_input(&self, input: &ProBf16Activation, heads: u32, dim: u32, wide: bool) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        if input.owner.device != self.owner.device
            || (!wide && !(1..=128).contains(&input.rows))
            || input.cols != heads as usize * dim as usize
        {
            return Err("Pro preparation input does not match its declared role/owner".into());
        }
        Ok(())
    }
    pub fn rope(
        &self,
        input: &ProBf16Activation,
        rows: &ProRotaryRows,
        role: ProRopeRole,
    ) -> Result<ProBf16Activation> {
        self.rope_impl(input, rows, role, false)
    }
    pub(super) fn rope_packed_attention(
        &self,
        input: &ProBf16Activation,
        rows: &ProRotaryRows,
        role: ProRopeRole,
    ) -> Result<ProBf16Activation> {
        self.rope_impl(input, rows, role, input.rows > 128)
    }
    fn rope_impl(
        &self,
        input: &ProBf16Activation,
        rows: &ProRotaryRows,
        role: ProRopeRole,
        wide: bool,
    ) -> Result<ProBf16Activation> {
        let (heads, dim, inverse) = role.layout();
        if wide && !matches!((input.rows, role),
            (256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS, ProRopeRole::Query | ProRopeRole::Output)
            | (PRO_WIDE_PACKED_C4_KEY_ROWS, ProRopeRole::Kv | ProRopeRole::IndexKv))
        {
            return Err("Pro wide packed RoPE requires M1024 query/output or M256 C4 keys".into());
        }
        self.check_input(input, heads, dim, wide)?;
        rows.owner.check()?;
        if rows.owner.device != self.owner.device
            || rows.positions.len() != input.rows
            || !Arc::ptr_eq(&rows.source, &self.source)
        {
            return Err("Pro rotary rows belong to another source/owner or token batch".into());
        }
        let shape = ProPrepGeometry::Rope {
            tokens: input.rows as u32,
            heads,
            dim,
            inverse,
        };
        self.prepare_activation(input, Some(&rows.data), shape, wide)
    }
    fn prepare_activation(
        &self,
        input: &ProBf16Activation,
        coeff: Option<&DeviceBuf>,
        shape: ProPrepGeometry,
        wide: bool,
    ) -> Result<ProBf16Activation> {
        let bytes = if wide { shape.packed_attention_bytes()? } else { shape.bytes()? };
        self.owner.budget((bytes[0] + 4) as u64)?;
        let mut output = DeviceBuf::alloc(bytes[0])?;
        if wide {
            pro_prep_ops::apply_packed_attention(&mut output, &input.data, coeff, None, shape)?;
        } else {
            pro_prep_ops::apply(&mut output, &input.data, coeff, None, shape)?;
        }
        Ok(ProBf16Activation {
            data: output,
            rows: input.rows,
            cols: input.cols,
            owner: self.owner.child(),
        })
    }
    pub fn hadamard(
        &self,
        input: &ProBf16Activation,
        role: ProIndexPrepRole,
    ) -> Result<ProBf16Activation> {
        self.hadamard_impl(input, role, false)
    }
    pub(super) fn hadamard_packed_c4_keys(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.hadamard_impl(input, ProIndexPrepRole::Key, input.rows == PRO_WIDE_PACKED_C4_KEY_ROWS)
    }
    fn hadamard_impl(
        &self,
        input: &ProBf16Activation,
        role: ProIndexPrepRole,
        wide: bool,
    ) -> Result<ProBf16Activation> {
        let heads = role.heads();
        self.check_input(input, heads, 128, wide)?;
        let shape = ProPrepGeometry::Hadamard { tokens: input.rows as u32, heads };
        self.prepare_activation(input, None, shape, wide)
    }
    fn qat(&self, input: &ProBf16Activation, shape: ProPrepGeometry, wide: bool) -> Result<ProQatBf16> {
        let bytes = if wide { shape.packed_attention_bytes()? } else { shape.bytes()? };
        self.owner.budget((bytes[0] + bytes[2] + 4) as u64)?;
        let mut output = DeviceBuf::alloc(bytes[0])?;
        let mut scales = DeviceBuf::alloc(bytes[2])?;
        if wide {
            pro_prep_ops::apply_packed_attention(&mut output, &input.data, None, Some(&mut scales), shape)?;
        } else {
            pro_prep_ops::apply(&mut output, &input.data, None, Some(&mut scales), shape)?;
        }
        Ok(ProQatBf16 {
            activation: ProBf16Activation {
                data: output,
                rows: input.rows,
                cols: input.cols,
                owner: self.owner.child(),
            },
            scales,
        })
    }
    pub fn qat_index(
        &self,
        input: &ProBf16Activation,
        role: ProIndexPrepRole,
    ) -> Result<ProQatBf16> {
        self.qat_index_impl(input, role, false)
    }
    pub(super) fn qat_packed_c4_keys(&self, input: &ProBf16Activation) -> Result<ProQatBf16> {
        self.qat_index_impl(input, ProIndexPrepRole::Key, input.rows == PRO_WIDE_PACKED_C4_KEY_ROWS)
    }
    fn qat_index_impl(
        &self,
        input: &ProBf16Activation,
        role: ProIndexPrepRole,
        wide: bool,
    ) -> Result<ProQatBf16> {
        let heads = role.heads();
        self.check_input(input, heads, 128, wide)?;
        self.qat(
            input,
            ProPrepGeometry::Fp4 {
                tokens: input.rows as u32,
                heads,
            },
            wide,
        )
    }
    pub fn qat_kv(&self, input: &ProBf16Activation) -> Result<ProQatBf16> {
        self.check_input(input, 1, 512, false)?;
        self.qat(
            input,
            ProPrepGeometry::KvFp8 {
                tokens: input.rows as u32,
            },
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_coefficient_upload_remains_bounded() {
        for n in [PRO_WIDE_PACKED_ATTENTION_ROWS, PRO_WIDE_PACKED_C4_KEY_ROWS, crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS, 4096,
                  PRO_LONG_PACKED_ATTENTION_ROWS] {
            let positions = vec![1; n];
            let bytes = vec![0; n * 256];
            assert!(coefficient_contract(&positions, &bytes, 2, true).is_ok());
            assert!(coefficient_contract(&positions, &bytes, 2, false).is_err());
            assert!(coefficient_contract(&positions, &bytes, 1, true).is_err());
            assert!(coefficient_contract(&positions[..n - 1], &bytes[..(n - 1) * 256], 2, true).is_err());
        }
        // Varlen 2048 adds the 2048-row block, the long prefill blocks the 4096 / 8192 ones only.
        for n in [2049, 3072, 8191, 8193] {
            let positions = vec![1; n];
            assert!(coefficient_contract(&positions, &vec![0; n * 256], 2, true).is_err(), "{n}");
        }
    }

    #[test]
    fn rotary_positions_and_f32_pair_contract_reject_bad_metadata() {
        let row: Vec<_> = (0..32)
            .flat_map(|_| [1.0f32, 0.0])
            .flat_map(f32::to_le_bytes)
            .collect();
        assert!(coefficient_contract(&[1048575], &row, 1048576, false).is_ok());
        assert!(coefficient_contract(&[1048576], &row, 1048576, false).is_err());
        assert!(coefficient_contract(&[], &[], 1048576, false).is_err());
        assert!(coefficient_contract(&[0], &row[..252], 1048576, false).is_err());
        let mut bad = row.clone();
        bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(coefficient_contract(&[0], &bad, 1048576, false).is_err());
    }

    /// H1: rows gathered from the load-validated tables skip the finite scan
    /// only; every structural check of the upload contract still applies.
    #[test]
    fn table_rows_contract_skips_only_the_finite_scan() {
        let table_rows = |positions: &[u32], bytes: &[u8], max: u32, wide: bool| {
            coefficient_rows_contract(positions, bytes, max, wide, false)
        };
        for (n, wide) in [(1, false), (128, false), (128, true), (256, true), (512, true), (1024, true), (2048, true),
                          (4096, true), (8192, true)] {
            let positions = vec![1; n];
            let bytes = vec![0; n * 256];
            assert!(table_rows(&positions, &bytes, 2, wide).is_ok());
            assert_eq!(table_rows(&positions, &bytes, 2, wide).is_ok(), coefficient_contract(&positions, &bytes, 2, wide).is_ok());
            // Position bound and byte extent.
            assert!(table_rows(&positions, &bytes, 1, wide).is_err());
            assert!(table_rows(&positions, &bytes[..bytes.len() - 4], 2, wide).is_err());
            assert!(table_rows(&positions[..n - 1], &bytes, 2, wide).is_err());
        }
        // Row-count admission.
        assert!(table_rows(&[], &[], 2, true).is_err());
        assert!(table_rows(&[1; 129], &[0; 129 * 256], 2, false).is_err());
        // (2048 / 4096 / 8192: the varlen 2048 and long blocks, admitted above; nothing else past
        // 1024.)
        for n in [129, 255, 384, 1023, 1025, 2047, 2049, 3072, 4095, 8191, 8193] {
            assert!(table_rows(&vec![1; n], &vec![0; n * 256], 2, true).is_err());
        }
        assert!(table_rows(&[1; 256], &[0; 256 * 256], 2, false).is_err());
        // The finite scan is the one difference.
        let mut nan = vec![0; 256];
        nan[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(table_rows(&[0], &nan, 1, false).is_ok());
        assert!(coefficient_contract(&[0], &nan, 1, false).is_err());
    }
}
