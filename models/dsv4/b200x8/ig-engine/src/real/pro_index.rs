//! Pro BF16 index logits with explicit causal metadata and device selection.
//! Selected coefficients/cache data remain caller-owned provenance inputs;
//! native KV lifecycle and graph capture belong to P3.
use super::pro_ops::ProOperatorOwner;
use super::{DeviceBuf, ProBf16Activation, ProBf16Matrix, ProCheckpoint, ProRank, Result};
use ig_kernels::pro_index_ops::{self, ProIndexGeometry};
use std::sync::Arc;

/// The switch (on unless `0`): a packed prefill block's index head weights (256 rows and up: the
/// wide blocks and the 2048 / 4096 / 8192-row varlen blocks) through SGLang's indexer
/// `weights_proj` linear, one launch a layer and no drain, instead of the native 128-row tiles
/// (eight 16-row splitK GEMMs and one drain each). The GEMM is another one, so the weights are
/// not bit-identical to the native path's. The linear lives in the full prefill's joined
/// compressor library: a rank without it keeps the native tiles.
pub(in crate::real) const INDEX_WEIGHTS_LINEAR: &str = "IG_PRO_INDEX_WEIGHTS_LINEAR";

/// Whether [`INDEX_WEIGHTS_LINEAR`] is on: unless `0` (installed serving table first, then the
/// environment).
pub(in crate::real) fn index_weights_linear() -> bool {
    linear_from(crate::pro_host::settings::var(INDEX_WEIGHTS_LINEAR).as_deref())
}

fn linear_from(value: Option<&str>) -> bool {
    value != Some("0")
}

std::thread_local! {
    /// This rank thread's index head weights linear (the full prefill's joined compressor
    /// library), set when the full prefill attention is allocated.
    static INDEX_LINEAR: std::cell::Cell<Option<super::ProIndexLinear>> = const { std::cell::Cell::new(None) };
}

/// Give this rank thread the joined library's index head weights linear.
pub(in crate::real) fn provision_index_linear(linear: super::ProIndexLinear) {
    INDEX_LINEAR.with(|cell| cell.set(Some(linear)));
}

/// Whether this rank thread has the linear ([`provision_index_linear`]).
fn index_linear_provisioned() -> bool {
    INDEX_LINEAR.with(std::cell::Cell::get).is_some()
}

/// Rows of the native wide head weights tiles: 256 / 512 / 1024 and the varlen blocks.
fn wide_head_rows(rows: usize) -> bool {
    matches!(rows, 256 | 512 | crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS) || super::pro_f32_ops::big_packed_rows(rows)
}

/// How a packed block's head weights go through the linear, which takes 8,192 rows: one
/// launch over the block itself (8,192 rows), or over a scratch whose first rows are a copy of
/// the block's (the other rows are not read back; each output row depends on its own input row
/// only), then the block's rows of the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LinearPlan {
    pub(super) rows: usize,
    /// Bytes of the block's rows copied into the scratch (0: the block is the input).
    pub(super) staged_bytes: usize,
    /// Bytes of the output's first rows copied into the block's weights (0: the output is them).
    pub(super) output_bytes: usize,
    /// Launches of the linear.
    pub(super) launches: usize,
}

const HEADS: usize = 64;

/// Which head weights path a packed block of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadWeightsRoute {
    /// Up to 128 rows: one native matmul call.
    Small,
    /// A wide block: the native 128-row tiles.
    Tiles,
    /// A wide block with [`INDEX_WEIGHTS_LINEAR`]: SGLang's linear ([`LinearPlan`]).
    Linear,
}

fn head_weights_route(rows: usize, linear: bool) -> HeadWeightsRoute {
    if !wide_head_rows(rows) {
        HeadWeightsRoute::Small
    } else if linear && LinearPlan::for_rows(rows).is_some() {
        HeadWeightsRoute::Linear
    } else {
        HeadWeightsRoute::Tiles
    }
}

impl LinearPlan {
    /// The plan of a block of `rows` rows (`None`: not a wide block).
    pub(super) fn for_rows(rows: usize) -> Option<Self> {
        use super::pro_compressor::{INDEX_LINEAR_HIDDEN as HIDDEN, INDEX_LINEAR_ROWS as FULL};
        if !wide_head_rows(rows) || rows > FULL {
            return None;
        }
        let whole = rows == FULL;
        Some(Self {
            rows,
            staged_bytes: if whole { 0 } else { rows * HIDDEN * 2 },
            output_bytes: if whole { 0 } else { rows * HEADS * 2 },
            launches: 1,
        })
    }
}

fn live_rows(positions: &[u32], cached_rows: u32, capacity: u32, offset: u32) -> Result<Vec<u32>> {
    let shape = ProIndexGeometry {
        m: u32::try_from(positions.len())?,
        capacity,
    };
    shape.bytes()?;
    if cached_rows > capacity || positions.iter().any(|&p| p >= 1048576) {
        return Err("Pro index positions or cached rows exceed official bounds".into());
    }
    let live: Vec<_> = positions
        .iter()
        .map(|&p| ((p + 1) / 4).min(cached_rows))
        .collect();
    shape.metadata(&live, offset)?;
    Ok(live)
}

pub struct ProIndexKeys {
    activation: ProBf16Activation,
    source: Arc<ProCheckpoint>,
    layer: usize,
}
impl ProIndexKeys {
    pub fn activation(&self) -> &ProBf16Activation {
        &self.activation
    }
}
pub struct ProIndexWeights {
    activation: ProBf16Activation,
    source: Arc<ProCheckpoint>,
    layer: usize,
}
impl ProIndexWeights {
    pub fn activation(&self) -> &ProBf16Activation {
        &self.activation
    }
}
pub struct ProIndexMetadata {
    live: Vec<u32>,
    offset: u32,
    capacity: u32,
    source: Arc<ProCheckpoint>,
    layer: usize,
    owner: ProOperatorOwner,
}
impl ProIndexMetadata {
    pub fn live(&self) -> &[u32] {
        &self.live
    }
    pub fn offset(&self) -> u32 {
        self.offset
    }
}
pub struct ProIndexScorer {
    source: Arc<ProCheckpoint>,
    matrix: ProBf16Matrix,
    layer: usize,
    owner: ProOperatorOwner,
}
impl ProIndexScorer {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let cfg = &source.config.raw;
        if layer >= 61
            || cfg["index_n_heads"].as_u64() != Some(64)
            || cfg["index_head_dim"].as_u64() != Some(128)
            || cfg["index_topk"].as_u64() != Some(1024)
            || cfg["compress_ratios"].get(layer).and_then(|x| x.as_u64()) != Some(4)
            || !pro_index_ops::available()
        {
            return Err(
                "Pro index scorer requires the ratio4 Pro H64 D128 role and real backend".into(),
            );
        }
        let name = format!("layers.{layer}.attn.indexer.weights_proj.weight");
        let matrix = ProBf16Matrix::load(Arc::clone(&source), rank, &name, device, reserve)?;
        if matrix.groups != 1 || matrix.n != 64 || matrix.k != 7168 {
            return Err("Pro index head projection has the wrong native geometry".into());
        }
        Ok(Self {
            source,
            matrix,
            layer,
            owner: ProOperatorOwner::new(device, reserve)?,
        })
    }
    fn peer(&self, owner: &ProOperatorOwner) -> Result<()> {
        self.owner.check()?;
        owner.check()?;
        if owner.device != self.owner.device {
            return Err("Pro index input belongs to another device".into());
        }
        Ok(())
    }
    fn same_source(&self, source: &Arc<ProCheckpoint>, layer: usize) -> Result<()> {
        if !Arc::ptr_eq(&self.source, source) || layer != self.layer {
            return Err("Pro index metadata/producer belongs to another source or layer".into());
        }
        Ok(())
    }
    pub(super) fn raw_head_weights(&self, hidden: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.peer(&hidden.owner)?;
        if hidden.rows == 0 || hidden.rows > 128 || hidden.cols != 7168 {
            return Err("Pro index head weights require M1..128 by hidden7168".into());
        }
        self.matrix.apply(hidden)?.round_bf16()
    }

    pub(super) fn raw_packed_head_weights(&self, hidden: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.peer(&hidden.owner)?;
        // The wide 128-row tiles: the 256 / 512 / 1024 blocks and the 2048 / 4096 / 8192-row
        // varlen blocks.
        match head_weights_route(hidden.rows, index_weights_linear() && index_linear_provisioned()) {
            HeadWeightsRoute::Linear => self.linear_head_weights(hidden),
            HeadWeightsRoute::Tiles => self.matrix.apply_wide_c4_head_weights(hidden)?.round_bf16(),
            HeadWeightsRoute::Small => self.raw_head_weights(hidden),
        }
    }

    /// [`INDEX_WEIGHTS_LINEAR`]: a wide block's raw head weights (BF16, before the scale) from
    /// SGLang's `weights_proj` linear over 8,192 rows ([`LinearPlan`]), queued on the per-thread
    /// stream. The scratch and the full output go back to this thread's stream-ordered pool,
    /// reused only by later work on the same stream.
    fn linear_head_weights(&self, hidden: &ProBf16Activation) -> Result<ProBf16Activation> {
        use super::pro_compressor::{INDEX_LINEAR_HIDDEN as HIDDEN, INDEX_LINEAR_ROWS as FULL};
        let linear = INDEX_LINEAR.with(std::cell::Cell::get)
            .ok_or("Index head weights linear needs the full prefill's joined compressor library")?;
        let plan = LinearPlan::for_rows(hidden.rows).ok_or("Index head weights linear needs a wide block")?;
        if hidden.cols != HIDDEN || hidden.buffer().bytes() != hidden.rows * HIDDEN * 2 {
            return Err("Index head weights linear input extent differs".into());
        }
        let scratch_bytes = if plan.staged_bytes == 0 { 0 } else { FULL * HIDDEN * 2 };
        self.owner.budget((scratch_bytes + FULL * HEADS * 2 + plan.output_bytes) as u64)?;
        let scratch;
        let input = if plan.staged_bytes == 0 {
            hidden.buffer()
        } else {
            let mut staged = DeviceBuf::alloc(scratch_bytes)?;
            ig_kernels::copy_d2d_async(&mut staged, 0, hidden.buffer(), 0, plan.staged_bytes)?;
            scratch = staged;
            &scratch
        };
        let mut full = DeviceBuf::alloc(FULL * HEADS * 2)?;
        linear.apply(input, self.matrix.buffer(), &mut full)?;
        let data = if plan.output_bytes == 0 {
            full
        } else {
            let mut rows = DeviceBuf::alloc(plan.output_bytes)?;
            ig_kernels::copy_d2d_async(&mut rows, 0, &full, 0, plan.output_bytes)?;
            rows
        };
        Ok(ProBf16Activation { data, rows: hidden.rows, cols: HEADS, owner: self.owner.child() })
    }

    pub(super) fn full_prefill_raw_head_weights(
        &self, runtime: &crate::ProCompressorJoined8192, hidden: &ProBf16Activation,
    ) -> Result<ProBf16Activation> {
        self.peer(&hidden.owner)?;
        runtime.project_c4_index_weights(hidden, &self.matrix)
    }

    /// # Safety
    /// Retain the same-stream input and output, scorer weight and runtime
    /// until graph destruction or completion of the eager warmup.
    pub(super) unsafe fn enqueue_b32_raw_head_weights(
        &self,
        runtime: &crate::real::ProB32CompressorProjection,
        hidden: &ProBf16Activation,
        output: &mut DeviceBuf,
        stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        self.peer(&hidden.owner)?;
        unsafe { runtime.enqueue_index_weights(hidden, &self.matrix, output, stream) }
    }

    /// Native BF16 projection -> explicit BF16 -> scalar scale -> BF16.
    pub fn head_weights(&self, hidden: &ProBf16Activation) -> Result<ProIndexWeights> {
        let projected = self.raw_head_weights(hidden)?;
        self.owner.budget((hidden.rows * 64 * 2 + 4) as u64)?;
        let mut data = DeviceBuf::alloc(hidden.rows * 64 * 2)?;
        pro_index_ops::scale_head_weights(&mut data, &projected.data, hidden.rows as u32)?;
        Ok(ProIndexWeights {
            activation: ProBf16Activation {
                data,
                rows: hidden.rows,
                cols: 64,
                owner: self.owner.child(),
            },
            source: Arc::clone(&self.source),
            layer: self.layer,
        })
    }
    /// Explicit fixture or already-folded BF16 head weights. This does not
    /// prove their producer; actual-source qualifications use head_weights.
    pub fn folded_weights(&self, activation: ProBf16Activation) -> Result<ProIndexWeights> {
        self.peer(&activation.owner)?;
        if activation.rows == 0 || activation.rows > 128 || activation.cols != 64 {
            return Err("Pro folded index weights require M1..128 by H64".into());
        }
        Ok(ProIndexWeights {
            activation,
            source: Arc::clone(&self.source),
            layer: self.layer,
        })
    }
    /// The caller supplies padded BF16 QAT rows and proves their producer;
    /// this checks the consumer role, ownership, and capacity only.
    pub fn keys(&self, activation: ProBf16Activation) -> Result<ProIndexKeys> {
        self.peer(&activation.owner)?;
        ProIndexGeometry {
            m: 1,
            capacity: u32::try_from(activation.rows)?,
        }
        .bytes()?;
        if activation.cols != 128 {
            return Err("Pro index keys require D128 BF16 rows".into());
        }
        Ok(ProIndexKeys {
            activation,
            source: Arc::clone(&self.source),
            layer: self.layer,
        })
    }
    pub fn append_keys(
        &self,
        keys: &mut ProIndexKeys,
        offset: usize,
        value: &ProBf16Activation,
    ) -> Result<()> {
        self.append_key_rows(keys, offset, value, 128)
    }
    pub(super) fn append_packed_keys(
        &self, keys: &mut ProIndexKeys, offset: usize, value: &ProBf16Activation,
    ) -> Result<()> {
        self.append_key_rows(keys, offset, value, 256)
    }
    fn append_key_rows(
        &self, keys: &mut ProIndexKeys, offset: usize, value: &ProBf16Activation, max_rows: usize,
    ) -> Result<()> {
        self.peer(&keys.activation.owner)?;
        self.peer(&value.owner)?;
        self.same_source(&keys.source, keys.layer)?;
        if value.cols != 128
            || value.rows == 0
            || value.rows > max_rows
            || offset
                .checked_add(value.rows)
                .is_none_or(|n| n > keys.activation.rows)
        {
            return Err("Pro index append exceeds its resident cache".into());
        }
        let call = ig_kernels::copy_d2d_async(
            &mut keys.activation.data,
            offset * 128 * 2,
            value.buffer(),
            0,
            value.rows * 128 * 2,
        );
        let done = ig_kernels::sync_unless_relaxed();
        call?;
        done?;
        Ok(())
    }
    pub fn clear_keys(&self, keys: &mut ProIndexKeys) -> Result<()> {
        self.peer(&keys.activation.owner)?;
        self.same_source(&keys.source, keys.layer)?;
        let n = keys.activation.data.bytes();
        let call = ig_kernels::zero_async(&mut keys.activation.data, n);
        let done = ig_kernels::sync_unless_relaxed();
        call?;
        done?;
        Ok(())
    }
    pub fn metadata(
        &self,
        positions: &[u32],
        cached_rows: u32,
        capacity: u32,
        offset: u32,
    ) -> Result<ProIndexMetadata> {
        self.owner.check()?;
        let live = live_rows(positions, cached_rows, capacity, offset)?;
        Ok(ProIndexMetadata {
            live,
            offset,
            capacity,
            source: Arc::clone(&self.source),
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
    pub fn score(
        &self,
        q: &ProBf16Activation,
        keys: &ProIndexKeys,
        weights: &ProIndexWeights,
        metadata: &ProIndexMetadata,
    ) -> Result<ProIndexScores> {
        for owner in [
            &q.owner,
            &keys.activation.owner,
            &weights.activation.owner,
            &metadata.owner,
        ] {
            self.peer(owner)?;
        }
        self.same_source(&keys.source, keys.layer)?;
        self.same_source(&weights.source, weights.layer)?;
        self.same_source(&metadata.source, metadata.layer)?;
        if q.rows != metadata.live.len()
            || q.cols != 64 * 128
            || weights.activation.rows != q.rows
            || weights.activation.cols != 64
            || keys.activation.rows != metadata.capacity as usize
            || keys.activation.cols != 128
        {
            return Err(
                "Pro index query, keys, weights, and metadata have different geometry".into(),
            );
        }
        let shape = ProIndexGeometry {
            m: u32::try_from(q.rows)?,
            capacity: metadata.capacity,
        };
        let b = shape.bytes()?;
        shape.metadata(&metadata.live, metadata.offset)?;
        self.owner.budget((b[3] + b[4] + 4) as u64)?;
        let mut data = DeviceBuf::alloc(b[3])?;
        let mut workspace = DeviceBuf::alloc(b[4])?;
        pro_index_ops::scores(
            &mut data,
            &mut workspace,
            &q.data,
            &keys.activation.data,
            &weights.activation.data,
            &metadata.live,
            shape,
        )?;
        Ok(ProIndexScores {
            data,
            source: Arc::clone(&self.source),
            shape,
            live: metadata.live.clone(),
            offset: metadata.offset,
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
}
pub struct ProIndexScores {
    data: DeviceBuf,
    source: Arc<ProCheckpoint>,
    shape: ProIndexGeometry,
    live: Vec<u32>,
    offset: u32,
    layer: usize,
    owner: ProOperatorOwner,
}
impl ProIndexScores {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.owner.check()?;
        let mut out = vec![0; self.data.bytes()];
        self.data.read(0, &mut out)?;
        Ok(out)
    }
    pub fn select(&self) -> Result<ProIndexSelection> {
        self.owner.check()?;
        let b = self.shape.bytes()?;
        let a = self.shape.aux_bytes()?;
        self.owner.budget((b[5] + 2 * a + 8) as u64)?;
        let mut data = DeviceBuf::alloc(b[5])?;
        let mut seq = DeviceBuf::alloc(4)?;
        let mut aux = DeviceBuf::alloc(a)?;
        let mut aux_indices = DeviceBuf::alloc(a)?;
        pro_index_ops::select(
            &mut data,
            &self.data,
            &mut seq,
            &mut aux,
            &mut aux_indices,
            &self.live,
            self.offset,
            self.shape,
        )?;
        Ok(ProIndexSelection {
            data,
            source: Arc::clone(&self.source),
            rows: self.shape.m as usize,
            width: self.shape.top_k() as usize,
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
}
pub struct ProIndexSelection {
    data: DeviceBuf,
    source: Arc<ProCheckpoint>,
    pub rows: usize,
    pub width: usize,
    pub layer: usize,
    owner: ProOperatorOwner,
}
impl ProIndexSelection {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.owner.check()?;
        let mut out = vec![0; self.data.bytes()];
        self.data.read(0, &mut out)?;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn official_ratio4_causality_and_explicit_pool_offsets() {
        assert_eq!(
            live_rows(&[0, 2, 3, 7, 1048575], 262144, 262144, 128).unwrap(),
            [0, 0, 1, 2, 262144]
        );
        assert_eq!(live_rows(&[127], 10, 128, 4096).unwrap(), [10]);
        for (p, c, n, o) in [
            (vec![], 0, 128, 128),
            (vec![1048576], 0, 128, 128),
            (vec![3], 129, 128, 128),
            (vec![3], 1, 127, 128),
            (vec![3], 1, 128, i32::MAX as u32),
        ] {
            assert!(live_rows(&p, c, n, o).is_err());
        }
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(linear_from(None) && linear_from(Some("1")) && linear_from(Some("true")));
        assert!(!linear_from(Some("0")));
    }

    /// Off, every block keeps today's path; on, only the wide blocks change, and each takes one
    /// linear launch over 8,192 rows where the native path runs a drained 128-row tile per 128
    /// rows (eight 16-row splitK GEMMs each).
    #[test]
    fn wide_blocks_take_one_linear_launch_instead_of_drained_tiles() {
        let wide = [256, 512, 1024, 2048, 4096, 8192];
        for rows in [1, 16, 32, 64, 127, 128] {
            assert_eq!(head_weights_route(rows, false), HeadWeightsRoute::Small, "{rows}");
            assert_eq!(head_weights_route(rows, true), HeadWeightsRoute::Small, "{rows}");
            assert_eq!(LinearPlan::for_rows(rows), None);
        }
        for rows in [3000, 16384] {
            assert_eq!(LinearPlan::for_rows(rows), None);
        }
        for rows in wide {
            assert_eq!(head_weights_route(rows, false), HeadWeightsRoute::Tiles, "{rows}");
            assert_eq!(head_weights_route(rows, true), HeadWeightsRoute::Linear, "{rows}");
            let plan = LinearPlan::for_rows(rows).unwrap();
            assert_eq!(plan.launches, 1);
            // The native path: one drained matmul call per 128-row tile.
            assert_eq!(rows % super::super::pro_ops::WIDE_TILE_ROWS, 0);
            let tiles = rows / super::super::pro_ops::WIDE_TILE_ROWS;
            assert_eq!(tiles, rows / 128);
            if rows == 8192 {
                assert_eq!((plan.staged_bytes, plan.output_bytes), (0, 0), "the block is the input and the output");
            } else {
                assert_eq!(plan.staged_bytes, rows * 7168 * 2);
                assert_eq!(plan.output_bytes, rows * 64 * 2);
            }
        }
        // A 2048-row block over the 30 C4 layers: 480 drains and 3,840 GEMMs (with as many
        // splitK reduces) on the native path, 30 launches on the linear.
        assert_eq!(30 * 2048 / 128, 480);
        assert_eq!(30 * LinearPlan::for_rows(2048).unwrap().launches, 30);
    }

    /// The linear is SGLang's indexer `weights_proj` (`F.linear`, BF16 out) written into the
    /// caller's output and left queued under `DS_PRO_R3_PREFILL_NO_DRAIN=1`; its input must be the
    /// 8,192-row extent the plan stages.
    #[test]
    fn the_native_entry_is_the_queued_bf16_linear_over_8192_rows() {
        let source = include_str!("../../../ig-kernels/cuda/pro_r1/pro_compressor_joined_8192.cpp");
        let queued = source.split("if (no_drain()) {").nth(1).unwrap().split("output = std::make_unique").next().unwrap();
        assert!(queued.contains("const auto output_type = index_weights ? at::kBFloat16 : at::kFloat;"));
        assert!(queued.contains("if (index_weights) at::linear_out(direct, input, weight);"));
        assert!(queued.contains("== 8192ll * columns) return 0;"));
        assert!(source.contains("if (columns != 64) return 1;"));
        let validate = include_str!("../../../ig-kernels/cuda/pro_r1/pro_compressor_joined_8192_validate.cpp");
        assert!(validate.contains("return validate(buffers, 64, 2);"));
        assert_eq!((super::super::pro_compressor::INDEX_LINEAR_ROWS, super::super::pro_compressor::INDEX_LINEAR_HIDDEN), (8192, 7168));
    }
}
