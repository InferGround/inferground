//! Isolated real K-cache publication over the qualified three-row dense owner.
//! Global forward/carry commits and the complete trunk remain separate work.
use super::*;

#[cfg(all(test, target_os = "linux"))]
#[path = "r4_prefill_indexer_cache_qualification.rs"]
pub(in crate::forward_device) mod qualification;
use crate::graph::LayerStep;
use crate::r4_prefill_state::{FrameId, RowCarries};
use mimo26f_kernels::sparse::SparsePlan;

const INDEX_WIDTH: usize = 128;
const CONSTANT_CAP: usize = 4 * 1024 * 1024;

#[derive(Clone, Debug)]
struct IndexerPlan {
    constants: [usize; 3],
    data: [usize; 3],
}
impl IndexerPlan {
    fn new(shape: (u32, u32), source: [usize; 4]) -> Result<Self> {
        let scales = mimo26f_kernels::fp8_layout::scale_shape(INDEX_WIDTH as u32, H);
        let required = [
            INDEX_WIDTH * H as usize,
            scales.0 as usize * scales.1 as usize * 4,
            INDEX_WIDTH * 2,
            INDEX_WIDTH * 2,
        ];
        if shape != (INDEX_WIDTH as u32, H)
            || source
                .iter()
                .zip(required)
                .any(|(bytes, need)| *bytes < need)
        {
            return Err(Error::new("prefill K cache requires complete checkpoint WK and normalization geometry before allocation"));
        }
        let constants = [
            INDEX_WIDTH * H as usize * 4,
            INDEX_WIDTH * 4,
            INDEX_WIDTH * 4,
        ];
        if constants.iter().sum::<usize>() > CONSTANT_CAP {
            return Err(Error::new(
                "prefill isolated indexer constants exceed the explicit four-MiB cap",
            ));
        }
        Ok(Self {
            constants,
            data: [
                3 * INDEX_WIDTH * 4,
                3 * indexer_k::IndexerKRow::Bf16UnitScale.row_bytes(),
                INDEX_WIDTH * 2,
            ],
        })
    }
    fn constant_bytes(&self) -> usize {
        self.constants.iter().sum()
    }
    fn data_bytes(&self) -> usize {
        self.data.iter().sum()
    }
}

fn cold_bytes(buffer: &DeviceBuf) -> Vec<u8> {
    let mut bytes = vec![0; buffer.bytes()];
    if buffer.read(0, &mut bytes).is_err() {
        eprintln!(
            "prefill indexer cold read completion unknown; aborting with source and destination live"
        );
        std::process::abort();
    }
    bytes
}
fn cold_upload(values: &[f32]) -> Result<DeviceBuf> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut output = alloc(bytes.len())?;
    if output.write(0, &bytes).is_err() {
        eprintln!("prefill indexer cold upload completion unknown; aborting with all buffers live");
        std::process::abort();
    }
    Ok(output)
}
struct ColdWeights {
    wk: DeviceBuf,
    norm: DeviceBuf,
    bias: DeviceBuf,
}
impl ColdWeights {
    fn new(sources: &[DeviceBuf; 4], plan: &IndexerPlan) -> Result<Self> {
        let raw = cold_bytes(&sources[0]);
        let scale_bytes = cold_bytes(&sources[1]);
        let scales: Vec<f32> = scale_bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let geometry = mimo26f_kernels::fp8_layout::scale_shape(INDEX_WIDTH as u32, H);
        let mut widened = vec![0.0; INDEX_WIDTH * H as usize];
        dequant::dequant_block_f32_host(
            &raw,
            &scales,
            INDEX_WIDTH as u32,
            H,
            geometry,
            &mut widened,
        )
        .map_err(|e| Error::new(e.to_string()))?;
        let wk = cold_upload(&widened)?;
        let norm = cold_bytes(&sources[2]);
        let bias = cold_bytes(&sources[3]);
        let widen_norm = |bytes: &[u8]| {
            bytes
                .chunks_exact(2)
                .take(INDEX_WIDTH)
                .map(|row| dequant::bf16_to_f32(u16::from_le_bytes(row.try_into().unwrap())))
                .collect::<Vec<_>>()
        };
        let owner = Self {
            wk,
            norm: cold_upload(&widen_norm(&norm))?,
            bias: cold_upload(&widen_norm(&bias))?,
        };
        if [owner.wk.bytes(), owner.norm.bytes(), owner.bias.bytes()] != plan.constants {
            return Err(Error::new("prefill owned indexer constant accounting mismatch"));
        }
        Ok(owner)
    }
}

pub(super) struct FirstIndexerCache<'a> {
    #[cfg(all(test, target_os = "linux"))]
    before_rope_snapshot: Option<(CopyPlan, DeviceBuf)>,
    dense: FirstDenseLayer<'a>,
    weights: ColdWeights,
    input: BatchInput,
    keys: DeviceBuf,
    rows: DeviceBuf,
    aux: DeviceBuf,
    carry: RowCarries<DeviceBuf>,
    prepared_views: [Option<DeviceBuf>; 3],
    full_index: u32,
    published: bool,
    failed: bool,
}
impl<'a> FirstIndexerCache<'a> {
    pub(super) fn new(
        forward: &'a mut EagerForwardDevice,
        input: BatchInput,
        sparse_plan: SparsePlan,
    ) -> Result<Self> {
        if !sparse_plan
            .needs_compute(0)
            .map_err(|e| Error::new(e.to_string()))?
        {
            return Err(Error::new(
                "prefill isolated K publication requires the original full layer zero",
            ));
        }
        let shape = forward
            .shapes
            .get("model.layers.0.self_attn.indexer.wk.weight")
            .ok_or_else(|| Error::new("prefill original indexer WK shape is missing"))?;
        let sources = [
            forward.resident_view(0, "self_attn.indexer.wk.weight")?,
            forward.resident_view(
                0,
                &format!(
                    "self_attn.indexer.wk.weight{}",
                    crate::weights::SCALE_SUFFIX
                ),
            )?,
            forward.resident_view(0, "self_attn.indexer.k_norm.weight")?,
            forward.resident_view(0, "self_attn.indexer.k_norm.bias")?,
        ];
        let plan = IndexerPlan::new(
            (shape.out_dim, shape.in_dim),
            sources.each_ref().map(|buffer| buffer.bytes()),
        )?;
        let full_index = forward
            .full_layer_index(0)?
            .ok_or_else(|| Error::new("prefill indexer full-layer slot zero is missing"))?;
        let mut carry = RowCarries::new(input.clone(), sparse_plan);
        for row in 0..3 {
            if carry.begin(0, input.frame(row)?)? != LayerStep::Compute {
                return Err(Error::new(
                    "prefill K publication failed its cold original carry preflight",
                ));
            }
        }
        let dense = FirstDenseLayer::new(forward, input.clone())?;
        let prepared_views = [
            Some(view(&dense.attention.indices, 0, 4)?),
            Some(view(&dense.attention.indices, 0, 8)?),
            Some(view(&dense.attention.indices, 0, 12)?),
        ];
        let weights = ColdWeights::new(&sources, &plan)?;
        let owner = Self {
            #[cfg(all(test, target_os = "linux"))]
            before_rope_snapshot: None,
            dense,
            weights,
            input,
            keys: alloc(plan.data[0])?,
            rows: alloc(plan.data[1])?,
            aux: alloc(plan.data[2])?,
            carry,
            prepared_views,
            full_index,
            published: false,
            failed: false,
        };
        if owner.keys.bytes() + owner.rows.bytes() + owner.aux.bytes() != plan.data_bytes() {
            return Err(Error::new("prefill indexer activation accounting mismatch"));
        }
        Ok(owner)
    }
    pub(super) fn stream(&self) -> &Stream {
        self.dense.stream()
    }
    pub(super) fn enqueue(&mut self) -> Result<()> {
        if self.failed {
            return Err(Error::new("prefill K cache owner is poisoned"));
        }
        self.dense.attention.kv.qkv.enqueue()?;
        self.dense.attention.kv.qkv.poisoned = true;
        let result = (|| {
            self.enqueue_indexer()?;
            self.dense.attention.kv.enqueue_tail()?;
            self.dense
                .attention
                .enqueue_attention_with_carries(Some((&self.carry, &self.input)))?;
            self.dense.enqueue_dense()
        })();
        if result.is_ok() {
            self.published = true;
            self.dense.attention.kv.qkv.poisoned = false;
        } else {
            self.failed = true;
            self.dense.attention.kv.qkv.complete_or_abort();
        }
        result
    }
    fn enqueue_indexer(&mut self) -> Result<()> {
        let kv = &mut self.dense.attention.kv;
        let qkv = &mut kv.qkv;
        let stream = &qkv.stream;
        indexer::indexer_prepare_k_device(
            stream,
            &qkv.h1,
            &self.weights.wk,
            &self.weights.norm,
            &self.weights.bias,
            &mut self.keys,
            3,
            H,
        )
        .map_err(|e| Error::new(e.to_string()))?;
        #[cfg(all(test, target_os = "linux"))]
        if let Some((plan, snapshot)) = &mut self.before_rope_snapshot {
            r4_row_layout::enqueue(stream, &self.keys, snapshot, plan, &qkv.drain)?;
        }
        rope::apply_rope_interleaved(
            stream,
            &mut self.keys,
            qkv.forward.rope.cos(),
            qkv.forward.rope.sin(),
            3,
            INDEX_WIDTH as u32,
            RopeLayout::IndexerRopeFirst,
        )
        .map_err(kernel)?;
        let arena = qkv
            .forward
            .kv
            .as_mut()
            .ok_or_else(|| Error::new("prefill indexer arena disappeared"))?;
        let KvBacking::Plain(device) = &mut arena.dev else {
            return Err(Error::new("prefill indexer backing changed after admission"));
        };
        for row in 0..3 {
            let key = view(&self.keys, row * INDEX_WIDTH * 4, INDEX_WIDTH * 4)?;
            let mut encoded = view(
                &self.rows,
                row * indexer_k::IndexerKRow::Bf16UnitScale.row_bytes(),
                indexer_k::IndexerKRow::Bf16UnitScale.row_bytes(),
            )?;
            indexer_k::encode_row_device(
                stream,
                &key,
                &mut encoded,
                &mut self.aux,
                indexer_k::IndexerKRow::Bf16UnitScale,
            )
            .map_err(|e| Error::new(e.to_string()))?;
            let params = view(&kv.params, row * 16, 16)?;
            device
                .write_indexer_k_params(stream, &params, self.full_index, &encoded)
                .map_err(kernel)?;
        }
        for row in 0..3 {
            let indices = self.prepared_views[row]
                .take()
                .ok_or_else(|| Error::new("prefill indexer carry view was already consumed"))?;
            self.carry.publish(0, self.input.frame(row)?, indices)?;
        }
        Ok(())
    }
    pub(super) fn carry(&self, frame: FrameId) -> Result<(u16, &DeviceBuf)> {
        if self.failed || !self.published {
            return Err(Error::new("prefill indexer carry is unpublished or poisoned"));
        }
        self.carry
            .carry(frame)?
            .ok_or_else(|| Error::new("prefill original row carry is missing"))
    }
    pub(super) fn finish(&mut self) -> Result<()> {
        self.dense.finish()
    }
}
impl Drop for FirstIndexerCache<'_> {
    fn drop(&mut self) {
        self.dense.attention.kv.qkv.complete_or_abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indexer_sources_are_checked_atomically_before_constant_allocation() {
        let source = [128 * 6144, 48 * 4, 128 * 2, 128 * 2];
        IndexerPlan::new((128, 6144), source).unwrap();
        for field in 0..4 {
            let mut bad = source;
            bad[field] -= 1;
            assert!(IndexerPlan::new((128, 6144), bad).is_err());
        }
        for shape in [(0, 6144), (127, 6144), (128, 6143), (129, 6144)] {
            assert!(IndexerPlan::new(shape, source).is_err());
        }
    }
    #[test]
    fn actual_k_format_and_constant_budget_are_counted_separately() {
        use crate::r4_prefill_workspace::{Geometry, RoleTable};
        let plan = IndexerPlan::new((128, 6144), [128 * 6144, 48 * 4, 256, 256]).unwrap();
        assert_eq!(plan.constant_bytes(), 128 * 6144 * 4 + 2 * 128 * 4);
        assert!(plan.constant_bytes() < CONSTANT_CAP);
        assert_eq!(plan.data, [3 * 128 * 4, 3 * (128 * 2 + 4), 128 * 2]);
        let table = RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128).unwrap();
        let capacities: std::collections::BTreeMap<_, _> = table.roles.into_iter().collect();
        for (name, bytes) in ["idx-k", "idx-row", "idx-bf16"].into_iter().zip(plan.data) {
            assert!(capacities[name] >= bytes);
        }
        assert_eq!(
            plan.constant_bytes() + plan.data_bytes() + TOTAL_ATTENTION_DATA_BYTES + 589824,
            5649636
        );
    }
}
