//! Isolated dense layer arithmetic over the original matrix attention component.
//! Indexer cache/carry publication and the full trunk remain separate work.
use super::*;

#[path = "r4_prefill_indexer_cache.rs"]
pub(super) mod indexer_cache;

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path = "r4_prefill_dense_layer_qualification.rs"]
pub(in crate::forward_device) mod qualification;

const INTERMEDIATE: u32 = 12288;
#[derive(Clone, Debug)]
struct DenseTailPlan {
    roles: [(&'static str, usize); 5],
}
impl DenseTailPlan {
    fn new(rows: u32, shapes: [(u32, u32); 3]) -> Result<Self> {
        if rows != 3 || shapes != [(INTERMEDIATE, H), (INTERMEDIATE, H), (H, INTERMEDIATE)] {
            return Err(Error::new("prefill dense layer requires atomic three-row checkpoint geometry for gate, up and down"));
        }
        let hidden = (rows as usize)
            .checked_mul(H as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::new("prefill dense hidden byte count overflow"))?;
        let intermediate = (rows as usize)
            .checked_mul(INTERMEDIATE as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::new("prefill dense intermediate byte count overflow"))?;
        Ok(Self {
            roles: [
                ("h3", hidden),
                ("mlp-gate", intermediate),
                ("mlp-up", intermediate),
                ("mlp-act", intermediate),
                ("mlp-y", hidden),
            ],
        })
    }
    fn bytes(&self) -> usize {
        self.roles.iter().map(|(_, bytes)| bytes).sum()
    }
}

pub(super) struct FirstDenseLayer<'a> {
    #[cfg(all(test, target_os = "linux"))]
    qualification_snapshot: Option<(CopyPlan, DeviceBuf)>,
    attention: FirstAttention<'a>,
    post_norm: DeviceBuf,
    normalized: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
    activation: DeviceBuf,
    down: DeviceBuf,
}
impl<'a> FirstDenseLayer<'a> {
    pub(super) fn new(forward: &'a mut EagerForwardDevice, input: BatchInput) -> Result<Self> {
        if !forward.plan_layer(0)?.streamed.is_empty() {
            return Err(Error::new(
                "isolated layer-zero tail refuses a streamed expert plan",
            ));
        }
        let mut shapes = [(0, 0); 3];
        for (slot, suffix) in shapes.iter_mut().zip(["gate", "up", "down"]) {
            let name = format!("model.layers.0.mlp.{suffix}_proj.weight");
            let shape = forward
                .shapes
                .get(&name)
                .ok_or_else(|| Error::new(format!("prefill dense projection is missing: {name}")))?;
            *slot = (shape.out_dim, shape.in_dim);
        }
        let plan = DenseTailPlan::new(3, shapes)?;
        let post_norm = forward.norm_weight_f32(0, "post_attention_layernorm.weight", H)?;
        let attention = FirstAttention::new(forward, input)?;
        let owner = Self {
            #[cfg(all(test, target_os = "linux"))]
            qualification_snapshot: None,
            attention,
            post_norm,
            normalized: alloc(plan.roles[0].1)?,
            gate: alloc(plan.roles[1].1)?,
            up: alloc(plan.roles[2].1)?,
            activation: alloc(plan.roles[3].1)?,
            down: alloc(plan.roles[4].1)?,
        };
        if owner
            .buffers()
            .iter()
            .map(|(_, b)| b.bytes())
            .sum::<usize>()
            != plan.bytes()
        {
            return Err(Error::new("prefill dense tail storage accounting mismatch"));
        }
        Ok(owner)
    }
    pub(super) fn stream(&self) -> &Stream {
        self.attention.stream()
    }
    pub(super) fn buffers(&self) -> [(&'static str, &DeviceBuf); 5] {
        [
            ("dense-normalized", &self.normalized),
            ("dense-gate", &self.gate),
            ("dense-up", &self.up),
            ("dense-activation", &self.activation),
            ("dense-output", &self.down),
        ]
    }
    pub(super) fn enqueue(&mut self) -> Result<()> {
        self.attention.enqueue()?;
        self.attention.kv.qkv.poisoned = true;
        let result = self.enqueue_dense();
        if result.is_ok() {
            self.attention.kv.qkv.poisoned = false;
        } else {
            self.attention.kv.qkv.complete_or_abort();
        }
        result
    }
    fn enqueue_dense(&mut self) -> Result<()> {
        let qkv = &mut self.attention.kv.qkv;
        let stream = &qkv.stream;
        #[cfg(all(test, target_os = "linux"))]
        if let Some((plan, snapshot)) = &mut self.qualification_snapshot {
            r4_row_layout::enqueue(stream, &qkv.hidden, snapshot, plan, &qkv.drain)?;
        }
        norm::rms_norm_device(
            stream,
            &qkv.hidden,
            &self.post_norm,
            &mut self.normalized,
            3,
            H,
            qkv.forward.cfg.eps,
        )
        .map_err(kernel)?;
        qkv.forward.fp8_linear_device(
            stream,
            0,
            "mlp.gate_proj.weight",
            &self.normalized,
            3,
            INTERMEDIATE,
            H,
            &mut self.gate,
        )?;
        qkv.forward.fp8_linear_device(
            stream,
            0,
            "mlp.up_proj.weight",
            &self.normalized,
            3,
            INTERMEDIATE,
            H,
            &mut self.up,
        )?;
        moe::swiglu_mul(
            stream,
            &self.gate,
            &self.up,
            &mut self.activation,
            3 * INTERMEDIATE as usize,
        )
        .map_err(kernel)?;
        qkv.forward.fp8_linear_device(
            stream,
            0,
            "mlp.down_proj.weight",
            &self.activation,
            3,
            H,
            INTERMEDIATE,
            &mut self.down,
        )?;
        elementwise::add_in_place_device(stream, &mut qkv.hidden, &self.down, 3 * H as usize)
            .map_err(kernel)
    }
    pub(super) fn finish(&mut self) -> Result<()> {
        self.attention.finish()
    }
}
impl Drop for FirstDenseLayer<'_> {
    fn drop(&mut self) {
        self.attention.kv.qkv.complete_or_abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_dense_projection_dimension_is_admitted_atomically() {
        let valid = [(12288, 6144), (12288, 6144), (6144, 12288)];
        DenseTailPlan::new(3, valid).unwrap();
        for rows in [0, 1, 2, 4, u32::MAX] {
            assert!(DenseTailPlan::new(rows, valid).is_err());
        }
        for projection in 0..3 {
            for axis in 0..2 {
                let mut changed = valid;
                if axis == 0 {
                    changed[projection].0 += 128;
                } else {
                    changed[projection].1 += 128;
                }
                assert!(DenseTailPlan::new(3, changed).is_err());
            }
        }
    }
    #[test]
    fn dense_roles_match_actual_row_layout_and_original_pool_capacities() {
        use crate::r4_prefill_workspace::{Geometry, RoleTable};
        let plan = DenseTailPlan::new(3, [(12288, 6144), (12288, 6144), (6144, 12288)]).unwrap();
        let table = RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128).unwrap();
        let capacities: std::collections::BTreeMap<_, _> = table.roles.into_iter().collect();
        for (name, bytes) in plan.roles {
            let width = if matches!(name, "h3" | "mlp-y") {
                6144
            } else {
                12288
            };
            assert_eq!(
                bytes,
                (0..3)
                    .map(|_| width * std::mem::size_of::<f32>())
                    .sum::<usize>()
            );
            assert!(
                capacities[name] >= bytes,
                "Dense role exceeds its original pool contract: {name}"
            );
        }
        assert_eq!(plan.bytes(), 589824);
        assert_eq!(TOTAL_ATTENTION_DATA_BYTES + plan.bytes(), 2500312);
        assert!(table.reserved_bytes < crate::r3_workspace::BUDGET);
    }
}
