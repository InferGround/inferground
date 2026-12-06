//! Official layer-3 B32 router witness with pinned eager and captured controls.
use super::*;
use crate::real::pro_routing::ProB32ScoreModule;
use ig_kernels::SideStream;

const ROWS: usize = 32;
const K: usize = 6;

impl ProModel {
    pub fn verify_b32_score_graph(
        &self,
        bridge_artifact: super::super::ProPackedArtifact<'_>,
        cubin: super::super::ProPackedArtifact<'_>,
    ) -> Result<Value> {
        self.owner.check()?;
        if !self.healthy || self.slot_epoch.is_some() || self.position != 0
            || self.packed_experts.is_none()
        {
            return Err("Pro B32 Score witness requires a fresh packed Pro worker".into());
        }
        let layer = 3;
        let backend = self.packed_backend.as_ref().ok_or("Pro B32 Score requires packed assets")?;
        let bridge = backend.runtime.flash_graph_bridge();
        let router = &self.blocks[layer].ffn.router;
        router.warm_b32_score_graph()?;
        let module = ProB32ScoreModule::load(self.owner.device, 0, bridge_artifact, cubin)?;
        let mut logits = allocate(&self.owner, ROWS * 384 * 4)?;
        let mut hidden = allocate(&self.owner, ROWS * 7168 * 2)?;
        let mut ids = allocate(&self.owner, ROWS * K * 4)?;
        let mut weights = allocate(&self.owner, ROWS * K * 4)?;
        let mut bound = allocate(&self.owner, 32)?;
        let stream = SideStream::new()?;
        let prepare = |hidden: &mut DeviceBuf, bound: &mut DeviceBuf, pass: usize| -> Result<usize> {
            let count: u32 = [32, 29][pass];
            // Capture observes changed hidden and a changed true-token count at
            // stable addresses. This fixture tests routing, independent of mHC.
            let values: Vec<_> = (0..ROWS * 7168)
                .flat_map(|i| {
                    let bits = 0x3d80 + ((i * 57 + pass * (i % 16) * 67) & 0x7f) as u16;
                    let sign = (((i / 16 + i + pass) & 1) as u16) << 15;
                    (bits | sign).to_le_bytes()
                }).collect();
            hidden.write(0, &values)?;
            let mut scalar = [0; 32];
            scalar[..4].copy_from_slice(&count.to_le_bytes());
            bound.write(0, &scalar)?;
            Ok(count as usize)
        };
        let drain = || {
            if let Err(error) = stream.synchronize() {
                eprintln!("Pro B32 Score witness could not drain: {error}");
                std::process::abort();
            }
        };
        let run_once = |hidden: &DeviceBuf, bound: &DeviceBuf, logits: &mut DeviceBuf,
                        ids: &mut DeviceBuf, weights: &mut DeviceBuf| -> Result<()> {
            let launch = unsafe {
                router.enqueue_b32_score_graph(&module, hidden, bound, logits, ids, weights, stream.raw())
            };
            drain();
            launch
        };
        let read = |ids: &DeviceBuf, weights: &DeviceBuf, count: usize| -> Result<_> {
            let mut id_data = [0; ROWS * K * 4];
            let mut weight_data = [0; ROWS * K * 4];
            ids.read(0, &mut id_data)?;
            weights.read(0, &mut weight_data)?;
            for (i, (id, weight)) in id_data.as_chunks::<4>().0.iter()
                .zip(weight_data.as_chunks::<4>().0).enumerate()
            {
                let id = i32::from_le_bytes(*id);
                let weight = f32::from_le_bytes(*weight);
                let valid = if i / K < count {
                    (0..384).contains(&id) && weight.is_finite() && (0.0..=2.5).contains(&weight)
                } else {
                    id == -1 && weight == 0.0
                };
                if !valid {
                    return Err("Pro B32 Score TopK or padding output differs".into());
                }
            }
            Ok((id_data, weight_data))
        };

        let mut expected = Vec::with_capacity(2);
        for pass in 0..2 {
            let count = prepare(&mut hidden, &mut bound, pass)?;
            run_once(&hidden, &bound, &mut logits, &mut ids, &mut weights)?;
            expected.push(read(&ids, &weights, count)?);
        }
        prepare(&mut hidden, &mut bound, 0)?;
        let mut graph = unsafe {
            bridge.capture_block(self.owner.device, stream.raw(), |raw_stream| {
                router.enqueue_b32_score_graph(
                    &module, &hidden, &bound, &mut logits, &mut ids, &mut weights, raw_stream,
                )
            })
        }?;
        let mut observed = Vec::with_capacity(2);
        for (pass, reference) in expected.into_iter().enumerate() {
            let count = prepare(&mut hidden, &mut bound, pass)?;
            let replay = unsafe { graph.replay() };
            drain();
            replay?;
            let result = read(&ids, &weights, count)?;
            if result != reference {
                return Err("Pro B32 Score replay differs from same-input pinned eager".into());
            }
            observed.push(result);
        }
        drop(graph);
        let real = 29 * K * 4;
        if observed[0].0[..real] == observed[1].0[..real]
            && observed[0].1[..real] == observed[1].1[..real]
        {
            return Err("Pro B32 Score replay failed to observe changed real input".into());
        }
        Ok(json!({
            "layer": layer, "rows": ROWS, "replays": 2, "real_rows": [32, 29],
            "same_input_pinned_eager_exact": true, "real_rows_changed": true,
            "pad_ids_are_minus_one_and_weights_zero": true,
            "stages": ["one_bf16_router_gemm", "pinned_score_topk", "fp32_route_scale"],
        }))
    }
}
