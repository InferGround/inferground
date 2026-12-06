//! Independent host dispatch and graph qualification; never used by forward.
use super::*;
use serde_json::{json, Value};
fn raw(x: &DeviceBuf) -> Result<Vec<u8>> {
    let mut b = vec![0; x.bytes()];
    x.read(0, &mut b)?;
    Ok(b)
}
fn equal(name: &str, a: &[u8], b: &[u8]) -> Result<()> {
    if a != b {
        return Err(format!(
            "FFN stage witness {name}: first byte {:?}, extents {}/{}",
            a.iter().zip(b).position(|(x, y)| x != y),
            a.len(),
            b.len()
        )
        .into());
    }
    Ok(())
}
fn require_owner(rank: ProRank, plan: &ProExpertDispatchPlan) -> Result<()> {
    if rank != plan.rank() {
        return Err("dispatch witness cross-owner mismatch".into());
    }
    Ok(())
}
impl ProFfnBoundary {
    /// Token-major host gather and sorted host sum, independent of the native
    /// expert-major dispatch and GPU scatter/slot-sum implementation.
    pub fn witness_local(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPrepared<'_>,
        actual: &ProFfnLocal,
        reserve: u64,
    ) -> Result<Value> {
        let experts = legacy_experts(self.experts.as_ref())?;
        self.prepared(input)?;
        let m = input.hidden.rows;
        let (ids, weights, _) = input.routing.read_proof()?;
        let hidden = input.hidden.read_bytes()?;
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 48];
        for t in 0..m {
            for slot in 0..6 {
                let id = ids[t * 6 + slot] as usize;
                if self.rank.owns(id) {
                    groups[id - self.rank.first_expert()].push((t, slot));
                }
            }
        }
        let mut gathered = vec![0; 48 * 128 * 7168 * 2];
        let mut row_weights = vec![0; 48 * 128 * 4];
        let mut counts = [0; 48];
        let mut mapping = Vec::new();
        for (group, rows) in groups.iter().enumerate() {
            counts[group] = rows.len() as i32;
            for (r, &(t, slot)) in rows.iter().enumerate() {
                let row = group * 128 + r;
                gathered[row * 7168 * 2..(row + 1) * 7168 * 2]
                    .copy_from_slice(&hidden[t * 7168 * 2..(t + 1) * 7168 * 2]);
                row_weights[row * 4..(row + 1) * 4]
                    .copy_from_slice(&weights[t * 6 + slot].to_le_bytes());
                mapping.push((t, slot, row));
            }
        }
        if actual.plan.rank() != self.rank
            || actual.plan.tokens() != m
            || actual.plan.counts != counts
            || actual.plan.rows.len() != mapping.len()
        {
            return Err("independent dispatch counts/owner mismatch".into());
        }
        for &(t, slot, row) in &mapping {
            let id = ids[t * 6 + slot];
            let sorted = ids[t * 6..t * 6 + 6].iter().filter(|&&v| v < id).count();
            if !actual.plan.rows.iter().any(|p| {
                p.token == t
                    && p.route_slot == slot
                    && p.physical_row == row
                    && p.sorted_slot == sorted
            }) {
                return Err("independent dispatch row mismatch".into());
            }
        }
        let mut cpu = vec![0f32; m * 7168];
        let mut late_weight_diff = false;
        if !mapping.is_empty() {
            let grouped =
                ProBf16Activation::upload(&gathered, 48 * 128, 7168, self.owner.device, reserve)?;
            let weights =
                ProF32Activation::upload(&row_weights, 48 * 128, 1, self.owner.device, reserve)?;
            let mask = context.mask(&counts)?;
            let mut gu = zero_bf16(&self.owner, 48 * 128, 6144)?;
            experts.apply_into(
                context,
                &grouped.quantize_fp8(48, 128)?,
                &mask,
                false,
                &mut gu.data,
            )?;
            let middle = pro_swiglu(&self.source, &gu, Some(&weights))?;
            let mut down = zero_bf16(&self.owner, 48 * 128, 7168)?;
            experts.apply_into(
                context,
                &middle.quantize_fp8(48, 128)?,
                &mask,
                true,
                &mut down.data,
            )?;
            let b = down.read_bytes()?;
            // Fill all six slots, including non-owned +0, then sum in expert order.
            for t in 0..m {
                let mut slots: Vec<_> = (0..6).collect();
                slots.sort_unstable_by_key(|&s| ids[t * 6 + s]);
                for slot in slots {
                    let row = mapping
                        .iter()
                        .find(|&&(token, s, _)| token == t && s == slot)
                        .map(|p| p.2);
                    for c in 0..7168 {
                        let x = row.map_or(0., |r| {
                            f32::from_bits(
                                (u16::from_le_bytes([
                                    b[(r * 7168 + c) * 2],
                                    b[(r * 7168 + c) * 2 + 1],
                                ]) as u32)
                                    << 16,
                            )
                        });
                        cpu[t * 7168 + c] += x;
                    }
                }
            }
            // Counterfactual: move the route weight after the down projection.
            let unweighted = pro_swiglu(&self.source, &gu, None)?;
            let mut late = zero_bf16(&self.owner, 48 * 128, 7168)?;
            experts.apply_into(
                context,
                &unweighted.quantize_fp8(48, 128)?,
                &mask,
                true,
                &mut late.data,
            )?;
            let late = late.read_bytes()?;
            for &(_, _, row) in &mapping {
                let w = f32::from_le_bytes(row_weights[row * 4..row * 4 + 4].try_into().unwrap());
                for c in 0..7168 {
                    let i = (row * 7168 + c) * 2;
                    let right = f32::from_bits((u16::from_le_bytes([b[i], b[i + 1]]) as u32) << 16);
                    let wrong =
                        f32::from_bits((u16::from_le_bytes([late[i], late[i + 1]]) as u32) << 16)
                            * w;
                    late_weight_diff |= right.to_bits() != wrong.to_bits();
                }
            }
        }
        equal(
            "token-major gather / primitive / sorted CPU sum",
            &raw(actual.routed.buffer())?,
            &cpu.into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        // Owner corruption is structural and remains rejectable for empty routes.
        require_owner(self.rank, &actual.plan)?;
        let wrong_owner = ProRank::new((self.rank.rank() + 1) % 8, 8)?;
        let bad = ProExpertDispatchPlan {
            rank: wrong_owner,
            m,
            counts,
            rows: Vec::new(),
        };
        if require_owner(self.rank, &bad).is_ok() {
            return Err("cross-owner fault undetected".into());
        }
        Ok(
            json!({"independent_dispatch_exact":true,"owned_pairs":mapping.len(),"cpu_sorted_sum_exact":true,
            "cross_owner_rejected":true,"weight_after_down_observable":late_weight_diff}),
        )
    }
    pub fn witness_prepared_shared(
        &self,
        context: &ProDeepGemmContext,
        residual: &ProBf16Activation,
        tokens: &[i32],
        input: &ProFfnPrepared<'_>,
        shared: &ProFfnShared,
        reserve: u64,
    ) -> Result<Value> {
        self.prepared(input)?;
        let device = self.owner.device;
        let m = input.hidden.rows;
        let hc = ProHcContext::load(
            Arc::clone(&self.source),
            self.rank,
            ProHcRole::Ffn(self.layer),
            device,
            reserve,
        )?;
        let pre = hc.pre(residual)?;
        equal(
            "HC FFN pre",
            input.qualification_pre().ok_or("FFN pre trace absent")?,
            &pre.activation.read_bytes()?,
        )?;
        equal(
            "HC FFN post coefficient",
            &raw(input.post_mix())?,
            &raw(pre.gates.post_buffer())?,
        )?;
        equal(
            "HC FFN comb coefficient",
            &raw(input.comb_mix())?,
            &raw(pre.gates.comb_buffer())?,
        )?;
        let norm = ProRmsNorm::load(
            Arc::clone(&self.source),
            self.rank,
            &format!("layers.{}.ffn_norm.weight", self.layer),
            device,
            reserve,
        )?;
        let hidden = norm.apply_bf16(&pre.activation)?;
        equal(
            "FFN norm",
            &hidden.read_bytes()?,
            &input.hidden.read_bytes()?,
        )?;
        let route = ProRouter::load(
            Arc::clone(&self.source),
            self.rank,
            self.layer,
            device,
            reserve,
        )?
        .apply(&hidden, tokens)?;
        if route.read_proof()? != input.routing.read_proof()? {
            return Err("FFN source routing witness mismatch".into());
        }
        let quant = hidden.quantize_fp8(1, m)?;
        let matrix = |name: &str| {
            context.load_fp8(
                Arc::clone(&self.source),
                &format!("layers.{}.ffn.shared_experts.{name}.weight", self.layer),
            )
        };
        let gate = matrix("w1")?.apply(context, &quant)?.read_bytes()?;
        let up = matrix("w3")?.apply(context, &quant)?.read_bytes()?;
        let mut both = Vec::with_capacity(m * 6144 * 2);
        for t in 0..m {
            both.extend_from_slice(&gate[t * 3072 * 2..(t + 1) * 3072 * 2]);
            both.extend_from_slice(&up[t * 3072 * 2..(t + 1) * 3072 * 2]);
        }
        let both = ProBf16Activation::upload(&both, m, 6144, device, reserve)?;
        let middle = pro_swiglu(&self.source, &both, None)?;
        let down = matrix("w2")?.apply(context, &middle.quantize_fp8(1, m)?)?;
        let middle_bytes = middle.read_bytes()?;
        let down_bytes = down.read_bytes()?;
        let expected = [
            ("shared_gate", 3072, gate.as_slice()),
            ("shared_up", 3072, up.as_slice()),
            ("shared_middle", 3072, middle_bytes.as_slice()),
            ("shared_down", 7168, down_bytes.as_slice()),
        ];
        if shared.qualification_stages.len() != 4 {
            return Err("missing shared stage trace".into());
        }
        for (stage, (name, cols, reference)) in shared.qualification_stages.iter().zip(expected) {
            if (stage.name.as_str(), stage.rows, stage.cols, stage.dtype) != (name, m, cols, "BF16")
            {
                return Err("shared stage metadata mismatch".into());
            }
            equal(name, &stage.bytes, reference)?;
        }
        equal(
            "shared gate/up/SiLU/down",
            &shared.activation.read_bytes()?,
            &down.read_bytes()?,
        )?;
        Ok(
            json!({"hc_pre_exact":true,"hc_gates_exact":true,"norm_exact":true,"norm_omission_observable":hidden.read_bytes()?!=pre.activation.read_bytes()?,"route_exact":true,"shared_graph_exact":true}),
        )
    }
}
