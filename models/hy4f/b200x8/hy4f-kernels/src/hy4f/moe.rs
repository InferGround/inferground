//! MoE routing and expert computation host twins.
//!
//! Contracts come from the Phase 2 oracle twins (the internal `hy4f_ref.py`,
//! read directly during the design review):
//!
//!   * `moe_router:398` -- `scores = sigmoid(hidden @ gate_w^T)`;
//!     **selection uses `scores + e_score_correction_bias`** with a stable (lowest
//!     expert index) tie-break, while **the returned weights are the unbiased scores**,
//!     normalised by their sum (when `norm_topk_prob`) and scaled by
//!     `routed_scaling_factor` (2.827 for Hy4f). The index buffer is fixed-width `[rows, top_k]`
//!     **and its order is part of the contract**, because it pairs with the weights
//!     (this is the difference from the DSA top-k, which is a set judgement);
//!   * `moe_experts:417` -- per expert `gate_up_proj [2*mi, hidden]` split with **gate
//!     first**, `silu(gate) * up`, then `down_proj [hidden, mi]`, accumulated per slot in
//!     f64 order;
//!   * `swiglu_mlp:434` -- the dense-layer path, **no clamp**;
//!   * `mlp_schedule:458` -- `first_dense` dense layers then sparse.
//!
//! The model has 256 routed experts, top-8, one shared expert, `n_group = 1` (so there is
//! no group-limited routing to implement -- a config asking for it is refused).

use super::{Fp8Error, Fp8Result};

/// `n_routed_experts`.
pub const NUM_EXPERTS: u32 = 256;
/// `num_experts_per_tok`.
pub const TOP_K: u32 = 8;
/// `routed_scaling_factor` (Hy4f's 2.827 as f32; the engine's model contract asserts the two
/// agree).
pub const ROUTED_SCALING: f32 = 2.827;
/// `n_shared_experts`.
pub const SHARED_EXPERTS: u32 = 1;
/// `moe_intermediate_size`.
pub const MOE_INTERMEDIATE: u32 = 2048;
/// `intermediate_size` of the dense layer (layer 0): Hy4f's 18432, run as two GEMMs, gate and up
/// (pinned by `hy4f-engine/tests/p2_dense_split.rs`).
pub const DENSE_INTERMEDIATE: u32 = 18432;
/// `first_k_dense_replace` (Hy4f: layer 0 only).
pub const FIRST_DENSE_REPLACE: u32 = 1;

/// Which MLP a layer uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerMlp {
    Dense,
    Sparse,
}

/// Layers `0..first_dense` are dense, the rest sparse (`oracle.mlp_schedule`).
pub fn mlp_schedule(num_layers: u32, first_dense: u32) -> Vec<LayerMlp> {
    let dense = first_dense.min(num_layers);
    (0..num_layers)
        .map(|l| if l < dense { LayerMlp::Dense } else { LayerMlp::Sparse })
        .collect()
}

/// Refuse the group-limited routing the checkpoint does not use.
pub fn check_group_routing(n_group: u32, topk_group: u32) -> Fp8Result<()> {
    if n_group > 1 || topk_group > 1 {
        return Err(Fp8Error::Unsupported(
            "group-limited routing is not implemented (this checkpoint has n_group = 1)",
        ));
    }
    Ok(())
}

/// Router output: `indices` is `[rows, top_k]` in selection order and `weights` matches it
/// element for element.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterOutput {
    pub weights: Vec<f32>,
    pub indices: Vec<u32>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The router twin. `hidden` is `[rows, hidden_size]`, `gate_w` is
/// `[num_experts, hidden_size]` and `bias` is `[num_experts]`.
#[allow(clippy::too_many_arguments)]
pub fn router_host(
    hidden: &[f32],
    gate_w: &[f32],
    bias: &[f32],
    rows: u32,
    hidden_size: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk_prob: bool,
    routed_scaling: f32,
) -> Fp8Result<RouterOutput> {
    let r = rows as usize;
    let h = hidden_size as usize;
    let ne = num_experts as usize;
    let k = top_k as usize;
    if r == 0 || h == 0 || ne == 0 {
        return Err(Fp8Error::InvalidArgument("empty router input"));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(Fp8Error::InvalidArgument("top_k must be in 1..=num_experts"));
    }
    if hidden.len() < r * h {
        return Err(Fp8Error::InvalidArgument("hidden shorter than [rows, hidden_size]"));
    }
    if gate_w.len() < ne * h {
        return Err(Fp8Error::InvalidArgument("gate_w shorter than [num_experts, hidden_size]"));
    }
    if bias.len() < ne {
        return Err(Fp8Error::InvalidArgument("bias shorter than num_experts"));
    }
    for v in hidden.iter().take(r * h) {
        if !v.is_finite() {
            return Err(Fp8Error::InvalidArgument("non-finite router input"));
        }
    }
    let mut weights = Vec::with_capacity(r * k);
    let mut indices = Vec::with_capacity(r * k);
    let mut scores = vec![0.0f64; ne];
    let mut choice = vec![0.0f64; ne];
    for row in 0..r {
        let x = &hidden[row * h..(row + 1) * h];
        for e in 0..ne {
            let mut acc = 0.0f64;
            for c in 0..h {
                acc += x[c] as f64 * gate_w[e * h + c] as f64;
            }
            let s = sigmoid(acc);
            scores[e] = s;
            // selection uses the biased score; weighting below uses the unbiased one
            choice[e] = s + bias[e] as f64;
        }
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| match choice[b].partial_cmp(&choice[a]) {
            Some(std::cmp::Ordering::Equal) | None => a.cmp(&b),
            Some(ord) => ord,
        });
        let picked = &order[..k];
        let mut w: Vec<f64> = picked.iter().map(|&e| scores[e]).collect();
        if norm_topk_prob {
            let sum: f64 = w.iter().sum::<f64>() + 1e-20;
            for v in w.iter_mut() {
                *v /= sum;
            }
        }
        for (slot, &e) in picked.iter().enumerate() {
            weights.push((w[slot] * routed_scaling as f64) as f32);
            indices.push(e as u32);
        }
    }
    Ok(RouterOutput { weights, indices })
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Dense layer / shared expert: `silu(gate) * up`, then down. **No clamp**.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_mlp_host(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    rows: u32,
    hidden_size: u32,
    mi: u32,
) -> Fp8Result<Vec<f32>> {
    let r = rows as usize;
    let h = hidden_size as usize;
    let m = mi as usize;
    if r == 0 || h == 0 || m == 0 {
        return Err(Fp8Error::InvalidArgument("empty mlp input"));
    }
    if x.len() < r * h
        || gate_w.len() < m * h
        || up_w.len() < m * h
        || down_w.len() < h * m
    {
        return Err(Fp8Error::InvalidArgument("mlp tensors smaller than their shapes"));
    }
    let mut out = vec![0.0f32; r * h];
    for row in 0..r {
        let mut act = vec![0.0f64; m];
        for j in 0..m {
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for c in 0..h {
                let v = x[row * h + c] as f64;
                g += v * gate_w[j * h + c] as f64;
                u += v * up_w[j * h + c] as f64;
            }
            act[j] = silu(g) * u;
        }
        for c in 0..h {
            let mut acc = 0.0f64;
            for j in 0..m {
                acc += act[j] * down_w[c * m + j] as f64;
            }
            out[row * h + c] = acc as f32;
        }
    }
    Ok(out)
}

/// Reference expert computation: per token, per slot, `down(silu(gate) * up) * weight`.
///
/// `gate_up[e]` is `[2*mi, hidden]` with **gate first**, `down[e]` is `[hidden, mi]`.
/// Accumulation is f64 like the oracle, so the device path (f32) is judged by drift.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_host(
    hidden: &[f32],
    gate_up: &[&[f32]],
    down: &[&[f32]],
    indices: &[u32],
    weights: &[f32],
    rows: u32,
    hidden_size: u32,
    mi: u32,
    top_k: u32,
) -> Fp8Result<Vec<f32>> {
    let r = rows as usize;
    let h = hidden_size as usize;
    let m = mi as usize;
    let k = top_k as usize;
    if r == 0 || h == 0 || m == 0 || k == 0 {
        return Err(Fp8Error::InvalidArgument("empty expert input"));
    }
    if hidden.len() < r * h || indices.len() < r * k || weights.len() < r * k {
        return Err(Fp8Error::InvalidArgument("expert inputs shorter than [rows, ...]"));
    }
    let mut out = vec![0.0f32; r * h];
    for row in 0..r {
        let mut acc = vec![0.0f64; h];
        for slot in 0..k {
            let e = indices[row * k + slot] as usize;
            if e >= gate_up.len() || e >= down.len() {
                return Err(Fp8Error::InvalidArgument("expert index out of range"));
            }
            if gate_up[e].len() < 2 * m * h || down[e].len() < h * m {
                return Err(Fp8Error::InvalidArgument("expert tensors smaller than their shapes"));
            }
            let mut act = vec![0.0f64; m];
            for j in 0..m {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for c in 0..h {
                    let v = hidden[row * h + c] as f64;
                    g += v * gate_up[e][j * h + c] as f64;
                    u += v * gate_up[e][(m + j) * h + c] as f64;
                }
                act[j] = silu(g) * u;
            }
            let w = weights[row * k + slot] as f64;
            for c in 0..h {
                let mut d = 0.0f64;
                for j in 0..m {
                    d += act[j] * down[e][c * m + j] as f64;
                }
                acc[c] += d * w;
            }
        }
        for c in 0..h {
            out[row * h + c] = acc[c] as f32;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Device entry points
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/hy4f_router.cu` (one block per token) and
// `cuda/hy4f_swiglu.cu` (elementwise). The router kernel reproduces the host twin's
// selection order, including the lowest-index tie-break, because the index buffer's order
// is part of the contract.

#[cfg(not(hy4f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn hy4f_router(
            stream: *mut core::ffi::c_void,
            hidden: *const f32,
            gate_w: *const f32,
            bias: *const f32,
            weights: *mut f32,
            indices: *mut u32,
            rows: u32,
            hidden_size: u32,
            num_experts: u32,
            top_k: u32,
            norm_topk_prob: u32,
            routed_scaling: f32,
        ) -> i32;

        fn hy4f_swiglu(
            stream: *mut core::ffi::c_void,
            gate: *const f32,
            up: *const f32,
            out: *mut f32,
            n: usize,
        ) -> i32;
    }

    /// Device twin of [`super::router_host`]. `weights`/`indices` are `[rows, top_k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn router(
        stream: &Stream,
        hidden: &DeviceBuf,
        gate_w: &DeviceBuf,
        bias: &DeviceBuf,
        weights: &mut DeviceBuf,
        indices: &mut DeviceBuf,
        rows: u32,
        hidden_size: u32,
        num_experts: u32,
        top_k: u32,
        norm_topk_prob: bool,
        routed_scaling: f32,
    ) -> Fp8Result<()> {
        if rows == 0 || hidden_size == 0 || num_experts == 0 {
            return Err(Fp8Error::InvalidArgument("empty router input"));
        }
        if top_k == 0 || top_k > num_experts || num_experts > NUM_EXPERTS {
            return Err(Fp8Error::InvalidArgument("top_k must be in 1..=num_experts"));
        }
        let r = rows as usize;
        let h = hidden_size as usize;
        let ne = num_experts as usize;
        let k = top_k as usize;
        if hidden.bytes() < r * h * 4 || gate_w.bytes() < ne * h * 4 || bias.bytes() < ne * 4 {
            return Err(Fp8Error::InvalidArgument("router inputs smaller than their shapes"));
        }
        if weights.bytes() < r * k * 4 || indices.bytes() < r * k * 4 {
            return Err(Fp8Error::InvalidArgument("router outputs smaller than [rows, top_k]"));
        }
        let ret = unsafe {
            hy4f_router(
                stream.as_raw(),
                hidden.ptr() as *const f32,
                gate_w.ptr() as *const f32,
                bias.ptr() as *const f32,
                weights.ptr_mut() as *mut f32,
                indices.ptr_mut() as *mut u32,
                rows,
                hidden_size,
                num_experts,
                top_k,
                u32::from(norm_topk_prob),
                routed_scaling,
            )
        };
        check(ret, "hy4f_router").map_err(Fp8Error::from)
    }

    /// Device twin of the elementwise half of [`super::swiglu_mlp_host`]:
    /// `out = silu(gate) * up`, no clamp.
    pub fn swiglu_mul(
        stream: &Stream,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        out: &mut DeviceBuf,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty swiglu input"));
        }
        if gate.bytes() < n * 4 || up.bytes() < n * 4 || out.bytes() < n * 4 {
            return Err(Fp8Error::InvalidArgument("swiglu buffers smaller than n"));
        }
        let ret = unsafe {
            hy4f_swiglu(
                stream.as_raw(),
                gate.ptr() as *const f32,
                up.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                n,
            )
        };
        check(ret, "hy4f_swiglu").map_err(Fp8Error::from)
    }
}

/// Declarations-only build: the device twins cannot run, and say so instead of
/// pretending the host twin's answer came from hardware.
#[cfg(hy4f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn router(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _gate_w: &DeviceBuf,
        _bias: &DeviceBuf,
        _weights: &mut DeviceBuf,
        _indices: &mut DeviceBuf,
        _rows: u32,
        _hidden_size: u32,
        _num_experts: u32,
        _top_k: u32,
        _norm_topk_prob: bool,
        _routed_scaling: f32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device router requires a CUDA build"))
    }

    /// See the CUDA twin.
    pub fn swiglu_mul(
        _stream: &Stream,
        _gate: &DeviceBuf,
        _up: &DeviceBuf,
        _out: &mut DeviceBuf,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device swiglu requires a CUDA build"))
    }
}

#[cfg(not(hy4f_no_cuda))]
pub use device::{router as router_device, swiglu_mul};
#[cfg(hy4f_no_cuda)]
pub use device_stub::{router as router_device, swiglu_mul};
