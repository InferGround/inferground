//! full/shared top-k chaining and sparse MLA attention.
//!
//! Two contracts live here:
//!
//!   * **chaining**: a `full` layer computes the indexer top-k; every `shared`
//!     layer after it **reuses that same set** for the rest of the forward pass. The
//!     layer kinds come from the checkpoint's `indexer_types` (read by
//!     `mimo26f_engine::config::Mimo26fConfig::full_layers`), never from the
//!     `index_topk_freq` schedule, which degenerates to "all layers full". A shared
//!     layer with no preceding full layer in the same forward is a hard error -- the
//!     transformers reference raises in the same situation, and a silent fallback
//!     (attend everything, or nothing) would be a wrong model that still runs;
//!   * **sparse attention**: the softmax runs over the selected set only. There
//!     is no dense fallback: at 1M context it would be both far slower and numerically
//!     divergent from the set path. `topk_indices_host` returns a fixed-width buffer, so
//!     the caller passes the per-row valid count and padding entries (score `-inf`) are
//!     never touched.

use super::{Fp8Error, Fp8Result};

/// What a layer does for the indexer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerKind {
    /// Owns an indexer and computes its own top-k this forward.
    Full,
    /// Reuses the index set of the given (preceding) full layer.
    Shared { reuse_from: u16 },
}

/// Where a layer's index set comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TopkSource<'a> {
    /// Computed by this layer in this forward.
    Computed(&'a [u32]),
    /// Reused from the group's full layer; never recomputed.
    Reused { from_layer: u16, indices: &'a [u32] },
}

/// The full/shared layout of one model, derived from the config's `full_layers`.
#[derive(Clone, Debug)]
pub struct SparsePlan {
    kinds: Vec<LayerKind>,
}

impl SparsePlan {
    /// Build the plan for `num_layers` layers whose full set is `full_layers`.
    ///
    /// `full_layers` must be non-empty, strictly ascending and in range; a layer before
    /// the first full layer cannot be shared (there is nothing to reuse) and is refused.
    pub fn from_full_layers(num_layers: u16, full_layers: &[u16]) -> Fp8Result<Self> {
        if num_layers == 0 || full_layers.is_empty() {
            return Err(Fp8Error::InvalidArgument("empty layer set"));
        }
        let mut prev: Option<u16> = None;
        for &l in full_layers {
            if l >= num_layers {
                return Err(Fp8Error::InvalidArgument("full layer index out of range"));
            }
            if let Some(p) = prev {
                if l <= p {
                    return Err(Fp8Error::InvalidArgument(
                        "full layers must be strictly ascending (no duplicates)",
                    ));
                }
            }
            prev = Some(l);
        }
        let mut kinds = Vec::with_capacity(num_layers as usize);
        let mut current: Option<u16> = None;
        for layer in 0..num_layers {
            if full_layers.contains(&layer) {
                current = Some(layer);
                kinds.push(LayerKind::Full);
            } else {
                match current {
                    Some(from) => kinds.push(LayerKind::Shared { reuse_from: from }),
                    None => {
                        return Err(Fp8Error::InvalidArgument(
                            "a layer before the first full layer cannot reuse an index set",
                        ))
                    }
                }
            }
        }
        Ok(SparsePlan { kinds })
    }

    /// True when this layer must run the indexer in this forward.
    pub fn needs_compute(&self, layer: u16) -> Fp8Result<bool> {
        Ok(matches!(self.kind(layer)?, LayerKind::Full))
    }

    pub fn kind(&self, layer: u16) -> Fp8Result<LayerKind> {
        self.kinds
            .get(layer as usize)
            .copied()
            .ok_or(Fp8Error::InvalidArgument("layer index out of range"))
    }

    /// Resolve the index set a layer attends with.
    ///
    /// `group_indices` is the set the group's full layer produced **in this forward**.
    /// Both kinds require it: a full layer must have just computed it, and a shared
    /// layer must reuse the very same one. Passing `None` is the "missing indices"
    /// failure the spec makes loud.
    pub fn topk_for<'a>(
        &self,
        layer: u16,
        group_indices: Option<&'a [u32]>,
    ) -> Fp8Result<TopkSource<'a>> {
        let kind = self.kind(layer)?;
        let indices = group_indices.ok_or(Fp8Error::InvalidArgument(
            "no indexer top-k available for this forward pass (a shared layer must reuse a full layer's set)",
        ))?;
        Ok(match kind {
            LayerKind::Full => TopkSource::Computed(indices),
            LayerKind::Shared { reuse_from } => TopkSource::Reused {
                from_layer: reuse_from,
                indices,
            },
        })
    }

    pub fn num_layers(&self) -> u16 {
        self.kinds.len() as u16
    }
}

/// Sparse MLA attention over an explicit allowed-index set (no dense fallback).
///
/// `q` is `[seq_len, n_heads, head_dim]`, `k`/`v` are `[key_len, n_heads, head_dim]` and
/// `[key_len, n_heads, v_dim]`. `allowed` is the fixed-width index buffer from
/// `topk_indices_host` (`[seq_len, k]`, row major, ascending) and `valid[r]` is how many
/// of row `r`'s entries are real selections rather than masked padding. Output is
/// `[seq_len, n_heads, v_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_mla_attention_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    allowed: &[u32],
    valid: &[u32],
    seq_len: u32,
    key_len: u32,
    topk: u32,
    n_heads: u32,
    head_dim: u32,
    v_dim: u32,
) -> Fp8Result<Vec<f32>> {
    let s = seq_len as usize;
    let t = key_len as usize;
    let h = n_heads as usize;
    let d = head_dim as usize;
    let dv = v_dim as usize;
    let kk = (topk as usize).min(t);
    if s == 0 || t == 0 || h == 0 || d == 0 || dv == 0 {
        return Err(Fp8Error::InvalidArgument("empty sparse attention input"));
    }
    if q.len() < s * h * d || k.len() < t * h * d || v.len() < t * h * dv {
        return Err(Fp8Error::InvalidArgument("q/k/v shorter than their shapes"));
    }
    if allowed.len() < s * kk || valid.len() < s {
        return Err(Fp8Error::InvalidArgument("allowed/valid shorter than [seq_len, k]"));
    }
    let scale = 1.0f64 / (d as f64).sqrt();
    let mut out = vec![0.0f32; s * h * dv];
    let mut scores = vec![0.0f64; kk.max(1)];
    for row in 0..s {
        let count = valid[row] as usize;
        if count == 0 {
            return Err(Fp8Error::InvalidArgument("a query row has no visible key"));
        }
        if count > kk {
            return Err(Fp8Error::InvalidArgument("valid count exceeds the top-k width"));
        }
        // The index set is ascending and duplicate-free (topk_indices_host's contract).
        let row_idx = &allowed[row * kk..row * kk + count];
        for (i, w) in row_idx.windows(2).enumerate() {
            if w[0] >= w[1] {
                return Err(Fp8Error::InvalidArgument(
                    "allowed indices must be ascending and duplicate-free",
                ));
            }
            let _ = i;
        }
        if row_idx[row_idx.len() - 1] as usize >= t {
            return Err(Fp8Error::InvalidArgument("allowed index out of range"));
        }
        for head in 0..h {
            // scores over the selected set only
            let mut max = f64::NEG_INFINITY;
            for (j, &key) in row_idx.iter().enumerate() {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += q[(row * h + head) * d + i] as f64
                        * k[(key as usize * h + head) * d + i] as f64;
                }
                let sc = dot * scale;
                scores[j] = sc;
                if sc > max {
                    max = sc;
                }
            }
            let mut sum = 0.0f64;
            for sc in scores[..count].iter_mut() {
                *sc = (*sc - max).exp();
                sum += *sc;
            }
            if sum <= 0.0 || !sum.is_finite() {
                return Err(Fp8Error::InvalidArgument("degenerate softmax denominator"));
            }
            for (j, &key) in row_idx.iter().enumerate() {
                let p = scores[j] / sum;
                for i in 0..dv {
                    out[(row * h + head) * dv + i] +=
                        (p * v[(key as usize * h + head) * dv + i] as f64) as f32;
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_sparse_mla.cu`: one block per (query row, head), softmax
// over the selected set only.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn mimo26f_sparse_mla(
            stream: *mut core::ffi::c_void,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            allowed: *const u32,
            valid: *const u32,
            out: *mut f32,
            seq_len: u32,
            key_len: u32,
            topk: u32,
            n_heads: u32,
            head_dim: u32,
            v_dim: u32,
        ) -> i32;
    }

    /// Sparse MLA attention on the device (device twin of
    /// [`super::sparse_mla_attention_host`]).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attention(
        stream: &Stream,
        q: &DeviceBuf,
        k: &DeviceBuf,
        v: &DeviceBuf,
        allowed: &DeviceBuf,
        valid: &DeviceBuf,
        out: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        topk: u32,
        n_heads: u32,
        head_dim: u32,
        v_dim: u32,
    ) -> Fp8Result<()> {
        let k_width = topk.min(key_len);
        if seq_len == 0 || key_len == 0 || n_heads == 0 || head_dim == 0 || v_dim == 0 {
            return Err(Fp8Error::InvalidArgument("empty sparse attention input"));
        }
        if q.bytes() < seq_len as usize * n_heads as usize * head_dim as usize * 4
            || k.bytes() < key_len as usize * n_heads as usize * head_dim as usize * 4
            || v.bytes() < key_len as usize * n_heads as usize * v_dim as usize * 4
        {
            return Err(Fp8Error::InvalidArgument("q/k/v device buffers too small"));
        }
        if allowed.bytes() < seq_len as usize * k_width as usize * 4
            || valid.bytes() < seq_len as usize * 4
        {
            return Err(Fp8Error::InvalidArgument("index/valid device buffers too small"));
        }
        if out.bytes() < seq_len as usize * n_heads as usize * v_dim as usize * 4 {
            return Err(Fp8Error::InvalidArgument("output device buffer too small"));
        }
        let ret = unsafe {
            mimo26f_sparse_mla(
                stream.as_raw(),
                q.ptr() as *const f32,
                k.ptr() as *const f32,
                v.ptr() as *const f32,
                allowed.ptr() as *const u32,
                valid.ptr() as *const u32,
                out.ptr_mut() as *mut f32,
                seq_len,
                key_len,
                topk,
                n_heads,
                head_dim,
                v_dim,
            )
        };
        check(ret, "mimo26f_sparse_mla").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attention(
        _stream: &Stream,
        _q: &DeviceBuf,
        _k: &DeviceBuf,
        _v: &DeviceBuf,
        _allowed: &DeviceBuf,
        _valid: &DeviceBuf,
        _out: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _topk: u32,
        _n_heads: u32,
        _head_dim: u32,
        _v_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device sparse attention requires a CUDA build"))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::sparse_mla_attention;
#[cfg(mimo26f_no_cuda)]
pub use device_stub::sparse_mla_attention;
