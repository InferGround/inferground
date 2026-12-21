//! All 48 layers, the final norm and the logits of one prefill on one rank of the competitor's serving
//! layout: DP 8 attention (each request runs its attention on its serving rank only), dense layer 0 at TP 1
//! on that rank, EP 8 MoE (every rank holds 32 of the 256 routed experts and runs every MoE layer of every
//! forward, idle or not).
//!
//! Per forward, in SGLang 0.5.23's order (`models/mimo_v2.py`, `layers/communicator.py`,
//! `layers/dp_attention.py`, `layers/moe/...`):
//! - owner: embedding and layer 0 exactly as the single-GPU path ([`forward_layer0`]);
//! - per MoE layer, owner: input fused add + RMSNorm, qkv FP8 linear, attention (full-attention layers through
//!   the layer-0 path with the theta 1e7 table; sliding-window layers with the theta 1e4 table, the SWA KV
//!   store module and the FA4 window-128 object with the learnable sink), o_proj cuBLAS, post-attention
//!   fused add + RMSNorm on the local rows;
//! - per MoE layer, every rank: the DP gather (`SUM_LEN` rows zero-filled, the owner's rows copied at its
//!   offset, the custom all-reduce), the router gate GEMM (bf16 x bf16 -> fp32, cuBLAS), the Triton top-8
//!   router, the MXFP8 quantization, the fused MXFP4 MoE over the rank's 32 experts, and the EP combine
//!   (`reduce_scatterv`: one grouped NCCL reduce per root);
//! - owner: the final fused add + RMSNorm and the LM head on the last row (cuBLAS bf16, widened to fp32).
//!
//! Every cuBLAS call takes the path the reference run logged for its (op, M) ([`Arms`]).

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::backend::{
    describe_args, fused_moe_args, kv_store_args, mxfp8_args, rope_args, upload_bf16, upload_linear, upload_weight, DeviceAct,
    DeviceLayer0, DeviceLinear, Fa4Call, Launch, MoeCall, LOCAL_EXPERTS, MOE_INTER, PAGE, ROUTED_EXPERTS, TOP_K,
};
use super::fa4::plan_sliding_window;
use super::ffi::{Dt, TensorArg};
use super::{BlasOut, BlasPath, Comm, DevPtr, Device, Entry, RouterLaunch};
use crate::mimo::checkpoint::Checkpoint;
use crate::mimo::dump::bf16_bytes;
use crate::mimo::layer0::{forward_layer0, AttnShape, Layer0Ops, HIDDEN, Q_HEADS, QK_DIM, ROPE_DIM, VOCAB, V_DIM};
use crate::mimo::load::{load_qkv, shuffle_expert, Mxfp4Expert, Ue8m0Linear};
use crate::mimo::num::bf16_to_f32;
use crate::weights::safetensors::Dtype;
use crate::{Error, Result};

/// Layers of the model (0 dense, 1..=47 MoE).
pub const LAYERS: usize = 48;
/// Pages of the competitor's sliding-window pool in the reference run.
pub const REFERENCE_SWA_POOL_PAGES: usize = 3064;
/// The world of the serving layout.
pub const WORLD: usize = 8;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("s2: {}", m.into()))
}

/// The most rows one forward gathers: every rank extending one full chunk.
pub const MAX_GATHERED_ROWS: usize = WORLD * 2048;

/// The cuBLAS ops whose path the reference run decides.
pub const BLAS_OPS: [&str; 3] = ["o_proj", "gate", "lm_head"];

/// The cuBLAS path of every (op, M) a run makes, as the reference run's cuBLAS log shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Arms {
    map: BTreeMap<(String, usize), BlasPath>,
    /// The path of every (op, M) the map does not name (host rehearsals only; a device run names each).
    fallback: Option<BlasPath>,
}

impl Arms {
    /// `{"o_proj": {"67": "gemmex", ...}, "gate": {...}, "lm_head": {"1": "lt"}}`.
    pub fn parse(v: &Value) -> Result<Arms> {
        let obj = v.as_object().ok_or_else(|| err("arms: not an object"))?;
        let mut map = BTreeMap::new();
        for (op, table) in obj {
            if !BLAS_OPS.contains(&op.as_str()) {
                return Err(err(format!("arms: unknown op {op}")));
            }
            for (m, path) in table.as_object().ok_or_else(|| err(format!("arms: {op} is not an object")))? {
                let m: usize = m.parse().map_err(|_| err(format!("arms: {op} M {m} is not a number")))?;
                let p = path.as_str().and_then(BlasPath::parse).ok_or_else(|| err(format!("arms: {op} M {m}: gemmex or lt")))?;
                map.insert((op.clone(), m), p);
            }
        }
        Ok(Arms { map, fallback: None })
    }

    pub fn single(path: BlasPath, ms: &[usize]) -> Arms {
        let mut map = BTreeMap::new();
        for op in BLAS_OPS {
            for &m in ms {
                map.insert((op.to_string(), m), path);
            }
            map.insert((op.to_string(), 1), path);
        }
        Arms { map, fallback: None }
    }

    /// `path` for every (op, M) (host rehearsals without the reference side).
    pub fn any(path: BlasPath) -> Arms {
        Arms { map: BTreeMap::new(), fallback: Some(path) }
    }

    /// The same table, with `path` for every (op, M) it does not name.
    pub fn with_fallback(self, path: BlasPath) -> Arms {
        Arms { fallback: Some(path), ..self }
    }

    /// Whether the table names (op, M) (the fallback aside).
    pub fn named(&self, op: &str, m: usize) -> bool {
        self.map.contains_key(&(op.to_string(), m))
    }

    pub fn get(&self, op: &str, m: usize) -> Result<BlasPath> {
        self.map
            .get(&(op.to_string(), m))
            .copied()
            .or(self.fallback)
            .ok_or_else(|| err(format!("arms: no cuBLAS path for {op} at M {m}")))
    }

    /// Every (op, M) a run over requests of these row counts needs.
    pub fn missing(&self, rows: &[usize]) -> Vec<String> {
        let mut need: Vec<(&str, usize)> = rows.iter().flat_map(|&n| [("o_proj", n), ("gate", n)]).collect();
        need.push(("lm_head", 1));
        need.into_iter().filter(|(op, m)| self.get(op, *m).is_err()).map(|(op, m)| format!("{op}@{m}")).collect()
    }

    pub fn to_json(&self) -> Value {
        let mut out = serde_json::Map::new();
        for ((op, m), p) in &self.map {
            out.entry(op.clone()).or_insert_with(|| json!({}))[m.to_string()] = json!(p.name());
        }
        Value::Object(out)
    }
}

/// The fused MoE tactic `[tile_n, config]` the competitor passes for `m` gathered rows: its autotune cache's
/// entry for the bucket of `m` (buckets 1, 2, 4, ..., 1024 by FlashInfer's `map_to_hybrid_bucket`), and for
/// 1025..=16384 rows, which no bucket of the cache covers, the autotuner's fallback tactic -1, passed as
/// `[-1, -1]` (`trtllm_fp4_block_scale_moe`'s `[-1, -1] if tactic == -1`); the library then resolves the
/// tile and config itself. 16384 is the most rows a forward gathers (8 ranks of one 2048-token chunk).
pub fn moe_tactic(m: usize) -> Result<[i64; 2]> {
    Ok(match m {
        1 => [16, 754],
        2 => [8, 859],
        3..=4 => [8, 1241],
        5..=8 => [8, 50],
        9..=16 => [16, 377],
        17..=32 => [16, 774],
        33..=64 => [32, 455],
        65..=128 => [32, 575],
        129..=256 => [128, 24],
        257..=512 => [128, 17],
        513..=768 => [128, 26],
        769..=1024 => [256, 0],
        1025..=MAX_GATHERED_ROWS => [-1, -1],
        _ => return Err(err(format!("no fused MoE tactic for {m} rows"))),
    })
}

/// The fused MoE call of EP rank `rank` over `m` gathered rows. `t` holds the device tensors in the order
/// ids, weights, MXFP8 activations, their scales, w13, w13 scales, w2, w2 scales.
pub fn moe_call(m: usize, rank: usize, t: [DevPtr; 8], ones: [DevPtr; 3], output: DevPtr) -> Result<MoeCall> {
    if rank >= WORLD {
        return Err(err("EP rank out of range"));
    }
    let [ids, weights, hidden, hidden_scale, w13, w13_scale, w2, w2_scale] = t;
    Ok(MoeCall {
        m,
        ids,
        weights,
        hidden,
        hidden_scale,
        w13,
        w13_scale,
        w2,
        w2_scale,
        ones,
        local_offset: rank * LOCAL_EXPERTS,
        output,
        tactic: moe_tactic(m)?,
    })
}

/// The fused MoE call of `rank` over `m` rows as the engine makes it, described argument by argument
/// (placeholder pointers): what the `moe-call` self-test prints for the host check against the
/// competitor's sources.
pub fn describe_moe_call(m: usize, rank: usize) -> Result<Value> {
    let t: [DevPtr; 8] = std::array::from_fn(|i| 0x1000 * (i as u64 + 1));
    let call = moe_call(m, rank, t, [0x9000, 0xa000, 0xb000], 0xc000)?;
    Ok(json!({"m": m, "rank": rank, "args": describe_args(&fused_moe_args(&call))}))
}

/// One MoE layer's weights as loaded on the host (this rank's experts only).
pub struct HostMoeLayer {
    pub layer: usize,
    pub input_ln: Vec<u16>,
    pub post_ln: Vec<u16>,
    pub qkv: Ue8m0Linear,
    pub o_proj: Vec<u8>,
    pub sink: Option<Vec<u16>>,
    pub gate: Vec<u8>,
    pub bias: Vec<u8>,
    pub experts: Vec<Mxfp4Expert>,
}

fn expert(ck: &Checkpoint, layer: usize, e: usize) -> Result<Mxfp4Expert> {
    let p = format!("model.layers.{layer}.mlp.experts.{e}");
    let u8t = |name: &str, shape: [u64; 2]| ck.bytes(&format!("{p}.{name}"), Dtype::U8, &shape);
    let (wk, sk) = ((HIDDEN / 2) as u64, (HIDDEN / 32) as u64);
    let (i, h) = (MOE_INTER as u64, HIDDEN as u64);
    Ok(shuffle_expert(
        HIDDEN,
        MOE_INTER,
        &u8t("gate_proj.weight", [i, wk])?,
        &u8t("gate_proj.weight_scale", [i, sk])?,
        &u8t("up_proj.weight", [i, wk])?,
        &u8t("up_proj.weight_scale", [i, sk])?,
        &u8t("down_proj.weight", [h, i / 2])?,
        &u8t("down_proj.weight_scale", [h, i / 32])?,
    ))
}

/// Loads MoE layer `layer` for EP rank `rank`: the shared tensors and the rank's 32 experts (global
/// `32 * rank ..`), the experts on `threads` threads.
pub fn load_moe_layer(ck: &Checkpoint, layer: usize, rank: usize, threads: usize) -> Result<HostMoeLayer> {
    let shape = AttnShape::of_layer(layer);
    let p = format!("model.layers.{layer}");
    let threads = threads.clamp(1, LOCAL_EXPERTS);
    let first = rank * LOCAL_EXPERTS;
    let (shared, experts) = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || -> Result<Vec<(usize, Mxfp4Expert)>> {
                    (0..LOCAL_EXPERTS).filter(|i| i % threads == t).map(|i| Ok((i, expert(ck, layer, first + i)?))).collect()
                })
            })
            .collect();
        let shared = (|| -> Result<_> {
            let qkv = load_qkv(&ck.fp8(&format!("{p}.self_attn.qkv_proj"), shape.qkv_rows(), HIDDEN)?, shape.qkv_layout());
            let o_proj = ck.bytes(&format!("{p}.self_attn.o_proj.weight"), Dtype::BF16, &[HIDDEN as u64, (Q_HEADS * V_DIM) as u64])?;
            let sink = if shape.sink { Some(ck.bf16(&format!("{p}.self_attn.attention_sink_bias"), &[Q_HEADS as u64])?) } else { None };
            let gate = ck.bytes(&format!("{p}.mlp.gate.weight"), Dtype::BF16, &[ROUTED_EXPERTS as u64, HIDDEN as u64])?;
            let bias = ck.bytes(&format!("{p}.mlp.gate.e_score_correction_bias"), Dtype::F32, &[ROUTED_EXPERTS as u64])?;
            let input_ln = ck.bf16(&format!("{p}.input_layernorm.weight"), &[HIDDEN as u64])?;
            let post_ln = ck.bf16(&format!("{p}.post_attention_layernorm.weight"), &[HIDDEN as u64])?;
            Ok((qkv, o_proj, sink, gate, bias, input_ln, post_ln))
        })();
        let mut experts: Vec<Option<Mxfp4Expert>> = (0..LOCAL_EXPERTS).map(|_| None).collect();
        let mut failure = None;
        for w in workers {
            match w.join() {
                Ok(Ok(v)) => v.into_iter().for_each(|(i, x)| experts[i] = Some(x)),
                Ok(Err(e)) => failure = failure.or(Some(e)),
                Err(_) => failure = failure.or(Some(err("an expert loader thread panicked"))),
            }
        }
        (shared, failure.map_or_else(|| Ok(experts.into_iter().map(|x| x.expect("every expert loaded")).collect()), Err))
    });
    let (qkv, o_proj, sink, gate, bias, input_ln, post_ln) = shared?;
    Ok(HostMoeLayer { layer, input_ln, post_ln, qkv, o_proj, sink, gate, bias, experts: experts? })
}

/// One MoE layer on the device.
pub(super) struct MoeLayer {
    pub(super) shape: AttnShape,
    pub(super) input_ln: DevPtr,
    pub(super) post_ln: DevPtr,
    pub(super) qkv: DeviceLinear,
    pub(super) o_proj: DevPtr,
    pub(super) sink: Option<DevPtr>,
    gate: DevPtr,
    bias: DevPtr,
    w13: DevPtr,
    w13_scale: DevPtr,
    w2: DevPtr,
    w2_scale: DevPtr,
}

/// The device tensors of one MoE layer's routed part (all `m` gathered rows), for the idle-row control.
#[derive(Clone, Copy, Debug)]
pub(super) struct MoeTrace {
    /// The gathered rows, bf16 `[m, 4096]` (the custom all-reduce output).
    pub(super) gathered: DevPtr,
    /// Gate logits, fp32 `[m, 256]`.
    pub(super) scores: DevPtr,
    /// Router top-8 ids (int32) and weights (fp32), `[m, 8]`.
    pub(super) ids: DevPtr,
    pub(super) weights: DevPtr,
    /// MXFP8 activations `[m, 4096]` and scales `[m * 128]`, uint8.
    pub(super) q: DevPtr,
    pub(super) sf: DevPtr,
    /// This rank's fused MoE output, bf16 `[m, 4096]`.
    pub(super) out: DevPtr,
    pub(super) m: usize,
}

/// How the EP combine sums the ranks' partial MoE outputs and hands each rank its own rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Combine {
    /// The competitor's default: NCCL's grouped `reduce_scatterv`, one `ncclReduce` per owner. Each owner's
    /// rows are summed along a chain that ends at the owner, so the bits of a token's MoE output depend on the
    /// rank that serves it.
    #[default]
    ReduceScatter,
    /// The shape of the competitor's deterministic mode (`GroupCoordinator.reduce_scatter` under
    /// `SGLANG_ENABLE_DETERMINISTIC_INFERENCE`: an all-reduce of the whole buffer, then the rank's own rows),
    /// with the all-reduce the DP gather uses: the custom kernels up to 16 MiB, which sum the ranks in the
    /// order 0..7 at every position, and NCCL's all-reduce in place above. Not that mode's numbers: it turns
    /// the competitor's custom all-reduce off and runs NCCL's tree all-reduce with a fixed channel count.
    /// Twice the reduce-scatter's traffic.
    AllReduce,
}

impl Combine {
    pub fn name(self) -> &'static str {
        match self {
            Combine::ReduceScatter => "reduce_scatter",
            Combine::AllReduce => "all_reduce",
        }
    }
}

/// The EP combine of `out` (the `sizes`-sum rows of this rank's experts' partial outputs): the rows of rank `me`
/// summed over the ranks, in a new tensor; `idle` when the rank owns none (a non-root receive buffer, never
/// read). The calls go to `launches`.
pub fn ep_combine<D: Device + Comm>(
    dev: &mut D,
    launches: &mut Vec<Launch>,
    how: Combine,
    out: DevPtr,
    sizes: &[usize; WORLD],
    me: usize,
    idle: DevPtr,
) -> Result<DevPtr> {
    let n: usize = sizes.iter().sum();
    let own = sizes[me];
    match how {
        Combine::ReduceScatter => {
            let recv = if own > 0 { dev.alloc(own * HIDDEN * 2)? } else { idle };
            launches.push(Launch { op: "ep_combine", detail: format!("nccl reduce_scatterv {sizes:?}") });
            dev.reduce_scatterv(out, recv, sizes, HIDDEN)?;
            Ok(recv)
        }
        Combine::AllReduce => {
            // The DP gather's choice per size: the custom all-reduce up to 16 MiB, NCCL's all-reduce in place above.
            let summed = match super::backend::custom_all_reduce_algo(n * HIDDEN * 2) {
                Some(algo) => {
                    let summed = dev.alloc(n * HIDDEN * 2)?;
                    launches.push(Launch { op: "ep_combine", detail: format!("custom all-reduce {algo} {} bytes", n * HIDDEN * 2) });
                    dev.all_reduce(out, summed, n * HIDDEN)?;
                    summed
                }
                None => {
                    launches.push(Launch { op: "ep_combine", detail: format!("nccl all-reduce in place {} bytes", n * HIDDEN * 2) });
                    dev.nccl_all_reduce(out, n * HIDDEN)?;
                    out
                }
            };
            if own == 0 {
                return Ok(idle);
            }
            let offset: usize = sizes[..me].iter().sum();
            let recv = dev.alloc(own * HIDDEN * 2)?;
            launches.push(Launch { op: "ep_combine", detail: format!("own rows {offset}..{}", offset + own) });
            dev.copy_2d(recv, HIDDEN * 2, summed + (offset * HIDDEN * 2) as u64, HIDDEN * 2, HIDDEN * 2, own)?;
            Ok(recv)
        }
    }
}

/// Run settings of a rank.
#[derive(Clone, Debug)]
pub struct S2Config {
    pub rank: usize,
    /// The last layer run (47 for the gate; less only for host rehearsals). The final norm and the logits
    /// always follow it.
    pub last_layer: usize,
    pub swa_pool_pages: usize,
    /// bf16 `[rows, 64]` cos / sin table of the sliding-window RoPE (theta 1e4).
    pub swa_rope_table: Vec<u16>,
    pub arms: Arms,
}

/// One request of the oracle: served alone on `owner`, prompt ids at positions `0..n-1`.
#[derive(Clone, Copy, Debug)]
pub struct S2Request<'r> {
    pub rid: &'r str,
    pub owner: usize,
    pub ids: &'r [i64],
    pub positions: &'r [i64],
}

/// A dumped tensor.
pub enum DumpData {
    /// bf16 bits, rows, cols.
    Bf16(Vec<u16>, usize, usize),
    /// fp32 `[n]`.
    F32(Vec<f32>),
}

/// One rank of the S2 run.
pub struct S2Rank<'a, D: Device + Comm> {
    pub l0: DeviceLayer0<'a, D>,
    pub cfg: S2Config,
    pub(super) layers: Vec<MoeLayer>,
    pub(super) final_ln: DevPtr,
    pub(super) lm_head: DevPtr,
    /// The bf16 `[1, VOCAB]` logits of the owner's last forward (its last row), on the device until the next
    /// forward's scratch is released.
    pub last_logits: DevPtr,
    pub(super) swa_rope: DevPtr,
    pub(super) swa_rope_rows: usize,
    swa_k: DevPtr,
    swa_v: DevPtr,
    /// Per-layer KV pools `(k, v)` (index = layer; [`S2Rank::own_kv_pools`]); empty when every layer of a kind
    /// shares one pool (a prefill-only run, where each layer writes the keys it reads in the same forward).
    pub(super) layer_kv: Vec<(DevPtr, DevPtr)>,
    /// The three fp32 `[32]` ones buffers of the MoE output scales.
    ones: [DevPtr; 3],
    /// Receive buffer of a non-root rank in the EP combine (never written).
    idle_recv: DevPtr,
    /// How the EP combine sums ([`Combine::ReduceScatter`] unless set before the graphs are captured).
    pub combine: Combine,
}

impl<'a, D: Device + Comm> S2Rank<'a, D> {
    /// Allocates the sliding-window pool and uploads the sliding-window RoPE table and the ones buffers.
    pub fn new(mut l0: DeviceLayer0<'a, D>, cfg: S2Config) -> Result<Self> {
        if cfg.rank >= WORLD || cfg.last_layer == 0 || cfg.last_layer >= LAYERS {
            return Err(err("rank or last layer out of range"));
        }
        if cfg.swa_rope_table.is_empty() || !cfg.swa_rope_table.len().is_multiple_of(ROPE_DIM) || cfg.swa_pool_pages < 2 {
            return Err(err("the sliding-window RoPE table must be [rows, 64] bf16 and the pool at least 2 pages"));
        }
        let dev = &mut l0.dev;
        let swa_rope = upload_bf16(dev, &cfg.swa_rope_table)?;
        let slots = cfg.swa_pool_pages * PAGE;
        let swa_k = dev.alloc(slots * 8 * QK_DIM * 2)?;
        let swa_v = dev.alloc(slots * 8 * V_DIM * 2)?;
        let one: Vec<u8> = (0..LOCAL_EXPERTS).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let mut ones = [0; 3];
        for o in ones.iter_mut() {
            *o = dev.alloc(one.len())?;
            dev.upload(*o, &one)?;
        }
        let idle_recv = dev.alloc(256)?;
        let swa_rope_rows = cfg.swa_rope_table.len() / ROPE_DIM;
        Ok(Self {
            l0,
            cfg,
            layers: Vec::new(),
            final_ln: 0,
            lm_head: 0,
            last_logits: 0,
            swa_rope,
            swa_rope_rows,
            swa_k,
            swa_v,
            layer_kv: Vec::new(),
            ones,
            idle_recv,
            combine: Combine::default(),
        })
    }

    /// Gives every layer its own KV pool, as the competitor's pools are per layer (needed once a later
    /// forward reads keys an earlier one wrote): layer 0 keeps the layer-0 pool, the shared sliding-window
    /// pool becomes layer 1's, every other layer gets a new pool of its kind's size. Every pool is zeroed
    /// (the competitor allocates its pools with `torch.zeros`). Returns the bytes allocated.
    pub fn own_kv_pools(&mut self) -> Result<usize> {
        if !self.layer_kv.is_empty() {
            return Err(err("the per-layer pools exist already"));
        }
        let (ga_slots, swa_slots) = (self.l0.cfg.pool_pages * PAGE, self.cfg.swa_pool_pages * PAGE);
        let mut bytes = 0;
        let mut kv = vec![(self.l0.k_cache, self.l0.v_cache)];
        for layer in 1..LAYERS {
            let shape = AttnShape::of_layer(layer);
            let slots = if shape.window_keys.is_some() { swa_slots } else { ga_slots };
            let (kb, vb) = (slots * shape.kv_heads * QK_DIM * 2, slots * shape.kv_heads * V_DIM * 2);
            let pair = if layer == 1 {
                (self.swa_k, self.swa_v)
            } else {
                bytes += kb + vb;
                // The fake device keeps bytes only for small pools of the layers that run (a rehearsal's
                // verify step reads its KV rows back); a layer past the last one never touches its pool.
                if layer > self.cfg.last_layer {
                    (self.l0.dev.alloc_weight(kb)?, self.l0.dev.alloc_weight(vb)?)
                } else {
                    (self.l0.dev.alloc_pool(kb)?, self.l0.dev.alloc_pool(vb)?)
                }
            };
            kv.push(pair);
        }
        for (layer, &(k, v)) in kv.iter().enumerate() {
            let shape = AttnShape::of_layer(layer);
            let slots = if shape.window_keys.is_some() { swa_slots } else { ga_slots };
            self.l0.dev.memset_zero(k, slots * shape.kv_heads * QK_DIM * 2)?;
            self.l0.dev.memset_zero(v, slots * shape.kv_heads * V_DIM * 2)?;
        }
        self.layer_kv = kv;
        Ok(bytes)
    }

    /// The KV pool of sliding-window layer `l` (its own when the pools are per layer).
    pub(super) fn swa_pool(&self, l: usize) -> (DevPtr, DevPtr) {
        self.layer_kv.get(l).copied().unwrap_or((self.swa_k, self.swa_v))
    }

    /// Uploads one MoE layer (layers in order 1, 2, ...).
    pub fn upload_layer(&mut self, h: &HostMoeLayer) -> Result<()> {
        if h.layer != self.layers.len() + 1 || h.experts.len() != LOCAL_EXPERTS {
            return Err(err(format!("layer {} uploaded out of order or without its 32 experts", h.layer)));
        }
        let dev = &mut self.l0.dev;
        let input_ln = upload_bf16(dev, &h.input_ln)?;
        let post_ln = upload_bf16(dev, &h.post_ln)?;
        let qkv = upload_linear(dev, &h.qkv)?;
        let o_proj = upload_weight(dev, &h.o_proj)?;
        let sink = match &h.sink {
            Some(s) => Some(upload_bf16(dev, s)?),
            None => None,
        };
        let gate = upload_weight(dev, &h.gate)?;
        let bias = dev.alloc(h.bias.len())?;
        dev.upload(bias, &h.bias)?;
        let mut stacked = |get: &dyn Fn(&Mxfp4Expert) -> &Vec<u8>| -> Result<DevPtr> {
            let each = get(&h.experts[0]).len();
            let p = dev.alloc_weight(each * LOCAL_EXPERTS)?;
            for (i, x) in h.experts.iter().enumerate() {
                let b = get(x);
                if b.len() != each {
                    return Err(err("experts of one layer differ in size"));
                }
                dev.upload(p + (i * each) as u64, b)?;
            }
            Ok(p)
        };
        let w13 = stacked(&|x| &x.w13)?;
        let w13_scale = stacked(&|x| &x.w13_scale)?;
        let w2 = stacked(&|x| &x.w2)?;
        let w2_scale = stacked(&|x| &x.w2_scale)?;
        self.layers.push(MoeLayer {
            shape: AttnShape::of_layer(h.layer),
            input_ln,
            post_ln,
            qkv,
            o_proj,
            sink,
            gate,
            bias,
            w13,
            w13_scale,
            w2,
            w2_scale,
        });
        Ok(())
    }

    /// Uploads `model.norm` and the LM head (after the last layer).
    pub fn upload_head(&mut self, ck: &Checkpoint) -> Result<()> {
        if self.layers.len() != self.cfg.last_layer {
            return Err(err("the head is uploaded after the last layer"));
        }
        let norm = ck.bf16("model.norm.weight", &[HIDDEN as u64])?;
        self.final_ln = upload_bf16(&mut self.l0.dev, &norm)?;
        let head = ck.bytes("lm_head.weight", Dtype::BF16, &[VOCAB as u64, HIDDEN as u64])?;
        self.lm_head = upload_weight(&mut self.l0.dev, &head)?;
        Ok(())
    }

    fn dump(&mut self, sink: &mut dyn FnMut(&str, &str, DumpData) -> Result<()>, site: &str, slot: &str, x: &DeviceAct) -> Result<()> {
        let (v, r, c) = self.l0.to_host(x)?;
        sink(site, slot, DumpData::Bf16(v, r, c))
    }

    /// The sliding-window attention of the owner: RoPE (theta 1e4 table), `v * 0.707`, the SWA KV store,
    /// `q.contiguous()`, FA4 window (128, 0) with the sink; returns `[rows, 64 * 128]`.
    fn swa_attention(&mut self, qkv: &DeviceAct, positions: &[i64], l: usize, notes: &mut Vec<Value>) -> Result<DeviceAct> {
        let shape = self.layers[l - 1].shape;
        let sink = self.layers[l - 1].sink.ok_or_else(|| err("a sliding-window layer without its sink"))?;
        let t = qkv.rows;
        let kv_heads = shape.kv_heads;
        let pitch = shape.qkv_rows();
        if positions.len() != t || qkv.cols != pitch {
            return Err(err("qkv rows, columns and positions disagree"));
        }
        if positions.iter().any(|&p| p < 0 || p as usize >= self.swa_rope_rows) {
            return Err(err("a position is outside the sliding-window RoPE table"));
        }
        let plan = plan_sliding_window(1, t as i64, self.cfg.swa_pool_pages as i64)
            .ok_or_else(|| err(format!("no sliding-window FA4 object bound for {t} rows")))?;
        let b = &mut self.l0;
        let pos = b.upload_i64(positions)?;
        b.call("rope", Entry::Rope, rope_args(pos, qkv.ptr, t, kv_heads, self.swa_rope, self.swa_rope_rows))?;
        let v_off = ((Q_HEADS * QK_DIM + kv_heads * QK_DIM) * 2) as u64;
        let v = b.act(t, kv_heads * V_DIM)?;
        b.launches.push(super::backend::Launch { op: "v_scale", detail: "mimo26f_v_scale".into() });
        b.dev.v_scale(qkv.ptr + v_off, pitch, v.ptr, t, kv_heads * V_DIM)?;
        let (slots, seq, pages) = super::backend::extend_kv(positions)?;
        if pages + 1 > self.cfg.swa_pool_pages {
            return Err(err("the request does not fit the sliding-window pool"));
        }
        let idx = b.upload_i64(&slots)?;
        let pool_slots = self.cfg.swa_pool_pages * PAGE;
        let (swa_k, swa_v) = self.swa_pool(l);
        let b = &mut self.l0;
        b.call("kv_store", Entry::KvStoreSwa, kv_store_args(qkv.ptr, t, kv_heads, v.ptr, swa_k, swa_v, pool_slots, idx))?;
        let q = b.act(t, Q_HEADS * QK_DIM)?;
        b.dev.copy_2d(q.ptr, Q_HEADS * QK_DIM * 2, qkv.ptr, pitch * 2, Q_HEADS * QK_DIM * 2, t)?;
        b.launches.push(super::backend::Launch { op: "q_contiguous", detail: "copy".into() });
        let cu = b.upload_i32(&[0, t as i32])?;
        let seqused = b.upload_i32(&[seq])?;
        let table: Vec<i32> = (1..=pages as i32).collect();
        let page_table = b.upload_i32(&table)?;
        let out = b.act(t, Q_HEADS * V_DIM)?;
        let lse = b.dev.alloc(Q_HEADS * t * 4)?;
        let call = Fa4Call {
            batch: 1,
            q: q.ptr,
            k_cache: swa_k,
            v_cache: swa_v,
            pool_pages: self.cfg.swa_pool_pages,
            kv_heads,
            rows: t,
            cu_seqlens_q: cu,
            seqused_k: seqused,
            page_table,
            page_table_width: pages,
            out: out.ptr,
            lse,
            splits: 1,
            window: Some(b.cfg.swa_window()),
            sink: Some(sink),
        };
        b.call("attention", Entry::Fa4Fwd(plan.fwd), super::backend::fa4_fwd_args(&call))?;
        if l == 1 {
            notes.push(json!({"swa_fa4": plan.fwd.file(), "q_stage": plan.q_stage, "tile_n": plan.tile_n}));
        }
        Ok(out)
    }

    /// The MoE part of layer `l` on every rank: gather, gate, router, MXFP8, fused MoE, combine. `x` is the
    /// rank's own normed rows (None on a rank with no rows); returns the combined rows of a rank with rows and
    /// the routed part's tensors.
    pub(super) fn moe(&mut self, l: usize, x: Option<&DeviceAct>, sizes: &[usize; WORLD], notes: &mut Vec<Value>) -> Result<(Option<DeviceAct>, MoeTrace)> {
        let me = self.cfg.rank;
        let n: usize = sizes.iter().sum();
        let offset: usize = sizes[..me].iter().sum();
        let lw = &self.layers[l - 1];
        let (gate_w, bias, w13, w13_scale, w2, w2_scale) = (lw.gate, lw.bias, lw.w13, lw.w13_scale, lw.w2, lw.w2_scale);
        let gate_path = self.cfg.arms.get("gate", n)?;
        let tactic = moe_tactic(n)?;
        let b = &mut self.l0;
        // DP gather: SUM_LEN rows of zeros, the owner's rows at its offset, the custom all-reduce.
        let gathered = b.dev.alloc(n * HIDDEN * 2)?;
        b.dev.memset_zero(gathered, n * HIDDEN * 2)?;
        if let Some(x) = x {
            if x.rows != sizes[me] || x.cols != HIDDEN {
                return Err(err("the owner's rows disagree with the forward's sizes"));
            }
            b.dev.copy_2d(gathered + (offset * HIDDEN * 2) as u64, HIDDEN * 2, x.ptr, HIDDEN * 2, HIDDEN * 2, x.rows)?;
        }
        // Up to the custom all-reduce's 16 MiB its kernel writes a new tensor; above it the competitor's
        // `tensor_model_parallel_all_reduce` falls back to torch.distributed's NCCL all-reduce, in place.
        let hidden = match super::backend::custom_all_reduce_algo(n * HIDDEN * 2) {
            Some(algo) => {
                let hidden = b.dev.alloc(n * HIDDEN * 2)?;
                b.launches.push(super::backend::Launch { op: "dp_gather", detail: format!("custom all-reduce {algo} {} bytes", n * HIDDEN * 2) });
                b.dev.all_reduce(gathered, hidden, n * HIDDEN)?;
                hidden
            }
            None => {
                b.launches.push(super::backend::Launch { op: "dp_gather", detail: format!("nccl all-reduce in place {} bytes", n * HIDDEN * 2) });
                b.dev.nccl_all_reduce(gathered, n * HIDDEN)?;
                gathered
            }
        };
        // Router: gate logits fp32, then the Triton top-8.
        let scores = b.blas_linear("gate", hidden, n, HIDDEN, gate_w, ROUTED_EXPERTS, gate_path, BlasOut::F32)?;
        let weights = b.dev.alloc(n * TOP_K * 4)?;
        let ids = b.dev.alloc(n * TOP_K * 4)?;
        let packed = b.dev.alloc(n * TOP_K * 4)?;
        b.launches.push(super::backend::Launch { op: "router", detail: "triton _router_triton_kernel".into() });
        b.dev.router_topk(&RouterLaunch { scores, bias, weights, ids, packed, m: n })?;
        // MXFP8 activations.
        let q = b.dev.alloc(n * HIDDEN)?;
        let sf = b.dev.alloc(n * HIDDEN / 32)?;
        let (variant, args) = mxfp8_args(&TensorArg::contiguous(hidden, Dt::Bf16, &[n as i64, HIDDEN as i64]), q, sf);
        b.call("mxfp8_quant", Entry::Mxfp8Quant(variant), args)?;
        // Fused MoE over this rank's experts.
        let out = b.dev.alloc(n * HIDDEN * 2)?;
        let call = moe_call(n, me, [ids, weights, q, sf, w13, w13_scale, w2, w2_scale], self.ones, out)?;
        b.call("fused_moe", Entry::FusedMoe, fused_moe_args(&call))?;
        // EP combine.
        let recv = ep_combine(&mut b.dev, &mut b.launches, self.combine, out, sizes, me, self.idle_recv)?;
        if l == 1 {
            notes.push(json!({"rows": n, "gate": gate_path.name(), "moe_tactic": tactic, "mxfp8": format!("{variant:?}"),
                              "all_reduce": super::backend::custom_all_reduce_algo(n * HIDDEN * 2)}));
        }
        let trace = MoeTrace { gathered: hidden, scores, ids, weights, q, sf, out, m: n };
        Ok(((sizes[me] > 0).then_some(DeviceAct { ptr: recv, rows: sizes[me], cols: HIDDEN }), trace))
    }

    /// One forward of request `r` on this rank. The owner hands every dump site to `sink`; the others run the
    /// MoE layers only. Returns the rank's notes for the report.
    pub fn forward(&mut self, r: &S2Request, sink: &mut dyn FnMut(&str, &str, DumpData) -> Result<()>) -> Result<Value> {
        if self.layers.len() != self.cfg.last_layer || self.lm_head == 0 {
            return Err(err("weights not loaded"));
        }
        let n = r.ids.len();
        let mut sizes = [0usize; WORLD];
        sizes[r.owner] = n;
        let owner = r.owner == self.cfg.rank;
        let mut notes = Vec::new();
        let oproj = self.cfg.arms.get("o_proj", n)?;
        let mut state = None;
        if owner {
            self.l0.cfg.oproj = oproj;
            let mut site_sink = |(site, slot, v, rows, cols): crate::mimo::layer0::Site| sink(site, slot, DumpData::Bf16(v, rows, cols));
            state = Some(forward_layer0(&mut self.l0, r.ids, r.positions, &mut site_sink)?);
            let plan = self.l0.attention_plan(n);
            notes.push(json!({"o_proj": oproj.name(), "ga_fa4": plan.fwd.file(), "ga_splits": plan.splits}));
        }
        for l in 1..=self.cfg.last_layer {
            let mut moe_in = None;
            if let Some((x, residual)) = state.take() {
                if l >= 2 {
                    self.dump(sink, &format!("attn_in.{l}"), "x", &x)?;
                    self.dump(sink, &format!("attn_in.{l}"), "residual", &residual)?;
                }
                let lw = &self.layers[l - 1];
                let (shape, input_ln, post_ln, qkv_w, o_w) = (lw.shape, lw.input_ln, lw.post_ln, lw.qkv, lw.o_proj);
                self.l0.fused_add_rmsnorm_on(&x, &residual, input_ln)?;
                let qkv = self.l0.fp8_linear_on(&x, qkv_w)?;
                let attn = if shape.window_keys.is_some() {
                    self.swa_attention(&qkv, r.positions, l, &mut notes)?
                } else if let Some(&(k, v)) = self.layer_kv.get(l) {
                    let saved = (self.l0.k_cache, self.l0.v_cache);
                    (self.l0.k_cache, self.l0.v_cache) = (k, v);
                    let a = self.l0.attention(&qkv, r.positions, &shape);
                    (self.l0.k_cache, self.l0.v_cache) = saved;
                    a?
                } else {
                    self.l0.attention(&qkv, r.positions, &shape)?
                };
                let o = self.l0.oproj_on(&attn, o_w, oproj)?;
                self.dump(sink, &format!("ffn_in.{l}"), "x", &o)?;
                self.dump(sink, &format!("ffn_in.{l}"), "residual", &residual)?;
                self.l0.fused_add_rmsnorm_on(&o, &residual, post_ln)?;
                moe_in = Some((o, residual));
            }
            let (combined, _) = self.moe(l, moe_in.as_ref().map(|(o, _)| o), &sizes, &mut notes)?;
            if let Some((_, residual)) = moe_in {
                state = Some((combined.ok_or_else(|| err("the owner received no combined rows"))?, residual));
            }
        }
        if let Some((x, residual)) = state {
            self.dump(sink, "final", "x", &x)?;
            self.dump(sink, "final", "residual", &residual)?;
            self.l0.fused_add_rmsnorm_on(&x, &residual, self.final_ln)?;
            self.dump(sink, "final", "out", &x)?;
            let head = self.cfg.arms.get("lm_head", 1)?;
            let last = x.ptr + ((n - 1) * HIDDEN * 2) as u64;
            let logits = self.l0.blas_linear("lm_head", last, 1, HIDDEN, self.lm_head, VOCAB, head, BlasOut::Bf16)?;
            self.last_logits = logits;
            if !self.l0.sites_off {
                let mut bytes = vec![0u8; VOCAB * 2];
                self.l0.dev.download(logits, &mut bytes)?;
                let f: Vec<f32> = bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                sink("logits", "next", DumpData::F32(f))?;
            }
            notes.push(json!({"lm_head": head.name()}));
        }
        let launches = self.l0.launches.len();
        self.l0.launches.clear();
        let blas: Vec<Value> = self
            .l0
            .blas
            .drain(..)
            .filter(|x| x.algo_id != 0 || x.tile_id != 0)
            .map(|x| json!([x.algo_id, x.tile_id, x.splitk, x.stages_id, x.workspace_needed]))
            .collect();
        Ok(json!({"rid": r.rid, "owner": r.owner, "rows": n, "launches": launches, "lt_reports": blas.len(), "notes": notes}))
    }
}

/// The bytes of an fp32 vector (dump helper).
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The bytes of bf16 bits (dump helper).
pub fn bf16_dump_bytes(v: &[u16]) -> Vec<u8> {
    bf16_bytes(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tactics_cover_every_chunk_size() {
        for m in 1..=2048 {
            assert!(moe_tactic(m).is_ok(), "{m}");
        }
        assert_eq!(moe_tactic(2048).unwrap(), [-1, -1]);
        assert_eq!(moe_tactic(1024).unwrap(), [256, 0]);
        assert_eq!((moe_tactic(8193).unwrap(), moe_tactic(16384).unwrap()), ([-1, -1], [-1, -1]));
        assert!(moe_tactic(0).is_err() && moe_tactic(16385).is_err());
    }

    #[test]
    fn tactics_cover_the_s2_row_counts() {
        for (n, t) in [(67, [32, 575]), (72, [32, 575]), (224, [128, 24]), (291, [128, 17]), (389, [128, 17]), (395, [128, 17]), (650, [128, 26]), (750, [128, 26])] {
            assert_eq!(moe_tactic(n).unwrap(), t, "{n}");
        }
        assert_eq!(moe_tactic(8).unwrap(), [8, 50]);
        assert_eq!((moe_tactic(64).unwrap(), moe_tactic(4).unwrap(), moe_tactic(9).unwrap()), ([32, 455], [8, 1241], [16, 377]));
    }

    #[test]
    fn the_described_moe_call_is_the_engine_call() {
        // Routing input mode 2 (FlashInfer RoutingInputMode.UnpackedPrecomputed); 3 matches no case of the
        // launcher's switch and made every slot read as expert 0 with bf16-reinterpreted fp32 weights.
        let d = describe_moe_call(67, 3).unwrap();
        let args = d["args"].as_array().unwrap();
        assert_eq!(args.len(), 43);
        assert_eq!(args[0], json!({"kind": "int", "value": 2}));
        assert_eq!(args[2], json!({"kind": "tensor", "dtype": "int32", "shape": [67, 8]}));
        assert_eq!(args[3], json!({"kind": "tensor", "dtype": "float32", "shape": [67, 8]}));
        assert_eq!(args[27], json!({"kind": "int", "value": 96}));
        assert_eq!(args[35], json!({"kind": "int_array", "value": [32, 575]}));
        assert!(describe_moe_call(67, 8).is_err() && describe_moe_call(16385, 0).is_err());
    }

    #[test]
    fn arms_parse_and_report_what_is_missing() {
        let a = Arms::parse(&json!({"o_proj": {"67": "gemmex", "72": "lt"}, "gate": {"67": "lt"}, "lm_head": {"1": "gemmex"}})).unwrap();
        assert_eq!(a.get("o_proj", 72).unwrap(), BlasPath::Lt);
        assert_eq!(a.missing(&[67, 72]), vec!["gate@72".to_string()]);
        assert!(Arms::parse(&json!({"o_proj": {"67": "cutlass"}})).is_err());
        assert!(Arms::parse(&json!({"qkv": {"67": "lt"}})).is_err());
        assert_eq!(Arms::parse(&a.to_json()).unwrap(), a);
    }

    /// Rank `rank`'s partial MoE outputs over `rows` rows: values of magnitudes 1/64 to 1024 apart by rank, so
    /// that the order of a sum shows in its bits.
    fn partial(rank: usize, rows: usize) -> Vec<u16> {
        let scale = [1.0f32, 1024.0, 1.0 / 64.0, 3.0][rank % 4];
        (0..rows * HIDDEN).map(|i| crate::mimo::num::f32_to_bf16((((i * 7 + rank * 13) % 23) as f32 - 11.0) * scale / 8.0)).collect()
    }

    /// The EP combine of `sizes` rows on eight fake ranks joined by a rendezvous, each rank contributing its
    /// [`partial`]: each rank's own rows and the calls noted.
    fn combine_on_fake_ranks(tag: &str, how: Combine, sizes: [usize; WORLD]) -> Vec<(Vec<u16>, Vec<String>)> {
        use super::super::fake::FakeDevice;
        use super::super::rdv::Rendezvous;
        let base = std::env::var_os("TMPDIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("mimo26f-combine-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let n: usize = sizes.iter().sum();
        let got = std::thread::scope(|s| {
            let ranks: Vec<_> = (0..WORLD)
                .map(|r| {
                    let dir = dir.clone();
                    s.spawn(move || {
                        let rdv = Rendezvous::new(&dir, r, WORLD, std::time::Duration::from_secs(120)).unwrap();
                        let mut dev = FakeDevice::new();
                        dev.comm_init(&rdv).unwrap();
                        let out = dev.alloc(n * HIDDEN * 2).unwrap();
                        dev.upload(out, &bf16_bytes(&partial(r, n))).unwrap();
                        let idle = dev.alloc(256).unwrap();
                        let mut launches = Vec::new();
                        let recv = ep_combine(&mut dev, &mut launches, how, out, &sizes, r, idle).unwrap();
                        let own: Vec<u16> = if sizes[r] > 0 {
                            dev.read(recv, sizes[r] * HIDDEN * 2).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
                        } else {
                            assert_eq!(recv, idle);
                            Vec::new()
                        };
                        rdv.barrier("done").unwrap();
                        (own, launches.iter().map(|l| l.detail.clone()).collect::<Vec<_>>())
                    })
                })
                .collect();
            ranks.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        let _ = std::fs::remove_dir_all(&dir);
        got
    }

    /// The default combine: NCCL's grouped reduce-scatter, each owner's rows summed toward the owner (the fake
    /// device's stand-in chain).
    #[test]
    fn the_reduce_scatter_combine_sums_each_owner_s_rows_toward_it() {
        let sizes = [5, 0, 9, 3, 0, 7, 4, 6];
        let n: usize = sizes.iter().sum();
        let all: Vec<Vec<u16>> = (0..WORLD).map(|k| partial(k, n)).collect();
        let mut offset = 0;
        for (r, (own, notes)) in combine_on_fake_ranks("rs", Combine::ReduceScatter, sizes).iter().enumerate() {
            let parts: Vec<Vec<u16>> = all.iter().map(|p| p[offset * HIDDEN..(offset + sizes[r]) * HIDDEN].to_vec()).collect();
            if sizes[r] > 0 {
                assert_eq!(*own, super::super::fake::ring_reduce_host(&parts, r), "rank {r}");
            }
            assert_eq!(*notes, [format!("nccl reduce_scatterv {sizes:?}")]);
            offset += sizes[r];
        }
    }

    /// The all-reduce combine: the DP gather's all-reduce for the size (1shot or 2shot push, NCCL's in place
    /// above 16 MiB), then each rank's own rows of the sum.
    #[test]
    fn the_all_reduce_combine_gives_each_rank_its_rows_of_the_sum() {
        use super::super::fake::{one_shot_push_host, ring_reduce_host, two_shot_push_host};
        let cases: [(&str, [usize; WORLD], &str); 3] = [
            ("ar1", [1, 2, 0, 3, 1, 0, 2, 1], "custom all-reduce 1shot_push"),
            ("ar2", [5, 0, 9, 3, 0, 7, 4, 6], "custom all-reduce 2shot_push"),
            ("arn", [0, 0, 0, 2049, 0, 0, 0, 0], "nccl all-reduce in place"),
        ];
        for (tag, sizes, call) in cases {
            let n: usize = sizes.iter().sum();
            let all: Vec<Vec<u16>> = (0..WORLD).map(|k| partial(k, n)).collect();
            let sum = match tag {
                "ar1" => one_shot_push_host(&all),
                "ar2" => two_shot_push_host(&all),
                _ => ring_reduce_host(&all, 0),
            };
            let mut offset = 0;
            for (r, (own, notes)) in combine_on_fake_ranks(tag, Combine::AllReduce, sizes).iter().enumerate() {
                let mut want = vec![format!("{call} {} bytes", n * HIDDEN * 2)];
                if sizes[r] > 0 {
                    assert!(own[..] == sum[offset * HIDDEN..(offset + sizes[r]) * HIDDEN], "{tag} rank {r}");
                    want.push(format!("own rows {offset}..{}", offset + sizes[r]));
                }
                assert_eq!(*notes, want, "{tag} rank {r}");
                offset += sizes[r];
            }
        }
    }

    /// One request's rows on one rank, as the cross-rank probe serves them: with the all-reduce combine every
    /// owner gets the same bits; the reduce-scatter's chain ends at the owner, so its sum moves with the owner.
    #[test]
    fn with_the_all_reduce_combine_a_request_s_sum_does_not_depend_on_its_rank() {
        let alone = |o: usize| {
            let mut s = [0; WORLD];
            s[o] = 40;
            s
        };
        let own = |how: Combine, o: usize| combine_on_fake_ranks(&format!("{}-{o}", how.name()), how, alone(o)).swap_remove(o).0;
        let ar: Vec<Vec<u16>> = [0, 3, 7].iter().map(|&o| own(Combine::AllReduce, o)).collect();
        assert!(ar[1] == ar[0] && ar[2] == ar[0]);
        let rs: Vec<Vec<u16>> = [0, 3, 7].iter().map(|&o| own(Combine::ReduceScatter, o)).collect();
        assert!(rs[1] != rs[0] && rs[2] != rs[0], "the stand-in chain's order moves with the owner");
    }
}
