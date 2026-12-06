//! Qualification graph assembled from explicit checkpoint roles and primitives.
//! This checks wiring; independent constructive mathematics remains a separate gate.
use ig_engine::*;
use ig_kernels::{pro_sparse_ops::ProSparseGeometry, DeviceBuf};
use serde_json::{json, Value};
use std::{collections::BTreeSet, sync::Arc};
type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn bytes(x: &DeviceBuf) -> R<Vec<u8>> {
    let mut b = vec![0; x.bytes()];
    x.read(0, &mut b)?;
    Ok(b)
}
pub fn exact(name: &str, got: &[u8], expected: &[u8]) -> R<()> {
    if got != expected {
        let first = got.iter().zip(expected).position(|(a, b)| a != b);
        return Err(format!(
            "stage witness {name}: byte mismatch at {first:?}, extents {}/{}",
            got.len(),
            expected.len()
        )
        .into());
    }
    Ok(())
}
fn bf(b: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16)
}
fn fp(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}
pub fn rne(x: f32) -> [u8; 2] {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes()
}
pub fn hc_cpu(
    m: usize,
    h: usize,
    branch: &[u8],
    residual: &[u8],
    post: &[u8],
    comb: &[u8],
) -> R<Vec<u8>> {
    if branch.len() != m * h * 2
        || residual.len() != m * 4 * h * 2
        || post.len() != m * 4 * 4
        || comb.len() != m * 16 * 4
    {
        return Err("CPU HC witness extent mismatch".into());
    }
    let mut out = vec![0; residual.len()];
    for t in 0..m {
        for to in 0..4 {
            for c in 0..h {
                let mut a = bf(branch, t * h + c) * fp(post, t * 4 + to);
                for from in 0..4 {
                    a = bf(residual, (t * 4 + from) * h + c)
                        .mul_add(fp(comb, t * 16 + from * 4 + to), a);
                }
                out[((t * 4 + to) * h + c) * 2..((t * 4 + to) * h + c + 1) * 2]
                    .copy_from_slice(&rne(a));
            }
        }
    }
    Ok(out)
}
fn causal_pages(actual: &[i32], expected: &[i32]) -> R<()> {
    if actual != expected {
        return Err("noncausal stage page witness".into());
    }
    Ok(())
}
struct Graph<'a> {
    stages: &'a [ProBlockStage],
    seen: BTreeSet<String>,
}
impl Graph<'_> {
    fn check(&mut self, name: &str, rows: usize, cols: usize, dtype: &str, b: &[u8]) -> R<()> {
        let matches: Vec<_> = self.stages.iter().filter(|s| s.name == name).collect();
        if matches.len() != 1 || !self.seen.insert(name.into()) {
            return Err(format!("missing/duplicate stage {name}").into());
        }
        let s = matches[0];
        if (s.rows, s.cols, s.dtype) != (rows, cols, dtype) {
            return Err(format!("stage {name} metadata mismatch").into());
        }
        exact(name, &s.bytes, b)
    }
    fn activation(&mut self, name: &str, x: &ProBf16Activation) -> R<()> {
        self.check(name, x.rows, x.cols, "BF16", &x.read_bytes()?)
    }
}
#[allow(clippy::too_many_arguments)]
pub fn attention(
    source: Arc<ProCheckpoint>,
    context: &ProDeepGemmContext,
    rank: ProRank,
    layer: usize,
    input: &ProBf16Activation,
    frequency: &[u8],
    actual: &ProPrefixAttentionOutput,
    device: i32,
    reserve: u64,
) -> R<Value> {
    let m = input.rows;
    let ratio = source.config.compress_ratios[layer] as usize;
    let mut graph = Graph {
        stages: &actual.stages,
        seen: BTreeSet::new(),
    };
    graph.activation("residual_input", input)?;
    let hc = ProHcContext::load(
        Arc::clone(&source),
        rank,
        ProHcRole::Attention(layer),
        device,
        reserve,
    )?;
    let pre = hc.pre(input)?;
    graph.activation("hc_attn_pre", &pre.activation)?;
    let post = bytes(pre.gates.post_buffer())?;
    let comb = bytes(pre.gates.comb_buffer())?;
    graph.check("hc_attn_post_mix", m, 4, "F32", &post)?;
    graph.check("hc_attn_comb_mix", m, 16, "F32", &comb)?;
    let norm = |suffix: &str, x: &ProBf16Activation| -> R<ProBf16Activation> {
        Ok(ProRmsNorm::load(
            Arc::clone(&source),
            rank,
            &format!("layers.{layer}.{suffix}"),
            device,
            reserve,
        )?
        .apply_bf16(x)?)
    };
    let dense = |suffix: &str, x: &ProBf16Activation| -> R<ProBf16Activation> {
        Ok(context
            .load_fp8(Arc::clone(&source), &format!("layers.{layer}.{suffix}"))?
            .apply(context, &x.quantize_fp8(1, m)?)?)
    };
    let hidden = norm("attn_norm.weight", &pre.activation)?;
    graph.activation("attn_norm", &hidden)?;
    let qa = dense("attn.wq_a.weight", &hidden)?;
    graph.activation("q_a", &qa)?;
    let qr = norm("attn.q_norm.weight", &qa)?;
    graph.activation("q_norm", &qr)?;
    let qb = dense("attn.wq_b.weight", &qr)?;
    graph.activation("q_b", &qb)?;
    let qn = ProQueryNorm::new(Arc::clone(&source), device, reserve)?.apply(&qb)?;
    graph.activation("query_norm", &qn)?;
    let prep = ProPreparationContext::new(Arc::clone(&source), device, reserve)?;
    let positions: Vec<_> = (0..m as u32).collect();
    let rotary = prep.rotary_rows(&positions, frequency)?;
    let q = prep.rope(&qn, &rotary, ProRopeRole::Query)?;
    graph.activation("query_rope", &q)?;
    let kv = dense("attn.wkv.weight", &hidden)?;
    graph.activation("wkv", &kv)?;
    let kv = norm("attn.kv_norm.weight", &kv)?;
    graph.activation("kv_norm", &kv)?;
    let kv = prep.rope(&kv, &rotary, ProRopeRole::Kv)?;
    graph.activation("kv_rope", &kv)?;
    let kv = prep.qat_kv(&kv)?.into_activation();
    graph.activation("kv_qat", &kv)?;
    let mut compress = |role: ProCompressRole| -> R<Option<ProBf16Activation>> {
        let mut op =
            ProCompressor::load(Arc::clone(&source), rank, layer, role, 128, device, reserve)?;
        let batch = op.advance(&hidden, 0)?;
        let Some(batch) = batch else { return Ok(None) };
        let starts = batch.window_starts();
        let coefficients: Vec<_> = starts
            .iter()
            .flat_map(|&s| {
                frequency[s as usize * 256..(s as usize + 1) * 256]
                    .iter()
                    .copied()
            })
            .collect();
        let rot = prep.rotary_rows(starts, &coefficients)?;
        let value = op.normalize(&batch)?;
        let index = role == ProCompressRole::Indexer;
        graph.activation(
            if index {
                "index_k_norm"
            } else {
                "compress_norm"
            },
            &value,
        )?;
        let value = prep.rope(
            &value,
            &rot,
            if index {
                ProRopeRole::IndexKv
            } else {
                ProRopeRole::Kv
            },
        )?;
        graph.activation(
            if index {
                "index_k_rope"
            } else {
                "compress_rope"
            },
            &value,
        )?;
        if index {
            let value = prep.hadamard(&value, ProIndexPrepRole::Key)?;
            graph.activation("index_k_hadamard", &value)?;
            let value = prep
                .qat_index(&value, ProIndexPrepRole::Key)?
                .into_activation();
            graph.activation("index_k_qat", &value)?;
            Ok(Some(value))
        } else {
            let value = prep.qat_kv(&value)?.into_activation();
            graph.activation("compress_qat", &value)?;
            Ok(Some(value))
        }
    };
    let compressed = compress(ProCompressRole::Attention)?;
    // Finish the compressor closure before borrowing the graph for index stages.
    let ik = if ratio == 4 {
        compress(ProCompressRole::Indexer)?
    } else {
        None
    };
    let mut selection = None;
    if ratio == 4 {
        let iq = dense("attn.indexer.wq_b.weight", &qr)?;
        graph.activation("index_q", &iq)?;
        let iq = prep.rope(&iq, &rotary, ProRopeRole::IndexQuery)?;
        graph.activation("index_q_rope", &iq)?;
        let iq = prep.hadamard(&iq, ProIndexPrepRole::Query)?;
        graph.activation("index_q_hadamard", &iq)?;
        let iq = prep
            .qat_index(&iq, ProIndexPrepRole::Query)?
            .into_activation();
        graph.activation("index_q_qat", &iq)?;
        let index = ProIndexScorer::load(Arc::clone(&source), rank, layer, device, reserve)?;
        let mut padded = vec![0; 128 * 128 * 2];
        if let Some(x) = &ik {
            let b = x.read_bytes()?;
            padded[..b.len()].copy_from_slice(&b);
        }
        let keys = index.keys(ProBf16Activation::upload(
            &padded, 128, 128, device, reserve,
        )?)?;
        let weights = index.head_weights(&hidden)?;
        graph.activation("index_weights", weights.activation())?;
        let meta = index.metadata(&positions, (m / ratio) as u32, 128, 0)?;
        let scores = index.score(&iq, &keys, &weights, &meta)?;
        graph.check("index_scores", m, 128, "F32", &scores.read_bytes()?)?;
        let ids = scores
            .select()?
            .read_bytes()?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if actual.index_ids.as_ref() != Some(&ids) {
            return Err("index selection witness mismatch".into());
        }
        selection = Some(ids);
    } else if actual.index_ids.is_some() {
        return Err("ratio128 unexpectedly has index IDs".into());
    }
    // Build causal rows without using the producer's prefix_tables function.
    let width = if m / ratio > 0 { 256 } else { 128 };
    let mut pages = vec![-1; m * width];
    for t in 0..m {
        for j in 0..=t {
            pages[t * width + j] = j as i32;
        }
        let live = (t + 1) / ratio;
        let selected = if let Some(ids) = &selection {
            ids[t * 128..(t + 1) * 128]
                .iter()
                .copied()
                .filter(|&id| id >= 0)
                .collect::<Vec<_>>()
        } else {
            (0..live as i32).collect()
        };
        let mut sorted = selected.clone();
        sorted.sort_unstable();
        if sorted != (0..live as i32).collect::<Vec<_>>() {
            return Err("noncausal or incomplete index witness".into());
        }
        pages[t * width + 128..t * width + 128 + live].copy_from_slice(&selected);
    }
    causal_pages(&actual.pages, &pages)?;
    if pages != actual.pages || width != actual.width || actual.compressed_rows != m / ratio {
        return Err("causal page witness mismatch".into());
    }
    let sparse = ProSparseAttention::load(Arc::clone(&source), rank, layer, device, reserve)?;
    let swa = sparse.pool(&kv, ProSparsePoolRole::Swa)?;
    let cp = if let Some(x) = &compressed {
        sparse.pool(x, ProSparsePoolRole::Dense)?
    } else {
        sparse.empty_dense_pool()?
    };
    let seq: Vec<_> = (1..=m as i32).collect();
    let cum: Vec<_> = (0..=m as i32).collect();
    let lengths: Vec<_> = (1..=m).map(|n| (128 + n / ratio) as i32).collect();
    let tables = sparse.tables(
        ProSparseGeometry {
            m: m as u32,
            width: width as u32,
            swa_rows: m as u32,
            dense_rows: (m / ratio) as u32,
        },
        &pages,
        &seq,
        &cum,
        &lengths,
    )?;
    let attended = sparse.apply(&q, &swa, &cp, &tables)?;
    graph.activation("attention", attended.activation())?;
    if attended.selected_kernel != actual.selected_kernel {
        return Err("sparse kernel witness mismatch".into());
    }
    let unrot = prep.rope(attended.activation(), &rotary, ProRopeRole::Output)?;
    graph.activation("inverse_rope", &unrot)?;
    let woa = ProWoaBf16::derive(Arc::clone(&source), rank, layer)?;
    let low = ProBf16Matrix::from_woa(&woa, device, reserve)?
        .apply(&unrot)?
        .round_bf16()?;
    graph.activation("wo_a", &low)?;
    let branch = dense("attn.wo_b.weight", &low)?;
    graph.activation("wo_b", &branch)?;
    let out = hc.post(&branch, &pre.gates)?;
    graph.activation("hc_attn_post", &out)?;
    exact(
        "attention CPU ordered FMA",
        &actual.residual.read_bytes()?,
        &hc_cpu(
            m,
            7168,
            &branch.read_bytes()?,
            &input.read_bytes()?,
            &post,
            &comb,
        )?,
    )?;
    if graph.seen.len() != actual.stages.len() {
        return Err("unexpected attention stage".into());
    }
    // The stage-presence controls remain observable for zero inputs as well.
    let mut structural_rejects = 0;
    for missing in ["hc_attn_pre", "attn_norm"] {
        let stages: Vec<_> = actual
            .stages
            .iter()
            .filter(|s| s.name != missing)
            .map(|s| ProBlockStage {
                name: s.name.clone(),
                rows: s.rows,
                cols: s.cols,
                dtype: s.dtype,
                bytes: s.bytes.clone(),
            })
            .collect();
        let mut fault = Graph {
            stages: &stages,
            seen: BTreeSet::new(),
        };
        let expected = actual
            .stages
            .iter()
            .find(|s| s.name == missing)
            .ok_or("fault target absent")?;
        if fault
            .check(
                missing,
                expected.rows,
                expected.cols,
                expected.dtype,
                &expected.bytes,
            )
            .is_ok()
        {
            return Err("missing-stage fault was accepted".into());
        }
        structural_rejects += 1;
    }
    let mut future = pages.clone();
    future[0] = 1;
    if causal_pages(&future, &pages).is_ok() {
        return Err("future in-pool causal fault accepted".into());
    }
    let mut bad_pages = pages.clone();
    bad_pages[0] = m as i32;
    if sparse
        .tables(
            ProSparseGeometry {
                m: m as u32,
                width: width as u32,
                swa_rows: m as u32,
                dense_rows: (m / ratio) as u32,
            },
            &bad_pages,
            &seq,
            &cum,
            &lengths,
        )
        .is_ok()
    {
        return Err("future page fault accepted".into());
    }
    Ok(
        json!({"stages":graph.seen,"exact":true,"cpu_ordered_hc_fma":true,"structural_rejections":structural_rejects,"future_page_rejected":true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage_gate_rejects_missing_dtype_and_value_faults() {
        let stages = vec![ProBlockStage {
            name: "norm".into(),
            rows: 1,
            cols: 1,
            dtype: "BF16",
            bytes: vec![0, 0],
        }];
        for (name, dtype, value) in [
            ("absent", "BF16", vec![0, 0]),
            ("norm", "F32", vec![0, 0]),
            ("norm", "BF16", vec![1, 0]),
        ] {
            let mut g = Graph {
                stages: &stages,
                seen: BTreeSet::new(),
            };
            assert!(g.check(name, 1, 1, dtype, &value).is_err());
        }
        assert!(causal_pages(&[1, -1], &[0, -1]).is_err());
    }
    #[test]
    fn ordered_fma_orientation_and_rne_ties() {
        assert_eq!(rne(f32::from_bits(0x3f808000)), 0x3f80u16.to_le_bytes());
        assert_eq!(rne(f32::from_bits(0x3f818000)), 0x3f82u16.to_le_bytes());
        let b = |x: f32| rne(x).to_vec();
        let residual: [u8; 8] = [b(1.), b(2.), b(3.), b(4.)].concat().try_into().unwrap();
        let post = [1f32; 4]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let comb = (0..16)
            .map(|i| if i % 5 == 0 { 1f32 } else { 0f32 })
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            hc_cpu(1, 1, &b(2.), &residual, &post, &comb).unwrap(),
            [b(3.), b(4.), b(5.), b(6.)].concat()
        );
    }
}
