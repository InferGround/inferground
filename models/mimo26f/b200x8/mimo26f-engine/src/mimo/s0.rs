//! The S0 load check: run the engine's load transforms on the real checkpoint and compare every
//! resulting tensor with the hashes SGLang's own loader produced (`scripts/mimo26f/p2-load-expected-tp1.json`
//! for dense TP 1, `p2-load-expected.json` for the TP 8 cuts of the dense FFN and every other key).
//!
//! Keys: the qkv of layer 0 (full attention), layer 1 (sliding window) and the MTP layer; the dense FFN of
//! layer 0 and the MTP layer at TP 1, and cut the way SGLang's TP 8 loaders shard them; four MXFP4 experts
//! of layer 1 on EP ranks 0 and 1; and the identity loads (embedding and lm_head rows, o_proj, eh_proj,
//! router, sinks). As negative controls the qkv weights are also hashed with true divisions, which must
//! give the recorded `true_division_sha256` values and not the final ones.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};

use super::checkpoint::Checkpoint;
use super::load::{
    load_dense_down, load_dense_gate_up, requant_ue8m0, resolve_qkv, resolve_qkv_true_division, shuffle_expert,
    QkvLayout, Ue8m0Linear,
};
use super::num::sha256_hex;
use crate::weights::safetensors::Dtype;
use crate::{Error, Result};

const HIDDEN: usize = 4096;
const DENSE_INTER: usize = 16_384;
const MOE_INTER: usize = 2048;
const VOCAB: u64 = 152_576;
const TP8: usize = 8;
/// The MTP layer SGLang loads as its draft layer.
const MTP_IDX: usize = 1;

/// One computed key with the expected value it was compared with.
#[derive(Clone, Debug)]
pub struct Row {
    pub key: String,
    pub got: String,
    pub expected: Option<String>,
    /// Which expected table the key came from.
    pub table: &'static str,
}

impl Row {
    pub fn ok(&self) -> bool {
        self.expected.as_deref() == Some(self.got.as_str())
    }
}

/// The comparison result.
#[derive(Debug, Default)]
pub struct Report {
    pub rows: Vec<Row>,
    /// Expected final keys nothing here computed (must be empty).
    pub uncovered: Vec<String>,
}

impl Report {
    pub fn pass(&self) -> bool {
        self.uncovered.is_empty() && !self.rows.is_empty() && self.rows.iter().all(Row::ok)
    }

    pub fn to_json(&self) -> Value {
        let failed: Vec<Value> = self
            .rows
            .iter()
            .filter(|r| !r.ok())
            .map(|r| json!({"key": r.key, "table": r.table, "got": r.got, "expected": r.expected}))
            .collect();
        let mut tables: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for r in &self.rows {
            let e = tables.entry(r.table).or_default();
            e.0 += 1;
            e.1 += usize::from(r.ok());
        }
        json!({
            "format": "mimo26f-s0/1",
            "verdict": if self.pass() { "PASS" } else { "FAIL" },
            "compared": self.rows.len(),
            "matched": self.rows.iter().filter(|r| r.ok()).count(),
            "tables": tables.iter().map(|(k, (n, ok))| (k.to_string(), json!({"compared": n, "matched": ok}))).collect::<serde_json::Map<_, _>>(),
            "uncovered": self.uncovered,
            "failed": failed,
        })
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::new(format!("s0: read {}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::new(format!("s0: parse {}: {e}", path.display())))
}

fn table(v: &Value, name: &str) -> BTreeMap<String, String> {
    v.get(name)
        .and_then(Value::as_object)
        .map(|m| m.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect())
        .unwrap_or_default()
}

/// The hashes of one UE8M0 linear under `tag` (`<tag>.weight`, `.weight_scale_inv.logical`, `.storage`).
fn linear_hashes(tag: &str, l: &Ue8m0Linear) -> Vec<(String, String)> {
    vec![
        (format!("{tag}.weight"), sha256_hex(&l.weight)),
        (format!("{tag}.weight_scale_inv.logical"), sha256_hex(&l.logical_bytes())),
        (format!("{tag}.weight_scale_inv.storage"), sha256_hex(&l.storage_bytes())),
    ]
}

/// (key, sha256) pairs.
pub type Hashes = Vec<(String, String)>;

/// Every key this check computes, in a fixed order, and the negative-control hashes. `progress` gets one
/// line per group.
pub fn compute(ck: &Checkpoint, progress: &mut dyn FnMut(&str)) -> Result<(Hashes, Hashes)> {
    let mut out = Vec::new();
    let mut negative = Vec::new();

    // qkv of the full-attention layer 0, the sliding-window layer 1 and the MTP layer.
    for (tag, prefix, layout) in [
        ("ga_qkv_l0", "model.layers.0.self_attn.qkv_proj".to_string(), QkvLayout::GA),
        ("swa_qkv_l1", "model.layers.1.self_attn.qkv_proj".to_string(), QkvLayout::SWA),
        ("mtp_qkv_idx1", format!("model.mtp.layers.{MTP_IDX}.self_attn.qkv_proj"), QkvLayout::SWA),
    ] {
        let ckpt = ck.fp8(&prefix, layout.rows(), HIDDEN)?;
        out.extend(linear_hashes(&format!("{tag}.final"), &requant_ue8m0(&resolve_qkv(&ckpt, layout))));
        let td = requant_ue8m0(&resolve_qkv_true_division(&ckpt, layout));
        negative.push((format!("{tag}.final.weight"), sha256_hex(&td.weight)));
        progress(tag);
    }

    // Dense FFN at TP 1 and its TP 8 cuts.
    for (tag, prefix, ranks) in [
        ("dense_l0", "model.layers.0.mlp".to_string(), (0..TP8).collect::<Vec<_>>()),
        ("dense_mtp_idx1", format!("model.mtp.layers.{MTP_IDX}.mlp"), vec![0, TP8 - 1]),
    ] {
        let gate = ck.fp8(&format!("{prefix}.gate_proj"), DENSE_INTER, HIDDEN)?;
        let up = ck.fp8(&format!("{prefix}.up_proj"), DENSE_INTER, HIDDEN)?;
        let gate_up = load_dense_gate_up(&gate, &up);
        drop((gate, up));
        let down = load_dense_down(&ck.fp8(&format!("{prefix}.down_proj"), HIDDEN, DENSE_INTER)?);
        out.extend(linear_hashes(&format!("{tag}.tp1.gate_up.final"), &gate_up));
        out.extend(linear_hashes(&format!("{tag}.tp1.down.final"), &down));
        let part = DENSE_INTER / TP8;
        for r in ranks {
            let gu = gate_up.take_rows(&[(r * part, part), (DENSE_INTER + r * part, part)]);
            out.extend(linear_hashes(&format!("{tag}.rank{r}.gate_up.final"), &gu));
            out.extend(linear_hashes(&format!("{tag}.rank{r}.down.final"), &down.take_k(r * part, part)));
        }
        progress(tag);
    }

    // MXFP4 experts of layer 1: global experts 0, 1 on EP rank 0 and 32, 33 on EP rank 1.
    for (rank, e) in [(0, 0), (0, 1), (1, 32), (1, 33)] {
        let p = format!("model.layers.1.mlp.experts.{e}");
        let u8t = |name: &str, shape: [u64; 2]| ck.bytes(&format!("{p}.{name}"), Dtype::U8, &shape);
        let (wk, sk) = ((HIDDEN / 2) as u64, (HIDDEN / 32) as u64);
        let (i, h) = (MOE_INTER as u64, HIDDEN as u64);
        let x = shuffle_expert(
            HIDDEN,
            MOE_INTER,
            &u8t("gate_proj.weight", [i, wk])?,
            &u8t("gate_proj.weight_scale", [i, sk])?,
            &u8t("up_proj.weight", [i, wk])?,
            &u8t("up_proj.weight_scale", [i, sk])?,
            &u8t("down_proj.weight", [h, i / 2])?,
            &u8t("down_proj.weight_scale", [h, i / 32])?,
        );
        let tag = format!("experts.rank{rank}.e{e}.final");
        out.push((format!("{tag}.w13_weight"), sha256_hex(&x.w13)));
        out.push((format!("{tag}.w13_weight_scale_inv"), sha256_hex(&x.w13_scale)));
        out.push((format!("{tag}.w2_weight"), sha256_hex(&x.w2)));
        out.push((format!("{tag}.w2_weight_scale_inv"), sha256_hex(&x.w2_scale)));
    }
    progress("experts");

    // Identity loads.
    out.push(("router_l1.weight".into(), sha256_hex(&ck.bytes("model.layers.1.mlp.gate.weight", Dtype::BF16, &[256, HIDDEN as u64])?)));
    out.push((
        "router_l1.e_score_correction_bias".into(),
        sha256_hex(&ck.bytes("model.layers.1.mlp.gate.e_score_correction_bias", Dtype::F32, &[256])?),
    ));
    out.push(("sink_l1".into(), sha256_hex(&ck.bytes("model.layers.1.self_attn.attention_sink_bias", Dtype::BF16, &[64])?)));
    out.push((
        "sink_mtp_idx1".into(),
        sha256_hex(&ck.bytes(&format!("model.mtp.layers.{MTP_IDX}.self_attn.attention_sink_bias"), Dtype::BF16, &[64])?),
    ));
    for (nm, shape) in [
        ("model.layers.0.self_attn.o_proj.weight".to_string(), [HIDDEN as u64, 8192]),
        (format!("model.mtp.layers.{MTP_IDX}.self_attn.o_proj.weight"), [HIDDEN as u64, 8192]),
        (format!("model.mtp.layers.{MTP_IDX}.eh_proj.weight"), [HIDDEN as u64, 2 * HIDDEN as u64]),
    ] {
        out.push((format!("identity.{nm}"), sha256_hex(&ck.bytes(&nm, Dtype::BF16, &shape)?)));
    }
    for nm in ["model.embed_tokens.weight", "lm_head.weight"] {
        out.push((format!("identity.{nm}.rows_0_256"), sha256_hex(&ck.rows(nm, 0, 256)?)));
        out.push((format!("identity.{nm}.rows_last_256"), sha256_hex(&ck.rows(nm, VOCAB - 256, 256)?)));
    }
    out.push(("identity.lm_head.weight.tp8_rank1_rows_0_256".into(), sha256_hex(&ck.rows("lm_head.weight", VOCAB / 8, 256)?)));
    progress("identity");
    Ok((out, negative))
}

/// Compare the computed keys with both expected files.
pub fn check(ck: &Checkpoint, expected_tp1: &Path, expected_tp8: &Path, progress: &mut dyn FnMut(&str)) -> Result<Report> {
    let tp1 = read_json(expected_tp1)?;
    let tp8 = read_json(expected_tp8)?;
    let tp1_final = table(&tp1, "final_sha256");
    let tp1_rel = table(&tp1, "tp8_relation_sha256");
    let tp1_true = table(&tp1, "true_division_sha256");
    let tp8_final = table(&tp8, "final_sha256");
    let tp8_true = table(&tp8, "true_division_sha256");
    if tp1_final.is_empty() || tp8_final.is_empty() {
        return Err(Error::new("s0: an expected file has no final_sha256 table"));
    }
    let (got, negative) = compute(ck, progress)?;
    let mut report = Report::default();
    let mut covered: std::collections::BTreeSet<(&str, String)> = Default::default();
    for (key, sha) in &got {
        for (name, t) in [("tp1.final", &tp1_final), ("tp1.tp8_relation", &tp1_rel), ("tp8.final", &tp8_final)] {
            if let Some(e) = t.get(key) {
                report.rows.push(Row { key: key.clone(), got: sha.clone(), expected: Some(e.clone()), table: name });
                covered.insert((name, key.clone()));
            }
        }
    }
    // Negative controls: true division must give the recorded true-division hash and differ from final.
    for (key, sha) in &negative {
        for (name, t) in [("tp1.true_division", &tp1_true), ("tp8.true_division", &tp8_true)] {
            if let Some(e) = t.get(key) {
                report.rows.push(Row { key: key.clone(), got: sha.clone(), expected: Some(e.clone()), table: name });
                covered.insert((name, key.clone()));
            }
        }
        if tp1_final.get(key) == Some(sha) {
            report.rows.push(Row {
                key: format!("{key} (true division equals final)"),
                got: sha.clone(),
                expected: None,
                table: "negative_control",
            });
        }
    }
    for (name, t) in [
        ("tp1.final", &tp1_final),
        ("tp1.tp8_relation", &tp1_rel),
        ("tp8.final", &tp8_final),
        ("tp1.true_division", &tp1_true),
        ("tp8.true_division", &tp8_true),
    ] {
        for k in t.keys() {
            if !covered.contains(&(name, k.clone())) {
                report.uncovered.push(format!("{name}:{k}"));
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real-weights check. Runs when `IG_MIMO26F_S0_WEIGHTS` names the checkpoint directory (read only);
    /// the release binary `ig-mimo26f-s0` is the faster way to run the same code.
    #[test]
    #[ignore = "needs the real checkpoint; set IG_MIMO26F_S0_WEIGHTS"]
    fn s0_load_hashes_match_the_competitor() {
        let Some(dir) = std::env::var_os("IG_MIMO26F_S0_WEIGHTS") else { return };
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../scripts/mimo26f");
        let ck = Checkpoint::open(Path::new(&dir)).unwrap();
        let report = check(
            &ck,
            &root.join("p2-load-expected-tp1.json"),
            &root.join("p2-load-expected.json"),
            &mut |s| eprintln!("s0: {s} done"),
        )
        .unwrap();
        assert!(report.pass(), "{}", serde_json::to_string_pretty(&report.to_json()).unwrap());
    }
}
