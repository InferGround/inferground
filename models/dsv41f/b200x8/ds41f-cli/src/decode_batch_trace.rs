//! First-step activation tracing for one chosen row in each EP rank.

use super::{json, layer0, Scratch, Value};
use std::cell::RefCell;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Point {
    layer: usize,
    step: &'static str,
    key: &'static str,
    sha256: Option<String>,
}

#[derive(Default)]
pub(super) struct Trace(Vec<Point>);

thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(super) fn enabled() -> bool {
    std::env::var("DS41F_R10_BATCH_FIRST_DIFF").as_deref() == Ok("1")
}

pub(super) fn run<T>(forward: impl FnOnce() -> Result<T, String>) -> Result<(T, Trace), String> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with_borrow_mut(|slot| {
                slot.take();
            });
        }
    }
    ACTIVE.with_borrow_mut(|slot| {
        assert!(slot.is_none());
        *slot = Some(Trace::default());
    });
    let _reset = Reset;
    let output = forward()?;
    let trace = ACTIVE.with_borrow_mut(|slot| slot.take().unwrap());
    Ok((output, trace))
}

pub(super) fn record(
    layer: usize,
    step: &'static str,
    scratch: Option<&Scratch>,
) -> Result<(), String> {
    ACTIVE.with_borrow_mut(|slot| {
        let Some(trace) = slot else {
            return Ok(());
        };
        let names: &[&str] = match step {
            "s1_expand" => &["trunk_attn"],
            "e2_engram_fetch" => &["engram_fetched", "engram_fetched_sf"],
            "e3_engram_kv_proj" => &["engram_kv"],
            "e5_engram_gate" => &["trunk_attn", "layer_input_attn"],
            "s3_attn_norm" => &["attn_normed", "attn_cast"],
            "s5_q_a_kv_proj" => &["q_a_proj", "kv_proj"],
            "s8_q_a_norm" => &["q_a_normed", "q_a_cast"],
            "s10_q_b_proj" => &["q_b_permuted"],
            "i1_indexer_qk_pack" => &["index_q", "index_q_sf"],
            "s11_attention" => &["context_fp8", "context_sf", "context_lse"],
            "s13_wv_einsum" => &["wv_fp8", "wv_sf"],
            "s14_out_proj" => &["attn_out"],
            "s15_mhc_post_pre" => &["trunk_ffn", "ffn_pre", "ffn_post", "ffn_comb"],
            "s16_ffn_norm_cast" => &["ffn_normed", "ffn_cast", "ffn_cast_sf"],
            "s17_moe_gate" => &["topk_idx", "topk_weights"],
            "s18_moe" => &["moe_out"],
            "s19_tail_post_mix" => &["trunk_tail", "tail_mixed"],
            "s20_out_norm" => &[layer0::OUT_NORM_BF16],
            _ => &[],
        };
        for &key in names {
            let Some(buffer) = scratch.and_then(|scratch| scratch.get(key)) else {
                trace.0.push(Point {
                    layer,
                    step,
                    key,
                    sha256: None,
                });
                continue;
            };
            let item_bytes = layer0::element_size(buffer.dtype);
            let bytes = if buffer.is_contiguous() {
                let row_bytes = buffer.shape.iter().skip(1).product::<usize>() * item_bytes;
                buffer.download_at(0, row_bytes)?
            } else {
                let raw = buffer.read()?;
                let shape = &buffer.shape[1..];
                let strides = &buffer.tensor.stride[1..1 + shape.len()];
                let count = shape.iter().product::<usize>();
                let mut row = Vec::with_capacity(count * item_bytes);
                for mut offset in 0..count {
                    let mut pos = 0;
                    for (&size, &stride) in shape.iter().zip(strides).rev() {
                        pos += (offset % size) * stride as usize;
                        offset /= size;
                    }
                    row.extend_from_slice(&raw[pos * item_bytes..(pos + 1) * item_bytes]);
                }
                row
            };
            trace.0.push(Point {
                layer,
                step,
                key,
                sha256: Some(crate::tapio::sha256_hex(&bytes)),
            });
        }
        Ok(())
    })
}

impl Trace {
    pub(super) fn compare(&self, actual: &Self) -> Result<Value, String> {
        if self.0.is_empty() || self.0.len() != actual.0.len() {
            return Err(format!(
                "Decode trace boundary counts differ {} vs {}",
                self.0.len(),
                actual.0.len()
            ));
        }
        let mut pairs = Vec::with_capacity(self.0.len());
        let mut first = None;
        let mut first_missing = None;
        let mut both_present = 0;
        for (left, right) in self.0.iter().zip(&actual.0) {
            if (left.layer, left.step, left.key) != (right.layer, right.step, right.key) {
                return Err(format!(
                    "Decode trace boundary order differs: {left:?} vs {right:?}"
                ));
            }
            let pair = json!({
                "layer": left.layer, "step": left.step, "tensor": left.key,
                "expected_sha256": left.sha256, "actual_sha256": right.sha256,
            });
            match (&left.sha256, &right.sha256) {
                (Some(left), Some(right)) => {
                    both_present += 1;
                    if left != right && first.is_none() {
                        first = Some(pair.clone());
                    }
                }
                (None, None) => {}
                _ if first_missing.is_none() => first_missing = Some(pair.clone()),
                _ => {}
            }
            pairs.push(pair);
        }
        Ok(json!({
            "compared": pairs.len(), "both_present": both_present, "first_difference": first,
            "first_missing": first_missing, "pairs": pairs,
        }))
    }
}
