//! Bounded teacher-forced logit evidence for the native packed worker.
use super::Result;
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};

const VOCAB: usize = 129280;
const TOP_K: usize = 8;

pub(super) fn summarize(logits: &[u32], target: i32) -> Result<Value> {
    if logits.len() != VOCAB || !(0..VOCAB as i32).contains(&target) {
        return Err("Pro quality logits or target extent differs".into());
    }
    let mut digest = Context::new(&SHA256);
    let target_value = f32::from_bits(logits[target as usize]);
    let mut top = Vec::<(usize, f32)>::with_capacity(TOP_K);
    let mut greater = 0usize;
    let mut equal = 0usize;
    let mut lower_id_ties = 0usize;
    for (id, &bits) in logits.iter().enumerate() {
        digest.update(&bits.to_le_bytes());
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            return Err("Pro quality contains nonfinite logits".into());
        }
        if value > target_value {
            greater += 1;
        } else if value == target_value {
            equal += 1;
            lower_id_ties += usize::from(id < target as usize);
        }
        let index = top.partition_point(|&(_, prior)| prior >= value);
        if index < TOP_K {
            if top.len() == TOP_K {
                top.pop();
            }
            top.insert(index, (id, value));
        }
    }
    let max = top[0].1 as f64;
    let denominator: f64 = logits.iter().map(|&bits| (f32::from_bits(bits) as f64 - max).exp()).sum();
    let log_z = max + denominator.ln();
    let sha256: String = digest.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
    let ranked: Vec<_> = top.iter().map(|&(id, value)| {
        json!({"id":id,"logprob":value as f64 - log_z,"f32_bits":value.to_bits()})
    }).collect();
    Ok(json!({"schema":1,"f32_logits_sha256":sha256,"argmax":top[0].0,"top8":ranked,
        "target":{"id":target,"logprob":target_value as f64 - log_z,
            "f32_bits":target_value.to_bits(),"rank":1 + greater + lower_id_ties,
            "rank_min":1 + greater,"rank_max":greater + equal}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_ties_exactly_and_records_normalized_logprobs() {
        let mut logits = vec![(-20.0f32).to_bits(); VOCAB];
        logits[10] = 2.0f32.to_bits();
        logits[30] = 2.0f32.to_bits();
        logits[20] = 1.0f32.to_bits();
        let row = summarize(&logits, 30).unwrap();
        assert_eq!(row["argmax"], 10);
        assert_eq!(row["target"]["rank"], 2);
        assert_eq!(row["target"]["rank_min"], 1);
        assert_eq!(row["target"]["rank_max"], 2);
        assert_eq!(row["top8"][2]["id"], 20);
        let expected = -(2.0 + (-1.0f64).exp() + (VOCAB - 3) as f64 * (-22.0f64).exp()).ln();
        assert!((row["target"]["logprob"].as_f64().unwrap() - expected).abs() < 1e-10);
        assert_ne!(row["f32_logits_sha256"], summarize(&vec![0; VOCAB], 30).unwrap()["f32_logits_sha256"]);
    }

    #[test]
    fn rejects_invalid_targets_and_nonfinite_rows() {
        let mut logits = vec![0; VOCAB];
        assert!(summarize(&logits[..VOCAB - 1], 1).is_err());
        assert!(summarize(&logits, VOCAB as i32).is_err());
        logits[0] = f32::NAN.to_bits();
        assert!(summarize(&logits, 1).is_err());
    }
}
