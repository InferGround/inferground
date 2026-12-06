//! Wire helpers shared by the Rust Pro serve front end (R2 A1).
//!
//! The plan digest is byte-for-byte the worker's `plan_digest`
//! (`pro_runtime_slots.rs`): every object sorted, compact JSON, SHA-256 hex.
//! The Python coordinator computes the same bytes with
//! `json.dumps(plan, separators=(",", ":"), sort_keys=True)`.
use serde_json::{json, Map, Value};

pub type R<T> = Result<T, String>;

pub const OWNERS: usize = 8;
pub const SLOTS: usize = 32;
pub const WIRE: u64 = 1;
pub const DECODE_GRAPH_BUCKETS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut hex = String::with_capacity(64);
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for &byte in digest.as_ref() {
        hex.push(char::from(DIGITS[(byte >> 4) as usize]));
        hex.push(char::from(DIGITS[(byte & 0x0f) as usize]));
    }
    hex
}

/// Same bytes as the worker's `plan_digest` and Python's sorted compact dump.
pub fn canonical_digest(value: &Value) -> String {
    // R2 D-3e: without serde_json's `preserve_order` a Map is already sorted,
    // so the value serializes canonically in place (no deep copy).
    let bytes = if maps_sorted() {
        serde_json::to_vec(value)
    } else {
        let mut canonical = value.clone();
        canonical.sort_all_objects();
        serde_json::to_vec(&canonical)
    };
    sha256_hex(&bytes.expect("JSON value serializes"))
}

static TRASH: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Value>>> = std::sync::OnceLock::new();

/// R2 D-3e: start the thread that frees large JSON values off the step's
/// critical path. Call before pinning any thread, so it keeps the default mask.
pub fn start_discard() -> R<()> {
    let (sender, values) = std::sync::mpsc::channel::<Value>();
    std::thread::Builder::new()
        .name("pro-serve-discard".into())
        .spawn(move || for value in values { drop(value) })
        .map_err(|e| format!("discard thread: {e}"))?;
    TRASH.set(std::sync::Mutex::new(sender)).map_err(|_| "discard thread started twice".to_string())
}

/// Free `value` on the discard thread (inline before `start_discard`).
pub fn discard(value: Value) {
    if let Some(trash) = TRASH.get() {
        if let Err(back) = trash.lock().map_err(|_| ()).and_then(|sender| sender.send(value).map_err(|_| ())) {
            let () = back;
        }
    }
}

/// Whether JSON objects serialize with sorted keys as built.
pub fn maps_sorted() -> bool {
    static SORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SORTED.get_or_init(|| serde_json::to_string(&serde_json::json!({"b": 1, "a": 2})).is_ok_and(|text| text == r#"{"a":2,"b":1}"#))
}

/// `{"step": plan.id, "plan_sha256": digest}` as Python's `step_receipt`.
pub fn step_receipt(plan: &Value) -> (Value, String) {
    (plan["id"].clone(), canonical_digest(plan))
}

/// Python `json.dumps(ids)` with default separators: "[1, 2, 3]".
pub fn python_list_dump(ids: &[i64]) -> String {
    let mut out = String::with_capacity(ids.len() * 7 + 2);
    out.push('[');
    for (index, id) in ids.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&id.to_string());
    }
    out.push(']');
    out
}

/// Token-log key: first 32 hex digits of sha256(json.dumps(input_ids)).
pub fn input_key(ids: &[i64]) -> String {
    sha256_hex(python_list_dump(ids).as_bytes())[..32].to_string()
}

pub fn identity(request: &Value) -> R<(u64, u64)> {
    match (request["epoch"].as_u64(), request["ordinal"].as_u64()) {
        (Some(epoch), Some(ordinal)) => Ok((epoch, ordinal)),
        _ => Err(format!("request identity differs: {request}")),
    }
}

pub fn monotonic_ns() -> u128 {
    let mut spec = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes into the provided timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut spec) };
    spec.tv_sec as u128 * 1_000_000_000 + spec.tv_nsec as u128
}

pub fn object(pairs: Vec<(&str, Value)>) -> Map<String, Value> {
    pairs.into_iter().map(|(key, value)| (key.to_string(), value)).collect()
}

pub fn merge(mut base: Map<String, Value>, extra: &Map<String, Value>) -> Map<String, Value> {
    for (key, value) in extra {
        base.insert(key.clone(), value.clone());
    }
    base
}

pub fn receipt_fields(step: &Value, digest: &str) -> Map<String, Value> {
    object(vec![("step", step.clone()), ("plan_sha256", json!(digest))])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_matches_worker_test_vector() {
        // pro_runtime_slots.rs::compact_sorted_json_matches_sha256sum_of_fixed_bytes
        let value: Value = serde_json::from_str(r#"{"z":[{"b":2,"a":1}],"a":true}"#).unwrap();
        assert_eq!(
            canonical_digest(&value),
            "4f1cc1676b4591a84b76768886f93f659ac89c3c0ff933f4a0dccb6b2ceda86b"
        );
    }

    #[test]
    fn python_dump_and_key() {
        assert_eq!(python_list_dump(&[1, 22, 333]), "[1, 22, 333]");
        assert_eq!(python_list_dump(&[]), "[]");
        // python3 -c 'import hashlib,json;print(hashlib.sha256(json.dumps([1,22,333]).encode()).hexdigest()[:32])'
        assert_eq!(input_key(&[1, 22, 333]), "276d8737d9d5a80805e0731e8d5ae189");
    }
}
