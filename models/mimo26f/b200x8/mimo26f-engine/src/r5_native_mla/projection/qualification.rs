//! Real checkpoint bank and full-matrix streaming qualification only.
use super::cpu_hash::Hasher;
use super::*;
use crate::serving_mla::qualification::{read, upload};
use crate::weights::{load_index, read_tensor_bytes};
use mimo26f_kernels::host::set_device;
use serde_json::{json, Value};
use std::io::Write;
use std::time::{Duration, Instant};

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(error)?;
    file.write_all(bytes).map_err(error)
}
fn publish_json(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension("json.tmp");
    write_new(&temporary, bytes)?;
    if path.exists() {
        return Err(error("qualification metadata already exists"));
    }
    std::fs::rename(temporary, path).map_err(error)
}
fn pattern(elements: usize, seed: u32) -> Vec<u8> {
    assert!(elements <= MAX_ROWS * HEADS * LATENT);
    assert!(elements.saturating_sub(1) as u64 * 13 + u64::from(seed) <= u64::from(u32::MAX));
    if elements == 0 {
        return Vec::new();
    }
    // Both original residues repeat after lcm(128, 3) elements, with no u32 overflow.
    let mut period = Vec::with_capacity(384 * 2);
    for i in 0..384u32 {
        let n = i * 13 + seed;
        let bits = (0x3f00 + (n % 128) as u16) | if n.is_multiple_of(3) { 0x8000 } else { 0 };
        period.extend_from_slice(&bits.to_le_bytes());
    }
    let mut bytes = vec![0u8; elements * 2];
    for chunk in bytes.chunks_mut(period.len()) {
        chunk.copy_from_slice(&period[..chunk.len()]);
    }
    bytes
}
pub(super) fn pattern_cpu_preflight(hasher: &Hasher) -> Result<Vec<Value>> {
    let mut observations = Vec::new();
    for (seed, expected) in [
        (
            5u32,
            "c0ca4b3df25ee4393ec5a992ddaa093b6c4b0270a65eb18ae5bbcd5e9e218adf",
        ),
        (
            315,
            "c3a2f04deed20084950eeaf2f5552b596cc64a73730f026119a98c6acdb43ace",
        ),
        (
            966,
            "fbf2e8f23590dfa08bf1ba29c4a1b77521bebeba190f55b0c70e2b576ccf3314",
        ),
    ] {
        let start = Instant::now();
        let bytes = pattern(1024 * 64 * 512, seed);
        let seconds = start.elapsed().as_secs_f64();
        let sha = hasher.sha(&bytes)?;
        if sha != expected {
            return Err(error(
                "periodic native fixture differs from original complete input",
            ));
        }
        observations.push(json!({"seed":seed,"bytes":bytes.len(),"sha256":sha,"seconds":seconds}));
    }
    for seed in [0, 5, 315, 966, 3288] {
        for elements in [0, 1, 383, 384, 385, 65541] {
            let actual = pattern(elements, seed);
            let expected: Vec<u8> = (0..elements)
                .flat_map(|i| {
                    let n = i as u32 * 13 + seed;
                    ((0x3f00 + (n % 128) as u16) | if n.is_multiple_of(3) { 0x8000 } else { 0 })
                        .to_le_bytes()
                })
                .collect();
            if actual != expected {
                return Err(error("periodic fixture prefix or boundary differs"));
            }
        }
    }
    Ok(observations)
}

fn publish(
    hasher: &Hasher,
    out: &Path,
    ledger: &mut Vec<Value>,
    mut metadata: Value,
    body: &[u8],
    deadline: Instant,
) -> Result<()> {
    let id = ledger.len();
    let leaf = format!("case-{id:04}");
    let digest = hasher.sha(body)?;
    metadata["case"] = json!(id);
    metadata["bytes"] = json!(body.len());
    metadata["sha256"] = json!(digest);
    write_new(&out.join(format!("{leaf}.bin")), body)?;
    publish_json(
        &out.join(format!("{leaf}.json")),
        &serde_json::to_vec(&metadata).map_err(error)?,
    )?;
    let ack_path = out.join(format!("{leaf}.ack"));
    while !ack_path.exists() {
        if Instant::now() > deadline {
            return Err(error("full-matrix reference acknowledgement deadline"));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    if std::fs::symlink_metadata(&ack_path)
        .map_err(error)?
        .file_type()
        .is_symlink()
    {
        return Err(error("reference acknowledgement cannot be a symlink"));
    }
    let ack: Value =
        serde_json::from_slice(&std::fs::read(&ack_path).map_err(error)?).map_err(error)?;
    if ack["case"].as_u64() != Some(id as u64)
        || ack["sha256"].as_str() != Some(digest.as_str())
        || ack["bitwise"].as_bool() != Some(true)
    {
        return Err(error(
            "reference acknowledgement differs from the complete output",
        ));
    }
    let mut record = serde_json::to_vec(&metadata).map_err(error)?;
    record.push(b'\n');
    let mut journal = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(out.join("native-progress.jsonl"))
        .map_err(error)?;
    journal.write_all(&record).map_err(error)?;
    ledger.push(metadata);
    std::fs::remove_file(ack_path).map_err(error)?;
    std::fs::remove_file(out.join(format!("{leaf}.json"))).map_err(error)?;
    Ok(())
}
/// Qualify real 78-layer banks with a separately owned original Torch reference.
///
/// # Safety
/// This process exclusively owns its broker-leased rank throughout the call.
pub(crate) unsafe fn run(
    directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    hash_library: &Path,
    hash_library_sha: &str,
    selected: std::ops::Range<usize>,
) -> Result<Value> {
    if selected.start >= selected.end || selected.end > LAYERS {
        return Err(error("qualification layer interval refused"));
    }
    let deadline = Instant::now() + Duration::from_secs(105);
    let hasher = Hasher::open(hash_library, hash_library_sha)?;
    set_device(i32::from(rank)).map_err(error)?;
    std::fs::create_dir_all(out).map_err(error)?;
    type Lock = unsafe extern "C" fn() -> i32;
    let lock = unsafe {
        std::mem::transmute::<Raw, Lock>(Module::process_symbol(b"r5_refuse_compiler_processes\0")?)
    };
    stage(unsafe { lock() }, "full-row no compiler processes")?;
    let cfg = std::fs::read(checkpoint.join("config.json")).map_err(error)?;
    if hasher.sha(&cfg)? != "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69" {
        return Err(error("full-row checkpoint configuration changed"));
    }
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    let stream = Arc::new(Mutex::new(Stream::new_nonblocking().map_err(error)?));
    let pinned = DeviceBuf::alloc_pinned(MAX_ROWS * HEADS * LATENT * 2).map_err(error)?;
    let mut weights = Vec::with_capacity(LAYERS);
    let mut bank = unsafe {
        Bank::open(
            directory,
            stream.clone(),
            i32::from(rank),
            MAX_ROWS,
            3 << 30,
            |layer| {
                let mut loaded = Vec::with_capacity(2);
                let mut receipts = Vec::with_capacity(2);
                for suffix in ["weight", "weight_scale_inv"] {
                    let name = format!("model.layers.{layer}.self_attn.kv_b_proj.{suffix}");
                    let shard = index
                        .weight_map
                        .get(&name)
                        .ok_or_else(|| error("checkpoint KV bank key absent"))?;
                    let body = read_tensor_bytes(&checkpoint.join(shard), &name)?;
                    receipts
                        .push(json!({"name":name,"bytes":body.len(),"sha256":hasher.sha(&body)?}));
                    let mut device = alloc(body.len())?;
                    let guard = stream.lock().map_err(error)?;
                    upload(&guard, &pinned, &mut device, &body)?;
                    loaded.push(device);
                }
                weights.push(json!({"layer":layer,"tensors":receipts}));
                let scales = loaded.pop().unwrap();
                Ok((loaded.pop().unwrap(), scales))
            },
        )?
    };
    publish_json(
        &out.join("weights.json"),
        &serde_json::to_vec(&weights).map_err(error)?,
    )?;
    let mut input_q = alloc(MAX_ROWS * HEADS * QUERY * 2)?;
    let mut input_v = alloc(MAX_ROWS * HEADS * LATENT * 2)?;
    let guard = stream.lock().map_err(error)?;
    let foreign = Stream::new_nonblocking().map_err(error)?;
    if unsafe { bank.project(&foreign, 0, 1, &input_q, PathKind::Query) }.is_ok() {
        return Err(error("foreign projection stream was accepted"));
    }
    let mut ledger = Vec::with_capacity(LAYERS * 16);
    let mut output_elements = 0u64;
    let mut bank_elements = 0u64;
    for layer in selected.clone() {
        for (kind, buffer) in [
            ("key_bank", &bank.layers[layer].key),
            ("value_bank", &bank.layers[layer].value),
        ] {
            let bytes = read(buffer, buffer.bytes())?;
            bank_elements += (bytes.len() / 2) as u64;
            publish(
                &hasher,
                out,
                &mut ledger,
                json!({"rank":rank,"layer":layer,"kind":kind,"rows":0}),
                &bytes,
                deadline,
            )?;
        }
        let seed = layer as u32 * 31 + u32::from(rank) * 17 + 5;
        let q = pattern(MAX_ROWS * HEADS * QUERY, seed);
        let v = pattern(MAX_ROWS * HEADS * LATENT, seed + 777);
        upload(&guard, &pinned, &mut input_q, &q)?;
        upload(&guard, &pinned, &mut input_v, &v)?;
        for rows in [1, 2, 3, 16, 64, 128, 1024] {
            for path in [PathKind::Query, PathKind::Value] {
                let (input, body, width, kind) = if path == PathKind::Query {
                    (&input_q, &q, QUERY, "query")
                } else {
                    (&input_v, &v, LATENT, "value")
                };
                let view = unsafe { bank.project(&guard, layer as u16, rows, input, path)? };
                let output = unsafe { view.buffer(&guard, layer as u16, rows, path)? };
                let elements = rows
                    * HEADS
                    * if path == PathKind::Query {
                        LATENT
                    } else {
                        VALUE
                    };
                let bytes = read(output, elements * 2)?;
                output_elements += elements as u64;
                publish(
                    &hasher,
                    out,
                    &mut ledger,
                    json!({"rank":rank,"layer":layer,"kind":kind,"rows":rows,
                    "input_sha256":hasher.sha(&body[..rows*HEADS*width*2])?}),
                    &bytes,
                    deadline,
                )?;
            }
        }
    }
    if ledger.len() != selected.len() * 16 {
        return Err(error("full-row projection case count incomplete"));
    }
    let result = json!({"verdict":"PASS_NATIVE_FULL_ROW_PROJECTION","rank":rank,"layers":LAYERS,
        "cases":ledger.len(),"layer_start":selected.start,"layer_end":selected.end,"bank_elements":bank_elements,"projection_elements":output_elements,
        "negative_gates":1,"real_checkpoint_weights":true,"full_model_qualified":false,"performance_sample":false});
    write_new(
        &out.join("native-ledger.json"),
        &serde_json::to_vec(&ledger).map_err(error)?,
    )?;
    write_new(
        &out.join("native-done.json"),
        &serde_json::to_vec(&result).map_err(error)?,
    )?;
    Ok(result)
}

/// Real-weight bank preparation reused only by the native pipeline qualifier.
/// # Safety
/// The caller owns the leased rank and retains this actual stream until bank retirement.
pub(crate) unsafe fn checkpoint_bank(
    directory: &Path,
    checkpoint: &Path,
    stream: Arc<Mutex<Stream>>,
    rank: u8,
    out: &Path,
) -> Result<Bank> {
    let hasher = Hasher::open(
        Path::new("/usr/lib/x86_64-linux-gnu/libcrypto.so.3"),
        "1451aceec262c3338052fa77542eb971d4ba311c6bf12d9aa70d0b56aca942f9",
    )?;
    let cfg = std::fs::read(checkpoint.join("config.json")).map_err(error)?;
    if hasher.sha(&cfg)? != "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69" {
        return Err(error("native pipeline checkpoint configuration changed"));
    }
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    let pinned = DeviceBuf::alloc_pinned(MAX_ROWS * HEADS * LATENT * 2).map_err(error)?;
    let mut receipts = Vec::with_capacity(LAYERS);
    let bank = unsafe {
        Bank::open(
            directory,
            stream.clone(),
            i32::from(rank),
            MAX_ROWS,
            3 << 30,
            |layer| {
                let mut tensors = Vec::with_capacity(2);
                let mut hashes = Vec::with_capacity(2);
                for suffix in ["weight", "weight_scale_inv"] {
                    let name = format!("model.layers.{layer}.self_attn.kv_b_proj.{suffix}");
                    let shard = index
                        .weight_map
                        .get(&name)
                        .ok_or_else(|| error("pipeline checkpoint KV bank key absent"))?;
                    let body = read_tensor_bytes(&checkpoint.join(shard), &name)?;
                    hashes
                        .push(json!({"name":name,"bytes":body.len(),"sha256":hasher.sha(&body)?}));
                    let mut value = alloc(body.len())?;
                    let guard = stream.lock().map_err(error)?;
                    upload(&guard, &pinned, &mut value, &body)?;
                    tensors.push(value);
                }
                receipts.push(json!({"layer":layer,"tensors":hashes}));
                let scales = tensors.pop().unwrap();
                Ok((tensors.pop().unwrap(), scales))
            },
        )?
    };
    write_new(
        &out.join("real-weights.json"),
        &serde_json::to_vec_pretty(&receipts).map_err(error)?,
    )?;
    Ok(bank)
}
