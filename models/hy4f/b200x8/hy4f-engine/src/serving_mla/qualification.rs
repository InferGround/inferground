//! Complete matrices over the real two-request pool; projection inputs are synthetic.
use super::*;
use crate::config::Hy4fConfig;
use crate::forward_device::fnv1a64_bytes;
use crate::serving_batch::{BatchLimits, RequestPhase, SequenceInput};
use crate::serving_dsa;
use crate::serving_dsa::qualification::Fixture;
use hy4f_kernels::host::set_device;
use serde_json::{json, Value};

const TOKENS: u32 = 8192;
pub(crate) fn read(b: &DeviceBuf, n: usize) -> Result<Vec<u8>> {
    let mut v = vec![0; n];
    b.read(0, &mut v).map_err(error)?;
    Ok(v)
}
fn same(a: &[u8], b: &[u8], label: &str, out: &Path) -> Result<()> {
    if a == b {
        return Ok(());
    }
    let at = a
        .iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()));
    std::fs::write(out.join("first-actual.bin"), a).map_err(error)?;
    std::fs::write(out.join("first-reference.bin"), b).map_err(error)?;
    Err(error(format!("{label} complete matrix mismatch at {at}")))
}
pub(super) fn identity(directory: &Path, name: &'static str, sha: &str) -> Result<Identity> {
    let b = std::fs::read(directory.join(name)).map_err(error)?;
    if crate::mtp_head::sha256_hex(&b) != sha {
        return Err(error(format!("qualification library SHA changed: {name}")));
    }
    Ok(Identity {
        file: name,
        bytes: b.len(),
        fnv1a64: fnv1a64_bytes(&b),
    })
}
pub(super) fn leaf(
    directory: &Path,
    name: &'static str,
    sha: &str,
) -> Result<serving_dsa::Library> {
    let id = identity(directory, name, sha)?;
    Ok(serving_dsa::Library {
        directory: directory.to_owned(),
        bytes: id.bytes,
        fnv1a64: id.fnv1a64,
    })
}
pub(crate) fn upload(
    stream: &Stream,
    stage: &DeviceBuf,
    target: &mut DeviceBuf,
    body: &[u8],
) -> Result<()> {
    let result = h2d_async(target, 0, body, stage, 0, stream).map_err(error);
    if sync_kernel_writes(stream, "main owner qualification upload").is_err() {
        eprintln!("MAIN_OWNER_UNKNOWN_UPLOAD_COMPLETION");
        std::process::abort();
    }
    result
}
pub(super) fn pattern(rows: &[(usize, u32, u32)], width: usize, layer: usize, tag: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows.len() * width * 2);
    for &(seq, pos, _) in rows {
        for col in 0..width {
            let n = pos
                .wrapping_mul(17)
                .wrapping_add(seq as u32 * 53)
                .wrapping_add(col as u32 * 13)
                .wrapping_add(layer as u32 * 29 + tag);
            let bits = (0x3e80 + (n % 384) as u16) | if n % 3 == 0 { 0x8000 } else { 0 };
            b.extend_from_slice(&bits.to_le_bytes());
        }
    }
    b
}
pub(super) fn absorbed(rows: &[(usize, u32, u32)], layer: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows.len() * 64 * 512 * 2);
    for h in 0..64 {
        for &(seq, pos, _) in rows {
            for c in 0..512 {
                let bits = (h * 131 + c * 17 + pos as usize * 7 + seq * 31 + layer * 53) as u16;
                b.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    b
}
/// Run once under the broker on the actual actor; unknown GPU completion aborts.
///
/// # Safety
/// The process must own its exclusive leased device for the entire call.
pub unsafe fn run(
    directory: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
) -> Result<Value> {
    unsafe { run_profile(directory, rope_directory, checkpoint, rank, out, None) }
}
/// # Safety
/// The process must own its exclusive broker-leased rank for the complete call.
pub unsafe fn run_fp8(
    directory: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    fp8_directory: &Path,
) -> Result<Value> {
    unsafe {
        run_profile(
            directory,
            rope_directory,
            checkpoint,
            rank,
            out,
            Some(fp8_directory),
        )
    }
}
unsafe fn run_profile(
    directory: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    fp8_directory: Option<&Path>,
) -> Result<Value> {
    let element = if fp8_directory.is_some() { 1 } else { 2 };
    type RefuseCompilers = unsafe extern "C" fn() -> i32;
    type DeniedCommands = unsafe extern "C" fn() -> u32;
    let denied = if fp8_directory.is_some() {
        let refuse = unsafe {
            std::mem::transmute::<Raw, RefuseCompilers>(Module::process_symbol(
                b"r5_refuse_compiler_processes\0",
            )?)
        };
        let denied = unsafe {
            std::mem::transmute::<Raw, DeniedCommands>(Module::process_symbol(
                b"r5_nonversion_commands_denied\0",
            )?)
        };
        if unsafe { refuse() } != 0 {
            return Err(error("native FP8 compiler process guard refused"));
        }
        Some(denied)
    } else {
        None
    };
    set_device(i32::from(rank)).map_err(error)?;
    std::fs::create_dir_all(out).map_err(error)?;
    let config = Hy4fConfig::from_json(&std::fs::read(checkpoint).map_err(error)?)?;
    let limits = BatchLimits::from_config(&config, 16, 1024)?;
    let fixture = Fixture::new(rank)?;
    let mut fixture = fixture;
    let stream = Arc::new(Mutex::new(Stream::new_nonblocking().map_err(error)?));
    let dsa = unsafe {
        serving_dsa::Runtime::open(
            serving_dsa::Assets {
                qk: leaf(
                    directory,
                    "libpacked_dsa.so",
                    "41363f3f16a98d63dfbf79d5962063f5b04b6fed67fe1f60a9d50b63ed9c15d2",
                )?,
                score: leaf(
                    directory,
                    "libmqa_score.so",
                    "34b99721c5b7f1aed820e534f6944b94e66980b6fb67aeff3370d76d8a4c30f5",
                )?,
                exact: leaf(
                    directory,
                    "libdsa_exact.so",
                    "79a40fe1e8318e3b16a822ae694f2bbf8a59b8d66081ff8dbcaa173a3d3f4d3d",
                )?,
                paged: None,
            },
            rope_directory,
            checkpoint,
            stream.clone(),
            rank,
            TOKENS,
            8 << 20,
        )?
    };
    let shared = dsa.full_rope();
    let id = identity(
        directory,
        "libmain_mla.so",
        "81d6c6e2b8d7480a2b4ce9afa70cd3ed56659583ff94e4e636dd11e65ee4f446",
    )?;
    let mut main = unsafe {
        match fp8_directory {
            Some(fp8) => Runtime::open_fp8(
                directory,
                id.bytes,
                id.fnv1a64,
                stream.clone(),
                Rc::clone(&shared),
                rank,
                TOKENS,
                1024,
                1 << 30,
                fp8,
            )?,
            None => Runtime::open(
                directory,
                id.bytes,
                id.fnv1a64,
                stream.clone(),
                Rc::clone(&shared),
                rank,
                TOKENS,
                1024,
                1 << 30,
            )?,
        }
    };
    if !Rc::ptr_eq(&main.rope, &shared) || !Rc::ptr_eq(&dsa.full_rope(), &shared) {
        return Err(error("RoPE allocation was duplicated"));
    }
    type Fp8Reference = unsafe extern "C" fn(*const Fp8Args, Raw, Raw, Raw, Raw) -> i32;
    let reference = match fp8_directory {
        Some(directory) => Module::open(
            directory,
            identity(
                directory,
                "libreference_fp8_main.so",
                "2e64d9abcdd93d51cf34405b31cf231fedf020ff9eea37f2a9112e09dc7ae728",
            )?,
        )?,
        None => Module::open(
            directory,
            identity(
                directory,
                "libmain_mla_reference.so",
                "5fe3d3543a5f471c8877468dbb8ad776b0759a52af8ab79188538b6a12a2797f",
            )?,
        )?,
    };
    let reference_rope = if fp8_directory.is_none() {
        Some(unsafe {
            std::mem::transmute::<Raw, Rope>(reference.symbol(b"hy4f_reference_main_rope\0")?)
        })
    } else {
        None
    };
    let reference_fp8 = if fp8_directory.is_some() {
        Some(unsafe {
            std::mem::transmute::<Raw, Fp8Reference>(
                reference.symbol(b"hy4f_reference_fp8_main\0")?,
            )
        })
    } else {
        None
    };
    // Separate original-wrapper output planes; no production concatenation is reused.
    let fp8_outputs = if fp8_directory.is_some() {
        Some([
            alloc(1024 * 64 * 64)?,
            alloc(1024 * 64)?,
            alloc(1024 * 64 * 512)?,
            alloc(1024 * 512)?,
        ])
    } else {
        None
    };
    type Memset = unsafe extern "C" fn(Raw, i32, usize, Raw) -> i32;
    let memset = unsafe {
        std::mem::transmute::<Raw, Memset>(Module::process_symbol(b"cudaMemsetAsync\0")?)
    };
    let guard = stream.lock().map_err(error)?;
    for layer in &main.layers {
        let code = unsafe {
            memset(
                layer.cache.ptr().cast_mut().cast(),
                0xa5,
                layer.cache.bytes(),
                guard.as_raw(),
            )
        };
        if code != 0 {
            main.drain(&guard);
            return Err(error(format!("qualification cache initialization {code}")));
        }
    }
    main.drain(&guard);
    let foreign = Stream::new_nonblocking().map_err(error)?;
    let mut negative = 0;
    let mut q = alloc(1024 * 64 * 256 * 2)?;
    let mut qr = alloc(q.bytes())?;
    let mut kv = alloc(1024 * 576 * 2)?;
    let mut kr = alloc(kv.bytes())?;
    let mut latent = alloc(1024 * 512 * 2)?;
    let mut absorb = alloc(1024 * 64 * 512 * 2)?;
    let mut pos = alloc(1024 * 8)?;
    let stage = DeviceBuf::alloc_pinned(1024 * 64 * 512 * 2).map_err(error)?;
    let mut expected_cache = vec![vec![0xa5; TOKENS as usize * 576 * element]; 78];
    let mut complete = 0;
    let mut layers = 0;
    let mut query_rows = 0;
    for counts in [[512, 504], [512, 512], [1, 9]] {
        let ids: [Vec<u32>; 2] = std::array::from_fn(|s| vec![3; counts[s]]);
        let phase = if counts == [1, 1] {
            RequestPhase::Decode
        } else {
            RequestPhase::Extend
        };
        let inputs: Vec<_> = (0..2)
            .map(|s| SequenceInput {
                request_id: u32::from(rank) + s as u32 * 8,
                rank,
                handle: &fixture.handles[s],
                prefix_len: fixture.prefix[s],
                token_ids: &ids[s],
                phase,
                draft_offset: 0,
                rope: Default::default(),
            })
            .collect();
        let plan = PackedBatch::build(
            &fixture.ownership,
            std::array::from_fn(|i| &fixture.arenas[i]),
            limits,
            &inputs,
        )?;
        if main.begin(&foreign, &plan).is_ok() {
            return Err(error("foreign stream was accepted"));
        }
        negative += 1;
        let rows = fixture.rows(counts);
        let n = rows.len();
        query_rows += n;
        let positions: Vec<_> = rows
            .iter()
            .flat_map(|x| i64::from(x.1).to_le_bytes())
            .collect();
        upload(&guard, &stage, &mut pos, &positions)?;
        let mut step = unsafe { main.begin(&guard, &plan)? };
        for (layer, expected) in expected_cache.iter_mut().enumerate() {
            std::fs::write(
                out.join("current-case.json"),
                serde_json::to_vec(
                    &json!({"layer":layer,"rows":n,"prefix":fixture.prefix,"counts":counts}),
                )
                .map_err(error)?,
            )
            .map_err(error)?;
            let qb = pattern(&rows, 64 * 256, layer, 5);
            let kb = pattern(&rows, 576, layer, 31);
            let lb = pattern(&rows, 512, layer, 97);
            let ab = absorbed(&rows, layer);
            for (target, body) in [
                (&mut q, &qb),
                (&mut qr, &qb),
                (&mut kv, &kb),
                (&mut kr, &kb),
                (&mut latent, &lb),
                (&mut absorb, &ab),
            ] {
                upload(&guard, &stage, target, body)?;
            }
            let ref_args = RopeArgs {
                stream: guard.as_raw(),
                rows: n as u32,
                context: 1_048_576,
                query: buffer(&qr),
                kv: buffer(&kr),
                positions: buffer(&pos),
                rope: buffer(unsafe { shared.device_table(&guard)? }),
            };
            let code = if let (Some(prepare), Some(outputs)) = (reference_fp8, &fp8_outputs) {
                let fp8_args = Fp8Args {
                    stream: ref_args.stream,
                    rows: ref_args.rows,
                    context: ref_args.context,
                    query: ref_args.query,
                    kv: ref_args.kv,
                    latent: buffer(&latent),
                    absorbed: buffer(&absorb),
                    positions: ref_args.positions,
                    rope: ref_args.rope,
                    // The independent reference only consumes inputs plus its four explicit outputs.
                    query_output: Buffer {
                        data: std::ptr::null_mut(),
                        bytes: 0,
                    },
                    kv_output: Buffer {
                        data: std::ptr::null_mut(),
                        bytes: 0,
                    },
                };
                unsafe {
                    prepare(
                        &fp8_args,
                        buffer(&outputs[0]).data,
                        buffer(&outputs[1]).data,
                        buffer(&outputs[2]).data,
                        buffer(&outputs[3]).data,
                    )
                }
            } else {
                unsafe {
                    reference_rope.ok_or_else(|| error("missing original BF16 reference"))?(
                        &ref_args,
                    )
                }
            };
            if code != 0 {
                step.runtime.drain(&guard);
                return Err(error(format!("original main RoPE returned {code}")));
            }
            step.runtime.drain(&guard);
            let view = unsafe {
                step.layer(
                    layer as u16,
                    Projection {
                        query: &mut q,
                        kv_projection: &mut kv,
                        normalized_latent: &latent,
                        absorbed_nope: &absorb,
                    },
                )?
            };
            let (cache, joined) = unsafe { view.buffers(&guard)? };
            let expected_q = read(&qr, n * 64 * 256 * 2)?;
            let expected_k = read(&kr, n * 576 * 2)?;
            same(
                &read(&q, expected_q.len())?,
                &expected_q,
                "entire main Q",
                out,
            )?;
            same(
                &read(&kv, expected_k.len())?,
                &expected_k,
                "entire main KV projection",
                out,
            )?;
            let mut joined_expected = vec![0; n * 64 * 576 * element];
            let (key_nope, key_rope) = if let Some(outputs) = &fp8_outputs {
                let q_rope = read(&outputs[0], n * 64 * 64)?;
                let k_rope = read(&outputs[1], n * 64)?;
                let q_nope = read(&outputs[2], n * 64 * 512)?;
                let k_nope = read(&outputs[3], n * 512)?;
                for t in 0..n {
                    for h in 0..64 {
                        let row = t * 64 + h;
                        let at = row * 576;
                        joined_expected[at..at + 512]
                            .copy_from_slice(&q_nope[row * 512..(row + 1) * 512]);
                        joined_expected[at + 512..at + 576]
                            .copy_from_slice(&q_rope[row * 64..(row + 1) * 64]);
                    }
                }
                (k_nope, k_rope)
            } else {
                for t in 0..n {
                    for h in 0..64 {
                        let at = (t * 64 + h) * 1152;
                        joined_expected[at..at + 1024]
                            .copy_from_slice(&ab[(h * n + t) * 1024..(h * n + t + 1) * 1024]);
                        joined_expected[at + 1024..at + 1152].copy_from_slice(
                            &expected_q[(t * 64 + h) * 512 + 384..(t * 64 + h + 1) * 512],
                        );
                    }
                }
                let key_rope = (0..n)
                    .flat_map(|t| expected_k[t * 1152 + 1024..(t + 1) * 1152].iter().copied())
                    .collect();
                (lb.clone(), key_rope)
            };
            same(
                &read(joined, joined_expected.len())?,
                &joined_expected,
                "complete joined Q original reference",
                out,
            )?;
            for (t, &(_, _, physical)) in rows.iter().enumerate() {
                let at = physical as usize * 576 * element;
                expected[at..at + 512 * element]
                    .copy_from_slice(&key_nope[t * 512 * element..(t + 1) * 512 * element]);
                expected[at + 512 * element..at + 576 * element]
                    .copy_from_slice(&key_rope[t * 64 * element..(t + 1) * 64 * element]);
            }
            same(
                &read(cache, cache.bytes())?,
                expected,
                "complete main cache including past and untouched pages",
                out,
            )?;
            // A real last reader is submitted while the borrowed view is live.
            let last_reader = read(cache, cache.bytes())?;
            same(
                &last_reader,
                expected,
                "last cache reader before next layer overwrite",
                out,
            )?;
            complete += 5;
            layers += 1;
        }
        step.finish()?;
        drop(plan);
        drop(inputs);
        for (prefix, &count) in fixture.prefix.iter_mut().zip(&counts) {
            *prefix += count as u32;
        }
    }
    main.drain(&guard);
    drop(main);
    drop(dsa);
    drop(shared);
    drop(guard);
    let commands_denied = denied.map(|count| unsafe { count() }).unwrap_or(0);
    if commands_denied != 0 {
        return Err(error("native FP8 attempted an unapproved external command"));
    }
    Ok(
        json!({"verdict":if element==1 {"PASS_FP8_MAIN_MLA_OWNER"} else {"PASS_MAIN_MLA_OWNER"},"element_bytes":element,"rank":rank,"layers":layers,"steps":3,
        "query_rows":query_rows,"complete_tensor_comparisons":complete,"negative_gates":negative,
        "final_prefix":fixture.prefix,"single_shared_rope":true,"actual_cache_tokens":TOKENS,
        "attention_executed":false,"full_model_qualified":false,"performance_sample":false,
        "compiler_guard_active":element==1,"nonversion_commands_denied":commands_denied}),
    )
}
