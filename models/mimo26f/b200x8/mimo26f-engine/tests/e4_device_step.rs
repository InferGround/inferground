//! E4 engine gates: the device step's contract surface (sandbox) and its device numerics
//! (node only).
//!
//! Sandbox (`IG_NO_CUDA=1`):
//!   * bucket arithmetic and the named `valid_len`-beyond-candidate-width error;
//!   * the 16-byte parameter slot layout;
//!   * the `S > 1` refusal;
//!   * per-buffer input validation refusals;
//!   * the captured body is a pure launch sequence (static, no host round trip);
//!   * the constructive negative: a host round trip **inside** a capture window is
//!     refused by the host-primitive capture guard;
//!   * `EngineDeviceStep::capture` in a declarations-only build is a named device refusal,
//!     not a capture-guard trip.
//!
//! Node (`IG_MIMO26F_REQUIRE_DEVICE=1` turns the loud SKIP into a hard failure):
//!   * one captured graph replayed at 511/512/513 gives the exact index set with the tail
//!     sentinel;
//!   * the KV arena reproduces the host twin byte for byte;
//!   * the byte comparator has teeth (a perturbed host twin is rejected).

#![allow(clippy::needless_range_loop)]

use mimo26f_engine::device_step::{
    bucket_stride, check_bucket, require_single_sequence, step_param_bytes, validate_inputs,
    DeviceStepInputs, EngineDeviceStep, CAPTURE_OPS, STEP_GAPS,
};
use mimo26f_engine::graph::{bucket_for, DecodeParams};
use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_kernels::act_quant::act_quant_dynamic_host;
use mimo26f_kernels::dequant::f32_to_bf16_rne;
use mimo26f_kernels::host::{DeviceBuf, Event, Graph, Stream};
use mimo26f_kernels::indexer::topk_indices_threshold_host;
use mimo26f_kernels::indexer_k::encode_row;
use mimo26f_kernels::kv_dev::KvGeometry;
use mimo26f_kernels::{Fp8ScaleFmt, ROPE_DIM};

const LAYERS: u32 = 4;
const FULL_LAYERS: &[u16] = &[1, 3];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 1024;
const KV_LORA: u32 = 512;
const TOPK: u32 = 64;
const BUCKET: u32 = 10; // stride 1024

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn dev_buf(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

fn device_or_skip(name: &str) -> bool {
    if !mimo26f_kernels::is_stub_build() {
        return true;
    }
    if std::env::var("IG_MIMO26F_REQUIRE_DEVICE").as_deref() == Ok("1") {
        panic!(
            "mimo26f-e4-{name}: device numerics are required (IG_MIMO26F_REQUIRE_DEVICE=1) but this \
             is a declarations-only build"
        );
    }
    eprintln!(
        "mimo26f-e4-{name} SKIP: declarations-only build; the device numerics need a node GPU run"
    );
    false
}

fn sync_stream(stream: &Stream) {
    let ev = Event::new_disable_timing().expect("event");
    ev.record(stream).expect("record");
    ev.sync().expect("event sync");
}

fn signal(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((s >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
            u * (1.0 + (s & 7) as f32)
        })
        .collect()
}

fn fp8_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn small_geom() -> KvGeometry {
    fp8_cfg()
        .geometry(8, 8)
        .expect("small geometry")
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// One layer's inputs, uploaded before any capture.
struct LayerData {
    k_pass: Vec<f32>,
    k_rot: Vec<f32>,
    indexer_k: Vec<f32>,
}

fn layer_data() -> Vec<LayerData> {
    (0..LAYERS as usize)
        .map(|l| LayerData {
            k_pass: signal(KV_LORA as usize, 0x100 + l as u32),
            k_rot: signal(ROPE_DIM as usize, 0x200 + l as u32),
            indexer_k: signal(128, 0x300 + l as u32),
        })
        .collect()
}

/// Build the moved-in inputs from host vectors.
fn build_inputs(data: &[LayerData], scores: &[f32], mask: &[u8]) -> DeviceStepInputs {
    let mut k_pass = Vec::new();
    let mut k_rot = Vec::new();
    let mut indexer_k = Vec::new();
    for l in data {
        let mut p = dev_buf(KV_LORA as usize * 4);
        p.write(0, &f32_bytes(&l.k_pass)).expect("upload k_pass");
        k_pass.push(p);
        let mut r = dev_buf(ROPE_DIM as usize * 4);
        r.write(0, &f32_bytes(&l.k_rot)).expect("upload k_rot");
        k_rot.push(r);
    }
    for fi in 0..FULL_LAYERS.len() {
        let mut k = dev_buf(128 * 4);
        k.write(0, &f32_bytes(&data[fi].indexer_k))
            .expect("upload indexer K");
        indexer_k.push(k);
    }
    let mut ds = dev_buf(scores.len() * 4);
    ds.write(0, &f32_bytes(scores)).expect("upload scores");
    let mut dm = dev_buf(mask.len());
    dm.write(0, mask).expect("upload mask");
    DeviceStepInputs {
        k_pass,
        k_rot,
        indexer_k,
        scores: ds,
        mask: dm,
    }
}

/// Host twin of the E4 FP8 MLA producer (identical to `forward::write_mla_row`'s FP8 arm).
fn mla_row_fp8(k_pass: &[f32], k_rot: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let as_bf16: Vec<u16> = k_pass.iter().map(|v| f32_to_bf16_rne(*v)).collect();
    let mut payload = vec![0u8; k_pass.len()];
    let groups = (k_pass.len() / 128).max(1);
    let mut scales = vec![0.0f32; groups];
    act_quant_dynamic_host(
        &as_bf16,
        &mut payload,
        &mut scales,
        1,
        k_pass.len() as u32,
        Fp8ScaleFmt::F32,
    )
    .expect("host NoPE quantization");
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let rot: Vec<u8> = k_rot
        .iter()
        .flat_map(|v| f32_to_bf16_rne(*v).to_le_bytes())
        .collect();
    (payload, scale_bytes, rot)
}

/// Write the whole host twin for the positions the device step also wrote.
fn host_twin(
    cfg: &KvConfig,
    data: &[LayerData],
    positions: &[u32],
    skip_first_layer: bool,
) -> KvHost {
    let mut host = KvHost::with_blocks(cfg.clone(), 8).expect("host twin");
    host.attach_request((0..8u32).collect()).expect("attach");
    for &pos in positions {
        for (l, d) in data.iter().enumerate() {
            if skip_first_layer && l == 0 {
                continue;
            }
            let (pass, scale, rot) = mla_row_fp8(&d.k_pass, &d.k_rot);
            host.write_mla(0, l as u32, pos, &pass, &scale, &rot)
                .expect("host MLA write");
        }
        for (fi, layer) in FULL_LAYERS.iter().enumerate() {
            let mut row = vec![0u8; cfg.dtype.indexer_row_bytes() as usize];
            encode_row(&data[fi].indexer_k, &mut row).expect("host indexer encode");
            host.write_indexer_k(0, *layer, pos, &row)
                .expect("host indexer write");
        }
    }
    host
}

/// First differing byte of two block images, or `None` when equal.
fn first_byte_difference(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8)> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            return Some((i, *x, *y));
        }
    }
    if a.len() != b.len() {
        return Some((a.len().min(b.len()), 0, 0));
    }
    None
}

// ---------------------------------------------------------------------------
// Sandbox gates
// ---------------------------------------------------------------------------

#[test]
fn e4_bucket_arithmetic_and_the_boundary_error() {
    assert_eq!(bucket_stride(9), Some(512));
    assert_eq!(bucket_stride(10), Some(1024));
    assert_eq!(bucket_stride(32), None, "2^32 is not a u32 width");

    // The three bucket-boundary points: 511 and 512 land in bucket 9, 513 in bucket 10;
    // a graph captured at bucket 10 serves all three because the kernel reads `valid_len`
    // from the slot.
    assert_eq!(bucket_for(511, 1 << 21).unwrap(), 9);
    assert_eq!(bucket_for(512, 1 << 21).unwrap(), 9);
    assert_eq!(bucket_for(513, 1 << 21).unwrap(), 10);
    for v in [511u32, 512, 513] {
        check_bucket(v, BUCKET).expect("all three boundary lengths fit the 1024 row");
    }
    check_bucket(1024, BUCKET).expect("the candidate width itself is served");
    let err = check_bucket(1025, BUCKET).expect_err("1025 is past the captured candidate width");
    let text = err.to_string();
    assert!(
        text.contains("1025") && text.contains("1024") && text.contains("valid_len"),
        "the out-of-width refusal must name the length and the width: {text}"
    );
    let err0 = check_bucket(0, BUCKET).expect_err("zero is not a length");
    assert!(err0.to_string().contains("valid_len"));
    eprintln!(
        "mimo26f-e4-bucket detail boundary=511/512/513 stride_9=512 stride_10=1024 \
         beyond=refused"
    );
}

#[test]
fn e4_param_slot_is_four_words() {
    let bytes = step_param_bytes(&DecodeParams {
        request: 7,
        position: 0x1122_3344,
        valid_len: 513,
    });
    assert_eq!(bytes.len(), 16);
    let word = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    assert_eq!(word(0), 7);
    assert_eq!(word(4), 0x1122_3344);
    assert_eq!(word(8), 513);
    assert_eq!(word(12), 0, "the reserved slot must stay zero");
    eprintln!("mimo26f-e4-param detail words=4 bytes=16 layout=request,position,valid_len,reserved");
}

#[test]
fn e4_s_greater_than_one_is_refused_by_name() {
    require_single_sequence(1).expect("S=1 is the captured graph");
    let text = require_single_sequence(2).unwrap_err().to_string();
    assert!(
        text.contains("S=2") && text.contains("S=1"),
        "the batch refusal must name both row counts: {text}"
    );
    eprintln!("mimo26f-e4-s-refusal OK S=2 refused");
}

#[test]
fn e4_input_validation_names_the_buffer() {
    let geom = small_geom();
    let stride = 1024;
    let scores = signal(stride as usize, 0x5A);
    let mask = vec![1u8; stride as usize];
    let data = layer_data();

    // The well-formed input passes.
    let ok = build_inputs(&data, &scores, &mask);
    validate_inputs(&geom, KvDtype::Fp8E4M3, &ok, stride).expect("well-formed inputs");

    // One layer too many.
    let mut too_many = build_inputs(&data, &scores, &mask);
    too_many.k_pass.push(dev_buf(KV_LORA as usize * 4));
    let text = validate_inputs(&geom, KvDtype::Fp8E4M3, &too_many, stride)
        .unwrap_err()
        .to_string();
    assert!(text.contains("5") && text.contains("4"), "names both counts: {text}");

    // k_pass / k_rot mismatch.
    let mut mismatched = build_inputs(&data, &scores, &mask);
    mismatched.k_rot.pop();
    let text = validate_inputs(&geom, KvDtype::Fp8E4M3, &mismatched, stride)
        .unwrap_err()
        .to_string();
    assert!(text.contains("k_pass") && text.contains("k_rot"), "names both sides: {text}");

    // A short score row.
    let short = build_inputs(&data, &scores[..16], &mask);
    let text = validate_inputs(&geom, KvDtype::Fp8E4M3, &short, stride)
        .unwrap_err()
        .to_string();
    assert!(text.contains("score") && text.contains("1024"), "names the row and width: {text}");
    eprintln!("mimo26f-e4-inputs OK refusals=3");
}

#[test]
fn e4_capture_body_is_a_pure_launch_sequence() {
    let src = include_str!("../src/device_step.rs");
    let start = src
        .find("fn run_capture_body(")
        .expect("run_capture_body must exist");
    let region = &src[start..];
    // The body is the last function in the file; stop at its closing brace at column zero.
    let end = region.find("\n}\n").expect("the body must close at column zero");
    let body = &region[..end];

    for forbidden in [
        "DeviceBuf::alloc",
        ".write(",
        ".read(",
        "capture_on",
        "pinned_alloc",
        "pinned_free",
        "h2d_async",
        "d2h_async",
        ".sync(",
        "read_block",
        "read_topk",
    ] {
        assert!(
            !body.contains(forbidden),
            "the captured body must not contain '{forbidden}': capture forbids allocation, \
             host round trips and synchronisation (I-G3/I-P4)"
        );
    }
    for required in [
        "narrow_f32_bf16_device",
        "act_quant_dynamic",
        "write_mla_params",
        "read_mla_params",
        "dequant_block_f32",
        "encode_row_device",
        "write_indexer_k_params",
        "topk_indices_params",
    ] {
        assert!(
            body.contains(required),
            "the captured body must launch '{required}' (E4's assembly table)"
        );
    }
    assert_eq!(CAPTURE_OPS.len(), 9, "the capture op table and the body must agree");
    assert!(!STEP_GAPS.is_empty(), "the honest gap list must not be empty");
    eprintln!("mimo26f-e4-capture-legality OK forbidden=0 ops={}", CAPTURE_OPS.len());
}

#[test]
fn e4_capture_window_refuses_a_host_round_trip() {
    let stream = Stream::new_nonblocking().expect("stream");
    let mut buf = dev_buf(16);

    // Constructive negative (reused from the primitive tests): a device write inside the window is
    // refused by the guard, before the captured graph could be silently invalidated.
    let err = match Graph::capture_on(&stream, || buf.write(0, &[1u8, 2, 3, 4])) {
        Ok(_) => panic!("a device write inside a capture window must be refused"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("illegal during graph capture"),
        "the refusal must name the capture guard: {err}"
    );

    let err = match Graph::capture_on(&stream, || {
        let _ = DeviceBuf::alloc(16)?;
        Ok(())
    }) {
        Ok(_) => panic!("a device allocation inside a capture window must be refused"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("illegal during graph capture"),
        "the allocation refusal must name the capture guard: {err}"
    );
    eprintln!("mimo26f-e4-window-negative OK write=refused alloc=refused");
}

#[test]
fn e4_device_step_is_a_named_refusal_in_stub() {
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("mimo26f-e4-stub SKIP: this is a CUDA build, the capture is the node gate");
        return;
    }
    let stream = Stream::new_nonblocking().expect("stream");
    let cfg = fp8_cfg();
    let stride = 1024;
    let inputs = build_inputs(
        &layer_data(),
        &signal(stride as usize, 0x5A),
        &vec![1u8; stride as usize],
    );
    let err = match EngineDeviceStep::capture(
        &stream,
        cfg,
        8,
        &(0..8u32).collect::<Vec<u32>>(),
        BUCKET,
        TOPK,
        inputs,
    ) {
        Ok(_) => panic!("a declarations-only build has no device step"),
        Err(e) => e,
    };
    let text = err.to_string();
    assert!(
        text.contains("device step") && text.contains("CUDA build"),
        "the refusal must name the device step and the missing CUDA build: {text}"
    );
    assert!(
        !text.contains("illegal during graph capture"),
        "the assembly must not trip the capture guard before the missing-device refusal: {text}"
    );
    eprintln!("mimo26f-e4-stub OK refusal=\"device KV requires a CUDA build\"");
}

// ---------------------------------------------------------------------------
// Node-only gate
// ---------------------------------------------------------------------------

#[test]
fn e4_device_step_replays_the_bucket_boundary_and_matches_the_host_twin() {
    if !device_or_skip("step") {
        return;
    }
    let stream = Stream::new_nonblocking().expect("stream");
    let cfg = fp8_cfg();
    let stride = 1u32 << BUCKET;
    let data = layer_data();
    let scores_host = signal(stride as usize, 0x5A);
    let mask_host = vec![1u8; stride as usize];
    let inputs = build_inputs(&data, &scores_host, &mask_host);

    let mut step = EngineDeviceStep::capture(
        &stream,
        cfg.clone(),
        8,
        &(0..8).collect::<Vec<u32>>(),
        BUCKET,
        TOPK,
        inputs,
    )
    .expect("capture the device step");
    assert_eq!(step.written_layers(), LAYERS as usize);
    assert_eq!(step.written_full_layers(), FULL_LAYERS.len());
    assert_eq!(step.stride(), stride);

    // ---- bucket-boundary replay: the same graph, three visible lengths ----
    for valid_len in [511u32, 512, 513] {
        step.replay(
            &stream,
            DecodeParams {
                request: 0,
                position: valid_len - 1,
                valid_len,
            },
        )
        .expect("replay");
        sync_stream(&stream);
        let params = step.read_params().expect("read params");
        assert_eq!(params.valid_len, valid_len, "valid_len must travel in the slot");
        let got = step.read_topk().expect("read top-k");
        let k = TOPK.min(valid_len);
        let mut got_set = got[..k as usize].to_vec();
        got_set.sort_unstable();
        let want = topk_indices_threshold_host(&scores_host, &mask_host, 1, valid_len, k)
            .expect("host top-k");
        let mut want_set = want.clone();
        want_set.sort_unstable();
        assert_eq!(
            got_set, want_set,
            "valid_len {valid_len}: the device index set must equal the host twin exactly"
        );
        assert!(
            got[k as usize..].iter().all(|v| *v == u32::MAX),
            "valid_len {valid_len}: the row tail must be the sentinel, never a stale index"
        );
    }
    eprintln!(
        "mimo26f-e4-bucket-replay detail lengths=511/512/513 captured_graph=one index_set=EXACT \
         tail=sentinel"
    );

    // ---- KV arena vs the host twin, byte for byte ----
    let positions = [0u32, 127, 128, 511];
    let geom = *step.geometry();
    let zero_payloads: Vec<Vec<u8>> = (0..8)
        .map(|_| vec![0u8; geom.block_bytes as usize])
        .collect();
    step.kv_mut()
        .fill_blocks(0, &(0..8).collect::<Vec<u32>>(), &zero_payloads)
        .expect("zero-fill the device arena");
    for &pos in &positions {
        step.replay(
            &stream,
            DecodeParams {
                request: 0,
                position: pos,
                valid_len: pos + 1,
            },
        )
        .expect("replay for the byte gate");
        sync_stream(&stream);
    }
    let host = host_twin(&cfg, &data, &positions, false);
    for physical in 0..8u32 {
        let device = step.read_block(physical).expect("read device block");
        let want = host.block_bytes(physical).expect("read host block");
        if let Some((i, d, h)) = first_byte_difference(&device, want) {
            panic!(
                "mimo26f-e4-kv-bytes: device block {physical} differs from the host twin at byte \
                 {i}: device=0x{d:02x} host=0x{h:02x} (the arena and the host twin must be \
                 byte-identical)"
            );
        }
    }
    eprintln!(
        "mimo26f-e4-kv-bytes detail host_compare=EXACT blocks=8 positions={} \
         block_bytes={} layers={} full={}",
        positions.len(),
        geom.block_bytes,
        LAYERS,
        FULL_LAYERS.len()
    );

    // ---- teeth: a host twin missing one layer must break the comparison ----
    let perturbed = host_twin(&cfg, &data, &positions, true);
    let device0 = step.read_block(0).expect("read device block");
    let perturbed0 = perturbed.block_bytes(0).expect("read perturbed block");
    let diff = first_byte_difference(&device0, perturbed0);
    assert!(
        diff.is_some(),
        "a host twin missing layer 0's MLA rows must differ from the device arena; if not, the \
         byte gate is blind"
    );
    eprintln!(
        "mimo26f-e4-kv-bytes-perturb OK compare=MISMATCH first_diff={}",
        diff.unwrap().0
    );

    eprintln!(
        "mimo26f-e4-step detail bucket={BUCKET} stride={stride} layers={} full={} topk={TOPK} \
         captured=1",
        LAYERS,
        FULL_LAYERS.len()
    );
}
