//! Device-step primitive tests: host twins, contract surface, sandbox-red negatives and
//! capture legality.
//!
//! What the sandbox can prove (this file, `IG_NO_CUDA=1`):
//!   * every new device entry exists, validates its arguments and reports a
//!     declarations-only build as `Err(Fp8Error::Unsupported)` (gate G-E2b-3);
//!   * the *host twins* are correct against independent references and against
//!     Rust models of the CUDA kernel arithmetic, at the contract band the spec
//!     names for each primitive (EXACT / D1 / O10);
//!   * the launch geometry is inside the CUDA grid limits (negative N3b);
//!   * the writer/reader pairing for the indexer K zero-scale gap;
//!   * the capture window refuses a host round trip (negative N5).
//!
//! What the sandbox CANNOT prove: the *device numerics*. No GPU exists here, so
//! the device-vs-host comparisons below run only when `mimo26f_kernels::is_stub_build()`
//! is false; on a node they execute for real, and here they print a named SKIP.
//! `IG_MIMO26F_REQUIRE_DEVICE=1` turns every one of those SKIPs into a hard failure
//! so a node run cannot pass by silently skipping.
//!
//! The `*_model` functions are line-by-line Rust transcriptions of the CUDA
//! kernels in `cuda/mimo26f_{norm,elementwise,lm_head}.cu`. They exist so the
//! negative mutations (wrong eps, f32 accumulator, narrowed activation, strided
//! payload) can be made red without a device; they are not a second contract.

#![allow(clippy::needless_range_loop)]
// clippy 1.98 added `chunks_exact_to_as_chunks`; one existing helper uses
// `chunks_exact(2)`. E5 touched no kernels test, so the new lint is allowed here
// (with `unknown_lints` so an older clippy still passes the `-D warnings` gate).
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use mimo26f_kernels::mimo26f::{
    dequant, elementwise, indexer_k, kv_dev::KvGeometry, lm_head, norm,
};
use mimo26f_kernels::host::{DeviceBuf, Event, Graph, Stream};
use mimo26f_kernels::{Fp8Error, Fp8Result};

/// Contract bands for the norm and lm_head primitives.
const NORM_D1_BAND: f32 = 3.0e-2;
const NORM_TIGHT_BAND: f32 = 1.0e-4;
const LM_HEAD_DRIFT_GATE: f32 = 1.0e-4;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A pinned (mapped) buffer: works in a declarations-only build (`cudaMalloc`
/// fails there by design) and is still device-visible on hardware, so the same
/// fixture runs on both sides of the stub/device boundary.
fn dev_buf(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// `true` when a real device is present; otherwise skip loudly (or fail hard when
/// `IG_MIMO26F_REQUIRE_DEVICE=1`).
fn device_or_skip(name: &str) -> bool {
    if !mimo26f_kernels::is_stub_build() {
        return true;
    }
    if std::env::var("IG_MIMO26F_REQUIRE_DEVICE").as_deref() == Ok("1") {
        panic!(
            "mimo26f-e2b-{name}: device numerics are required (IG_MIMO26F_REQUIRE_DEVICE=1) \
             but this is a declarations-only build"
        );
    }
    eprintln!(
        "mimo26f-e2b-{name} SKIP: declarations-only build; the device numerics need a node GPU run"
    );
    false
}

/// Order the explicit stream's work before a blocking host read. `DeviceBuf::read`
/// syncs the per-thread stream, which is not where an explicit `Stream` lands.
fn sync_stream(stream: &Stream) {
    let ev = Event::new_disable_timing().expect("event");
    ev.record(stream).expect("record");
    ev.sync().expect("event sync");
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        m = m.max((x - y).abs() / y.abs().max(1.0e-6));
    }
    m
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

/// Deterministic non-trivial signal, used wherever a fixture must not be all-zero.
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

// ---------------------------------------------------------------------------
// Rust transcriptions of the CUDA kernel arithmetic (negative-test vehicles)
// ---------------------------------------------------------------------------

/// `cuda/mimo26f_norm.cu`: 256-lane f32 tree reduction, then `x / sqrt(mean + eps) * w`.
fn rms_norm_device_model(x: &[f32], w: &[f32], rows: u32, width: u32, eps: f32) -> Vec<f32> {
    const THREADS: usize = 256;
    let (r, c) = (rows as usize, width as usize);
    let mut out = vec![0.0f32; r * c];
    for row in 0..r {
        let base = row * c;
        let mut red = [0.0f32; THREADS];
        for i in 0..c {
            let v = x[base + i];
            red[i % THREADS] += v * v;
        }
        let mut off = THREADS / 2;
        while off > 0 {
            for t in 0..off {
                red[t] += red[t + off];
            }
            off >>= 1;
        }
        let mean = red[0] / width as f32;
        let denom = (mean + eps).sqrt();
        for i in 0..c {
            out[base + i] = (x[base + i] / denom) * w[i];
        }
    }
    out
}

/// `cuda/mimo26f_elementwise.cu::mimo26f_add_in_place_kernel`.
fn add_in_place_device_model(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

/// `mimo26f_accumulate_scaled_kernel`: separate `__dmul_rn` and `__dadd_rn`
/// roundings (Rust does not contract, so this is literally two operations).
fn accumulate_scaled_device_model(acc: &mut [f64], src: &[f32], weight: f64) {
    for (a, s) in acc.iter_mut().zip(src) {
        *a += weight * (*s as f64);
    }
}

/// The FMA-contracted variant: what nvcc would emit for a bare `a + w * x` under
/// `--fmad=true`. Negative N2's discriminating half.
fn accumulate_scaled_contracted_model(acc: &mut [f64], src: &[f32], weight: f64) {
    for (a, s) in acc.iter_mut().zip(src) {
        *a = weight.mul_add(*s as f64, *a);
    }
}

/// `mimo26f_narrow_f64_f32_kernel` / `mimo26f_narrow_f32_bf16_kernel` / `mimo26f_fill_f32_kernel`.
fn narrow_f64_f32_device_model(acc: &[f64]) -> Vec<f32> {
    acc.iter().map(|a| *a as f32).collect()
}

fn narrow_f32_bf16_device_model(x: &[f32]) -> Vec<u16> {
    x.iter().map(|v| dequant::f32_to_bf16_rne(*v)).collect()
}

/// `mimo26f_lm_head_gemv_kernel`: f32 FMA accumulation, warp reduction (a plain
/// f32 sum reproduces the rounding sequence for the purpose of the drift band).
fn lm_head_device_model(h: &[f32], w: &[u16], rows: u32, hidden: u32, out_dim: u32) -> Vec<f32> {
    let (r, c, o) = (rows as usize, hidden as usize, out_dim as usize);
    let mut out = vec![0.0f32; r * o];
    for row in 0..r {
        for col in 0..o {
            let mut lane_sums = [0.0f32; 32];
            for i in 0..c {
                let wv = dequant::bf16_to_f32(w[col * c + i]);
                lane_sums[i % 32] = wv.mul_add(h[row * c + i], lane_sums[i % 32]);
            }
            let mut sum = 0.0f32;
            for v in lane_sums {
                sum += v;
            }
            out[row * o + col] = sum;
        }
    }
    out
}

/// Negative N3a's bad variant: the activation narrowed to bf16 before the dot.
fn lm_head_narrowed_activation_model(
    h: &[f32],
    w: &[u16],
    rows: u32,
    hidden: u32,
    out_dim: u32,
) -> Vec<f32> {
    let narrowed: Vec<f32> = h
        .iter()
        .map(|v| dequant::bf16_to_f32(dequant::f32_to_bf16_rne(*v)))
        .collect();
    lm_head_device_model(&narrowed, w, rows, hidden, out_dim)
}

/// The BF16 arena row with a stride-1 payload write (negative N4b's bad variant):
/// each bf16 lands in one byte instead of the two-byte slot.
fn encode_row_bf16_stride_one_bad(k: &[f32]) -> Vec<u8> {
    let mut row = vec![0u8; indexer_k::INDEXER_K_BF16_ROW_BYTES];
    for (i, v) in k.iter().enumerate() {
        row[i] = dequant::f32_to_bf16_rne(*v).to_le_bytes()[0];
    }
    row[indexer_k::INDEXER_K_BF16_PAYLOAD_BYTES
        ..indexer_k::INDEXER_K_BF16_PAYLOAD_BYTES + 4]
        .copy_from_slice(&1.0f32.to_le_bytes());
    row
}

// ===========================================================================
// 1. RMSNorm
// ===========================================================================

fn norm_fixture(width: u32) -> (Vec<f32>, Vec<f32>) {
    // mean(x^2) must stay below ~1e-4, otherwise eps is swamped and negative N1
    // is vacuous. The 3e-3 scale brings the ~16 mean square
    // of `signal` down to ~1.5e-4.
    let x: Vec<f32> = signal(width as usize, 0x51A7)
        .into_iter()
        .map(|v| v * 3.0e-3)
        .collect();
    let w: Vec<f32> = signal(width as usize, 0xBEEF)
        .into_iter()
        .map(|v| 0.5 + 0.1 * v)
        .collect();
    (x, w)
}

/// G-E2b-4 (host model half) + negative N1.
#[test]
fn e2b_rms_norm_eps_is_explicit_and_the_two_epsilons_differ() {
    // (width, family, correct eps): the q_a/kv_a widths use the 1e-6 class
    // default, the trunk widths use config.rms_norm_eps = 1e-5.
    let cases: [(u32, &str, f32); 2] = [
        (512, "q_a_layernorm/kv_a_layernorm", norm::CLASS_DEFAULT_EPS),
        (2048, "q_a_layernorm/kv_a_layernorm", norm::CLASS_DEFAULT_EPS),
    ];
    for (width, family, eps) in cases {
        let (x, w) = norm_fixture(width);
        let mut host = vec![0.0f32; width as usize];
        norm::rms_norm_host(&x, &w, 1, width, eps, &mut host).expect("host norm");
        let model = rms_norm_device_model(&x, &w, 1, width, eps);

        let rel_correct = max_rel(&model, &host);
        assert!(
            rel_correct <= NORM_TIGHT_BAND,
            "rms norm eps: width={width} family={family} uses {eps} and the f32 device model \
             must stay inside the tight band {NORM_TIGHT_BAND}; rel={rel_correct}"
        );

        // Discriminating power: the trunk eps on a q_a/kv_a-width row.
        let wrong = rms_norm_device_model(&x, &w, 1, width, 1.0e-5);
        let rel_wrong = max_rel(&wrong, &host);
        assert!(
            rel_wrong > NORM_TIGHT_BAND,
            "rms norm eps: width={width} uses {eps} ({family}), not 1e-5 (config.rms_norm_eps); \
             the wrong-eps variant must exceed the band {NORM_TIGHT_BAND}, got rel={rel_wrong}"
        );
        assert!(
            rel_wrong > rel_correct,
            "rms norm eps: width={width} family={family}: wrong-eps rel={rel_wrong} must exceed \
             correct-eps rel={rel_correct}"
        );
        eprintln!(
            "mimo26f-e2b-norm-host OK width={width} family={family} eps={eps} \
             max_rel={rel_correct} wrong_eps_rel={rel_wrong} band={NORM_TIGHT_BAND}"
        );
    }
}

/// G-E2b-4: the host twin sits inside the contract D1 band of the f32 device model.
#[test]
fn e2b_rms_norm_host_matches_the_f32_model_within_d1() {
    for width in [512u32, 2048, 6144] {
        let (x, w) = norm_fixture(width);
        let mut host = vec![0.0f32; width as usize];
        norm::rms_norm_host(&x, &w, 1, width, 1.0e-5, &mut host).unwrap();
        let model = rms_norm_device_model(&x, &w, 1, width, 1.0e-5);
        let rel = max_rel(&model, &host);
        assert!(rel <= NORM_D1_BAND, "width={width} rel={rel} > D1 {NORM_D1_BAND}");
        eprintln!("mimo26f-e2b-norm-host OK width={width} max_rel={rel} band={NORM_D1_BAND}");
    }
}

#[test]
fn e2b_rms_norm_device_entry_validates_and_stubs() {
    let stream = Stream::new_nonblocking().unwrap();
    let x = dev_buf(512 * 4);
    let w = dev_buf(512 * 4);
    let mut out = dev_buf(512 * 4);
    // Wrong width in the weight buffer is refused before any launch.
    let short_w = dev_buf(511 * 4);
    assert!(norm::rms_norm_device(&stream, &x, &short_w, &mut out, 1, 512, 1.0e-6).is_err());
    // eps must be positive and finite.
    assert!(norm::rms_norm_device(&stream, &x, &w, &mut out, 1, 512, 0.0).is_err());
    if mimo26f_kernels::is_stub_build() {
        let err = norm::rms_norm_device(&stream, &x, &w, &mut out, 1, 512, 1.0e-6).unwrap_err();
        assert!(
            matches!(&err, Fp8Error::Unsupported(m) if m.contains("rms norm") && !m.is_empty()),
            "stub must name the primitive, got {err:?}"
        );
        eprintln!("mimo26f-e2b-stub OK entry=rms_norm_device msg={err}");
    }
}

// ===========================================================================
// 2. Element-wise
// ===========================================================================

/// G-E2b-5 (host model half) + negative N2.
#[test]
fn e2b_accumulate_scaled_is_bit_exact_to_the_f64_twin() {
    const SLOTS: usize = 8;
    let n = 32usize;
    let mut src = vec![vec![0.0f32; n]; SLOTS];
    for s in 0..SLOTS {
        // Three binades plus a non-power-of-two weight: the last ulp is then
        // observable, which is what makes FMA contraction visible.
        let mag = 2.0f32.powi(-6 + (s as i32 % 4) * 3);
        for i in 0..n {
            let sign = if (i + s) % 2 == 0 { 1.0 } else { -1.0 };
            src[s][i] = sign * mag * (1.0 + 0.125 * i as f32);
        }
    }
    let weights = [0.3f64, 1.7, 0.11, 2.3, 0.7, 1.3, 0.9, 3.1];

    let mut host_acc = vec![0.0f64; n];
    for s in 0..SLOTS {
        elementwise::accumulate_scaled_host(&mut host_acc, &src[s], weights[s]).unwrap();
    }

    let mut model_acc = vec![0.0f64; n];
    for s in 0..SLOTS {
        accumulate_scaled_device_model(&mut model_acc, &src[s], weights[s]);
    }

    // EXACT at the accumulator level (the device keeps f64 until the final narrow),
    // then EXACT after the narrowing.
    for i in 0..n {
        assert_eq!(
            model_acc[i].to_bits(),
            host_acc[i].to_bits(),
            "accumulate_scaled f64 drift at i={i}: model=0x{:016x} host=0x{:016x} (must be \
             bit-exact; an f32 accumulator changes these bits)",
            model_acc[i].to_bits(),
            host_acc[i].to_bits()
        );
    }
    let host = narrow_f64_f32_device_model(&host_acc);
    let model = narrow_f64_f32_device_model(&model_acc);
    for i in 0..n {
        assert_eq!(
            model[i].to_bits(),
            host[i].to_bits(),
            "accumulate_scaled drift at i={i}: model=0x{:08x} host=0x{:08x} (must be bit-exact)",
            model[i].to_bits(),
            host[i].to_bits()
        );
    }

    // Discriminating power, mutation (a): a vLLM-style f32 accumulator (and f32
    // FMA) must change the narrowed f32 bits. This is the mutation that matters;
    // it is what `__dadd_rn`/`__dmul_rn` on an f64 accumulator buy.
    let mut f32_acc = vec![0.0f32; n];
    for s in 0..SLOTS {
        for (a, v) in f32_acc.iter_mut().zip(&src[s]) {
            *a = (weights[s] as f32).mul_add(*v, *a);
        }
    }
    let differing = (0..n).filter(|&i| f32_acc[i].to_bits() != host[i].to_bits()).count();
    assert!(
        differing > 0,
        "the f32-accumulator variant produced the identical bits; the EXACT gate has no teeth"
    );

    // Mutation (b) FMA contraction: with the real caller's weight
    // (`routed.weights[slot] as f64`, an exact f32 widening) an f32 x f32 product
    // is exact in f64, so contraction is a no-op -- provable, and worth recording.
    let mut contracted_acc = vec![0.0f64; n];
    for s in 0..SLOTS {
        accumulate_scaled_contracted_model(&mut contracted_acc, &src[s], weights[s]);
    }
    let contraction_noop = contracted_acc
        .iter()
        .zip(&host_acc)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    // A full-precision (non-f32-representable) weight plus a cancelling seed does
    // expose the difference, so the intrinsic spelling is not decoration.
    let w = 1.0f64 + 2.0f64.powi(-52);
    let s = 1.0f32 + 2.0f32.powi(-23);
    let rounded = w * s as f64;
    let seed = [-rounded];
    let mut nofma = seed;
    let mut withfma = seed;
    accumulate_scaled_device_model(&mut nofma, &[s], w);
    accumulate_scaled_contracted_model(&mut withfma, &[s], w);
    assert_ne!(
        nofma[0].to_bits(),
        withfma[0].to_bits(),
        "the contraction probe must separate mul+add from fma"
    );
    eprintln!(
        "mimo26f-e2b-elementwise-host OK accumulate=EXACT differing_f32acc={differing} \
         f32_weight_contraction_is_noop={contraction_noop} full_f64_contraction_differs=1"
    );
}

/// G-E2b-5 (host model half): add / narrow / fill / concat are EXACT.
#[test]
fn e2b_elementwise_host_models_are_bit_exact() {
    let src = signal(257, 0x1234);
    let mut dst_host: Vec<f32> = signal(257, 0x9876);
    let mut dst_model = dst_host.clone();
    elementwise::add_in_place_host(&mut dst_host, &src).unwrap();
    add_in_place_device_model(&mut dst_model, &src);
    assert_eq!(
        dst_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        dst_model.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "add must be bit-exact"
    );

    let bf16_model = narrow_f32_bf16_device_model(&src);
    let mut bf16_host = vec![0u16; src.len()];
    elementwise::narrow_f32_bf16_host(&src, &mut bf16_host).unwrap();
    assert_eq!(bf16_host, bf16_model, "f32->bf16 narrowing must be bit-exact");

    let mut filled = vec![0.0f32; 16];
    elementwise::fill_f32_host(&mut filled, -3.5);
    assert!(filled.iter().all(|v| *v == -3.5), "fill must write the constant");
    eprintln!("mimo26f-e2b-elementwise-host OK add=EXACT narrow16=EXACT fill=EXACT");
}

/// The `k_nope || k_rot` head-slice glue:
/// host twin against a hand-built expectation.
#[test]
fn e2b_concat_k_nope_rot_host_glue_is_exact() {
    let (rows, heads, nope, rope, vdim) = (3u32, 4u32, 5u32, 2u32, 3u32);
    let per_head = (nope + vdim) as usize;
    let expanded = signal(rows as usize * heads as usize * per_head, 0xABCD);
    let rot = signal(rows as usize * rope as usize, 0xFEED);
    let mut keys = vec![0.0f32; rows as usize * heads as usize * (nope + rope) as usize];
    let mut values = vec![0.0f32; rows as usize * heads as usize * vdim as usize];
    elementwise::concat_k_nope_rot_host(
        &expanded, &rot, &mut keys, &mut values, rows, heads, nope, rope, vdim,
    )
    .unwrap();

    for r in 0..rows as usize {
        for h in 0..heads as usize {
            for i in 0..nope as usize {
                let want = expanded[(r * heads as usize + h) * per_head + i];
                assert_eq!(keys[(r * heads as usize + h) * (nope + rope) as usize + i], want);
            }
            for i in 0..rope as usize {
                assert_eq!(
                    keys[(r * heads as usize + h) * (nope + rope) as usize + nope as usize + i],
                    rot[r * rope as usize + i]
                );
            }
            for i in 0..vdim as usize {
                assert_eq!(
                    values[(r * heads as usize + h) * vdim as usize + i],
                    expanded[(r * heads as usize + h) * per_head + nope as usize + i]
                );
            }
        }
    }
    eprintln!("mimo26f-e2b-concat-host OK kind=k_nope||k_rot exact=1");
}

#[test]
fn e2b_elementwise_device_entries_validate_and_stub() {
    let stream = Stream::new_nonblocking().unwrap();
    let mut a = dev_buf(64);
    let b = dev_buf(64);
    let mut kout = dev_buf(64);
    let mut vout = dev_buf(64);
    assert!(elementwise::add_in_place_device(&stream, &mut a, &b, 0).is_err());
    assert!(elementwise::accumulate_scaled_device(&stream, &mut a, &b, f64::NAN, 4).is_err());
    assert!(elementwise::fill_f32_device(&stream, &mut a, 1.0, 0).is_err());
    assert!(elementwise::concat_k_nope_rot_device(
        &stream, &a, &b, &mut kout, &mut vout, 0, 4, 5, 2, 3
    )
    .is_err());

    if mimo26f_kernels::is_stub_build() {
        let entries: [(&str, Fp8Result<()>); 6] = [
            (
                "add_in_place",
                elementwise::add_in_place_device(&stream, &mut a, &b, 4),
            ),
            (
                "accumulate_scaled",
                elementwise::accumulate_scaled_device(&stream, &mut a, &b, 1.0, 4),
            ),
            (
                "narrow_f64_f32",
                elementwise::narrow_f64_f32_device(&stream, &b, &mut a, 4),
            ),
            (
                "narrow_f32_bf16",
                elementwise::narrow_f32_bf16_device(&stream, &b, &mut a, 4),
            ),
            (
                "fill_f32",
                elementwise::fill_f32_device(&stream, &mut a, 1.0, 4),
            ),
            (
                "concat_k_nope_rot",
                elementwise::concat_k_nope_rot_device(
                    &stream, &a, &b, &mut kout, &mut vout, 1, 4, 5, 2, 3,
                ),
            ),
        ];
        let mut named = 0;
        for (name, res) in entries {
            match res {
                Err(Fp8Error::Unsupported(msg)) => {
                    assert!(!msg.is_empty(), "{name}: empty stub message");
                    named += 1;
                }
                other => panic!("{name}: stub must return Unsupported, got {other:?}"),
            }
        }
        // silu_mul is the expert-path re-export, and it must resolve in this build too.
        let res = elementwise::silu_mul_device(&stream, &a, &b, &mut kout, 4);
        assert!(matches!(res, Err(Fp8Error::Unsupported(_))), "silu_mul stub: {res:?}");
        eprintln!("mimo26f-e2b-stub OK entries={}", named + 1);
    }
}

// ===========================================================================
// 3. BF16 lm_head GEMV
// ===========================================================================

/// O10 host-twin check: `gemv_bf16_host` against a direct f64 inner product
/// (the same loop `forward::lm_head_logits` runs).
#[test]
fn e2b_lm_head_host_twin_matches_a_direct_f64_inner_product() {
    let (rows, hidden, out_dim) = (1u32, 64u32, 37u32);
    let h = signal(hidden as usize, 0x0F0F);
    let wf = signal(out_dim as usize * hidden as usize, 0x1111);
    let w: Vec<u16> = wf.iter().map(|v| dequant::f32_to_bf16_rne(*v)).collect();
    let mut got = vec![0.0f32; out_dim as usize];
    lm_head::gemv_bf16_host(&h, &w, rows, hidden, &mut got).unwrap();
    for o in 0..out_dim as usize {
        let mut acc = 0.0f64;
        for c in 0..hidden as usize {
            acc += h[c] as f64 * dequant::bf16_to_f32(w[o * hidden as usize + c]) as f64;
        }
        assert_eq!(got[o].to_bits(), (acc as f32).to_bits(), "logit {o}");
    }
    // Shape guard: a ragged weight is refused.
    assert!(lm_head::gemv_bf16_host(&h, &w[..5], rows, hidden, &mut got).is_err());
    eprintln!("mimo26f-e2b-lm-head-host OK top1_gap=0 f64_twin=EXACT");
}

/// Negative N3b: the launch geometry must fit the CUDA grid limits.
///
/// `rows = vocab = 154880` is the stress input the spec's N3b names. The ds4-ref
/// axis assignment (`(out_dim/8, rows, 1)`) puts 154880 on `gridDim.y`, which is
/// capped at 65535 and could never launch.
#[test]
fn e2b_lm_head_launch_geometry_fits_the_cuda_grid_limits() {
    let vocab = 154_880u32;
    let (gx, gy, gz) = lm_head::launch_dims(vocab, vocab);
    assert!(
        (gx as u64) <= lm_head::CUDA_GRID_X_MAX,
        "lm_head launch: gridDim.x={gx} exceeds the CUDA limit {} (vocab={vocab})",
        lm_head::CUDA_GRID_X_MAX
    );
    assert!(
        gy <= lm_head::CUDA_GRID_Y_MAX,
        "lm_head launch: gridDim.y={gy} exceeds the CUDA limit {} (vocab={vocab}); \
         put rows on blockIdx.x",
        lm_head::CUDA_GRID_Y_MAX
    );
    assert!(gz <= lm_head::CUDA_GRID_Z_MAX, "lm_head launch: gridDim.z={gz} exceeds 65535");
    // The geometry must also cover every output column exactly once.
    assert_eq!(
        gy as u64 * lm_head::LM_HEAD_WARPS_PER_BLOCK as u64,
        vocab as u64,
        "the column groups must tile the vocabulary"
    );
    assert_eq!(
        lm_head::launch_dims(1, vocab),
        (1, vocab / lm_head::LM_HEAD_WARPS_PER_BLOCK, 1)
    );

    // The rejected ds4-ref axis assignment is illegal, not merely different.
    let ds4_geometry = (vocab / lm_head::LM_HEAD_WARPS_PER_BLOCK, vocab, 1u32);
    assert!(
        ds4_geometry.1 > lm_head::CUDA_GRID_Y_MAX,
        "the ds4-ref axis assignment ({ds4_geometry:?}) must be rejected"
    );
    eprintln!(
        "mimo26f-e2b-lm-head-geometry OK dims=({gx},{gy},{gz}) caps=(2^31-1,65535,65535)"
    );
}

/// Negative N3a: the activation must stay f32. Narrowing it to bf16 must either
/// flip top-1 or push the drift past the O10 gate.
#[test]
fn e2b_lm_head_does_not_narrow_the_activation() {
    let (rows, hidden, out_dim) = (1u32, 128u32, 256u32);
    let h = signal(hidden as usize, 0x2222);
    let wf = signal(out_dim as usize * hidden as usize, 0x3333);
    let w: Vec<u16> = wf.iter().map(|v| dequant::f32_to_bf16_rne(*v)).collect();

    let mut host = vec![0.0f32; out_dim as usize];
    lm_head::gemv_bf16_host(&h, &w, rows, hidden, &mut host).unwrap();
    let amax = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));

    let good = lm_head_device_model(&h, &w, rows, hidden, out_dim);
    let drift_good = max_abs(&good, &host) / amax;
    assert!(
        drift_good <= LM_HEAD_DRIFT_GATE,
        "lm_head f32 activation drift={drift_good} > gate={LM_HEAD_DRIFT_GATE}"
    );

    let narrowed = lm_head_narrowed_activation_model(&h, &w, rows, hidden, out_dim);
    let drift_bad = max_abs(&narrowed, &host) / amax;
    let top1 = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    let (d_top, h_top) = (top1(&narrowed), top1(&host));
    assert!(
        drift_bad > LM_HEAD_DRIFT_GATE || d_top != h_top,
        "lm_head drift={drift_bad} <= gate={LM_HEAD_DRIFT_GATE} and top1 device={d_top} \
         host={h_top}; the activation must stay f32, only the weight is bf16"
    );
    eprintln!(
        "mimo26f-e2b-lm-head-narrow OK activation=narrowed drift={drift_bad} gate={LM_HEAD_DRIFT_GATE} \
         top1_device={d_top} top1_host={h_top} good_drift={drift_good}"
    );
}

#[test]
fn e2b_lm_head_device_entry_validates_and_stubs() {
    let stream = Stream::new_nonblocking().unwrap();
    let weight = dev_buf(64 * 8 * 2);
    let hidden = dev_buf(8 * 4);
    let mut out = dev_buf(64 * 4);
    assert!(lm_head::lm_head_gemv_device(&stream, &weight, &hidden, &mut out, 1, 8, 60).is_err());
    assert!(lm_head::lm_head_gemv_device(&stream, &weight, &hidden, &mut out, 0, 8, 64).is_err());
    if mimo26f_kernels::is_stub_build() {
        let err = lm_head::lm_head_gemv_device(&stream, &weight, &hidden, &mut out, 1, 8, 64)
            .unwrap_err();
        assert!(
            matches!(&err, Fp8Error::Unsupported(m) if m.contains("lm_head gemv")),
            "stub must name the primitive, got {err:?}"
        );
        eprintln!("mimo26f-e2b-stub OK entry=lm_head_gemv_device msg={err}");
    }
}

// ===========================================================================
// 4. indexer K encode / decode / gather
// ===========================================================================

#[test]
fn e2b_indexer_row_widths_are_exact() {
    assert_eq!(indexer_k::IndexerKRow::Fp8E4m3Ue8m0.row_bytes(), 132);
    assert_eq!(indexer_k::IndexerKRow::Fp8E4m3Ue8m0.payload_bytes(), 128);
    assert_eq!(indexer_k::IndexerKRow::Fp8E4m3Ue8m0.scale_offset(), 128);
    assert_eq!(indexer_k::IndexerKRow::Fp8E4m3Ue8m0.scale_bytes(), 4);
    assert_eq!(indexer_k::IndexerKRow::Bf16UnitScale.row_bytes(), 260);
    assert_eq!(indexer_k::IndexerKRow::Bf16UnitScale.payload_bytes(), 256);
    assert_eq!(indexer_k::IndexerKRow::Bf16UnitScale.scale_offset(), 256);
    assert_eq!(indexer_k::IndexerKRow::Bf16UnitScale.scale_bytes(), 4);
    assert_eq!(indexer_k::IndexerKRow::Fp8E4m3Ue8m0.device_code(), 0);
    assert_eq!(indexer_k::IndexerKRow::Bf16UnitScale.device_code(), 1);
}

/// G-E2b-8 host half + negative N4b: the host rows are byte-exact against a
/// hand-built expectation, and a stride-1 payload is not.
#[test]
fn e2b_indexer_row_bytes_are_exact() {
    let k = signal(indexer_k::INDEXER_K_DIM as usize, 0x4444);

    // BF16: 128 little-endian bf16 pairs then 1.0f32.
    let mut bf16_row = vec![0u8; indexer_k::INDEXER_K_BF16_ROW_BYTES];
    let s = indexer_k::encode_row_bf16(&k, &mut bf16_row).unwrap();
    assert_eq!(s, indexer_k::INDEXER_K_BF16_SCALE);
    for i in 0..k.len() {
        let want = dequant::f32_to_bf16_rne(k[i]).to_le_bytes();
        assert_eq!(&bf16_row[i * 2..i * 2 + 2], &want, "bf16 payload byte {i}");
    }
    assert_eq!(
        f32::from_le_bytes([bf16_row[256], bf16_row[257], bf16_row[258], bf16_row[259]]),
        1.0
    );
    let mut back = vec![0.0f32; indexer_k::INDEXER_K_DIM as usize];
    indexer_k::decode_row_bf16(&bf16_row, &mut back).unwrap();
    assert_eq!(
        back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        k.iter()
            .map(|v| dequant::bf16_to_f32(dequant::f32_to_bf16_rne(*v)).to_bits())
            .collect::<Vec<_>>()
    );

    // The stride-1 mutation lands different bytes inside the payload.
    let bad = encode_row_bf16_stride_one_bad(&k);
    let first_diff = (0..bad.len()).find(|&i| bad[i] != bf16_row[i]);
    assert!(
        first_diff.is_some(),
        "indexer K row kind=Bf16UnitScale: the stride-1 payload must differ (row_bytes=260, payload=256)"
    );
    eprintln!(
        "mimo26f-e2b-indexer-row-host OK kind=Bf16UnitScale row_bytes=260 bytes_exact=1 \
         bad_first_diff={}",
        first_diff.unwrap()
    );

    // FP8: the host encoder is exactly narrow-to-bf16 then the FP8 block quantiser.
    let mut fp8_row = vec![0u8; indexer_k::INDEXER_K_ROW_BYTES];
    let scale = indexer_k::encode_row(&k, &mut fp8_row).unwrap();
    let mut bf16 = vec![0u16; k.len()];
    elementwise::narrow_f32_bf16_host(&k, &mut bf16).unwrap();
    let mut payload = vec![0u8; 128];
    let mut scales = [0.0f32; 1];
    mimo26f_kernels::mimo26f::act_quant::act_quant_dynamic_host(
        &bf16,
        &mut payload,
        &mut scales,
        1,
        128,
        mimo26f_kernels::Fp8ScaleFmt::Ue8m0,
    )
    .unwrap();
    assert_eq!(&fp8_row[..128], &payload[..]);
    assert_eq!(
        f32::from_le_bytes([fp8_row[128], fp8_row[129], fp8_row[130], fp8_row[131]]),
        scales[0]
    );
    assert_eq!(scale, scales[0]);
    eprintln!(
        "mimo26f-e2b-indexer-row-host OK kind=Fp8E4m3Ue8m0 row_bytes=132 bytes_exact=1 scale={scale}"
    );
}

/// Negative N4c: the narrowing must be RNE, not truncation.
#[test]
fn e2b_indexer_bf16_narrowing_is_rne() {
    // Strictly above the bf16 midpoint 1 + 2^-8 (bf16 has 7 mantissa bits): RNE
    // goes up to 1 + 2^-7, a truncating conversion stays at 1.0. (At the midpoint
    // itself both agree on 1.0, so the midpoint is not a usable probe.)
    let mut x = vec![0.0f32; 8];
    x[5] = 1.0 + 2.0f32.powi(-8) + 2.0f32.powi(-16);
    let mut got = vec![0u16; x.len()];
    elementwise::narrow_f32_bf16_host(&x, &mut got).unwrap();
    let rne = dequant::f32_to_bf16_rne(x[5]);
    assert_eq!(got[5], rne);
    assert_eq!(
        got[5], 0x3F81,
        "f32->bf16 narrowing is not RNE at i=5: host=0x{:04x} rne=0x{:04x}",
        got[5], rne
    );
    // The truncating mutation (round toward zero) is a different code.
    let bits = x[5].to_bits();
    let truncated = (bits >> 16) as u16;
    assert_ne!(truncated, got[5], "truncation must differ from RNE at this probe");
    eprintln!(
        "mimo26f-e2b-indexer-narrow-host OK mode=RNE i=5 rne=0x{:04x} rz=0x{truncated:04x}",
        got[5]
    );
}

/// Negative N4a (rewritten): a non-power-of-two *non-zero* scale is refused.
#[test]
fn e2b_indexer_row_carries_the_ue8m0_scale() {
    let mut row = vec![0u8; indexer_k::INDEXER_K_ROW_BYTES];
    row[indexer_k::INDEXER_K_SCALE_OFFSET..indexer_k::INDEXER_K_SCALE_OFFSET + 4]
        .copy_from_slice(&2.5f32.to_le_bytes());
    let err = indexer_k::row_scale(&row).unwrap_err();
    assert!(
        matches!(&err, Fp8Error::InvalidArgument(m) if m.contains("power of two")),
        "indexer K scale must be a power of two (UE8M0); got 0x{:08x} (2.5) at row[128..132] \
         of a 132-byte row; err={err:?}",
        2.5f32.to_bits()
    );
    eprintln!("mimo26f-e2b-indexer-scale OK non_power_of_two reject=1");
}

/// A zero scale is refused by the reader, and the
/// writer guarantees a non-zero payload never emits one.
#[test]
fn e2b_indexer_row_rejects_a_zero_scale() {
    let mut row = vec![0u8; indexer_k::INDEXER_K_ROW_BYTES];
    row[0] = 0x38; // a non-zero e4m3 payload
    let err = indexer_k::row_scale(&row).unwrap_err();
    assert!(
        matches!(&err, Fp8Error::InvalidArgument(m) if m.contains("zero scale")),
        "a zero indexer K scale must be refused, got {err:?}"
    );
    let mut decoded = vec![0.0f32; 128];
    assert!(indexer_k::decode_row(&row, &mut decoded).is_err());

    // The writer half is a *paired* guarantee, not a blanket zero rejection: an
    // all-zero payload may (and does) carry a positive scale from the quantiser's epsilon floor.
    assert!(indexer_k::writer_scale_is_consistent(&[0u8; 128], 0.0).is_ok());
    let mut nonzero = [0u8; 128];
    nonzero[7] = 0x01;
    assert!(indexer_k::writer_scale_is_consistent(&nonzero, 0.0).is_err());
    assert!(indexer_k::writer_scale_is_consistent(&nonzero, 1.0).is_ok());
    // Sign-only bytes are a zero payload in both formats.
    let mut neg_zero = [0u8; 128];
    neg_zero[3] = 0x80;
    assert!(indexer_k::writer_scale_is_consistent(&neg_zero, 0.0).is_ok());

    // End to end: the real writer's all-zero row is accepted by the hardened reader.
    let mut zero_row = vec![0u8; indexer_k::INDEXER_K_ROW_BYTES];
    let scale = indexer_k::encode_row(&[0.0f32; 128], &mut zero_row).unwrap();
    assert!(scale > 0.0, "the quantiser's epsilon floor must keep an all-zero block's scale non-zero");
    assert!(indexer_k::row_scale(&zero_row).is_ok());
    eprintln!("mimo26f-e2b-indexer-zero-scale OK reader_rejects=1 writer_paired=1 zero_block_scale={scale}");
}

/// The gather host twin decodes through
/// the arena geometry exactly like `forward.rs:850-862`.
#[test]
fn e2b_indexer_gather_host_matches_direct_decodes() {
    for kind in [
        indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        indexer_k::IndexerKRow::Bf16UnitScale,
    ] {
        let row_bytes = kind.row_bytes() as u32;
        // block_tokens = 1 so each global position lands in its own physical
        // block, which is what makes the table resolution observable.
        let geom = KvGeometry {
            blocks: 2,
            table_stride: 2,
            block_tokens: 1,
            layers: 1,
            full_layers: 1,
            per_token_mla: 12,
            pass_bytes: 4,
            scale_bytes: 4,
            rot_bytes: 4,
            mla_region_bytes: 12,
            row_bytes,
            block_bytes: 12 + row_bytes as u64,
        };
        geom.validate().unwrap();
        let mut arena = vec![0u8; geom.block_bytes as usize * 2];
        let table = [0u32, 1u32];
        let mut expected = vec![0.0f32; 2 * 128];
        for p in 0..2u32 {
            let k: Vec<f32> = signal(128, 0x5000 + p);
            let mut row = vec![0u8; row_bytes as usize];
            match kind {
                indexer_k::IndexerKRow::Fp8E4m3Ue8m0 => {
                    indexer_k::encode_row(&k, &mut row).unwrap();
                }
                indexer_k::IndexerKRow::Bf16UnitScale => {
                    indexer_k::encode_row_bf16(&k, &mut row).unwrap();
                }
            }
            let off = geom.indexer_offset(p, 0, 0).unwrap() as usize;
            arena[off..off + row.len()].copy_from_slice(&row);
            let dst = &mut expected[p as usize * 128..(p as usize + 1) * 128];
            match kind {
                indexer_k::IndexerKRow::Fp8E4m3Ue8m0 => indexer_k::decode_row(&row, dst).unwrap(),
                indexer_k::IndexerKRow::Bf16UnitScale => {
                    indexer_k::decode_row_bf16(&row, dst).unwrap()
                }
            }
        }
        let mut got = vec![0.0f32; 2 * 128];
        indexer_k::gather_rows_host(&arena, &table, &geom, 0, 0, 2, kind, &mut got).unwrap();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "gather mismatch for {kind:?}"
        );
        // A row-width mismatch between the format and the arena is refused.
        let other = match kind {
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0 => indexer_k::IndexerKRow::Bf16UnitScale,
            indexer_k::IndexerKRow::Bf16UnitScale => indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        };
        assert!(
            indexer_k::gather_rows_host(&arena, &table, &geom, 0, 0, 2, other, &mut got).is_err(),
            "a row-width mismatch must be refused"
        );
        eprintln!("mimo26f-e2b-gather-host OK kind={kind:?} rows=2 exact=1");
    }
}

#[test]
fn e2b_indexer_device_entries_validate_and_stub() {
    let stream = Stream::new_nonblocking().unwrap();
    let k = dev_buf(128 * 4);
    let mut row = dev_buf(260);
    let mut scratch = dev_buf(256);
    let mut out = dev_buf(128 * 4);
    let arena = dev_buf(1024);
    let table = dev_buf(8);
    let geom = KvGeometry {
        blocks: 1,
        table_stride: 1,
        block_tokens: 1,
        layers: 1,
        full_layers: 1,
        per_token_mla: 12,
        pass_bytes: 4,
        scale_bytes: 4,
        rot_bytes: 4,
        mla_region_bytes: 12,
        row_bytes: 132,
        block_bytes: 12 + 132,
    };
    if mimo26f_kernels::is_stub_build() {
        let entries: [(&str, Fp8Result<()>); 3] = [
            (
                "encode_row",
                indexer_k::encode_row_device(
                    &stream,
                    &k,
                    &mut row,
                    &mut scratch,
                    indexer_k::IndexerKRow::Bf16UnitScale,
                ),
            ),
            (
                "decode_row",
                indexer_k::decode_row_device(
                    &stream,
                    &row,
                    &mut out,
                    indexer_k::IndexerKRow::Bf16UnitScale,
                ),
            ),
            (
                "gather_rows",
                indexer_k::gather_rows_device(
                    &stream,
                    &arena,
                    &table,
                    &mut out,
                    &geom,
                    0,
                    0,
                    1,
                    indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
                ),
            ),
        ];
        for (name, res) in entries {
            match res {
                Err(Fp8Error::Unsupported(msg)) => assert!(!msg.is_empty(), "{name}: empty message"),
                other => panic!("{name}: stub must return Unsupported, got {other:?}"),
            }
        }
        eprintln!("mimo26f-e2b-stub OK entries=3 indexer_k");
    } else {
        // On a device the geometry mismatch must be refused before any launch.
        let bad = KvGeometry { row_bytes: 260, ..geom };
        assert!(indexer_k::gather_rows_device(
            &stream,
            &arena,
            &table,
            &mut out,
            &bad,
            0,
            0,
            1,
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        )
        .is_err());
    }
}

// ===========================================================================
// 5. Capture legality (negative N5)
// ===========================================================================

/// N5: the host-twin-shaped implementation of the encode is `host encode -> write`, and
/// that write is refused inside a capture window (I-G3). This is the standing
/// counterexample the real entry must not resemble.
#[test]
fn e2b_no_host_round_trip_inside_the_capture_window() {
    let stream = Stream::new_nonblocking().unwrap();
    let mut row = dev_buf(indexer_k::INDEXER_K_ROW_BYTES);
    let host_result = Graph::capture_on(&stream, || {
        // The mutation: compute the row on the host, then upload it.
        let mut bytes = vec![0u8; indexer_k::INDEXER_K_ROW_BYTES];
        let _ = indexer_k::encode_row(&[0.125f32; 128], &mut bytes).expect("host encode");
        row.write(0, &bytes)?;
        Ok(())
    });
    let err = match host_result {
        Ok(_) => panic!("a host write inside the capture window must be refused"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("illegal during graph capture"),
        "capture window: DeviceBuf::write must be refused with the I-G3 message, got {msg}"
    );
    assert!(msg.contains("(I-G3)"), "the message must name I-G3, got {msg}");

    // Allocation is refused for the same reason (I-G3); the guard is not write-only.
    let alloc_result = Graph::capture_on(&stream, || {
        let _ = DeviceBuf::alloc(64)?;
        Ok(())
    });
    let amsg = match alloc_result {
        Ok(_) => panic!("an allocation inside the capture window must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        amsg.contains("illegal during graph capture"),
        "capture window: DeviceBuf::alloc must be refused with the I-G3 message, got {amsg}"
    );
    eprintln!("mimo26f-e2b-capture OK write_refused=1 alloc_refused=1 (I-G3)");
}

/// The real entries themselves must not perform a host round trip: called inside
/// a capture window they either succeed (device build) or fail because the build
/// is declarations-only -- never with an I-G3 capture violation.
#[test]
fn e2b_new_device_entries_do_not_break_the_capture_window() {
    let stream = Stream::new_nonblocking().unwrap();
    let k = dev_buf(128 * 4);
    let mut row = dev_buf(260);
    let mut scratch = dev_buf(256);
    let mut out = dev_buf(128 * 4);
    let w = dev_buf(512 * 4);
    let x = dev_buf(512 * 4);
    let mut xout = dev_buf(512 * 4);

    let res = Graph::capture_on(&stream, || {
        indexer_k::encode_row_device(
            &stream,
            &k,
            &mut row,
            &mut scratch,
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        )
        .map_err(|e| mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
        indexer_k::decode_row_device(
            &stream,
            &row,
            &mut out,
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        )
        .map_err(|e| mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
        norm::rms_norm_device(&stream, &x, &w, &mut xout, 1, 512, 1.0e-6)
            .map_err(|e| mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
        Ok(())
    });
    if mimo26f_kernels::is_stub_build() {
        let msg = match res {
            Ok(_) => panic!("a declarations-only build must report the missing device"),
            Err(e) => e.to_string(),
        };
        assert!(
            !msg.contains("illegal during graph capture"),
            "a new device entry tripped the capture guard (host round trip in the step): {msg}"
        );
        assert!(
            msg.contains("CUDA build"),
            "the failure must be the declarations-only stub, got {msg}"
        );
        eprintln!("mimo26f-e2b-capture-entries OK no_host_round_trip=1 stub_message=1");
    } else {
        res.expect("all new entries must be capture-legal on a device");
        eprintln!("mimo26f-e2b-capture-entries OK device=1");
    }
}

// ===========================================================================
// 6. Device-vs-host comparisons (node-gated; SKIP loudly here)
// ===========================================================================

#[test]
fn e2b_norm_device_matches_host_within_d1() {
    if !device_or_skip("norm") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    for width in [512u32, 2048, 6144] {
        let eps = if width == 6144 { 1.0e-5 } else { 1.0e-6 };
        let (x, w) = norm_fixture(width);
        let mut host = vec![0.0f32; width as usize];
        norm::rms_norm_host(&x, &w, 1, width, eps, &mut host).unwrap();
        let mut xd = dev_buf(width as usize * 4);
        let mut wd = dev_buf(width as usize * 4);
        let mut od = dev_buf(width as usize * 4);
        xd.write(0, unsafe {
            std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4)
        })
        .unwrap();
        wd.write(0, unsafe {
            std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)
        })
        .unwrap();
        norm::rms_norm_device(&stream, &xd, &wd, &mut od, 1, width, eps).unwrap();
        sync_stream(&stream);
        let got = od.read_f32(width as usize).unwrap();
        let rel = max_rel(&got, &host);
        assert!(rel <= NORM_D1_BAND, "width={width} eps={eps} max_rel={rel} > D1");
        eprintln!("mimo26f-e2b-norm OK width={width} eps={eps} max_rel={rel} band={NORM_D1_BAND}");
    }
}

#[test]
fn e2b_elementwise_device_matches_host_exactly() {
    if !device_or_skip("elementwise") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let n = 64usize;
    let src = signal(n, 0x77);
    let dst0 = signal(n, 0x88);

    // add
    let mut host_dst = dst0.clone();
    elementwise::add_in_place_host(&mut host_dst, &src).unwrap();
    let mut dd = dev_buf(n * 4);
    let mut sd = dev_buf(n * 4);
    dd.write(0, as_bytes(&dst0)).unwrap();
    sd.write(0, as_bytes(&src)).unwrap();
    elementwise::add_in_place_device(&stream, &mut dd, &sd, n).unwrap();
    sync_stream(&stream);
    assert_eq!(
        to_bits(&dd.read_f32(n).unwrap()),
        to_bits(&host_dst),
        "device add must be bit-exact"
    );

    // f64 accumulate + narrow
    let mut host_acc = vec![0.0f64; n];
    elementwise::accumulate_scaled_host(&mut host_acc, &src, 0.37).unwrap();
    let mut host_narrow = vec![0.0f32; n];
    elementwise::narrow_host(&host_acc, &mut host_narrow).unwrap();
    let mut accd = dev_buf(n * 8);
    accd.write(0, as_bytes_f64(&vec![0.0f64; n])).unwrap();
    elementwise::accumulate_scaled_device(&stream, &mut accd, &sd, 0.37, n).unwrap();
    let mut narrowd = dev_buf(n * 4);
    elementwise::narrow_f64_f32_device(&stream, &accd, &mut narrowd, n).unwrap();
    sync_stream(&stream);
    assert_eq!(
        to_bits(&narrowd.read_f32(n).unwrap()),
        to_bits(&host_narrow),
        "device f64 accumulate+narrow must be bit-exact"
    );

    // f32 -> bf16
    let mut host_bf16 = vec![0u16; n];
    elementwise::narrow_f32_bf16_host(&src, &mut host_bf16).unwrap();
    let mut bf16d = dev_buf(n * 2);
    elementwise::narrow_f32_bf16_device(&stream, &sd, &mut bf16d, n).unwrap();
    sync_stream(&stream);
    let mut raw = vec![0u8; n * 2];
    bf16d.read(0, &mut raw).unwrap();
    let got_bf16: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(got_bf16, host_bf16, "device bf16 narrowing must be bit-exact");
    eprintln!("mimo26f-e2b-elementwise OK add=EXACT accumulate=EXACT narrow64=EXACT narrow16=EXACT");
}

#[test]
fn e2b_lm_head_device_matches_host() {
    if !device_or_skip("lm_head") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let (rows, hidden, out_dim) = (1u32, 64u32, 256u32);
    let h = signal(hidden as usize, 0x99);
    let wf = signal(out_dim as usize * hidden as usize, 0xAA);
    let w: Vec<u16> = wf.iter().map(|v| dequant::f32_to_bf16_rne(*v)).collect();
    let mut host = vec![0.0f32; out_dim as usize];
    lm_head::gemv_bf16_host(&h, &w, rows, hidden, &mut host).unwrap();
    let mut wd = dev_buf(w.len() * 2);
    let mut hd = dev_buf(hidden as usize * 4);
    let mut od = dev_buf(out_dim as usize * 4);
    let wbytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    wd.write(0, &wbytes).unwrap();
    hd.write(0, as_bytes(&h)).unwrap();
    lm_head::lm_head_gemv_device(&stream, &wd, &hd, &mut od, rows, hidden, out_dim).unwrap();
    sync_stream(&stream);
    let got = od.read_f32(out_dim as usize).unwrap();
    let amax = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let drift = max_abs(&got, &host) / amax;
    let top1 = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    assert_eq!(top1(&got), top1(&host), "lm_head top-1 must match the host twin");
    assert!(got.iter().all(|v| v.is_finite()), "logits must be finite");
    assert!(drift <= LM_HEAD_DRIFT_GATE, "lm_head drift={drift} > gate");
    eprintln!(
        "mimo26f-e2b-lm-head OK top1={} drift={drift} gate={LM_HEAD_DRIFT_GATE}",
        top1(&got)
    );
}

#[test]
fn e2b_indexer_rows_device_match_host_bytes() {
    if !device_or_skip("indexer-k") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let k = signal(128, 0xBB);
    let mut kd = dev_buf(128 * 4);
    kd.write(0, as_bytes(&k)).unwrap();
    let mut scratch = dev_buf(256);
    for kind in [
        indexer_k::IndexerKRow::Fp8E4m3Ue8m0,
        indexer_k::IndexerKRow::Bf16UnitScale,
    ] {
        let mut row = dev_buf(kind.row_bytes());
        indexer_k::encode_row_device(&stream, &kd, &mut row, &mut scratch, kind).unwrap();
        sync_stream(&stream);
        let got_row = {
            let mut raw = vec![0u8; kind.row_bytes()];
            row.read(0, &mut raw).unwrap();
            raw
        };
        let mut host_row = vec![0u8; kind.row_bytes()];
        match kind {
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0 => {
                indexer_k::encode_row(&k, &mut host_row).unwrap();
            }
            indexer_k::IndexerKRow::Bf16UnitScale => {
                indexer_k::encode_row_bf16(&k, &mut host_row).unwrap();
            }
        }
        assert_eq!(
            got_row, host_row,
            "indexer K device row kind={kind:?} differs from the host twin (row_bytes={})",
            kind.row_bytes()
        );

        let mut outd = dev_buf(128 * 4);
        indexer_k::decode_row_device(&stream, &row, &mut outd, kind).unwrap();
        sync_stream(&stream);
        let got = outd.read_f32(128).unwrap();
        let mut host_dec = vec![0.0f32; 128];
        match kind {
            indexer_k::IndexerKRow::Fp8E4m3Ue8m0 => {
                indexer_k::decode_row(&host_row, &mut host_dec).unwrap();
            }
            indexer_k::IndexerKRow::Bf16UnitScale => {
                indexer_k::decode_row_bf16(&host_row, &mut host_dec).unwrap();
            }
        }
        assert_eq!(to_bits(&got), to_bits(&host_dec), "decode mismatch for {kind:?}");
        eprintln!(
            "mimo26f-e2b-indexer-k OK kind={kind:?} row_bytes={} bytes_exact=1",
            kind.row_bytes()
        );
    }
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn as_bytes_f64(v: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn to_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// G-E2b-6 (node): the expert-path `silu(gate) * up` device kernel against its host twin.
///
/// The fixture deliberately makes the nonlinearity observable (gate crosses 0 and
/// +/-3), otherwise the D10/D11 band is decoration.
#[test]
fn e2b_silu_mul_device_matches_host_within_d10() {
    if !device_or_skip("silu-mul") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let n = 33usize;
    let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 16.0) * 0.25).collect();
    let up = signal(n, 0xC0DE);
    let mut host = vec![0.0f32; n];
    elementwise::silu_mul_host(&gate, &up, &mut host).unwrap();

    let mut gd = dev_buf(n * 4);
    let mut ud = dev_buf(n * 4);
    let mut od = dev_buf(n * 4);
    gd.write(0, as_bytes(&gate)).unwrap();
    ud.write(0, as_bytes(&up)).unwrap();
    elementwise::silu_mul_device(&stream, &gd, &ud, &mut od, n).unwrap();
    sync_stream(&stream);
    let got = od.read_f32(n).unwrap();
    let rel = max_rel(&got, &host);
    assert!(
        rel <= 0.03,
        "silu-mul D10/D11 max_rel={rel} > 3e-2 (gate must cross 0 and +/-3)"
    );
    eprintln!("mimo26f-e2b-silu-mul OK max_rel={rel} gate=3e-2 crosses_zero_and_pm3=1");
}

/// G-E2b (node): the `k_nope || k_rot` glue kernel against its host twin.
#[test]
fn e2b_concat_k_nope_rot_device_matches_host() {
    if !device_or_skip("concat") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let (rows, heads, nope, rope, vdim) = (2u32, 4u32, 5u32, 2u32, 3u32);
    let per_head = (nope + vdim) as usize;
    let expanded = signal(rows as usize * heads as usize * per_head, 0xEE01);
    let rot = signal(rows as usize * rope as usize, 0xEE02);
    let mut host_keys = vec![0.0f32; rows as usize * heads as usize * (nope + rope) as usize];
    let mut host_values = vec![0.0f32; rows as usize * heads as usize * vdim as usize];
    elementwise::concat_k_nope_rot_host(
        &expanded,
        &rot,
        &mut host_keys,
        &mut host_values,
        rows,
        heads,
        nope,
        rope,
        vdim,
    )
    .unwrap();

    let mut ed = dev_buf(expanded.len() * 4);
    let mut rd = dev_buf(rot.len() * 4);
    let mut kd = dev_buf(host_keys.len() * 4);
    let mut vd = dev_buf(host_values.len() * 4);
    ed.write(0, as_bytes(&expanded)).unwrap();
    rd.write(0, as_bytes(&rot)).unwrap();
    elementwise::concat_k_nope_rot_device(
        &stream, &ed, &rd, &mut kd, &mut vd, rows, heads, nope, rope, vdim,
    )
    .unwrap();
    sync_stream(&stream);
    assert_eq!(
        to_bits(&kd.read_f32(host_keys.len()).unwrap()),
        to_bits(&host_keys),
        "concat glue keys must be bit-exact"
    );
    assert_eq!(
        to_bits(&vd.read_f32(host_values.len()).unwrap()),
        to_bits(&host_values),
        "concat glue values must be bit-exact"
    );
    eprintln!("mimo26f-e2b-concat OK kind=k_nope||k_rot exact=1");
}
