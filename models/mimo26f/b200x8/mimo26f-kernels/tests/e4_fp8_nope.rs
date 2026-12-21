//! E4: the FP8 KV NoPE f32 device consumer (the prerequisite the bf16 dequantizer left out).
//!
//! The packed MLA row stores its 512-wide NoPE latent as e4m3 plus four f32 block scales
//! The existing device dequantizer (`dequant::dequant_block_bf16`) only produces
//! bf16, which throws away half the mantissa before the attention matvec; the host
//! consumer (`dequant_block_f32_host`) produces f32. E4 adds the f32 device twin.
//!
//! What the sandbox proves (this file, `IG_NO_CUDA=1`):
//!   * the CUDA kernel's arithmetic, transcribed line by line into `dequant_f32_model`,
//!     agrees bit for bit with the host twin on a non-trivial signal;
//!   * a **perturbed** transcription (one scale slot off) makes the shared comparator go
//!     red, so the byte-exact gate has teeth;
//!   * the device entry is a named refusal in a declarations-only build.
//!
//! What only a node proves: the device kernel itself against the host twin
//! (`IG_MIMO26F_REQUIRE_DEVICE=1` turns the loud SKIP into a hard failure).

#![allow(clippy::needless_range_loop)]
// clippy 1.98 added `chunks_exact_to_as_chunks`; E5 touched no kernels test, so the
// new lint is allowed here (with `unknown_lints` so an older clippy still passes).
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use mimo26f_kernels::dequant::{dequant_block_f32_host, e4m3_to_f32, f32_to_e4m3_rne};
use mimo26f_kernels::host::{DeviceBuf, Event, Stream};
use mimo26f_kernels::{dequant, Fp8Error};

const NOPE_WIDTH: u32 = 512;
const NOPE_GROUPS: u32 = NOPE_WIDTH / 128;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Pinned (mapped) buffer: usable in a declarations-only build and still device-visible on
/// hardware, so one fixture spans both sides of the stub/device boundary (the device-test pattern).
fn dev_buf(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// `true` when a real device is present; otherwise skip loudly, or fail hard when the lane
/// demands device numerics.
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

/// Order the explicit stream's work before a blocking host read.
fn sync_stream(stream: &Stream) {
    let ev = Event::new_disable_timing().expect("event");
    ev.record(stream).expect("record");
    ev.sync().expect("event sync");
}

/// Deterministic non-trivial signal in `[-4, 4]`.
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

/// Bit comparison: the two slices must be equal f32 bit patterns. Returns the first
/// mismatch as `(index, device/model bits, host bits)`, or `None` when equal.
pub fn first_bit_difference(a: &[f32], b: &[f32]) -> Option<(usize, u32, u32)> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            return Some((i, x.to_bits(), y.to_bits()));
        }
    }
    if a.len() != b.len() {
        return Some((a.len().min(b.len()), 0, 0));
    }
    None
}

// ---------------------------------------------------------------------------
// Line-by-line transcription of `cuda/mimo26f_fp8_dequant.cu`'s
// `mimo26f_dequant_block_f32_kernel` (the exact twin), plus a perturbed variant used to
// prove the comparator has teeth.
// ---------------------------------------------------------------------------

/// Exact transcription: `dst[i] = e4m3(w[i]) * s[(row>>7)*scale_cols + (col>>7)]`.
fn dequant_f32_model(w: &[u8], s: &[f32], out_dim: u32, in_dim: u32, scale_cols: u32) -> Vec<f32> {
    let n = out_dim as usize * in_dim as usize;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let row = i / in_dim as usize;
        let col = i % in_dim as usize;
        let scale = s[(row >> 7) * scale_cols as usize + (col >> 7)];
        out[i] = e4m3_to_f32(w[i]) * scale;
    }
    out
}

/// The mutation the negative gate uses: the scale slot is taken one block to the right
/// (wrapping), i.e. the "payload written with the wrong stride" family. Every other line
/// is identical, so a mismatch can only come from the comparator being alive.
fn dequant_f32_perturbed_model(
    w: &[u8],
    s: &[f32],
    out_dim: u32,
    in_dim: u32,
    scale_cols: u32,
) -> Vec<f32> {
    let n = out_dim as usize * in_dim as usize;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let row = i / in_dim as usize;
        let col = i % in_dim as usize;
        let block = ((col >> 7) + 1) % scale_cols as usize;
        let scale = s[(row >> 7) * scale_cols as usize + block];
        out[i] = e4m3_to_f32(w[i]) * scale;
    }
    out
}

// ---------------------------------------------------------------------------
// Sandbox gates
// ---------------------------------------------------------------------------

#[test]
fn e4_fp8_nope_host_model_is_bit_exact() {
    let raw = signal(NOPE_WIDTH as usize, 0x51E4);
    let payload: Vec<u8> = raw.iter().map(|v| f32_to_e4m3_rne(*v)).collect();
    let scales: Vec<f32> = (0..NOPE_GROUPS)
        .map(|g| 0.03125f32 * (1.0 + g as f32))
        .collect();

    let mut host = vec![0.0f32; NOPE_WIDTH as usize];
    dequant_block_f32_host(&payload, &scales, 1, NOPE_WIDTH, (1, NOPE_GROUPS), &mut host)
        .expect("host twin");
    let model = dequant_f32_model(&payload, &scales, 1, NOPE_WIDTH, NOPE_GROUPS);

    assert_eq!(
        first_bit_difference(&model, &host),
        None,
        "the CUDA kernel's transcription must match dequant_block_f32_host bit for bit"
    );
    // The signal must exercise more than one block, otherwise a block-scale defect cannot
    // show up (the four scales differ by construction).
    assert!(scales.windows(2).all(|w| w[0] != w[1]));
    eprintln!("mimo26f-e4-fp8-nope-model OK compare=EXACT elements={NOPE_WIDTH}");
}

#[test]
fn e4_fp8_nope_perturbed_scale_breaks_the_compare() {
    let raw = signal(NOPE_WIDTH as usize, 0x7E57);
    let payload: Vec<u8> = raw.iter().map(|v| f32_to_e4m3_rne(*v)).collect();
    let scales: Vec<f32> = (0..NOPE_GROUPS)
        .map(|g| 0.03125f32 * (1.0 + g as f32))
        .collect();
    let mut host = vec![0.0f32; NOPE_WIDTH as usize];
    dequant_block_f32_host(&payload, &scales, 1, NOPE_WIDTH, (1, NOPE_GROUPS), &mut host)
        .expect("host twin");

    let perturbed = dequant_f32_perturbed_model(&payload, &scales, 1, NOPE_WIDTH, NOPE_GROUPS);
    let diff = first_bit_difference(&perturbed, &host);
    let (i, got, want) = diff.expect(
        "the perturbed scale slot must differ from the host twin; if this passes, the \
         byte-exact gate is blind and the E4 claim has no teeth",
    );
    assert_ne!(got, want);
    assert!(
        i < NOPE_WIDTH as usize,
        "the first difference must be inside the row, got i={i}"
    );
    eprintln!(
        "mimo26f-e4-fp8-nope-perturb OK compare=MISMATCH first_diff={i} \
         perturbed=0x{got:08x} host=0x{want:08x}"
    );
}

#[test]
fn e4_fp8_nope_device_entry_is_named_in_stub() {
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("mimo26f-e4-fp8-nope-stub SKIP: this is a CUDA build");
        return;
    }
    let stream = Stream::new_nonblocking().expect("stream");
    let w = dev_buf(NOPE_WIDTH as usize);
    let s = dev_buf(NOPE_GROUPS as usize * 4);
    let mut out = dev_buf(NOPE_WIDTH as usize * 4);
    let err = dequant::dequant_block_f32(&stream, &w, &s, &mut out, 1, NOPE_WIDTH, (1, NOPE_GROUPS))
        .expect_err("a declarations-only build must refuse the FP8 NoPE consumer");
    assert_eq!(
        err,
        Fp8Error::Unsupported(
            "device FP8 NoPE dequantization requires a CUDA build (this is declarations-only)"
        )
    );
    eprintln!("mimo26f-e4-fp8-nope-stub OK primitive=\"FP8 NoPE\"");
}

// ---------------------------------------------------------------------------
// Node-only gate
// ---------------------------------------------------------------------------

#[test]
fn e4_fp8_nope_device_matches_host() {
    if !device_or_skip("fp8-nope") {
        return;
    }
    let stream = Stream::new_nonblocking().expect("stream");
    let raw = signal(NOPE_WIDTH as usize, 0x4E0B);
    let payload: Vec<u8> = raw.iter().map(|v| f32_to_e4m3_rne(*v)).collect();
    let scales: Vec<f32> = (0..NOPE_GROUPS)
        .map(|g| 0.03125f32 * (1.0 + g as f32))
        .collect();

    let mut host = vec![0.0f32; NOPE_WIDTH as usize];
    dequant_block_f32_host(&payload, &scales, 1, NOPE_WIDTH, (1, NOPE_GROUPS), &mut host)
        .expect("host twin");

    let mut dw = dev_buf(NOPE_WIDTH as usize);
    let mut ds = dev_buf(NOPE_GROUPS as usize * 4);
    let mut dout = dev_buf(NOPE_WIDTH as usize * 4);
    dw.write(0, &payload).expect("upload payload");
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    ds.write(0, &scale_bytes).expect("upload scales");
    dequant::dequant_block_f32(&stream, &dw, &ds, &mut dout, 1, NOPE_WIDTH, (1, NOPE_GROUPS))
        .expect("device FP8 NoPE dequant");
    sync_stream(&stream);

    let mut got_bytes = vec![0u8; NOPE_WIDTH as usize * 4];
    dout.read(0, &mut got_bytes).expect("read back");
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    match first_bit_difference(&got, &host) {
        None => {}
        Some((i, d, h)) => panic!(
            "mimo26f-e4-fp8-nope: FP8 NoPE device vs host differs at i={i}: device=0x{d:08x} \
             host=0x{h:08x} (must be bit-exact; a bf16 detour or a wrong block scale)"
        ),
    }

    // Teeth: the same comparator on perturbed bytes must report a difference.
    let perturbed = dequant_f32_perturbed_model(&payload, &scales, 1, NOPE_WIDTH, NOPE_GROUPS);
    assert!(
        first_bit_difference(&perturbed, &host).is_some(),
        "the comparator must reject the perturbed scale slot"
    );
    eprintln!("mimo26f-e4-fp8-nope detail host_compare=EXACT bytes={NOPE_WIDTH} perturb=MISMATCH");
}
