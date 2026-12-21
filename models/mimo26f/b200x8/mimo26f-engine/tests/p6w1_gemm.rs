//! The block-scaled w8a8 GEMM, judged on the CPU where it can be judged.
//!
//! # What this file judges
//!
//! The GEMM's arithmetic claim is narrow and checkable without a card: **one dequantisation per
//! 128-K block equals the element-wise math**. `G-P6-1.5` (3) asks for exactly that, with a
//! constructive negative; `G-P6-1.5` (1)/(4) ask for the entry's shape (the activation is a
//! quantised byte buffer, not `float*`) and for the absence of a per-element e4m3 decode on
//! the main path; `G-P6-1.5` (2) asks for a tensor-core mnemonic **inside the pinned kernel's
//! SASS scope**, which is the node CPU-only leg and runs here when `nvcc`/`cuobjdump` exist.
//!
//! * [`the_block_fold_matches_the_elementwise_math_on_a_constructed_case`] compares the
//!   kernel's fold (a f32 `part` per 128-K block, one `s_a * s_w`, a f32 fold) against an
//!   independent f64 element-wise reference: every element multiplies both scales inside the
//!   K loop, a different summation order and a different precision. The band is `MATH-EQ`'s
//!   `2e-5`.
//! * [`a_missing_128_k_block_scale_is_red_by_name`] is the "one block's scale was forgotten"
//!   red. It is *constructed*: the transcription is run with `FoldForm::DropBlock(kb)` for
//!   every block, and the same judge that passes the canonical fold must refuse each one by
//!   name. No reviewer judgement is involved.
//! * [`the_n_576_tail_keeps_its_slot`] covers `kv_a`'s `N = 576`: 5 scale slots for 576
//!   outputs, slot 4 owning only the 64-row tail, and the tail row grid (4 or 6 slots)
//!   refused by name. [`m_one_and_m_seventeen_match_the_elementwise_math`] covers decode's
//!   `M = 1` and a row tail (`M = 17`).
//! * [`the_new_translation_unit_keeps_the_pinned_shape`] is the structural leg: the pinned
//!   symbols, the one PTX instruction, the four `mma.sync` per 128-K block, the byte-buffer
//!   activation formal, and no e4m3 scalar decode / TMEM / `tcgen05` / `wgmma` anywhere.
//! * [`the_sass_leg_finds_hmma_inside_the_pinned_kernel_scope`] compiles the TU with the
//!   image's `nvcc` for `sm_100a` and `sm_100`, runs `cuobjdump -sass`, and counts
//!   `HMMA|OMMA|QMMA` **only inside `mimo26f_w8a8_gemm_kernel`'s `Function :` scope**. Its
//!   negative is MF13's tooth: a cubin whose only tensor-core instruction lives in a
//!   different kernel must be red even though the whole-cubin count is positive.
//!
//! # What this file cannot judge
//!
//! The compiled kernel's numbers and the device lane's `rel` need a lease; nothing here is a
//! substitute for them. The host transcription is what runs in this sandbox, and it is
//! pinned to the kernel text by the structural leg so an edit that changes the fold without
//! changing the transcription turns this file red.
//!
//! Recorded commands (node CPU-only, `G-P6-1.5` (2)):
//!
//! ```text
//! nvcc -O3 --use_fast_math --default-stream=per-thread \
//!      -gencode arch=compute_100a,code=sm_100a \
//!      -cubin cuda/mimo26f_w8a8_gemm.cu -o mimo26f_w8a8_gemm_sm_100a.cubin
//! cuobjdump -sass mimo26f_w8a8_gemm_sm_100a.cubin > sass.txt
//! awk '/Function : /{in_fn = index($0, "mimo26f_w8a8_gemm_kernel") > 0} in_fn' sass.txt \
//!   | grep -Eo '\b(HMMA|OMMA|QMMA)\b' | wc -l   # must be > 0
//! ```
//!
//! The same pair with `arch=compute_100,code=sm_100` is the repository's default arch
//! (`build.rs`'s `IG_CUDA_ARCH=100`, unchanged by this GEMM).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use mimo26f_kernels::dequant::{e4m3_to_f32, f32_to_e4m3_rne};
use mimo26f_kernels::fp8_layout::{scale_shape, FP8_BLOCK};
use mimo26f_kernels::grouped_gemm::{
    block_scale_form, validate_w8a8_gemm_shapes, W8A8_GEMM_KERNEL_SYMBOL, W8A8_GEMM_MMAS_PER_BLOCK,
    W8A8_GEMM_MMA_K, W8A8_GEMM_PTX,
};

/// The new translation unit (the SASS leg's input and the structural leg's object).
const W8A8_GEMM_CU: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../mimo26f-kernels/cuda/mimo26f_w8a8_gemm.cu"
);

/// `MATH-EQ`'s band: the same constant the engine is judged with against its
/// same-shape host twin with. It is used here for the fold against the element-wise math.
const MATH_EQ_TOL: f64 = 2e-5;

// ---------------------------------------------------------------------------
// 1. G-P6-1.5 (3): the block fold == the element-wise math, and the missing-scale red
// ---------------------------------------------------------------------------

/// The fold matches an independent f64 element-wise reference on a constructed case.
///
/// The corpus is written out, not randomised per run: three 128-K blocks with distinct
/// per-block activation and weight scales, mixed finite e4m3 codes including zeros, and a
/// single 128-wide weight scale slot. The reference applies both scales **per element**
/// (`sum_c q_a * q_b * (s_a * s_w)` in f64) while the kernel's fold applies them once per
/// block (`sum_c q_a * q_b`, then `* (s_a * s_w)`, in f32): the two are mathematically
/// equal, so the comparison is a real cross-check of the block-scaling semantics.
#[test]
fn the_block_fold_matches_the_elementwise_math_on_a_constructed_case() {
    let (rows, in_dim, out_dim) = (16u32, 384u32, 128u32);
    let blocks = (in_dim / FP8_BLOCK) as usize;
    assert_eq!(blocks, 3, "the case must span three 128-K blocks");
    let q_a = e4m3_bytes(0x51, rows as usize * in_dim as usize);
    let q_b = e4m3_bytes(0x77, out_dim as usize * in_dim as usize);
    let a_scale = activation_scales(rows, blocks);
    let w_scale = weight_scales(out_dim, in_dim);

    // The constructed data must actually exercise the scales: distinct per block, non-zero.
    for kb in 0..blocks {
        assert!(a_scale[kb] > 0.0 && w_scale[kb] > 0.0);
        assert_ne!(
            w_scale[kb], w_scale[(kb + 1) % blocks],
            "each 128-K block must carry its own weight scale"
        );
    }

    let reference = elementwise_f64(&q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim);
    assert!(
        reference.iter().any(|v| v.abs() > 0.0),
        "the reference case is degenerate (all zeros)"
    );
    let folded = block_scale_form::gemm_canonical(
        &q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim,
    )
    .expect("the canonical fold runs on the constructed case");
    assert_eq!(folded.len(), rows as usize * out_dim as usize);
    let rel = judge_block_scale_math(&folded, &reference, "canonical")
        .expect("the canonical fold must equal the element-wise math");
    eprintln!(
        "mimo26f-p6w1-gemm EQUIV rows={rows} in_dim={in_dim} out_dim={out_dim} blocks={blocks} \
         rel={rel:.3e} tol={MATH_EQ_TOL:.1e}"
    );
    assert!(rel <= MATH_EQ_TOL, "rel={rel:.3e} is outside MATH-EQ");
}

/// The constructive negative `G-P6-1.5` (3) / MF10 requires: **dropping one 128-K block's
/// `s_a * s_w` must be red by name**, for every block.
///
/// The canonical fold passes the judge first, so the red belongs to the dropped factor and
/// not to a judge that always refuses. The broken matrix is also shown to differ from the
/// honest one, so the red is a real numeric difference rather than a message.
#[test]
fn a_missing_128_k_block_scale_is_red_by_name() {
    let (rows, in_dim, out_dim) = (16u32, 384u32, 128u32);
    let blocks = (in_dim / FP8_BLOCK) as usize;
    let q_a = e4m3_bytes(0x51, rows as usize * in_dim as usize);
    let q_b = e4m3_bytes(0x77, out_dim as usize * in_dim as usize);
    let a_scale = activation_scales(rows, blocks);
    let w_scale = weight_scales(out_dim, in_dim);
    let reference = elementwise_f64(&q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim);

    let honest = block_scale_form::gemm_canonical(
        &q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim,
    )
    .expect("the canonical fold runs");
    judge_block_scale_math(&honest, &reference, "canonical")
        .expect("the honest fold must pass before a block is dropped");

    for kb in 0..blocks {
        let broken = block_scale_form::gemm(
            &q_a,
            &a_scale,
            &q_b,
            &w_scale,
            rows,
            in_dim,
            out_dim,
            block_scale_form::FoldForm::DropBlock(kb),
        )
        .expect("the dropped-scale form runs (it is the gate's negative, not a crash)");
        let error = judge_block_scale_math(&broken, &reference, &format!("drop-block-{kb}"))
            .expect_err("dropping one 128-K block's scale must be red");
        assert!(
            error.contains(&format!("drop-block-{kb}")),
            "the red must name the arm it judged: {error}"
        );
        assert!(
            error.contains("missing or applied twice"),
            "the red must say why a scale mismatch matters: {error}"
        );
        // And the matrix really moved, by much more than the band.
        let moved = rel_against_f32(&broken, &honest);
        assert!(
            moved > MATH_EQ_TOL,
            "block {kb}: the dropped scale moved the result by only rel={moved:.3e}, which is \
             inside MATH-EQ; the corpus does not make the block load-bearing"
        );
        eprintln!("mimo26f-p6w1-gemm NEG block={kb} rel_vs_honest={moved:.3e} red={error}");
    }

    // `DropBlock` outside the block range drops nothing: the knob is a construction, not a
    // silent re-normalisation.
    let no_op = block_scale_form::gemm(
        &q_a,
        &a_scale,
        &q_b,
        &w_scale,
        rows,
        in_dim,
        out_dim,
        block_scale_form::FoldForm::DropBlock(blocks),
    )
    .expect("an out-of-range drop still runs");
    judge_block_scale_math(&no_op, &reference, "drop-out-of-range")
        .expect("an out-of-range block index must not change the math");
}

// ---------------------------------------------------------------------------
// 2. I-7: the N tail (kv_a N = 576) and the M tail (decode M = 1)
// ---------------------------------------------------------------------------

/// `N = 576`: the weight scale grid is 5 slots wide, slot 4 owns the 64-row tail, and the
/// tail keeps slot 4 rather than getting a slot of its own (`I-7`).
#[test]
fn the_n_576_tail_keeps_its_slot() {
    let (rows, in_dim, out_dim) = (16u32, 256u32, 576u32);
    let blocks = (in_dim / FP8_BLOCK) as usize;
    assert_eq!(
        scale_shape(out_dim, in_dim),
        (5, 2),
        "576 outputs occupy 5 128-wide scale slots (slot 4 covers only 64 rows)"
    );
    let q_a = e4m3_bytes(0x11, rows as usize * in_dim as usize);
    let q_b = e4m3_bytes(0x23, out_dim as usize * in_dim as usize);
    let a_scale = activation_scales(rows, blocks);
    let w_scale = weight_scales(out_dim, in_dim);
    assert_eq!(w_scale.len(), 5 * blocks);

    let reference = elementwise_f64(&q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim);
    let folded = block_scale_form::gemm_canonical(
        &q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim,
    )
    .expect("the N=576 fold runs");
    let rel = judge_block_scale_math(&folded, &reference, "n576")
        .expect("the N=576 fold must equal the element-wise math");
    eprintln!("mimo26f-p6w1-gemm TAIL n=576 rel={rel:.3e}");

    // Slot 4 is the tail's slot: zeroing it moves output 512..575 and leaves 0..511 alone.
    let mut tail_zeroed = w_scale.clone();
    for kb in 0..blocks {
        tail_zeroed[4 * blocks + kb] = 0.0;
    }
    let tail_changed = block_scale_form::gemm_canonical(
        &q_a,
        &a_scale,
        &q_b,
        &tail_zeroed,
        rows,
        in_dim,
        out_dim,
    )
    .expect("the tail-slot probe runs");
    for o in 0..512usize {
        assert_eq!(
            folded[o], tail_changed[o],
            "output {o} belongs to slots 0..3 and must not feel slot 4"
        );
    }
    let mut tail_moved = false;
    for o in 512..576usize {
        if folded[o].to_bits() != tail_changed[o].to_bits() {
            tail_moved = true;
        }
    }
    assert!(
        tail_moved,
        "slot 4 must own the 64-row tail; zeroing it changed nothing in 512..576"
    );

    // The grid shape is a named refusal: a 4-row grid silently drops the tail, a 6-row grid
    // invents a slot the layout does not have, a 1-column grid cannot tile K.
    assert!(validate_w8a8_gemm_shapes(rows, in_dim, out_dim, 5, 2).is_ok());
    for (sr, sc) in [(4u32, 2u32), (6, 2), (5, 1)] {
        let e = validate_w8a8_gemm_shapes(rows, in_dim, out_dim, sr, sc)
            .expect_err("a grid that is not (ceil(N/128), ceil(K/128)) must refuse");
        assert!(
            format!("{e}").contains("weight scale grid is not"),
            "({sr},{sc}) refused with '{e}'"
        );
    }
}

/// `M = 1` (decode) and `M = 17` (a row tail): the fold is the same math for any row count
/// (`I-7`; the kernel's 16-row tile zero-pads and masks).
#[test]
fn m_one_and_m_seventeen_match_the_elementwise_math() {
    let (in_dim, out_dim) = (256u32, 128u32);
    let blocks = (in_dim / FP8_BLOCK) as usize;
    let q_b = e4m3_bytes(0x35, out_dim as usize * in_dim as usize);
    let w_scale = weight_scales(out_dim, in_dim);
    for rows in [1u32, 16, 17] {
        let q_a = e4m3_bytes(0x40 + rows, rows as usize * in_dim as usize);
        let a_scale = activation_scales(rows, blocks);
        let reference = elementwise_f64(&q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim);
        let folded = block_scale_form::gemm_canonical(
            &q_a, &a_scale, &q_b, &w_scale, rows, in_dim, out_dim,
        )
        .expect("the fold runs for any row count");
        assert_eq!(folded.len(), rows as usize * out_dim as usize);
        let rel = judge_block_scale_math(&folded, &reference, &format!("m{rows}"))
            .expect("the fold must equal the element-wise math for every M");
        eprintln!("mimo26f-p6w1-gemm TAIL m={rows} rel={rel:.3e}");
        assert!(validate_w8a8_gemm_shapes(rows, in_dim, out_dim, 1, 2).is_ok());
    }
}

// ---------------------------------------------------------------------------
// 3. Parameter validation, by name
// ---------------------------------------------------------------------------

/// Every bad parameter is a named refusal, never a padded or partial GEMM.
#[test]
fn bad_parameters_are_named_refusals() {
    let e = validate_w8a8_gemm_shapes(16, 130, 128, 1, 2)
        .expect_err("K must tile into 128-K blocks");
    assert!(
        format!("{e}").contains("in_dim must be a multiple of 128"),
        "got '{e}'"
    );

    let e = validate_w8a8_gemm_shapes(0, 128, 128, 1, 1).expect_err("zero rows refuse");
    assert!(format!("{e}").contains("at least one row"), "got '{e}'");

    let e = validate_w8a8_gemm_shapes(16, 128, 0, 1, 1).expect_err("zero out_dim refuses");
    assert!(format!("{e}").contains("non-zero out_dim"), "got '{e}'");

    let e = validate_w8a8_gemm_shapes(16, 128, 128, 2, 1)
        .expect_err("a grid wider than ceil(out/128) refuses");
    assert!(format!("{e}").contains("weight scale grid"), "got '{e}'");

    // The transcription refuses buffers shorter than its shapes instead of reading them.
    let e = block_scale_form::gemm(
        &[],
        &[],
        &[],
        &[],
        16,
        128,
        128,
        block_scale_form::CANONICAL,
    )
    .expect_err("short buffers must refuse");
    assert!(
        format!("{e}").contains("shorter than") || format!("{e}").contains("smaller than"),
        "got '{e}'"
    );
}

// ---------------------------------------------------------------------------
// 4. G-P6-1.5 (1)/(4) and the compiled kernel's shape: the structural leg
// ---------------------------------------------------------------------------

/// The new TU keeps the pinned shape: the two `extern "C"` symbols, one PTX instruction,
/// four `mma.sync` per 128-K block, a quantised (not `float*`) activation formal, no
/// per-element e4m3 decode, and none of the forbidden families.
#[test]
fn the_new_translation_unit_keeps_the_pinned_shape() {
    let src = fs::read_to_string(W8A8_GEMM_CU)
        .expect("the w8a8 GEMM translation unit must be in the tree (build.rs globs cuda/*.cu)");

    // Both symbols pinned, both `extern "C"` so cuobjdump sees the name.
    assert!(
        src.contains("extern \"C\" int mimo26f_w8a8_gemm("),
        "the host entry lost its pinned name or its C linkage"
    );
    assert!(
        src.contains("extern \"C\" __global__ void mimo26f_w8a8_gemm_kernel("),
        "the device kernel lost its pinned name or its C linkage"
    );

    // One PTX instruction, four per 128-K block (K = 32 each).
    assert!(
        src.contains(W8A8_GEMM_PTX),
        "the kernel no longer issues the pinned PTX instruction"
    );
    assert!(src.contains("kBlockK = 128") && src.contains("kMmaK = 32"));
    assert!(
        src.contains("kMmasPerBlock = kBlockK / kMmaK"),
        "the four-mma-per-block relation must stay expressed, not hard-coded by accident"
    );
    assert_eq!(W8A8_GEMM_MMAS_PER_BLOCK, 4);
    assert_eq!(W8A8_GEMM_MMA_K, 32);
    assert_eq!(
        src.matches("mimo26f_mma_m16n8k32_e4m3(part, frag_a, frag_b);").count(),
        1,
        "exactly one mma call site in the K loop (it runs four times per scale block)"
    );

    // G-P6-1.5 (1): the activation formal is the quantised byte buffer, not `float*`.
    // The definition (not the header comment's `(...)` sketch) is the one with the full
    // parameter list.
    let host_start = src
        .find("extern \"C\" int mimo26f_w8a8_gemm(cudaStream_t stream")
        .expect("the host entry definition");
    let host_sig = &src[host_start..host_start + 400];
    assert!(
        host_sig.contains("cudaStream_t stream, const uint8_t* a, const float* a_scale,"),
        "the activation formal must be an e4m3 byte pointer (got: {host_sig})"
    );
    assert!(
        !src.contains("const float* __restrict__ a,"),
        "an f32 activation pointer would be the pre-S4 scalar shape"
    );

    // G-P6-1.5 (4): no per-element e4m3 decode on the main path (the mma decodes the codes).
    assert!(
        !src.contains("mimo26f_e4m3_to_f32"),
        "the new TU must not carry a scalar e4m3 decode: that is the pre-S4 pseudo-path"
    );

    // The block-end fold, the 1x128 activation scale, and the tail rules are in the text.
    assert!(
        src.contains("acc[0] = __fadd_rn(acc[0], __fmul_rn(part[0], __fmul_rn(s_a0, s_w)));"),
        "the block-end `acc += part * (s_a * s_w)` fold is gone"
    );
    assert!(
        src.contains("nb = n_safe >> 7"),
        "the weight scale slot must be o >> 7, tail included"
    );
    assert!(
        src.contains("a_scale_cols") && src.contains("use_ue8m0"),
        "the kernel comment must record the 1x128 activation scale and the F32 (non-UE8M0) form"
    );
    assert!(
        src.contains("a_scale[(size_t)(r0 < rows ? r0 : rows - 1u) * a_scale_cols + kb]"),
        "the activation scale read must be clamped for the M tail"
    );

    // The pinned shape's must-not list, as a source fact.
    for forbidden in ["tcgen05", "tmem", "TMEM", "wgmma", "cutlass", "cute/", "deepgemm"] {
        assert!(
            !src.contains(forbidden),
            "the new TU must not mention `{forbidden}`"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. G-P6-1.5 (2): the SASS leg (node CPU-only; skipped loudly without a toolkit)
// ---------------------------------------------------------------------------

/// `G-P6-1.5` (2): a tensor-core mnemonic inside **`mimo26f_w8a8_gemm_kernel`'s scope**, for
/// both archs the task names (`sm_100a`, and the repository's `sm_100` default).
///
/// The whole-cubin count is printed next to the in-scope count on purpose: MF13's hole is a
/// mnemonic that exists somewhere in the cubin while the pinned kernel has none, so the
/// negative below compiles exactly that shape and the judge must refuse it.
#[test]
fn the_sass_leg_finds_hmma_inside_the_pinned_kernel_scope() {
    let Some(nvcc) = resolve_tool("nvcc", &["/usr/local/cuda/bin", "/usr/local/cuda-12.8/bin", "/usr/local/cuda-13.0/bin"]) else {
        sass_skip("nvcc is not on this host");
        return;
    };
    let Some(cuobjdump) = resolve_tool("cuobjdump", &["/usr/local/cuda/bin", "/usr/local/cuda-12.8/bin", "/usr/local/cuda-13.0/bin"]) else {
        sass_skip("cuobjdump is not on this host");
        return;
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("p6w1_sass");
    fs::create_dir_all(&dir).expect("the target tmp dir is writable");

    for arch in ["sm_100a", "sm_100"] {
        let cubin = dir.join(format!("mimo26f_w8a8_gemm_{arch}.cubin"));
        compile_cubin(&nvcc, W8A8_GEMM_CU, arch, &cubin);
        let sass = disassemble(&cuobjdump, &cubin);
        let in_scope = count_mnemonics_in_scope(&sass, W8A8_GEMM_KERNEL_SYMBOL);
        let whole = count_mnemonics(&sass);
        eprintln!(
            "p6w1-sass arch={arch} symbol={W8A8_GEMM_KERNEL_SYMBOL} \
             tensor_core_mnemonics={in_scope} whole_cubin={whole} artifact={}",
            cubin.display()
        );
        assert!(
            whole >= in_scope,
            "the scope filter cannot see more mnemonics than the whole cubin"
        );
        judge_sass_scope(in_scope, whole, arch)
            .expect("the pinned kernel must contain a tensor-core instruction");
    }

    // MF13's negative: the same PTX in a different kernel, the pinned kernel present but
    // empty. Whole-cubin hits > 0, in-scope == 0 => the scope-filtered judge must be red.
    let decoy_cu = dir.join("p6w1_sass_decoy.cu");
    fs::write(&decoy_cu, DECOY_SOURCE).expect("the decoy source is writable");
    let decoy_cubin = dir.join("p6w1_sass_decoy.cubin");
    compile_cubin(&nvcc, decoy_cu.to_str().expect("utf-8 path"), "sm_100", &decoy_cubin);
    let sass = disassemble(&cuobjdump, &decoy_cubin);
    let in_scope = count_mnemonics_in_scope(&sass, W8A8_GEMM_KERNEL_SYMBOL);
    let whole = count_mnemonics(&sass);
    assert_eq!(
        in_scope, 0,
        "the decoy's pinned-kernel scope must be empty (the construction is broken)"
    );
    assert!(
        whole > 0,
        "the decoy must still put the mnemonic in the cubin, else it does not test MF13"
    );
    let error = judge_sass_scope(in_scope, whole, "decoy")
        .expect_err("a whole-cubin hit with an empty pinned scope must be red");
    assert!(
        error.contains("whole_cubin_hits=1") || error.contains("whole-cubin hits=") || error.contains("whole"),
        "the red must show the whole-cubin count next to the in-scope count: {error}"
    );
    eprintln!("p6w1-sass NEG {error}");
}

/// The decoy: `mimo26f_w8a8_gemm_kernel` exists but contains no tensor-core instruction, and
/// `mimo26f_decoy_mma_kernel` holds the real `mma.sync`. This is MF13's exact false-green.
const DECOY_SOURCE: &str = r#"
#include <cstdint>

extern "C" __global__ void mimo26f_w8a8_gemm_kernel(float* out) { out[0] = 1.0f; }

extern "C" __global__ void mimo26f_decoy_mma_kernel(const uint32_t* a, const uint32_t* b,
                                                  float* out) {
    const uint32_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const uint32_t b0 = b[0], b1 = b[1];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    out[0] = d0 + d1 + d2 + d3;
}
"#;

/// The judge `G-P6-1.5` (2) needs: an in-scope count of zero is red **even when** the whole
/// cubin contains the mnemonic (MF13's tooth).
fn judge_sass_scope(in_scope: usize, whole: usize, what: &str) -> Result<(), String> {
    if in_scope == 0 {
        return Err(format!(
            "p6w1: SASS leg red: tensor_core_mnemonics=0 inside {W8A8_GEMM_KERNEL_SYMBOL}'s \
             scope for {what} (whole-cubin hits={whole}); a mnemonic somewhere in the cubin is \
             not G-P6-1.5 (2)"
        ));
    }
    Ok(())
}

/// `HMMA|OMMA|QMMA` in the SASS text, counted as word tokens (SASS prints
/// `HMMA.16816.F32`, so a substring match would also count comments and symbol names).
fn count_mnemonics(sass: &str) -> usize {
    sass.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|token| matches!(*token, "HMMA" | "OMMA" | "QMMA"))
        .count()
}

/// The same count restricted to one kernel's `Function :` scope.
///
/// `cuobjdump -sass` emits a `Function : <name>` header before each kernel's instructions;
/// a new header closes the previous scope. The symbol is matched exactly (trimmed), so a
/// longer name with the pinned one as a prefix cannot borrow its instructions.
fn count_mnemonics_in_scope(sass: &str, symbol: &str) -> usize {
    let marker = "Function : ";
    let mut inside = false;
    let mut count = 0usize;
    for line in sass.lines() {
        if let Some(pos) = line.find(marker) {
            let name = line[pos + marker.len()..].trim();
            inside = name == symbol;
            continue;
        }
        if inside {
            count += count_mnemonics(line);
        }
    }
    count
}

/// Resolve one CUDA toolkit tool: `IG_<UPPER>` pin first (the project's convention is
/// `IG_NVCC` for nvcc), then the image's toolkit directories, then `PATH`.
fn resolve_tool(name: &str, dirs: &[&str]) -> Option<PathBuf> {
    let env_name = format!("IG_{}", name.to_ascii_uppercase());
    if let Ok(raw) = std::env::var(&env_name) {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Some(path);
        }
    }
    for dir in dirs {
        let path = Path::new(dir).join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|path| path.is_file())
    })
}

/// A loud skip: a sandbox without a toolkit must not look like a pass.
fn sass_skip(reason: &str) {
    if std::env::var("IG_MIMO26F_REQUIRE_SASS").as_deref() == Ok("1") {
        panic!(
            "mimo26f-p6w1-sass: the SASS leg is required (IG_MIMO26F_REQUIRE_SASS=1) but {reason}"
        );
    }
    eprintln!("mimo26f-p6w1-sass SKIP reason={reason}");
}

/// Compile one TU to a cubin for `arch`, failing with nvcc's own message.
fn compile_cubin(nvcc: &Path, source: &str, arch: &str, cubin: &Path) {
    let compute = arch.trim_start_matches("sm_");
    let gencode = format!("arch=compute_{compute},code={arch}");
    let output = Command::new(nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "--default-stream=per-thread",
            "-gencode",
            &gencode,
            "-cubin",
            source,
            "-o",
        ])
        .arg(cubin)
        .output()
        .unwrap_or_else(|e| panic!("nvcc could not be started ({}): {e}", nvcc.display()));
    assert!(
        output.status.success(),
        "nvcc -gencode {gencode} -cubin {source} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `cuobjdump -sass <cubin>`, as text.
fn disassemble(cuobjdump: &Path, cubin: &Path) -> String {
    let output = Command::new(cuobjdump)
        .arg("-sass")
        .arg(cubin)
        .output()
        .unwrap_or_else(|e| panic!("cuobjdump could not be started ({}): {e}", cuobjdump.display()));
    assert!(
        output.status.success(),
        "cuobjdump -sass {} failed:\n{}",
        cubin.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

// ---------------------------------------------------------------------------
// Helpers: the corpus, the element-wise reference, and the judge
// ---------------------------------------------------------------------------

/// Deterministic finite e4m3 codes through the crate's own encoder: mixed magnitudes and
/// signs, with every eleventh element exactly zero.
fn e4m3_bytes(seed: u32, n: usize) -> Vec<u8> {
    assert_ne!(seed, 0, "the xorshift state must be non-zero");
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let magnitude = (state % 0x1F00) as f32 / 0x1F00 as f32;
        let sign = if state & 1 == 0 { 1.0f32 } else { -1.0f32 };
        let value = if i % 11 == 0 { 0.0 } else { sign * magnitude * 96.0 };
        out.push(f32_to_e4m3_rne(value));
    }
    out
}

/// The activation scale grid `[rows, blocks]`, one distinct positive f32 per 1x128 group.
fn activation_scales(rows: u32, blocks: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows as usize * blocks);
    for r in 0..rows as usize {
        for kb in 0..blocks {
            out.push(1.0e-3 * (1 + ((r * 3 + kb * 5) % 11)) as f32);
        }
    }
    out
}

/// The weight scale grid `[ceil(out_dim/128), blocks]`, distinct positive f32 per slot and
/// per block (so a dropped block and a shifted slot are both visible).
fn weight_scales(out_dim: u32, in_dim: u32) -> Vec<f32> {
    let (rows, cols) = scale_shape(out_dim, in_dim);
    assert_eq!(cols as usize, (in_dim / FP8_BLOCK) as usize);
    let mut out = Vec::with_capacity(rows as usize * cols as usize);
    for nb in 0..rows as usize {
        for kb in 0..cols as usize {
            out.push(2.0e-3 * (1 + ((nb * 7 + kb * 2) % 13)) as f32);
        }
    }
    out
}

/// The element-wise f64 reference: every element multiplies both its own activation scale
/// and its own weight scale inside the K loop. That is the "element-wise math" `G-P6-1.5` (3)
/// names, and it is deliberately a different summation order and precision from the fold.
fn elementwise_f64(
    q_a: &[u8],
    a_scale: &[f32],
    q_b: &[u8],
    w_scale: &[f32],
    rows: u32,
    in_dim: u32,
    out_dim: u32,
) -> Vec<f64> {
    let blocks = (in_dim / FP8_BLOCK) as usize;
    let cols = in_dim as usize;
    let outs = out_dim as usize;
    let mut out = vec![0.0f64; rows as usize * outs];
    for r in 0..rows as usize {
        for o in 0..outs {
            let mut acc = 0.0f64;
            for c in 0..cols {
                let kb = c / FP8_BLOCK as usize;
                let a = e4m3_to_f32(q_a[r * cols + c]) as f64;
                let b = e4m3_to_f32(q_b[o * cols + c]) as f64;
                acc += a * b * (f64::from(a_scale[r * blocks + kb]) * f64::from(w_scale[(o >> 7) * blocks + kb]));
            }
            out[r * outs + o] = acc;
        }
    }
    out
}

/// `MATH-EQ`'s `rel`: `max|actual - reference| / max|reference|`, refused by name above the
/// band. A missing or doubled 128-K block scale is what this message names, because that is
/// the only way the fold's result can move by orders of magnitude.
fn judge_block_scale_math(actual: &[f32], reference: &[f64], what: &str) -> Result<f64, String> {
    assert_eq!(
        actual.len(),
        reference.len(),
        "the arm and the reference must cover the same matrix"
    );
    let mut max_abs = 0.0f64;
    let mut max_ref = 0.0f64;
    for (value, expect) in actual.iter().zip(reference) {
        assert!(value.is_finite(), "{what}: the fold produced a non-finite value");
        max_abs = max_abs.max((f64::from(*value) - expect).abs());
        max_ref = max_ref.max(expect.abs());
    }
    let rel = if max_ref == 0.0 { max_abs } else { max_abs / max_ref };
    if rel > MATH_EQ_TOL {
        return Err(format!(
            "p6w1: block-scale fold '{what}' is red: rel={rel:.3e} > MATH-EQ {MATH_EQ_TOL:.1e} \
             (max_abs={max_abs:.3e} max_ref={max_ref:.3e}); one 128-K block's s_a*s_w is \
             missing or applied twice"
        ));
    }
    Ok(rel)
}

/// `rel` between two f32 matrices, for the negative's "the matrix really moved" check.
fn rel_against_f32(actual: &[f32], reference: &[f32]) -> f64 {
    let mut max_abs = 0.0f64;
    let mut max_ref = 0.0f64;
    for (value, expect) in actual.iter().zip(reference) {
        max_abs = max_abs.max((f64::from(*value) - f64::from(*expect)).abs());
        max_ref = max_ref.max(f64::from(*expect).abs());
    }
    if max_ref == 0.0 {
        max_abs
    } else {
        max_abs / max_ref
    }
}
