//! The device forward (src/engine.rs) end to end on the CPU, over the host stand-in of
//! libhy4f_vit.so (native/p6_vit/vit_host_stub.c: the same C ABI, every step computed on the
//! host with the planned rounding points), against the CPU oracle for image A (24 x 32
//! patches). This checks the Rust side of the device path, which no GPU has run yet: the
//! buffer plan and its aliasing, every GEMM descriptor, the head padding and the packed QKV
//! layout as the stand-in reads it, the merger's batched GEMMs and the newline copy, the
//! unpadded dumps, and the teacher-forced entries. It cannot check the GPU kernels themselves.
//!
//! `--ignored`, with HY4F_P6_CKPT, HY4F_P6_ORACLE, HY4F_VIT_STUB_LIB (the built stand-in) and
//! HY4F_VIT_CUBIN (the attention cubin; only its sha256 is checked, as the engine does).
//!
//! Pass rule per stage: the stand-in's distance from the float64 truth is at most 1.5 times
//! that of the oracle's `emu_ours` emulation plus 1e-3 (both are BF16 implementations of the
//! same rounding plan; they differ in float summation order), and the position embedding is
//! bit for bit the emulation's.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use common::{ckpt, oracle, Npy};
use hy4f_vit::engine::{Capacity, Grid, StageSink, VitEngine};
use hy4f_vit::layout::bf16_to_f32;
use hy4f_vit::native::Lib;
use hy4f_vit::safetensors::VitIndex;

#[derive(Default)]
struct Memory {
    stages: BTreeMap<String, (usize, usize, Vec<u16>)>,
}

impl StageSink for Memory {
    fn wants(&self, _: &str) -> bool {
        true
    }
    fn put(&mut self, stage: &str, rows: usize, cols: usize, data: Vec<u16>) -> Result<()> {
        assert_eq!(data.len(), rows * cols, "{stage}");
        assert!(self.stages.insert(stage.to_owned(), (rows, cols, data)).is_none(), "{stage} dumped twice");
        Ok(())
    }
}

fn rel_fro(y: &[f64], t: &[f64]) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (a, b) in y.iter().zip(t) {
        d += (a - b) * (a - b);
        n += b * b;
    }
    (d / n.max(1e-300)).sqrt()
}

fn widen(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&b| bf16_to_f32(b) as f64).collect()
}

fn engine(max_patches: usize) -> VitEngine {
    let lib = Arc::new(Lib::open(&common::data_file("HY4F_VIT_STUB_LIB")).unwrap());
    let cubin = std::fs::read(common::data_file("HY4F_VIT_CUBIN")).unwrap();
    let index = VitIndex::open(&ckpt()).unwrap();
    VitEngine::load(lib, 0, &index, &cubin, Capacity::for_patches(max_patches)).unwrap()
}

/// Compares every dumped stage with the truth and emu_ours of `image` (where the oracle stored
/// both); returns the stages checked.
fn judge(stages: &BTreeMap<String, (usize, usize, Vec<u16>)>, image: &str, label: &str) -> usize {
    let root = oracle().join(image);
    let dir = "emu_ours";
    let mut checked = 0;
    for (stage, (rows, cols, data)) in stages {
        let truth_name = if stage == "embed.pos_bf16" { "embed.pos" } else { stage.as_str() };
        let truth_path = root.join("truth").join(format!("{truth_name}.npy"));
        let emu_path = root.join(dir).join(format!("{stage}.npy"));
        if !truth_path.is_file() || !emu_path.is_file() {
            println!("{label} {stage}: no oracle array, not judged");
            continue;
        }
        let truth = Npy::read(&truth_path);
        let emu = Npy::read(&emu_path);
        assert_eq!(truth.shape, vec![*rows, *cols], "{label} {stage}: shape");
        let t = truth.as_f64();
        let e = widen(&emu.u16());
        let y = widen(data);
        assert!(y.iter().all(|v| v.is_finite()), "{label} {stage}: non-finite values");
        let (ry, re) = (rel_fro(&y, &t), rel_fro(&e, &t));
        let same = data.iter().zip(emu.u16()).filter(|(a, b)| **a == *b).count() as f64 / data.len() as f64;
        println!("{label} {stage}: rel_fro stand-in {ry:.3e}, emu_ours {re:.3e}, equal to emu_ours {:.1}%", 100.0 * same);
        if stage == "embed.pos_bf16" {
            assert_eq!(data, &emu.u16(), "{label} {stage}: the host position table must be emu_ours' bit for bit");
        }
        assert!(ry <= 1.5 * re + 1e-3, "{label} {stage}: stand-in {ry:.3e} against emu_ours {re:.3e}");
        checked += 1;
    }
    checked
}

/// The full forward of an oracle image over the stand-in, judged stage by stage.
fn full_forward(image: &str, gh: usize, gw: usize, min_judged: usize) {
    let mut e = engine(gh * gw);
    let patches = Npy::read(&oracle().join(image).join("input/pixel_values_bf16.npy")).u16();
    let mut sink = Memory::default();
    e.encode(&patches, Grid { gh, gw }, &mut sink).unwrap();
    // 3 embedding stages, 27 block outputs, 4 x 11 intermediates, 5 merger stages.
    assert_eq!(sink.stages.len(), 3 + 27 + 4 * 11 + 5, "{:?}", sink.stages.keys().collect::<Vec<_>>());
    assert_eq!(e.log.padding_violations, 0, "a padded attention column is not zero");
    let (rows, cols) = (gh / 2, gw / 2 + 1);
    let (r_out, c_out, out) = &sink.stages["merger.out"];
    assert_eq!((*r_out, *c_out), (rows * cols, 3072));
    // The newline column: the checkpoint's vector at the end of every merged row.
    let newline = VitIndex::open(&ckpt()).unwrap().read_bf16("vit.perceive.image_newline").unwrap();
    for r in 0..rows {
        assert_eq!(&out[(r * cols + cols - 1) * 3072..(r * cols + cols) * 3072], &newline[..], "{image}: newline of merged row {r}");
    }
    let checked = judge(&sink.stages, image, &format!("D {image}"));
    println!("HOST_STUB_FORWARD_OK image={image} stages={} judged={checked}", sink.stages.len());
    assert!(checked >= min_judged, "only {checked} stages judged");
}

#[test]
#[ignore = "needs HY4F_P6_CKPT, HY4F_P6_ORACLE, HY4F_VIT_STUB_LIB and HY4F_VIT_CUBIN"]
fn full_forward_of_image_a_over_the_host_stand_in() {
    full_forward("A", 24, 32, 3 + 27 + 4 * 11 + 5);
}

#[test]
#[ignore = "needs HY4F_P6_CKPT, HY4F_P6_ORACLE, HY4F_VIT_STUB_LIB and HY4F_VIT_CUBIN (slow: about 2 minutes on 64 threads)"]
fn full_forward_of_image_c_over_the_host_stand_in() {
    // 800 x 1088: 50 x 68 patches, 25 merged rows of 34 + 1 tokens; the oracle keeps the block
    // intermediates of the emulations only up to 1024 patches, so the embedding, the 27 block
    // outputs and the merger stages are judged.
    full_forward("C", 50, 68, 3 + 27 + 5);
}

#[test]
#[ignore = "needs HY4F_P6_CKPT, HY4F_P6_ORACLE, HY4F_VIT_STUB_LIB and HY4F_VIT_CUBIN"]
fn teacher_forced_units_of_image_a_over_the_host_stand_in() {
    let mut e = engine(768);
    let truth = |s: &str| Npy::read(&oracle().join("A/truth").join(format!("{s}.npy"))).as_f64();
    let bf = |v: Vec<f64>| -> Vec<u16> { v.into_iter().map(|x| hy4f_vit::layout::f32_to_bf16(x as f32)).collect() };
    let mut sink = Memory::default();
    e.run_block_from(0, &bf(truth("embed.out")), 768, &mut sink).unwrap();
    e.run_block_from(26, &bf(truth("block.25.out")), 768, &mut sink).unwrap();
    e.run_merger_from(&bf(truth("block.26.out")), Grid { gh: 24, gw: 32 }, &mut sink).unwrap();
    assert_eq!(sink.stages.len(), 12 + 12 + 5);
    // Fed the truth's input, each unit's output is close to the truth of that stage.
    for (stage, (_, _, data)) in &sink.stages {
        let r = rel_fro(&widen(data), &truth(stage));
        println!("K {stage}: rel_fro {r:.3e}");
        assert!(r < 0.05, "K {stage}: {r:.3e}");
    }
    let ln_in = bf(truth("embed.out"));
    let ln = e.layernorm_unit(&ln_in[..256 * 1152], 0).unwrap();
    let want = truth("block.00.ln1");
    assert!(rel_fro(&widen(&ln), &want[..256 * 1152]) < 0.01);
    println!("HOST_STUB_TEACHER_FORCED_OK stages={}", sink.stages.len());
}
