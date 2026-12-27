//! The host position interpolation (src/posemb.rs) against every grid of the CPU oracle's
//! `posgrid/` (`--ignored`, HY4F_P6_CKPT and HY4F_P6_ORACLE): the F32 values (`emu_f32`, vLLM's
//! float32 path) and their BF16 rounding (`emu_bf16`) bit for bit, including 128 x 64 and
//! 64 x 128 (one side of 128 patches: the CUDA kernel's rule) and 128 x 128 (a copy).

mod common;

use common::{ckpt, oracle, Npy};
use hy4f_vit::config::{HIDDEN, POS_EDGE};
use hy4f_vit::posemb::{interpolate_f32, rule, PosTable, Rule};
use hy4f_vit::safetensors::VitIndex;

#[test]
fn rules_follow_the_grid_sides() {
    assert_eq!(rule(128, 128), Rule::Copy);
    assert_eq!(rule(128, 64), Rule::CudaBothAxes);
    assert_eq!(rule(64, 128), Rule::CudaBothAxes);
    assert_eq!(rule(24, 32), Rule::TorchCpu);
    assert_eq!(rule(1638, 10), Rule::TorchCpu);
}

#[test]
fn a_constant_table_interpolates_to_the_constant() {
    let rows = vec![0.75f32; POS_EDGE * POS_EDGE * HIDDEN];
    for (gh, gw) in [(1, 1), (2, 4), (24, 32), (128, 64), (128, 128), (300, 5)] {
        let out = interpolate_f32(&rows, gh, gw);
        assert_eq!(out.len(), gh * gw * HIDDEN);
        assert!(out.iter().all(|&v| (v - 0.75).abs() < 1e-6), "{gh}x{gw}");
    }
}

#[test]
#[ignore = "needs HY4F_P6_CKPT and HY4F_P6_ORACLE"]
fn every_oracle_grid_bit_for_bit() {
    let index = VitIndex::open(&ckpt()).unwrap();
    let table = PosTable::new(&index.read_bf16("vit.embeddings.position_embedding.weight").unwrap(), 4);
    let dir = oracle().join("posgrid");
    let mut grids: Vec<(usize, usize)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| {
            let name = e.unwrap().file_name().into_string().unwrap();
            let (h, w) = name.split_once('x').unwrap();
            (h.parse().unwrap(), w.parse().unwrap())
        })
        .collect();
    grids.sort();
    assert!(grids.contains(&(128, 64)) && grids.contains(&(64, 128)) && grids.contains(&(128, 128)), "{grids:?}");
    for (gh, gw) in &grids {
        let g = dir.join(format!("{gh}x{gw}"));
        let want32 = Npy::read(&g.join("emu_f32.npy"));
        assert_eq!(want32.shape, vec![gh * gw, HIDDEN]);
        let got32 = interpolate_f32(table.rows(), *gh, *gw);
        let bad32 = got32.iter().zip(want32.f32()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let want16 = Npy::read(&g.join("emu_bf16.npy")).u16();
        let got16 = table.grid_bf16(*gh, *gw);
        let bad16 = got16.iter().zip(&want16).filter(|(a, b)| a != b).count();
        println!("posgrid {gh}x{gw} ({:?}): f32 differing {bad32}, bf16 differing {bad16}", rule(*gh, *gw));
        assert_eq!((bad32, bad16), (0, 0), "{gh}x{gw}");
    }
    println!("POSGRID_BITWISE_OK grids={}", grids.len());
}
