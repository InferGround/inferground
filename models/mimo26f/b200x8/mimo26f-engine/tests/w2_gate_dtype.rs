#![allow(clippy::chunks_exact_to_as_chunks)] // fixed-size bf16 pairs; see the existing mimo26f-kernels test debt
//! The router gate's dtype contract (the `e5` layer-4 NaN-gate blocker).
//!
//! # The failure this file pins
//!
//! The lane's device forward refused at layer 4 with `router slot 0 gate weight is
//! NaN`. The witness said the row had been *widened* from the resident slot
//! `model.layers.4.mlp.gate.weight`, and a BF16 widening cannot turn a finite BF16
//! value into a NaN -- so the bytes fed to the widening were not a BF16 row. The
//! checkpoint stores that tensor as **BF16 [256, 6144]** (measured from the real
//! shard headers: `model.layers.77` and `model.layers.78` both declare
//! `mlp.gate.weight` BF16 and `mlp.gate.e_score_correction_bias` F32), which is what
//! [`mimo26f_engine::weights::classify`] already says. The gap was elsewhere: the plan
//! decided the *role* from the name but never checked the checkpoint's **declared
//! dtype** against it, so a locally-inconsistent checkpoint (a gate stored F32, or
//! an FP8-style gate) would be accepted and then silently reinterpreted at the
//! role's element width. A full-precision row read as BF16 is not a small error:
//! each f32 is split into two BF16 halves, and half of those land on the BF16
//! all-ones exponent, i.e. a NaN gate.
//!
//! # The gates
//!
//! * `gate_row_loads_finite_at_the_real_layer4_shape` -- the real layer-4 header
//!   (BF16 [256, 6144] + F32 [256] bias) classifies as the BF16 router role and its
//!   row widens finite (no GPU, no checkpoint);
//! * `misdeclared_gate_row_is_refused_by_name_at_classification_time` -- a gate
//!   declared FP8 (with or without a block scale) is refused by name when the plan is
//!   built, not as a NaN at use time;
//! * `reinterpreting_a_full_precision_row_as_bf16_is_constructive_nan` -- the
//!   constructive half: the same bytes that a `F32`-declared gate would have carried
//!   really do widen to non-finite BF16 values, so the refusal above is the thing
//!   that prevents the NaN rather than a cosmetic check;
//! * `non_finite_router_row_is_refused_at_load_time_by_name` -- a checkpoint whose
//!   gate row is already NaN is a checkpoint finding, refused by tensor name and
//!   element index when the row is read (`Model::read_entry`), instead of surfacing
//!   on the device;
//! * `the_non_finite_scan_is_explicit_about_what_it_cannot_read` -- the scan's own
//!   contract (a truncated row and an unreadable dtype are refusals, never guesses).

mod common;


use std::collections::BTreeMap;
use std::path::PathBuf;

use mimo26f_engine::weights::{
    build_plan, classify, load_index, merge_shards, scan_non_finite, Dtype, PlanOptions,
    TensorRole,
};
use mimo26f_engine::Model;
use mimo26f_kernels::dequant::bf16_to_f32;

// ---------------------------------------------------------------------------
// A synthetic shard builder: real safetensors layout, every byte caller-chosen
// ---------------------------------------------------------------------------

fn element_size(token: &str) -> u64 {
    match token {
        "F32" | "U32" => 4,
        "F16" | "BF16" => 2,
        "F8_E4M3" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        other => panic!("unknown dtype token {other}"),
    }
}

fn numel(shape: &[u64]) -> u64 {
    shape.iter().product()
}

/// One shard: header JSON plus `data` for the first entry, zeros for the rest.
fn synth_shard(entries: &[(&str, &str, Vec<u64>)], data: &[u8]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut offset = 0u64;
    for (i, (name, dtype, shape)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let len = element_size(dtype) * numel(shape);
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{:?},\"data_offsets\":[{offset},{}]}}",
            shape,
            offset + len
        ));
        offset += len;
    }
    header.push('}');
    let mut bytes = Vec::with_capacity(8 + header.len() + offset as usize);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes.resize(8 + header.len() + offset as usize, 0);
    bytes
}

struct Fixture {
    dir: PathBuf,
    weight_map: BTreeMap<String, String>,
}

/// The fixture's directory goes with it: test runs leave nothing in the temporary directory.
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mimo26f-gate-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        Fixture {
            dir,
            weight_map: BTreeMap::new(),
        }
    }

    fn shard(&mut self, file: &str, entries: &[(&str, &str, Vec<u64>)], data: &[u8]) {
        std::fs::write(self.dir.join(file), synth_shard(entries, data)).expect("write shard");
        for (name, _, _) in entries {
            self.weight_map
                .insert((*name).to_string(), file.to_string());
        }
    }

    fn plan(&self) -> mimo26f_engine::Result<mimo26f_engine::weights::LoadPlan> {
        let index = serde_json::json!({
            "metadata": {"total_size": 1},
            "weight_map": self.weight_map,
        });
        let path = self.dir.join("model.safetensors.index.json");
        std::fs::write(&path, serde_json::to_vec(&index).unwrap()).expect("write index");
        let index = load_index(&path)?;
        let store = merge_shards(&self.dir, &index, false)?;
        build_plan(&index, &store, &PlanOptions::default())
    }
}

/// The real layer-4 headers measured from the official shards: the router gate is
/// BF16 [256, 6144], the correction bias is F32 [256] and both layer norms are BF16
/// [6144]. Nothing here is a model literal invented for the test.
const GATE_ROWS: u64 = 256;
const HIDDEN: u64 = 6144;
const GATE_BYTES: usize = (GATE_ROWS * HIDDEN) as usize * 2;

fn layer4_entries(gate_dtype: &'static str) -> Vec<(&'static str, &'static str, Vec<u64>)> {
    vec![
        (
            "model.layers.4.mlp.gate.weight",
            gate_dtype,
            vec![GATE_ROWS, HIDDEN],
        ),
        (
            "model.layers.4.mlp.gate.e_score_correction_bias",
            "F32",
            vec![GATE_ROWS],
        ),
        (
            "model.layers.4.input_layernorm.weight",
            "BF16",
            vec![HIDDEN],
        ),
        (
            "model.layers.4.post_attention_layernorm.weight",
            "BF16",
            vec![HIDDEN],
        ),
    ]
}

/// A BF16 row of `rows * cols` finite values (a small deterministic ramp).
fn finite_bf16_row(values: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(values * 2);
    for i in 0..values {
        let v = ((i % 97) as f32 - 48.0) / 128.0;
        let bits = mimo26f_kernels::dequant::f32_to_bf16_rne(v);
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// G-1: the real layer-4 shape classifies as BF16 and widens finite
// ---------------------------------------------------------------------------

#[test]
fn gate_row_loads_finite_at_the_real_layer4_shape() {
    assert_eq!(
        classify("model.layers.4.mlp.gate.weight"),
        TensorRole::Bf16RouterWeight { layer: 4 }
    );
    assert_eq!(
        classify("model.layers.4.mlp.gate.e_score_correction_bias"),
        TensorRole::Fp32RouterBias { layer: 4 }
    );
    assert_eq!(
        TensorRole::Bf16RouterWeight { layer: 4 }.expected_dtype(),
        Some(Dtype::BF16)
    );
    assert_eq!(
        TensorRole::Fp32RouterBias { layer: 4 }.expected_dtype(),
        Some(Dtype::F32)
    );

    let mut fixture = Fixture::new("real-shape");
    let data = finite_bf16_row((GATE_ROWS * HIDDEN) as usize);
    fixture.shard(
        "model-00060-of-00141.safetensors",
        &layer4_entries("BF16"),
        &data,
    );
    let plan = fixture.plan().expect("the real layer-4 headers must plan");

    let gate = plan
        .entries
        .iter()
        .find(|e| e.name == "model.layers.4.mlp.gate.weight")
        .expect("the gate is planned");
    assert_eq!(gate.role, TensorRole::Bf16RouterWeight { layer: 4 });
    assert_eq!(gate.dtype, Dtype::BF16);
    assert_eq!(gate.bytes, GATE_BYTES as u64);
    assert!(
        gate.scale.is_none(),
        "the router gate is not quantized: it must carry no block scale"
    );
    assert_eq!(
        gate.shape_2d(),
        Some((GATE_ROWS as u32, HIDDEN as u32))
    );

    let bias = plan
        .entries
        .iter()
        .find(|e| e.name == "model.layers.4.mlp.gate.e_score_correction_bias")
        .expect("the bias is planned");
    assert_eq!(bias.role, TensorRole::Fp32RouterBias { layer: 4 });
    assert_eq!(bias.dtype, Dtype::F32);

    // The widen path the router runs: BF16 bytes -> f32, every value finite.
    let raw = mimo26f_engine::weights::read_tensor_bytes(
        &fixture.dir.join("model-00060-of-00141.safetensors"),
        "model.layers.4.mlp.gate.weight",
    )
    .expect("read the gate row");
    assert_eq!(raw.len(), GATE_BYTES);
    let scan = scan_non_finite(&gate.dtype, &raw).expect("scan the gate row");
    assert!(scan.is_finite(), "the fixture row is finite by construction");
    let widened: Vec<f32> = raw
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert_eq!(widened.len(), (GATE_ROWS * HIDDEN) as usize);
    assert!(
        widened.iter().all(|v| v.is_finite()),
        "a finite BF16 row widens finite (a widening cannot create a NaN)"
    );
}

// ---------------------------------------------------------------------------
// G-2: a misdeclared gate is refused by name when the plan is built
// ---------------------------------------------------------------------------

#[test]
fn misdeclared_gate_row_is_refused_by_name_at_classification_time() {
    // Arm A: the gate declared FP8 (no block scale). This is the "classified like an
    // expert projection" shape the blocker's prime suspect described.
    let mut fp8 = Fixture::new("fp8-gate");
    fp8.shard(
        "model-00060-of-00141.safetensors",
        &layer4_entries("F8_E4M3"),
        &[],
    );
    let err = fp8
        .plan()
        .expect_err("an FP8-declared router gate must be refused")
        .to_string();
    assert!(
        err.contains("model.layers.4.mlp.gate.weight"),
        "the refusal must name the tensor: {err}"
    );
    assert!(
        err.contains("bf16.router") && err.contains("BF16") && err.contains("F8_E4M3"),
        "the refusal must name the role, the planned dtype and the declared dtype: {err}"
    );
    assert!(
        err.contains("classification time") && err.contains("refusing to reinterpret"),
        "the refusal must be the classification-time one, not the use-time NaN: {err}"
    );
    assert!(
        !err.contains("router slot"),
        "the refusal must not be the device leg's NaN refusal: {err}"
    );

    // Arm B: the gate declared F32 -- the realistic full-precision variant.
    let mut f32 = Fixture::new("f32-gate");
    f32.shard(
        "model-00060-of-00141.safetensors",
        &layer4_entries("F32"),
        &[],
    );
    let err = f32
        .plan()
        .expect_err("an F32-declared router gate must be refused")
        .to_string();
    assert!(
        err.contains("model.layers.4.mlp.gate.weight") && err.contains("F32"),
        "the F32 arm must name the tensor and the declared dtype: {err}"
    );

    // A norm weight declared F32 is *accepted*: the norm consumer has an explicit f32
    // branch (`cached_norm_weight_f32`), so this is not a reinterpretation. The gate
    // contract must not be widened into a blanket dtype refusal that would reject a
    // legitimate full-precision norm.
    let mut f32_norm = Fixture::new("f32-norm");
    let mut entries = layer4_entries("BF16");
    entries.retain(|(name, _, _)| *name != "model.layers.4.input_layernorm.weight");
    entries.push((
        "model.layers.4.input_layernorm.weight",
        "F32",
        vec![HIDDEN],
    ));
    f32_norm.shard("model-00060-of-00141.safetensors", &entries, &[]);
    let plan = f32_norm
        .plan()
        .expect("a full-precision norm is an explicitly supported storage form");
    let norm = plan
        .entries
        .iter()
        .find(|e| e.name == "model.layers.4.input_layernorm.weight")
        .expect("the norm is planned");
    assert_eq!(norm.dtype, Dtype::F32);
    assert!(norm
        .role
        .accepts_declared_dtype(&Dtype::F32));

    // Arm C: the gate declared FP8 *with* a block scale. Whether the dtype rule or
    // the role/scale rule fires first, the tensor is refused by name -- never loaded.
    let mut scaled = Fixture::new("fp8-gate-scale");
    let mut entries = layer4_entries("F8_E4M3");
    entries.push((
        "model.layers.4.mlp.gate.weight_scale_inv",
        "F32",
        vec![2, 48],
    ));
    scaled.shard("model-00060-of-00141.safetensors", &entries, &[]);
    let err = scaled
        .plan()
        .expect_err("a block-scaled router gate must be refused")
        .to_string();
    assert!(
        err.contains("model.layers.4.mlp.gate.weight"),
        "the refusal must name the tensor: {err}"
    );
}

// ---------------------------------------------------------------------------
// G-3: the constructive half -- the reinterpretation really is a NaN gate
// ---------------------------------------------------------------------------

#[test]
fn reinterpreting_a_full_precision_row_as_bf16_is_constructive_nan() {
    // A full-precision router row whose values are perfectly finite: the f32 bit
    // pattern 0x00007FC0 is a denormal (about 1.1e-41), not a NaN. Read at the BF16
    // element width instead, its two halves are 0x7FC0 (a BF16 NaN) and 0x0000.
    let f32_value: u32 = 0x0000_7FC0;
    assert!(
        f32::from_bits(f32_value).is_finite(),
        "the fixture value must be a finite f32, otherwise the proof is vacuous"
    );
    let mut f32_row = Vec::new();
    for _ in 0..64 {
        f32_row.extend_from_slice(&f32_value.to_le_bytes());
    }
    let scan_f32 = scan_non_finite(&Dtype::F32, &f32_row).expect("scan as F32");
    assert!(
        scan_f32.is_finite(),
        "declared F32 the row is finite -- the checkpoint is well formed"
    );

    // The same bytes read at the BF16 width (what an unguarded widen path would do):
    // half of them are non-finite, i.e. exactly the "gate weight is NaN" refusal.
    let bf16_view = &f32_row[..f32_row.len() / 2];
    let scan_bf16 = scan_non_finite(&Dtype::BF16, bf16_view).expect("scan as BF16");
    assert!(
        !scan_bf16.is_finite(),
        "reinterpreting the F32 row as BF16 must produce non-finite values"
    );
    assert_eq!(
        scan_bf16.first,
        Some(0),
        "the first BF16 half of the finite denormal is already a NaN"
    );
    let widened: Vec<f32> = bf16_view
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert!(
        widened.iter().any(|v| v.is_nan()),
        "the widened row carries a NaN gate: this is the symptom the plan-time \
         refusal prevents"
    );
}

// ---------------------------------------------------------------------------
// G-4: a non-finite checkpoint row is refused at load time, by name and index
// ---------------------------------------------------------------------------

#[test]
fn non_finite_router_row_is_refused_at_load_time_by_name() {
    // The sandbox's synthetic checkpoint: a well-formed two-layer model whose layer 1
    // is sparse, so it carries `mlp.gate.weight` (BF16) and the F32 bias.
    let dir = common::write_checkpoint("gate-load-scan", common::Variant::Ok);
    let model = Model::try_load(dir.to_string_lossy().as_ref()).expect("load the fixture");
    let name = "model.layers.1.mlp.gate.weight";
    // A well-formed fixture reads cleanly: the load-time scan must not fire.
    let raw = model.read_entry(name).expect("a finite gate row reads");
    assert!(scan_non_finite(&Dtype::BF16, &raw).unwrap().is_finite());

    // Patch one element of that row to a BF16 NaN in the shard on disk.
    let shard = model
        .index()
        .weight_map
        .get(name)
        .expect("the gate is in the checkpoint index")
        .clone();
    let path = dir.join(&shard);
    let header = mimo26f_engine::weights::read_shard_header(&path).expect("shard header");
    let info = header
        .tensors
        .get(name)
        .expect("the shard declares the gate");
    let index = 17u64;
    let at = header.data_start + info.data_offsets.0 + index * 2;
    let mut file = std::fs::read(&path).expect("read shard bytes");
    file[at as usize..at as usize + 2].copy_from_slice(&0x7FC0u16.to_le_bytes());
    std::fs::write(&path, &file).expect("write the patched shard");

    // Re-read through the loader: the row is a checkpoint finding, named by tensor and
    // element index, before it can ever reach a device.
    let model = Model::try_load(dir.to_string_lossy().as_ref()).expect("reload the fixture");
    let err = model
        .read_entry(name)
        .expect_err("a non-finite gate row must be refused at load time")
        .to_string();
    assert!(
        err.contains(name),
        "the refusal must name the tensor: {err}"
    );
    assert!(
        err.contains("checkpoint finding") && err.contains("load time"),
        "the refusal must classify the finding: {err}"
    );
    assert!(
        err.contains(&format!("first at element {index}")),
        "the refusal must name the offending element: {err}"
    );
    assert!(
        !err.contains("router slot"),
        "the refusal must not be the device leg's use-time NaN: {err}"
    );

    // The bias is scanned too, and a clean bias keeps loading (the scan is not a blanket
    // refusal of the role).
    assert!(model
        .read_entry("model.layers.1.mlp.gate.e_score_correction_bias")
        .is_ok());
}

// ---------------------------------------------------------------------------
// G-5: the scan is explicit about what it cannot read
// ---------------------------------------------------------------------------

#[test]
fn the_non_finite_scan_is_explicit_about_what_it_cannot_read() {
    // Non-finite detection on the three full-precision widths.
    let nan_bf16 = [0xC0u8, 0x7F];
    assert_eq!(scan_non_finite(&Dtype::BF16, &nan_bf16).unwrap().count, 1);
    let inf_bf16 = [0x80u8, 0x7F];
    assert_eq!(scan_non_finite(&Dtype::BF16, &inf_bf16).unwrap().count, 1);
    let nan_f32 = 0x7FC0_0000u32.to_le_bytes();
    assert_eq!(scan_non_finite(&Dtype::F32, &nan_f32).unwrap().count, 1);
    let finite_f32 = 1.0f32.to_le_bytes();
    assert!(scan_non_finite(&Dtype::F32, &finite_f32).unwrap().is_finite());

    // A truncated row is refused rather than scanned as if it were whole.
    let err = scan_non_finite(&Dtype::F32, &[0u8; 6])
        .expect_err("a 6-byte F32 buffer is not a whole number of elements")
        .to_string();
    assert!(err.contains("truncated"), "{err}");

    // A dtype the scan cannot read is refused, not guessed.
    let err = scan_non_finite(&Dtype::F8E4M3, &[0u8; 8])
        .expect_err("an FP8 row has no finite-value scan")
        .to_string();
    assert!(err.contains("refusing to guess"), "{err}");
}
