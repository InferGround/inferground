//! P2 dense group: Hy4's dense layer runs its gate and up projections as two GEMMs, pinned in the
//! sources.
//!
//! Layer 0's gate and up are 18432 wide each; fused (36864) they exceed the engine's MAX_N and the
//! DeepGEMM wrapper's 32768, so they are packed apart and multiplied one after the other, each
//! output copied into its half of the SwiGLU input rows. SGLang's SwiGLU computes silu(gate) * up
//! over rows laid out [gate | up], so the gate must take the first half. A change of that order,
//! or a return to the fused role for the dense layer, turns these red.

const NN: &str = include_str!("../src/capacity_nn.rs");
const DENSE: &str = include_str!("../src/r5_native_dense.rs");

fn between<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let from = source.find(start).unwrap_or_else(|| panic!("{start} not found"));
    let rest = &source[from..];
    &rest[..rest.find(end).unwrap_or_else(|| panic!("{end} not found after {start}"))]
}

#[test]
fn the_dense_layer_packs_its_gate_and_up_apart_and_the_shared_experts_stay_fused() {
    let roles = between(NN, "let mut roles = vec![", "for (role, names) in roles {");
    assert!(
        roles.contains("if layer < crate::hy4_contract::FIRST_DENSE {\n                    roles.push((Role::DenseGate, vec![gate.as_str()]));\n                    roles.push((Role::DenseUp, vec![up.as_str()]));\n                } else {\n                    roles.push((Role::GateUp, vec![gate.as_str(), up.as_str()]));"),
        "dense layers pack DenseGate and DenseUp; MoE layers' shared experts pack the fused GateUp"
    );
    assert!(!roles.contains("(Role::GateUp, vec![gate.as_str(), up.as_str()]),\n                    (Role::Down"), "no unconditional fused GateUp");
}

#[test]
fn the_mlp_takes_the_split_path_with_the_gate_in_the_first_half() {
    let mlp = between(DENSE, "fn project_mlp_on(", "let activation = self");
    assert!(
        mlp.contains("if self.bank.contains_key(&(layer, Role::DenseGate)) {")
            && mlp.contains("return self.project_dense_split_on("),
        "a dense layer's MLP goes through the split path"
    );
    let split = between(DENSE, "fn project_dense_split_on(", "\n    }\n}\n");
    assert!(
        split.contains("for (part, bank) in [gate, up].into_iter().enumerate() {")
            && split.contains("gate_up.ptr_at(part * half).cast_mut(),"),
        "the gate output goes to the first half of each SwiGLU input row, the up output to the second"
    );
    assert!(split.contains("raw(gate_up),"), "the SwiGLU reads the side-by-side rows");
    assert!(split.contains("!std::ptr::eq(scratch, &self.scratch)"), "main stream only: one SwiGLU input buffer");
}
