//! Keep only the exact checkpoint bytes still consumed after cold conversion.
use super::super::{EagerForwardDevice, sync_kernel_writes};
use crate::resident::{SLOT_ALIGN, TensorSlot, WeightArena};
use crate::{Error, Result};
use glm53f_kernels::host::{DeviceBuf, Stream, current_device_index, d2d_async};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-retained-weights: {value}"))
}
fn align(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(SLOT_ALIGN - 1)
        .map(|v| v / SLOT_ALIGN * SLOT_ALIGN)
        .ok_or_else(|| error("aligned retained extent overflow"))
}
struct Entry {
    layer: u16,
    suffix: String,
    source: TensorSlot,
    target: TensorSlot,
}
struct Layout {
    entries: Vec<Entry>,
    bytes: usize,
    compared: usize,
}
impl Layout {
    fn build(slots: Vec<(u16, String, TensorSlot)>) -> Result<Self> {
        let mut keys = std::collections::BTreeSet::new();
        let mut names = std::collections::BTreeSet::new();
        let mut entries = Vec::new();
        let mut bytes = 0usize;
        let mut compared = 0usize;
        for (layer, suffix, source) in slots {
            if source.len == 0
                || suffix.is_empty()
                || !source.name.ends_with(&suffix)
                || !keys.insert((layer, suffix.clone()))
                || !names.insert(source.name.clone())
            {
                return Err(error("zero, duplicate or mismatched retained slot"));
            }
            let target = TensorSlot {
                name: source.name.clone(),
                off: align(bytes)?,
                len: source.len,
            };
            bytes = target
                .off
                .checked_add(target.len)
                .ok_or_else(|| error("retained extent overflow"))?;
            compared = compared
                .checked_add(source.len)
                .ok_or_else(|| error("retained byte count overflow"))?;
            entries.push(Entry {
                layer,
                suffix,
                source,
                target,
            });
        }
        if entries.is_empty() {
            return Err(error("empty retained weight set"));
        }
        Ok(Self {
            entries,
            bytes: align(bytes)?,
            compared,
        })
    }
}

/// The MTP-only tensors, by the suffix of their checkpoint name `model.language_model.layers.45.*`.
pub(super) const MTP_ENORM: &str = "layers.45.enorm.weight";
pub(super) const MTP_HNORM: &str = "layers.45.hnorm.weight";
pub(super) const MTP_HEAD_NORM: &str = "layers.45.shared_head.norm.weight";
pub(super) const MTP_EH_PROJ: &str = "layers.45.eh_proj.weight";

pub(super) struct Weights {
    arena: WeightArena,
    slots: BTreeMap<u16, BTreeMap<String, TensorSlot>>,
    owner: Arc<Mutex<Stream>>,
    pointer: usize,
    actor: ThreadId,
    rank: i32,
    compared: u64,
}
impl Weights {
    /// `mtp` also keeps layer 78's norms and router plus the four MTP-only tensors
    /// (`enorm`, `hnorm`, `shared_head.norm`, `eh_proj`), which the checkpoint files under
    /// the global entry.
    pub(super) fn open(
        owner: Arc<Mutex<Stream>>,
        stream: &Stream,
        source: &EagerForwardDevice,
        mtp: bool,
    ) -> Result<Self> {
        let mut slots = Vec::new();
        let trunk_layers = crate::flash_contract::LAYERS as u16;
        let layers = if mtp { trunk_layers + 1 } else { trunk_layers };
        for layer in 0..layers {
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                slots.push((layer, suffix.to_owned(), source.resident_slot(layer, suffix)?));
            }
            if layer < trunk_layers {
                for suffix in [
                    "hc_attn_fn",
                    "hc_attn_scale",
                    "hc_attn_base",
                    "hc_ffn_fn",
                    "hc_ffn_scale",
                    "hc_ffn_base",
                ] {
                    slots.push((layer, suffix.to_owned(), source.resident_slot(layer, suffix)?));
                }
            }
            if crate::flash_contract::is_kda_layer(usize::from(layer)) {
                for suffix in [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.b_proj.weight",
                    "self_attn.f_a_proj.weight",
                    "self_attn.f_b_proj.weight",
                    "self_attn.g_a_proj.weight",
                    "self_attn.g_b_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_conv1d.weight",
                    "self_attn.k_conv1d.weight",
                    "self_attn.v_conv1d.weight",
                    "self_attn.o_norm.weight",
                    "self_attn.A_log",
                    "self_attn.dt_bias",
                ] {
                    slots.push((layer, suffix.to_owned(), source.resident_slot(layer, suffix)?));
                }
            } else {
                for suffix in [
                    "self_attn.q_a_layernorm.weight",
                    "self_attn.kv_a_layernorm.weight",
                    "self_attn.indexer.wq_b.weight",
                    "self_attn.indexer.wk.weight",
                    "self_attn.indexer.weights_proj.weight",
                    "self_attn.indexer.k_norm.weight",
                    "self_attn.indexer.k_norm.bias",
                    "self_attn.indexer.index_kpool_compress_gate",
                    "self_attn.indexer.index_kpool_compress_ape",
                ] {
                    slots.push((layer, suffix.to_owned(), source.resident_slot(layer, suffix)?));
                }
            }
            if layer >= crate::flash_contract::FIRST_DENSE {
                for suffix in ["mlp.gate.weight", "mlp.gate.e_score_correction_bias"] {
                    slots.push((layer, suffix.to_owned(), source.resident_slot(layer, suffix)?));
                }
            }
        }
        let globals: &[&str] = if mtp {
            &[
                "embed_tokens.weight",
                "lm_head.weight",
                "norm.weight",
                MTP_ENORM,
                MTP_HNORM,
                MTP_HEAD_NORM,
                MTP_EH_PROJ,
            ]
        } else {
            &["embed_tokens.weight", "lm_head.weight", "norm.weight"]
        };
        for suffix in globals {
            slots.push((
                super::super::GLOBAL_LAYER,
                (*suffix).to_owned(),
                source.resident_slot(super::super::GLOBAL_LAYER, suffix)?,
            ));
        }
        let layout = Layout::build(slots)?;
        // Trunk: 45*(2 norms + 6 mHC) + 34*15 KDA + 11*9 DSA/indexer + 42*2 router + 3 globals = 1056.
        // MTP Layer 45 adds: 2 norms + 9 DSA/indexer + 2 router + 4 MTP globals = 17 (total 1073).
        let expected_entries = if mtp { 1073 } else { 1056 };
        if layout.entries.len() != expected_entries {
            return Err(error(format!(
                "complete retained trunk set required (got {}, expected {expected_entries})",
                layout.entries.len()
            )));
        }
        for entry in &layout.entries {
            source.resident.check_slot(&entry.source)?;
        }
        let arena = WeightArena::attach(DeviceBuf::alloc(layout.bytes).map_err(error)?);
        // The owner exists before the first asynchronous copy, including error paths.
        let mut result = Self {
            arena,
            slots: BTreeMap::new(),
            owner,
            pointer: stream.as_raw() as usize,
            actor: thread::current().id(),
            rank: current_device_index(),
            compared: 0,
        };
        result
            .arena
            .register(layout.entries.iter().map(|e| e.target.clone()))?;
        for entry in &layout.entries {
            let input = source.resident.view(&entry.source);
            let output = result.arena.view(&entry.target);
            unsafe {
                d2d_async(
                    stream,
                    output.ptr().cast_mut().cast(),
                    input.ptr().cast(),
                    input.bytes(),
                )
            }
            .map_err(error)?;
            result
                .slots
                .entry(entry.layer)
                .or_default()
                .insert(entry.suffix.clone(), entry.target.clone());
        }
        result.drain();
        let mut before = vec![0u8; 4 << 20];
        let mut after = vec![0u8; 4 << 20];
        for entry in &layout.entries {
            let input = source.resident.view(&entry.source);
            let output = result.arena.view(&entry.target);
            for offset in (0..entry.source.len).step_by(before.len()) {
                let len = before.len().min(entry.source.len - offset);
                input.read(offset, &mut before[..len]).map_err(error)?;
                output.read(offset, &mut after[..len]).map_err(error)?;
                if before[..len] != after[..len] {
                    return Err(error(format!(
                        "retained bytes differ: {}",
                        entry.source.name
                    )));
                }
                result.compared += len as u64;
            }
        }
        if result.compared != layout.compared as u64 {
            return Err(error("incomplete retained-byte comparison"));
        }
        Ok(result)
    }
    pub(super) fn view(&self, layer: u16, suffix: &str) -> Result<DeviceBuf> {
        let slot = self
            .slots
            .get(&layer)
            .and_then(|layer| layer.get(suffix))
            .ok_or_else(|| error("weight is not in the actual retained set"))?;
        self.arena.check_slot(slot)?;
        Ok(self.arena.view(slot))
    }
    pub(super) fn bytes(&self) -> u64 {
        self.arena.bytes() as u64
    }
    pub(super) fn compared_bytes(&self) -> u64 {
        self.compared
    }
    fn drain(&self) {
        let _keep_owner = &self.owner;
        let stream = Stream::from_raw(self.pointer as *mut std::ffi::c_void);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || sync_kernel_writes(&stream, "retained checkpoint byte readers").is_err()
        {
            eprintln!("capacity-retained-weights: unknown completion; abort with owners live");
            std::process::abort();
        }
    }
}
impl Drop for Weights {
    fn drop(&mut self) {
        self.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_arena_slots_map_without_overlap_and_invalid_layouts_are_rejected() {
        if !glm53f_kernels::is_stub_build() {
            return;
        }
        let mut arena = WeightArena::attach(DeviceBuf::alloc_pinned(8192).unwrap());
        let a = TensorSlot {
            name: "model.layers.0.norm".into(),
            off: 0,
            len: 16,
        };
        let b = TensorSlot {
            name: "model.layers.3.gate".into(),
            off: 4096,
            len: 32,
        };
        arena.register([a.clone(), b.clone()]).unwrap();
        arena.upload(&a, &[7; 16]).unwrap();
        arena.upload(&b, &[9; 32]).unwrap();
        let layout = Layout::build(vec![
            (0, "norm".into(), a.clone()),
            (3, "gate".into(), b.clone()),
        ])
        .unwrap();
        let mut target = WeightArena::attach(DeviceBuf::alloc_pinned(layout.bytes).unwrap());
        target
            .register(layout.entries.iter().map(|e| e.target.clone()))
            .unwrap();
        for entry in &layout.entries {
            target
                .upload(
                    &entry.target,
                    &arena.read_slot_bytes(&entry.source).unwrap(),
                )
                .unwrap();
            assert_eq!(
                arena.read_slot_bytes(&entry.source).unwrap(),
                target.read_slot_bytes(&entry.target).unwrap()
            );
        }
        assert_eq!(layout.compared, 48);
        assert_eq!(layout.bytes, 8192);
        assert!(
            Layout::build(vec![
                (0, "norm".into(), a.clone()),
                (0, "norm".into(), a.clone())
            ])
            .is_err()
        );
        assert!(Layout::build(vec![(0, "other".into(), a.clone())]).is_err());
        assert!(Layout::build(Vec::new()).is_err());
        assert!(
            Layout::build(vec![(
                0,
                "norm".into(),
                TensorSlot {
                    len: 0,
                    ..a.clone()
                }
            )])
            .is_err()
        );
        assert!(
            Layout::build(vec![(
                0,
                "norm".into(),
                TensorSlot {
                    len: usize::MAX,
                    ..a
                }
            )])
            .is_err()
        );
        assert_eq!(arena.read_slot_bytes(&b).unwrap(), vec![9; 32]);
    }
}
