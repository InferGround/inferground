//! Stable per-layer derived rows, adapted from SGLang's token-to-KV pool.
use std::collections::BTreeMap;

use mimo26f_kernels::host::{DeviceBuf, Event, Stream};

use crate::{Error, Result};

pub const CAPACITY: u32 = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Identity {
    pub device: i32,
    pub owner: u8,
    pub request: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Slot {
    Mla(u16),
    Indexer(u32),
}

/// Current FP32 rows are never published as historical quantized rows.
pub struct RowLedger {
    last: Option<u32>,
    ready: [bool; CAPACITY as usize],
}

impl Default for RowLedger {
    fn default() -> Self {
        Self {
            last: None,
            ready: [false; CAPACITY as usize],
        }
    }
}

impl RowLedger {
    pub fn begin(&mut self, pos: u32, key_len: u32) -> Result<(Vec<u32>, u64)> {
        if pos >= CAPACITY || key_len != pos + 1 {
            return Err(Error::new(
                "derived history requires a causal prefix within 128 positions",
            ));
        }
        if self.last.is_some_and(|last| pos <= last) {
            self.ready.fill(false);
        }
        self.last = Some(pos);
        self.ready[pos as usize] = false;
        let missing: Vec<u32> = (0..pos).filter(|&p| !self.ready[p as usize]).collect();
        let hits = u64::from(pos) - missing.len() as u64;
        Ok((missing, hits))
    }

    pub fn publish_history(&mut self, positions: &[u32]) -> Result<()> {
        let current = self
            .last
            .ok_or_else(|| Error::new("derived history has no active position"))?;
        if positions.iter().any(|&p| p >= current) {
            return Err(Error::new(
                "derived history refuses to publish a current or future row as history",
            ));
        }
        for &p in positions {
            self.ready[p as usize] = true;
        }
        Ok(())
    }
}

pub fn required_bytes(
    layers: u16,
    full_layers: u32,
    key_width: usize,
    value_width: usize,
) -> Result<u64> {
    let mla = (layers as u64).checked_mul(
        (key_width as u64)
            .checked_add(value_width as u64)
            .ok_or_else(|| Error::new("derived history geometry overflow"))?,
    );
    mla.and_then(|n| n.checked_add(u64::from(full_layers) * 128))
        .and_then(|n| n.checked_mul(u64::from(CAPACITY) * 4))
        .ok_or_else(|| Error::new("derived history byte accounting overflow"))
}

struct Slab {
    buffers: Vec<DeviceBuf>,
    graph_parents:Vec<Option<std::sync::Arc<std::sync::Mutex<DeviceBuf>>>>,
    widths: Vec<usize>,
    rows: RowLedger,
    fence: Event,
}

pub struct HistoryPool {
    pub budget: u64,
    pub reserved: u64,
    pub resident: u64,
    pub allocations: u64,
    pub mla_hits: u64,
    pub mla_misses: u64,
    pub projection_calls: u64,
    pub indexer_hits: u64,
    pub indexer_decodes: u64,
    identity: Identity,
    layers: u16,
    full_layers: u32,
    key_width: usize,
    value_width: usize,
    slabs: BTreeMap<Slot, Slab>,
}

impl HistoryPool {
    pub fn new(
        budget: u64,
        identity: Identity,
        layers: u16,
        full_layers: u32,
        key_width: usize,
        value_width: usize,
    ) -> Result<Self> {
        let reserved = required_bytes(layers, full_layers, key_width, value_width)?;
        if layers == 0 || key_width == 0 || value_width == 0 || reserved > budget {
            return Err(Error::new(format!(
                "R2 history budget refused: need={reserved} budget={budget}"
            )));
        }
        Ok(Self {
            budget,
            reserved,
            resident: 0,
            allocations: 0,
            mla_hits: 0,
            mla_misses: 0,
            projection_calls: 0,
            indexer_hits: 0,
            indexer_decodes: 0,
            identity,
            layers,
            full_layers,
            key_width,
            value_width,
            slabs: BTreeMap::new(),
        })
    }

    /// Invalidate request rows after every previous reader has completed.
    pub fn reset_request(&mut self) -> Result<()> {
        for slab in self.slabs.values_mut() {
            slab.fence.sync().map_err(|e| Error::new(e.to_string()))?;
            slab.rows = RowLedger::default();
        }
        Ok(())
    }

    pub fn check_identity(&self, identity: Identity) -> Result<()> {
        if identity != self.identity {
            return Err(Error::new(
                "derived history device, owner or request identity changed",
            ));
        }
        Ok(())
    }

    pub fn begin(
        &mut self,
        identity: Identity,
        slot: Slot,
        pos: u32,
        key_len: u32,
    ) -> Result<(Vec<DeviceBuf>, Vec<u32>)> {
        self.check_identity(identity)?;
        if pos >= CAPACITY || key_len != pos + 1 {
            return Err(Error::new(
                "derived history position admission refused before allocation",
            ));
        }
        let widths = match slot {
            Slot::Mla(layer) if layer < self.layers => vec![self.key_width, self.value_width],
            Slot::Indexer(index) if index < self.full_layers => vec![128],
            _ => {
                return Err(Error::new(
                    "derived history layer or indexer slot is outside the bound geometry",
                ))
            }
        };
        if !self.slabs.contains_key(&slot) {
            let bytes = widths
                .iter()
                .try_fold(0u64, |n, &w| {
                    n.checked_add(w as u64 * u64::from(CAPACITY) * 4)
                })
                .ok_or_else(|| Error::new("derived history allocation accounting overflow"))?;
            if self
                .resident
                .checked_add(bytes)
                .is_none_or(|n| n > self.reserved || n > self.budget)
            {
                return Err(Error::new(
                    "derived history persistent allocation exceeds its preflight reservation",
                ));
            }
            let mut buffers=Vec::with_capacity(widths.len());
            let mut graph_parents=Vec::with_capacity(widths.len());
            for &width in &widths {
                let allocation=DeviceBuf::alloc(width*CAPACITY as usize*4).map_err(|e|Error::new(e.to_string()))?;
                let (buffer,parent)=crate::r4_layer_graph::retain_storage(allocation)?;
                buffers.push(buffer);graph_parents.push(parent);
            }
            let fence = Event::new_disable_timing().map_err(|e| Error::new(e.to_string()))?;
            self.allocations += buffers.len() as u64;
            self.resident += bytes;
            self.slabs.insert(
                slot,
                Slab {
                    buffers,graph_parents,
                    widths,
                    rows: RowLedger::default(),
                    fence,
                },
            );
        }
        let slab = self
            .slabs
            .get_mut(&slot)
            .expect("allocated stable history slab");
        let (missing, hits) = slab.rows.begin(pos, key_len)?;
        match slot {
            Slot::Mla(_) => {
                self.mla_hits += hits;
                self.mla_misses += missing.len() as u64;
            }
            Slot::Indexer(_) => {
                self.indexer_hits += hits;
            }
        }
        let views = slab
            .buffers
            .iter()
            .zip(&slab.widths)
            .map(|(buffer, &width)| {
                DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), key_len as usize * width * 4)
            })
            .collect();
        Ok((views, missing))
    }

    pub fn fence(&self, stream: &Stream, slot: Slot) -> Result<()> {
        let slab = self
            .slabs
            .get(&slot)
            .ok_or_else(|| Error::new("derived history slab is not allocated"))?;
        crate::forward_device::fence_kernel_writes(stream, &slab.fence, "derived history row")
    }

    pub fn commit(
        &mut self,
        identity: Identity,
        stream: &Stream,
        slot: Slot,
        missing: &[u32],
    ) -> Result<()> {
        self.check_identity(identity)?;
        self.fence(stream, slot)?;
        self.slabs
            .get_mut(&slot)
            .expect("fenced history slab")
            .rows
            .publish_history(missing)?;
        match slot {
            Slot::Mla(_) => self.projection_calls += missing.len() as u64 + 1,
            Slot::Indexer(_) => self.indexer_decodes += missing.len() as u64,
        }
        Ok(())
    }

    pub fn metrics(&self) -> serde_json::Value {
        serde_json::json!({"budget_bytes":self.budget,"reserved_bytes":self.reserved,
            "resident_bytes":self.resident,"allocations":self.allocations,
            "mla_history_hits":self.mla_hits,"mla_history_misses":self.mla_misses,
            "projection_calls":self.projection_calls,"indexer_history_hits":self.indexer_hits,
            "indexer_decodes":self.indexer_decodes})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_transition_requires_quantized_reload() {
        let mut rows = RowLedger::default();
        assert_eq!(rows.begin(0, 1).unwrap(), (vec![], 0));
        assert!(rows.publish_history(&[0]).is_err());
        let current = f32::from_bits(0x3f80_8000);
        let mut raw = vec![0u8; mimo26f_kernels::indexer_k::INDEXER_K_BF16_ROW_BYTES];
        mimo26f_kernels::indexer_k::encode_row_bf16(&vec![current; 128], &mut raw).unwrap();
        let mut decoded = vec![0.0f32; 128];
        mimo26f_kernels::indexer_k::decode_row_bf16(&raw, &mut decoded).unwrap();
        let persisted = decoded[0];
        assert_ne!(current.to_bits(), persisted.to_bits());
        assert_eq!(rows.begin(1, 2).unwrap(), (vec![0], 0));
        rows.publish_history(&[0]).unwrap();
        assert_eq!(rows.begin(2, 3).unwrap(), (vec![1], 1));
        rows.publish_history(&[1]).unwrap();
        assert_eq!(rows.begin(3, 4).unwrap(), (vec![2], 2));
    }

    #[test]
    fn rewind_and_rewrite_invalidate_the_visible_prefix() {
        let mut rows = RowLedger::default();
        rows.begin(64, 65).unwrap();
        rows.publish_history(&(0..64).collect::<Vec<_>>()).unwrap();
        assert_eq!(rows.begin(65, 66).unwrap(), (vec![64], 64));
        assert_eq!(
            rows.begin(32, 33).unwrap(),
            ((0..32).collect::<Vec<_>>(), 0)
        );
        rows.publish_history(&(0..32).collect::<Vec<_>>()).unwrap();
        assert_eq!(
            rows.begin(32, 33).unwrap(),
            ((0..32).collect::<Vec<_>>(), 0)
        );
        assert_eq!(rows.begin(0, 1).unwrap(), (vec![], 0));
    }

    #[test]
    fn capacity_edges_and_noncausal_axes_refuse() {
        for pos in [0, 31, 32, 33, 63, 64, 65, 127] {
            assert!(RowLedger::default().begin(pos, pos + 1).is_ok());
        }
        let mut rows = RowLedger::default();
        assert!(rows.begin(128, 129).is_err());
        assert!(rows.begin(32, 32).is_err());
        assert!(rows.publish_history(&[0]).is_err());
    }

    #[test]
    fn complete_reservation_and_identity_precede_any_gpu_allocation() {
        let id = Identity {
            device: 0,
            owner: 0,
            request: 0,
        };
        let bytes = required_bytes(78, 21, 16384, 16384).unwrap();
        assert_eq!(bytes, 1_309_999_104);
        assert!(HistoryPool::new(bytes - 1, id, 78, 21, 16384, 16384).is_err());
        let pool = HistoryPool::new(bytes, id, 78, 21, 16384, 16384).unwrap();
        assert_eq!(pool.resident, 0);
        for other in [
            Identity { device: 1, ..id },
            Identity { owner: 1, ..id },
            Identity { request: 1, ..id },
        ] {
            assert!(pool.check_identity(other).is_err());
        }
        assert!(required_bytes(78, 21, usize::MAX, usize::MAX).is_err());
    }
}

impl HistoryPool {
    /// Obtain already allocated physical parents without advancing RowLedger.
    /// Native graph owners retire before these aliases or the actual pool.
    pub(crate) fn layer_graph_backing(&self,identity:Identity,layer:u16)->Result<Vec<DeviceBuf>> {
        self.check_identity(identity)?;
        if mimo26f_kernels::is_stub_build() || mimo26f_kernels::host::current_device_index()!=identity.device
            || mimo26f_kernels::CaptureGuard::active() || self.layers!=78 || self.full_layers!=21
            || self.key_width!=16384 || self.value_width!=16384 || layer<4 || layer>=78 {
            return Err(Error::new("layer-graph history requires the original actual fixed-capacity model owner"));
        }
        let slab=self.slabs.get(&Slot::Mla(layer)).ok_or_else(||Error::new("layer-graph history requires completed original cold preparation"))?;
        if slab.buffers.len()!=2 || slab.widths!=[16384,16384] {return Err(Error::new("layer-graph history slab geometry changed"));}
        slab.buffers.iter().zip(&slab.graph_parents).map(|(buffer,owner)|{
            let parent=owner.as_ref().ok_or_else(||Error::new("layer-graph history lacks its actual cold allocation parent"))?;
            let actual=parent.lock().map_err(|_|Error::new("layer-graph history actual parent poisoned"))?;
            if actual.bytes()!=8<<20 || !actual.owns_device_storage() || actual.is_pinned() || actual.device()!=identity.device
                || actual.ptr()!=buffer.ptr() || actual.bytes()!=buffer.bytes() {
                return Err(Error::new("layer-graph history physical parent changed"));
            }
            Ok(unsafe{DeviceBuf::from_retained_owner(actual.ptr().cast_mut(),actual.bytes(),identity.device,std::sync::Arc::clone(parent))})
        }).collect()
    }
}
