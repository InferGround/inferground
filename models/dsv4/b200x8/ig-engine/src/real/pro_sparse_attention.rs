//! Typed Pro BF16 dual pools and native F32 sink for the selected TRT cubins.
use super::pro_ops::ProOperatorOwner;
use super::{
    DeviceBuf, ProBf16Activation, ProCheckpoint, ProHostTensor, ProRank, ProTensorFormat, Result,
};
use ig_kernels::pro_sparse_ops::{self, ProSparseGeometry, ProSparseInputs, ProSparseRunner};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProSparsePoolRole {
    Swa,
    Dense,
}
fn sink_bytes(bytes: &[u8]) -> Result<()> {
    if bytes.len() != 128 * 4
        || bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000)
    {
        return Err("Pro attention sink requires 128 finite native F32 values".into());
    }
    Ok(())
}
pub struct ProSparseSink {
    data: DeviceBuf,
    source: Arc<ProCheckpoint>,
    layer: usize,
    source_name: Option<String>,
    owner: ProOperatorOwner,
}
impl ProSparseSink {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn source_name(&self) -> Option<&str> {
        self.source_name.as_deref()
    }
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.owner.check()?;
        let mut out = vec![0; self.data.bytes()];
        self.data.read(0, &mut out)?;
        Ok(out)
    }
}
pub struct ProSparsePool {
    data: DeviceBuf,
    pub rows: usize,
    pub role: ProSparsePoolRole,
    source: Arc<ProCheckpoint>,
    layer: usize,
    owner: ProOperatorOwner,
}
impl ProSparsePool {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.owner.check()?;
        let mut out = vec![0; self.data.bytes()];
        self.data.read(0, &mut out)?;
        Ok(out)
    }
}
pub struct ProSparseTables {
    pages: DeviceBuf,
    seq: DeviceBuf,
    cumq: DeviceBuf,
    lengths: DeviceBuf,
    pub geometry: ProSparseGeometry,
    source: Arc<ProCheckpoint>,
    layer: usize,
    owner: ProOperatorOwner,
}
impl ProSparseTables {
    pub fn pages(&self) -> &DeviceBuf {
        &self.pages
    }
    pub fn seq(&self) -> &DeviceBuf {
        &self.seq
    }
    pub fn cumq(&self) -> &DeviceBuf {
        &self.cumq
    }
    pub fn lengths(&self) -> &DeviceBuf {
        &self.lengths
    }
}
pub struct ProSparseOutput {
    activation: ProBf16Activation,
    pub selected_kernel: String,
    pub workspace: pro_sparse_ops::ProSparseWorkspace,
}
impl ProSparseOutput {
    pub fn activation(&self) -> &ProBf16Activation {
        &self.activation
    }
    pub fn into_activation(self) -> ProBf16Activation {
        self.activation
    }
}
pub struct ProSparseAttention {
    source: Arc<ProCheckpoint>,
    layer: usize,
    sink: ProSparseSink,
    runner: ProSparseRunner,
    owner: ProOperatorOwner,
}
impl ProSparseAttention {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        if layer > crate::real::pro_native::PRO_NEXTN_LAYER || !pro_sparse_ops::available() {
            return Err("Pro sparse attention requires a main layer and real CUDA backend".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        let name = format!("{}attn.attn_sink", crate::real::pro_native::layer_prefix(layer));
        let host = source.read(rank, &name)?;
        let ProHostTensor::Raw { spec, bytes } = &host else {
            return Err("Pro attention sink must be native F32".into());
        };
        if spec.format != ProTensorFormat::F32 || spec.shape != [128] {
            return Err("Pro native sink dtype/shape mismatch".into());
        }
        sink_bytes(bytes)?;
        owner.budget(512)?;
        let uploaded = host.upload()?;
        if uploaded.scales.is_some() {
            return Err("Pro F32 sink unexpectedly has quantization scales".into());
        }
        let sink = ProSparseSink {
            data: uploaded.weight,
            source: Arc::clone(&source),
            layer,
            source_name: Some(name),
            owner: owner.child(),
        };
        let runner = ProSparseRunner::new(reserve)?;
        Ok(Self {
            source,
            layer,
            sink,
            runner,
            owner,
        })
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn native_sink(&self) -> &ProSparseSink {
        &self.sink
    }
    pub fn runner(&self) -> &ProSparseRunner {
        &self.runner
    }
    fn peer(&self, owner: &ProOperatorOwner) -> Result<()> {
        self.owner.check()?;
        owner.check()?;
        if self.owner.device != owner.device {
            return Err("Pro sparse input has another device owner".into());
        }
        Ok(())
    }
    fn provenance(&self, source: &Arc<ProCheckpoint>, layer: usize) -> Result<()> {
        if !Arc::ptr_eq(&self.source, source) || layer != self.layer {
            return Err("Pro sparse input has another source/layer".into());
        }
        Ok(())
    }
    fn resident(&self, data: &DeviceBuf) -> Result<()> {
        if data.is_pinned() || data.device() != self.owner.device {
            return Err("Pro sparse allocation must remain resident on its device".into());
        }
        Ok(())
    }
    /// Explicit independent fixture data, not a claim of native sink provenance.
    pub fn fixture_sink(&self, bytes: &[u8]) -> Result<ProSparseSink> {
        self.owner.check()?;
        sink_bytes(bytes)?;
        self.owner.budget(512)?;
        let mut data = DeviceBuf::alloc(512)?;
        self.resident(&data)?;
        data.write(0, bytes)?;
        Ok(ProSparseSink {
            data,
            source: Arc::clone(&self.source),
            layer: self.layer,
            source_name: None,
            owner: self.owner.child(),
        })
    }
    /// D2D staging preserves BF16 and initializes the mandatory 128-row tail.
    /// The caller separately proves the producer/temporal mapping of rows.
    pub fn pool(
        &self,
        activation: &ProBf16Activation,
        role: ProSparsePoolRole,
    ) -> Result<ProSparsePool> {
        self.peer(&activation.owner)?;
        if activation.cols != 512
            || activation.rows == 0
            || activation.rows
                > match role {
                    ProSparsePoolRole::Swa => 16384,
                    ProSparsePoolRole::Dense => 262144,
                }
            || activation.buffer().bytes() < activation.rows * 512 * 2
        {
            return Err("Pro sparse pool requires bounded BF16 D512 rows".into());
        }
        self.resident(activation.buffer())?;
        let bytes = (activation.rows + 128) * 512 * 2;
        self.owner.budget(bytes as u64)?;
        let mut data = DeviceBuf::alloc(bytes)?;
        self.resident(&data)?;
        let launch = (|| {
            ig_kernels::zero(&mut data, bytes)?;
            ig_kernels::copy_d2d_async(
                &mut data,
                0,
                activation.buffer(),
                0,
                activation.rows * 512 * 2,
            )?;
            Ok::<_, Box<dyn std::error::Error>>(())
        })();
        let complete = ig_kernels::sync_per_thread();
        launch?;
        complete?;
        Ok(ProSparsePool {
            data,
            rows: activation.rows,
            role,
            source: Arc::clone(&self.source),
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
    pub fn empty_dense_pool(&self) -> Result<ProSparsePool> {
        self.owner.check()?;
        let bytes = 128 * 512 * 2;
        self.owner.budget(bytes as u64)?;
        let mut data = DeviceBuf::alloc(bytes)?;
        self.resident(&data)?;
        let launch = ig_kernels::zero(&mut data, bytes);
        let complete = ig_kernels::sync_per_thread();
        launch?;
        complete?;
        Ok(ProSparsePool {
            data,
            rows: 0,
            role: ProSparsePoolRole::Dense,
            source: Arc::clone(&self.source),
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
    /// Qualification metadata staging. GPU table construction and production
    /// KV mappings are P3; this entry validates the explicit caller table.
    pub fn tables(
        &self,
        shape: ProSparseGeometry,
        pages: &[i32],
        seq: &[i32],
        cumq: &[i32],
        lengths: &[i32],
    ) -> Result<ProSparseTables> {
        self.owner.check()?;
        shape.table_contract(pages, seq, cumq, lengths)?;
        let b = shape.bytes()?;
        self.owner.budget((b[3] + b[4] + b[5] + b[6]) as u64)?;
        let upload = |values: &[i32]| -> Result<DeviceBuf> {
            let bytes: Vec<_> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
            let mut data = DeviceBuf::alloc(bytes.len())?;
            self.resident(&data)?;
            data.write(0, &bytes)?;
            Ok(data)
        };
        Ok(ProSparseTables {
            pages: upload(pages)?,
            seq: upload(seq)?,
            cumq: upload(cumq)?,
            lengths: upload(lengths)?,
            geometry: shape,
            source: Arc::clone(&self.source),
            layer: self.layer,
            owner: self.owner.child(),
        })
    }
    pub fn apply(
        &self,
        q: &ProBf16Activation,
        swa: &ProSparsePool,
        dense: &ProSparsePool,
        tables: &ProSparseTables,
    ) -> Result<ProSparseOutput> {
        self.apply_with_sink(q, swa, dense, tables, &self.sink)
    }
    pub fn apply_with_sink(
        &self,
        q: &ProBf16Activation,
        swa: &ProSparsePool,
        dense: &ProSparsePool,
        tables: &ProSparseTables,
        sink: &ProSparseSink,
    ) -> Result<ProSparseOutput> {
        for owner in [
            &q.owner,
            &swa.owner,
            &dense.owner,
            &tables.owner,
            &sink.owner,
        ] {
            self.peer(owner)?;
        }
        for (source, layer) in [
            (&swa.source, swa.layer),
            (&dense.source, dense.layer),
            (&tables.source, tables.layer),
            (&sink.source, sink.layer),
        ] {
            self.provenance(source, layer)?;
        }
        let shape = tables.geometry;
        if q.rows != shape.m as usize
            || q.cols != 128 * 512
            || swa.rows != shape.swa_rows as usize
            || dense.rows != shape.dense_rows as usize
            || swa.role != ProSparsePoolRole::Swa
            || dense.role != ProSparsePoolRole::Dense
        {
            return Err("Pro sparse typed query, pool roles, and table geometry differ".into());
        }
        let bytes = shape.bytes()?[0];
        self.owner.budget((bytes + 12) as u64)?;
        let mut data = DeviceBuf::alloc(bytes)?;
        self.resident(&data)?;
        let selected_kernel = pro_sparse_ops::run(
            &self.runner,
            &mut data,
            ProSparseInputs {
                q: q.buffer(),
                swa: swa.buffer(),
                dense: dense.buffer(),
                pages: tables.pages(),
                seq: tables.seq(),
                cumq: tables.cumq(),
                lengths: tables.lengths(),
                sinks: sink.buffer(),
            },
            shape,
        )?;
        Ok(ProSparseOutput {
            activation: ProBf16Activation {
                data,
                rows: q.rows,
                cols: q.cols,
                owner: self.owner.child(),
            },
            selected_kernel: selected_kernel.selected_kernel,
            workspace: selected_kernel.workspace,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_f32_sink_shape_and_finite_boundary() {
        assert!(sink_bytes(&[0; 512]).is_ok());
        assert!(sink_bytes(&[0; 256]).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = [0; 512];
            bytes[..4].copy_from_slice(&value.to_le_bytes());
            assert!(sink_bytes(&bytes).is_err());
        }
    }
}
