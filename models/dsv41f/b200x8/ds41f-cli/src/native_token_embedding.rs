//! Host launch for the pinned DeepInfer BF16 vocabulary gather.

use crate::{
    cudamem,
    decode40::decode_native_kv::{args, Handle, Module},
    layer0::{Buffer, Geo},
};
use ds41f_sys::abi::dtype;
use serde_json::{json, Value};
use std::{mem::size_of, ptr::from_mut};

const DIRECTORY: &str = "DS41F_R10_NATIVE_TOKEN_EMBEDDING_DIR";
const SHA256: &str = "55bd1f2ee8ed6c4489b36df18719f65090bf176e86dddfda0c6a81667bdfc052";
const HIDDEN: usize = 5120;
const VOCAB: usize = 129280;

pub(crate) struct NativeTokenEmbedding {
    module: Module,
    function: Handle,
    indices: Buffer,
    enqueues: u64,
    rows: u64,
    copied_rows: u64,
}

impl NativeTokenEmbedding {
    pub(crate) fn requested() -> bool {
        std::env::var_os(DIRECTORY).is_some()
    }

    pub(crate) fn load(geo: &Geo) -> Result<Option<Self>, String> {
        if !Self::requested() {
            return Ok(None);
        }
        if (geo.vocab, geo.hidden) != (VOCAB, HIDDEN) || !cudamem::device_mode() {
            return Err(
                "Pinned DeepInfer vocabulary gather requires the DSV41F device geometry".into(),
            );
        }
        let module = Module::load(DIRECTORY, SHA256)?;
        let function = module.function(c"_gather_kernel")?;
        Ok(Some(Self {
            module,
            function,
            // Eager prefill gathers up to the packed prefill capacity.
            indices: Buffer::overwritten(&[crate::layer0::r11_prefill_capacity()], dtype::I32),
            enqueues: 0,
            rows: 0,
            copied_rows: 0,
        }))
    }

    pub(crate) fn gather(
        &mut self,
        ids: &[usize],
        weight: &Buffer,
        out: &Buffer,
    ) -> Result<(), String> {
        let entry = "native DeepInfer token embedding";
        let stream = ds41f_shim::stream::entry(entry)?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err("Vocabulary gather must share the metadata and model stream".into());
        }
        if ids.is_empty() || ids.len() > crate::layer0::r11_prefill_capacity() || ids.iter().any(|&id| id >= VOCAB) {
            return Err("Vocabulary gather has invalid token IDs or row count".into());
        }
        validate_matrix(weight, VOCAB)?;
        validate_matrix(out, ids.len())?;
        let packed: Vec<u8> = ids
            .iter()
            .flat_map(|&id| (id as i32).to_le_bytes())
            .collect();
        self.indices.upload_at(0, &packed)?;
        self.launch(self.indices.address() as Handle, ids.len(), weight, out, entry)?;
        self.copied_rows += ids.len() as u64;
        Ok(())
    }

    /// The graph owns these I32 input IDs and records their upload.
    pub(crate) fn gather_graph(
        &mut self, indices: Handle, rows: usize, weight: &Buffer, out: &Buffer,
    ) -> Result<(), String> {
        let entry = "native DeepInfer graph token embedding";
        let stream = ds41f_shim::stream::entry(entry)?;
        if !(1..=192).contains(&rows) || indices.is_null() || indices.addr() % size_of::<i32>() != 0
            || stream.is_null() || stream != cudamem::copy_stream()
        {
            return Err("Captured vocabulary gather has invalid indices or stream".into());
        }
        validate_matrix(weight, VOCAB)?;
        validate_matrix(out, rows)?;
        self.launch(indices, rows, weight, out, entry)
    }

    fn launch(
        &mut self, mut index: Handle, count: usize, weight: &Buffer, out: &Buffer,
        entry: &'static str,
    ) -> Result<(), String> {
        let mut input = weight.address() as Handle;
        let mut output = out.address() as Handle;
        let mut rows = count as i32;
        let mut vocab = VOCAB as i32;
        self.module.launch_grid(
            self.function,
            [rows as u32, 1, 1],
            256,
            0,
            &mut args![index, input, output, rows, vocab],
            entry,
        )?;
        self.enqueues += 1;
        self.rows += count as u64;
        Ok(())
    }

    pub(crate) fn report(&self) -> Value {
        json!({
            "cubin_sha256": SHA256,
            "host_enqueues": self.enqueues,
            "rows_gathered": self.rows,
            "token_index_h2d_bytes": self.copied_rows * 4,
        })
    }
}

fn validate_matrix(buffer: &Buffer, rows: usize) -> Result<(), String> {
    // SAFETY: the caller retains the Buffer and its descriptor for this launch.
    let tensor = unsafe { &*buffer.ptr() };
    if !buffer.is_device()
        || tensor.ndim != 2
        || tensor.shape != [rows as i64, HIDDEN as i64, 0, 0]
        || tensor.dtype != dtype::BF16
        || !buffer.is_contiguous()
        || tensor.data.is_null()
        || tensor.data.addr() % 16 != 0
    {
        return Err(format!(
            "Vocabulary gather requires an aligned device BF16 [{rows}, {HIDDEN}] tensor"
        ));
    }
    Ok(())
}
