//! Host arguments for the pinned text-only TileKernels Engram hash.

use super::DeviceBytes;
use crate::decode40::decode_native_kv::{args, Handle, Module};
use crate::{copystage, cudamem, engram_tables as table, model40};
use ds41f_sys::abi::{dtype, Tensor};
use serde_json::{json, Value};
use std::{collections::BTreeMap, mem::size_of, ptr::from_mut};

const CUBIN_SHA256: &str = "ec05528c0f44b09ca4fc1eb10d41051de8a663a1e21a2fc6d29ec8bc07048a31";
const CUDA_SOURCE_SHA256: &str = "5644f23366597a39690619a6f7b9c246f8da371b88b9e17db80b40d957ecbd0d";
const NATIVE_CACHE_KEY: &str = "eb8bd5208a852df3d032895af148bdbf0d04974f96be6b4f118f93f1f1063011";
const DIR: &str = "DS41F_R10_NATIVE_ENGRAM_HASH_DIR";
const COMPARE: &str = "DS41F_R10_NATIVE_ENGRAM_HASH_COMPARE";
const LAYERS: usize = table::LAYERS.len();
const WARP: usize = 32;

pub(super) struct NativeHash {
    module: Module,
    function: Handle,
    multipliers: DeviceBytes,
    vocab_sizes: DeviceBytes,
    offsets: DeviceBytes,
    windows: DeviceBytes,
    capacity: usize,
    compare: bool,
    launches_by_width: BTreeMap<usize, u64>,
    compared_bytes: u64,
}

impl NativeHash {
    pub(super) fn load(capacity: usize) -> Result<Option<Self>, String> {
        let compare = std::env::var(COMPARE).as_deref() == Ok("1");
        if std::env::var_os(DIR).is_none() {
            return if compare {
                Err("Native Engram hash comparison requires the pinned device kernel".into())
            } else {
                Ok(None)
            };
        }
        if !cudamem::device_mode() || capacity == 0 {
            return Err("Native Engram hash requires a resident device owner".into());
        }
        let module = Module::load(DIR, CUBIN_SHA256)?;
        let function = module.function(c"engram_hash_kernel_cuda_kernel")?;
        let multipliers: Vec<u8> = (0..LAYERS)
            .flat_map(table::multipliers)
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let vocab_sizes: Vec<u8> = (0..LAYERS)
            .flat_map(table::vocab_sizes)
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let offsets: Vec<u8> = (0..LAYERS)
            .flat_map(table::offsets)
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Ok(Some(Self {
            module,
            function,
            multipliers: DeviceBytes::upload(&multipliers)?,
            vocab_sizes: DeviceBytes::upload(&vocab_sizes)?,
            offsets: DeviceBytes::upload(&offsets)?,
            windows: DeviceBytes::new(capacity * table::MAX_NGRAM * size_of::<i32>())?,
            capacity,
            compare,
            launches_by_width: BTreeMap::new(),
            compared_bytes: 0,
        }))
    }

    pub(super) fn launch(&mut self, windows: &[i64], destination: &Tensor) -> Result<(), String> {
        let tokens = windows.len() / table::MAX_NGRAM;
        if !(1..=self.capacity).contains(&tokens) || windows.len() != tokens * table::MAX_NGRAM {
            return Err("Native Engram hash has invalid input rows".into());
        }
        let entry = "native DeepInfer text Engram hash";
        self.validate_launch(tokens, self.windows.ptr(), destination, entry)?;
        let mut window_bytes = Vec::with_capacity(windows.len() * size_of::<i32>());
        for &id in windows {
            if !(0..table::TOKEN_VOCAB as i64).contains(&id) {
                return Err(
                    "Native Engram text hash received an invalid compressed token ID".into(),
                );
            }
            window_bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        copystage::upload(self.windows.ptr(), &window_bytes)?;

        self.submit(tokens, self.windows.ptr(), destination, entry)?;

        if self.compare {
            let expected: Vec<u8> = (0..LAYERS)
                .flat_map(|position| model40::engram_hash_rows(windows, position))
                .flat_map(i32::to_le_bytes)
                .collect();
            let actual = copystage::download(destination.data, expected.len())?;
            if actual != expected {
                let difference = actual
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b)
                    .ok_or("Native Engram hash byte count changed")?;
                return Err(format!(
                    "Native Engram hash differs at layer {}, token {}, entry {}",
                    difference / size_of::<i32>() / table::ENTRIES_PER_TOKEN / tokens,
                    difference / size_of::<i32>() / table::ENTRIES_PER_TOKEN % tokens,
                    difference / size_of::<i32>() % table::ENTRIES_PER_TOKEN,
                ));
            }
            self.compared_bytes += actual.len() as u64;
        }
        *self.launches_by_width.entry(tokens).or_default() += 1;
        Ok(())
    }

    pub(super) fn supports_graph_inputs(&self) -> bool {
        !self.compare
    }

    pub(super) fn launch_graph(&mut self, tokens: usize, windows: Handle, destination: &Tensor) -> Result<(), String> {
        if !self.supports_graph_inputs() {
            return Err("Captured Engram hash requires no comparison readback".into());
        }
        let entry = "native DeepInfer graph Engram hash";
        self.validate_launch(tokens, windows, destination, entry)?;
        self.submit(tokens, windows, destination, entry)?;
        *self.launches_by_width.entry(tokens).or_default() += 1;
        Ok(())
    }

    fn validate_launch(
        &self, tokens: usize, windows: Handle, destination: &Tensor, entry: &'static str,
    ) -> Result<(), String> {
        let rows = tokens as i64;
        let columns = table::ENTRIES_PER_TOKEN as i64;
        if !(1..=self.capacity).contains(&tokens)
            || windows.is_null() || windows.addr() % size_of::<i32>() != 0
            || destination.ndim != 3
            || destination.shape != [LAYERS as i64, rows, columns, 0]
            || destination.stride != [rows * columns, columns, 1, 0]
            || destination.dtype != dtype::I32
            || destination.data.is_null()
        {
            return Err(
                "Native Engram hash expects compact I32 [layers, tokens, heads] output".into(),
            );
        }
        let stream = ds41f_shim::stream::entry(entry)?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err(
                "Native Engram hash and DeepEP fetch must use the same installed stream".into(),
            );
        }
        Ok(())
    }

    fn submit(
        &self, tokens: usize, mut ngram_token_ids: Handle, destination: &Tensor, entry: &'static str,
    ) -> Result<(), String> {
        let mut multipliers = self.multipliers.ptr();

        let mut offsets = self.offsets.ptr();
        let mut output = destination.data;
        let mut vocab_sizes = self.vocab_sizes.ptr();
        let mut num_tokens = tokens as i32;
        // The original TVM host wrapper uses a warp per 32 token rows and
        // grid.y for the two layers. The shared loader sets the PDL attribute.
        self.module.launch_grid(
            self.function,
            [tokens.div_ceil(WARP) as u32, LAYERS as u32, 1],
            WARP as u32,
            0,
            &mut args![
                multipliers,
                ngram_token_ids,
                offsets,
                output,
                vocab_sizes,
                num_tokens
            ],
            entry,
        )?;

        Ok(())
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "symbol": "engram_hash_kernel_cuda_kernel",
            "cuda_source_sha256": CUDA_SOURCE_SHA256,
            "cubin_sha256": CUBIN_SHA256,
            "cache_key": NATIVE_CACHE_KEY,
            "hash_output": "same_stream_deepep_receive_indices",
            "launches_by_tokens": self.launches_by_width,
            "comparison_enabled": self.compare,
            "compared_bytes": self.compared_bytes,
        })
    }
}
