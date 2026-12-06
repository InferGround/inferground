//! Host launch of the pinned text-only DeepInfer Engram gate.

use crate::decode40::decode_native_kv::{args, Handle, Module};
use crate::{
    cudamem,
    layer0::{Buffer, Geo},
};
use ds41f_sys::abi::{dtype, Tensor};
use serde_json::{json, Value};
use std::{cell::Cell, ptr::from_mut};

const GATE_DIR: &str = "DS41F_R10_NATIVE_ENGRAM_TEXT_GATE_DIR";
const FUSION_DIR: &str = "DS41F_R10_NATIVE_ENGRAM_FUSED_WEIGHT_DIR";
const GATE_SHA: &str = "ee18874adab0c723d3925b22d8d0ececfd7874597f3e83e9e5b0bdb8df344274";
const FUSION_SHA: &str = "5c3655e6fe99363425061c9b682b0c43583f9a6caebaf11f3e07dcb54a88bca8";
const HIDDEN: usize = 5120;
const HC: usize = 4;
const GATE_SHARED_BYTES: u32 = 14336;

pub(crate) struct NativeGate {
    module: Module,
    function: Handle,
    launches: Cell<u64>,
}

impl NativeGate {
    pub(crate) fn requested() -> bool {
        std::env::var_os(GATE_DIR).is_some() || std::env::var_os(FUSION_DIR).is_some()
    }

    pub(crate) fn load(geo: &Geo) -> Result<Option<(Self, WeightFusion)>, String> {
        if !Self::requested() {
            return Ok(None);
        }
        if (geo.m, geo.hidden, geo.eps) != (HC, HIDDEN, 1e-20) || !cudamem::device_mode() {
            return Err("Pinned text Engram gate requires the DSV41F device geometry".into());
        }
        let module = Module::load(GATE_DIR, GATE_SHA)?;
        module.require_multiprocessors(148)?;
        let function = module.function(c"engram_gate_fwd_kernel_cuda_kernel")?;
        module.set_dynamic_shared_memory(function, GATE_SHARED_BYTES)?;
        let fusion_module = Module::load(FUSION_DIR, FUSION_SHA)?;
        let fusion_function = fusion_module.function(c"engram_fused_weight_kernel_cuda_kernel")?;
        Ok(Some((
            Self {
                module,
                function,
                launches: Cell::new(0),
            },
            WeightFusion {
                module: fusion_module,
                function: fusion_function,
            },
        )))
    }

    pub(crate) fn launch(
        &self,
        kv: &Buffer,
        trunk: &Buffer,
        fused: &Buffer,
        tokens: usize,
    ) -> Result<(), String> {
        let rows = i64::try_from(tokens).map_err(|_| "Engram token count overflow")?;
        let mut num_tokens = i32::try_from(tokens).map_err(|_| "Engram token count overflow")?;
        if tokens == 0 {
            return Err("Text Engram gate requires a positive token count".into());
        }
        let hidden = HIDDEN as i64;
        let hc = HC as i64;
        let entry = "native DeepInfer text Engram gate";
        installed_stream(entry)?;
        let mut kv = compact_device(kv, &[rows, hc + 1, hidden], dtype::BF16)?.data;
        let mut trunk = compact_device(trunk, &[rows, hc, hidden], dtype::BF16)?.data;
        let mut weight = compact_device(fused, &[hc, hidden], dtype::F32)?.data;
        self.module.launch_grid(
            self.function,
            [4, 592, 1],
            32,
            GATE_SHARED_BYTES,
            &mut args![kv, trunk, weight, num_tokens],
            entry,
        )?;
        self.launches.set(self.launches.get() + 1);
        Ok(())
    }

    pub(crate) fn report(&self) -> Value {
        json!({
            "text_gate_cubin_sha256": GATE_SHA,
            "fused_weight_cubin_sha256": FUSION_SHA,
            "gate_host_enqueues": self.launches.get(),
        })
    }
}

pub(crate) struct WeightFusion {
    module: Module,
    function: Handle,
}

impl WeightFusion {
    pub(crate) fn fuse(
        &self,
        embed: &Buffer,
        hidden: &Buffer,
        fused: &Buffer,
    ) -> Result<(), String> {
        let shape = [HC as i64, HIDDEN as i64];
        let entry = "native DeepInfer Engram weight fusion";
        let stream = installed_stream(entry)?;
        let mut weight_embed = compact_device(embed, &shape, dtype::BF16)?.data;
        let mut weight_fused = compact_device(fused, &shape, dtype::F32)?.data;
        let mut weight_hidden = compact_device(hidden, &shape, dtype::BF16)?.data;
        self.module.launch_grid(
            self.function,
            [4, 20, 1],
            32,
            0,
            &mut args![weight_embed, weight_fused, weight_hidden],
            entry,
        )?;
        // These temporary BF16 inputs only live through load-time fusion.
        cudamem::stream_synchronize(stream)
    }
}

fn installed_stream(entry: &'static str) -> Result<Handle, String> {
    let stream = ds41f_shim::stream::entry(entry)?;
    if stream.is_null() || stream != cudamem::copy_stream() {
        return Err(format!(
            "{entry}: the forward stream must own the device buffers"
        ));
    }
    Ok(stream)
}

fn compact_device<'a>(buffer: &'a Buffer, shape: &[i64], dt: i32) -> Result<&'a Tensor, String> {
    // SAFETY: Buffer owns this descriptor and all callers keep its storage live.
    let tensor = unsafe { &*buffer.ptr() };
    let alignment = if dt == dtype::F32 { 32 } else { 16 };
    if !buffer.is_device()
        || tensor.ndim as usize != shape.len()
        || &tensor.shape[..shape.len()] != shape
        || tensor.dtype != dt
        || !buffer.is_contiguous()
        || tensor.data.is_null()
        || tensor.data.addr() % alignment != 0
    {
        return Err(format!(
            "Native Engram expects a compact device tensor of dtype {dt}, shape {shape:?}"
        ));
    }
    Ok(tensor)
}
