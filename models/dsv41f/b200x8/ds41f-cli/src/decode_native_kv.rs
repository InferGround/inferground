//! Host launch bindings for the pinned DeepInfer TileLang decode cache kernels.

use super::{dtype, Buffer, SwaCache, KV_HEAD_DIM};
use crate::layer0::PackedCache;
use core::ffi::{c_char, c_int, c_void};
use std::ffi::CStr;
use std::path::PathBuf;
use std::ptr::{from_mut, null_mut};
use std::sync::OnceLock;

pub(crate) type Handle = *mut c_void;
type LoadModule = unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int;
type UnloadModule = unsafe extern "C" fn(Handle) -> c_int;
type GetFunction = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int;
type Launch = unsafe extern "C" fn(*const LaunchConfig, Handle, *mut Handle, *mut Handle) -> c_int;
type SetFunctionAttribute = unsafe extern "C" fn(Handle, c_int, c_int) -> c_int;

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, symbol: *const c_char) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
}

// Layouts from cuda.h, CUlaunchAttribute and CUlaunchConfig.
#[repr(C)]
struct LaunchAttribute {
    id: c_int,
    pad: c_int,
    value: [u64; 8],
}

#[repr(C)]
struct LaunchConfig {
    grid: [u32; 3],
    block: [u32; 3],
    shared_memory: u32,
    stream: Handle,
    attrs: *mut LaunchAttribute,
    attr_count: u32,
}

const PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

struct Driver {
    load: LoadModule,
    unload: UnloadModule,
    function: GetFunction,
    launch: Launch,
    set_function_attribute: SetFunctionAttribute,
    current_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    device_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
}

impl Driver {
    fn get() -> Result<&'static Self, String> {
        static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
        DRIVER
            .get_or_init(Self::open)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn open() -> Result<Self, String> {
        const RTLD_NOW: c_int = 2;
        let lib = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            return Err("Native decode KV requires the CUDA driver library".into());
        }
        let symbol = |name: &CStr| {
            let address = unsafe { dlsym(lib, name.as_ptr()) };
            if address.is_null() {
                return Err(format!(
                    "CUDA driver did not export {}",
                    name.to_string_lossy()
                ));
            }
            Ok(address)
        };
        let result = (|| {
            // SAFETY: these CUDA driver exports have the function signatures above.
            unsafe {
                Ok(Self {
                    load: std::mem::transmute::<Handle, LoadModule>(symbol(c"cuModuleLoadData")?),
                    unload: std::mem::transmute::<Handle, UnloadModule>(symbol(c"cuModuleUnload")?),
                    function: std::mem::transmute::<Handle, GetFunction>(symbol(
                        c"cuModuleGetFunction",
                    )?),
                    launch: std::mem::transmute::<Handle, Launch>(symbol(c"cuLaunchKernelEx")?),
                    set_function_attribute: std::mem::transmute::<Handle, SetFunctionAttribute>(
                        symbol(c"cuFuncSetAttribute")?,
                    ),
                    current_device: std::mem::transmute::<Handle, unsafe extern "C" fn(*mut c_int) -> c_int>(
                        symbol(c"cuCtxGetDevice")?,
                    ),
                    device_attribute: std::mem::transmute::<Handle, unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>(
                        symbol(c"cuDeviceGetAttribute")?,
                    ),
                })
            }
        })();
        if result.is_err() {
            unsafe { dlclose(lib) };
        }
        // Keep the CUDA driver library loaded for the cached function pointers.
        result
    }
}

fn check(code: c_int, entry: &str) -> Result<(), String> {
    if code != 0 {
        return Err(format!("{entry}: CUDA driver error {code}"));
    }
    Ok(())
}

pub(crate) struct Module {
    driver: &'static Driver,
    module: Handle,
}

impl Module {
    pub(crate) fn load(env: &str, expected_sha: &str) -> Result<Self, String> {
        let path = std::env::var_os(env)
            .map(PathBuf::from)
            .ok_or_else(|| format!("Missing {env}"))?
            .join("kernel.cubin");
        let cubin = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        if crate::tapio::sha256_hex(&cubin) != expected_sha {
            return Err(format!("{env} does not contain the pinned DeepInfer cubin"));
        }
        let driver = Driver::get()?;
        let mut module = null_mut();
        // SAFETY: the checked cubin bytes are live through the synchronous module load.
        check(
            unsafe { (driver.load)(&mut module, cubin.as_ptr().cast()) },
            env,
        )?;
        Ok(Self { driver, module })
    }

    pub(crate) fn function(&self, name: &CStr) -> Result<Handle, String> {
        let mut function = null_mut();
        check(
            unsafe { (self.driver.function)(&mut function, self.module, name.as_ptr()) },
            &name.to_string_lossy(),
        )?;
        Ok(function)
    }

    fn launch(
        &self,
        function: Handle,
        grid: u32,
        threads: u32,
        shared_memory: u32,
        arguments: &mut [Handle],
        entry: &'static str,
    ) -> Result<(), String> {
        self.launch_grid(
            function,
            [grid, 1, 1],
            threads,
            shared_memory,
            arguments,
            entry,
        )
    }

    pub(crate) fn require_multiprocessors(&self, expected: c_int) -> Result<(), String> {
        const MULTIPROCESSOR_COUNT: c_int = 16;
        let mut device = 0;
        let mut actual = 0;
        // SAFETY: the module was loaded into the current context and both outputs are writable.
        check(unsafe { (self.driver.current_device)(&mut device) }, "cuCtxGetDevice")?;
        check(
            unsafe { (self.driver.device_attribute)(&mut actual, MULTIPROCESSOR_COUNT, device) },
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?;
        if actual != expected {
            return Err(format!("Pinned CUDA launch expects {expected} SMs, current device has {actual}"));
        }
        Ok(())
    }

    pub(crate) fn set_dynamic_shared_memory(
        &self,
        function: Handle,
        bytes: u32,
    ) -> Result<(), String> {
        const MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        let bytes = c_int::try_from(bytes).map_err(|_| "CUDA shared-memory size overflow")?;
        // SAFETY: function belongs to this live module in the current context.
        check(
            unsafe {
                (self.driver.set_function_attribute)(function, MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)
            },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }

    pub(crate) fn launch_grid(
        &self,
        function: Handle,
        grid: [u32; 3],
        threads: u32,
        shared_memory: u32,
        arguments: &mut [Handle],
        entry: &'static str,
    ) -> Result<(), String> {
        let mut pdl = LaunchAttribute {
            id: PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: 0,
            value: [0; 8],
        };
        pdl.value[0] = 1;
        let config = LaunchConfig {
            grid,
            block: [threads, 1, 1],
            shared_memory,
            stream: ds41f_shim::stream::entry_or_refuse(entry),
            attrs: &mut pdl,
            attr_count: 1,
        };
        // SAFETY: arguments point to the host values of kernel parameters. The CUDA
        // driver copies these before it returns. The caller owns the device buffers.
        check(
            unsafe { (self.driver.launch)(&config, function, arguments.as_mut_ptr(), null_mut()) },
            entry,
        )
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { (self.driver.unload)(self.module) };
    }
}

macro_rules! args {
    ($($value:ident),+ $(,)?) => {
        [$(from_mut(&mut $value).cast()),+]
    };
}

pub(crate) use args;

struct KvStore {
    module: Module,
    function: Handle,
    page_rows: usize,
}

impl KvStore {
    fn load(env: &str, sha: &str, page_rows: usize) -> Result<Self, String> {
        let module = Module::load(env, sha)?;
        let function = module.function(c"_fused_norm_rope_hadamard_cast_store_kvcache_kernel")?;
        Ok(Self {
            module,
            function,
            page_rows,
        })
    }

    fn run(
        &self,
        input: &Buffer,
        norm: &Buffer,
        rope: &Buffer,
        positions: &Buffer,
        slots: &Buffer,
        cache: &Buffer,
        mut block_count: i32,
        mut block_stride: i32,
        pre_rope: Option<&Buffer>,
    ) -> Result<(), String> {
        let n = positions.shape.first().copied().unwrap_or_default();
        let swa = matches!(self.page_rows, 129 | 134);
        let mut sf_stride = if swa { 528 } else { 288 };
        let mut quant_stride = if swa { sf_stride } else { sf_stride * 2 };
        // `x_stride_n` is a runtime argument of the pinned kernel. The SWA instance also
        // serves the DSpark main-key store, whose rows are 512-column slices of the
        // merged `[n, 1536]` projection (DeepInfer `DFlashAttention.update_main_cache`).
        let x_stride = swa_input_stride(input, n, swa);
        if !(1..=crate::layer0::r11_prefill_capacity()).contains(&n)
            || positions.shape != [n]
            || slots.shape != [n]
            || positions.dtype != dtype::I32
            || slots.dtype != dtype::I32
            || x_stride.is_none()
            || norm.shape != [KV_HEAD_DIM]
            || norm.dtype != dtype::BF16
            || rope.shape.len() != 2
            || rope.shape[1] != 64
            || rope.dtype != dtype::F32
            || cache.dtype != dtype::U8
            || block_count <= 0
            || block_stride < (self.page_rows as i32) * sf_stride
            || cache.bytes_len() != block_count as usize * block_stride as usize
            || [norm, rope, positions, slots, cache]
                .iter()
                .any(|b| !b.is_device() || !b.is_contiguous())
            || pre_rope.is_none() != swa
            || pre_rope.is_some_and(|b| {
                !b.is_device()
                    || !b.is_contiguous()
                    || b.dtype != dtype::BF16
                    || b.shape != [n, KV_HEAD_DIM]
            })
        {
            return Err(
                "Native decode fused KV store descriptors do not match the pinned layout".into(),
            );
        }

        let mut x = input.tensor.data;
        let mut weight = norm.tensor.data;
        let mut cos = rope.tensor.data;
        let mut sin = cos.cast::<f32>().wrapping_add(32);
        let mut positions = positions.tensor.data;
        let mut slots = slots.tensor.data;
        let mut quant = cache.tensor.data;
        let mut sf = quant.cast::<u8>().wrapping_add(if swa { 512 } else { 256 });
        let mut rope_stride = 64_i32;
        let mut rows = n as i32;
        let mut x_stride = x_stride.expect("checked above");
        let grid = n.div_ceil(4) as u32;
        // Argument order, grid and scratch bytes match the generated TVM host launch.
        if let Some(pre_rope) = pre_rope {
            let mut pre_rope = pre_rope.tensor.data;
            self.module.launch(
                self.function,
                grid,
                128,
                512,
                &mut args![
                    quant,
                    sf,
                    cos,
                    pre_rope,
                    positions,
                    sin,
                    slots,
                    weight,
                    x,
                    rope_stride,
                    rows,
                    block_count,
                    quant_stride,
                    sf_stride,
                    block_stride,
                    x_stride,
                ],
                "native decode compressed KV store",
            )
        } else {
            self.module.launch(
                self.function,
                grid,
                128,
                512,
                &mut args![
                    quant,
                    sf,
                    cos,
                    positions,
                    sin,
                    slots,
                    weight,
                    x,
                    rope_stride,
                    rows,
                    block_count,
                    quant_stride,
                    sf_stride,
                    block_stride,
                    x_stride,
                ],
                "native decode SWA store",
            )
        }
    }
}

pub(super) struct NativeDecodeKv {
    swa: KvStore,
    main_r1: KvStore,
    main_r2: KvStore,
    compressor: Module,
    compressor_store: Handle,
    compressor_reduce: Handle,
}

impl NativeDecodeKv {
    pub(super) fn load() -> Result<Self, String> {
        // DeepInfer's 134-row instance of the same kernel under nextn 5.
        let swa = if crate::decode40::decode_scheduler::r11_swa_ring() == 134 {
            KvStore::load(
                "DS41F_R11_NATIVE_DECODE_SWA_R134_DIR",
                "cbbb79158bab742d59381fb5c69b86f06b678099b67e07fc3290f9754a99ed01",
                134,
            )?
        } else {
            KvStore::load(
                "DS41F_R10_NATIVE_DECODE_SWA_DIR",
                "de49748152b701bcfa1fb2f82fd4d896574e4d2b30f1edbf6c4e123685c91a15",
                129,
            )?
        };
        let main_r1 = KvStore::load(
            "DS41F_R10_NATIVE_DECODE_MAIN_R1_DIR",
            "4fa2dd7ea1cd69edd341a3e14e95a5460225e677c55e0cff0e5316ea6e153a31",
            128,
        )?;
        let main_r2 = KvStore::load(
            "DS41F_R10_NATIVE_DECODE_MAIN_R2_DIR",
            "9e70972279b0f0d32b9c1189d0c93a309247fc377cca941b9ab17cdf55951e18",
            64,
        )?;
        let compressor = Module::load(
            "DS41F_R10_NATIVE_DECODE_COMPRESS_R2_DIR",
            "908254ee48a38756da30d4822b1c67a06a6556c371b6a431a9af22bdc134a116",
        )?;
        let compressor_store = compressor.function(c"_compress_and_update_state_decode_kernel")?;
        let compressor_reduce =
            compressor.function(c"_compress_and_update_state_decode_kernel_1")?;
        Ok(Self {
            swa,
            main_r1,
            main_r2,
            compressor,
            compressor_store,
            compressor_reduce,
        })
    }

    pub(super) fn store_swa(
        &self,
        cache: &SwaCache,
        input: &Buffer,
        norm: &Buffer,
        rope: &Buffer,
        positions: &Buffer,
        slots: &Buffer,
    ) -> Result<(), String> {
        if cache.geo.ring != self.swa.page_rows || cache.geo.token_bytes != 528 {
            return Err("Native decode SWA store requires 129-row FP8 rings".into());
        }
        let n = positions.shape[0];
        if input.bytes_len() != n * KV_HEAD_DIM * 2 || !input.is_contiguous() {
            return Err("Native decode SWA requires contiguous KV projection rows".into());
        }
        let input = Buffer::reinterpreted(input, &[n, KV_HEAD_DIM], &[KV_HEAD_DIM as i64, 1]);
        self.swa.run(
            &input,
            norm,
            rope,
            positions,
            slots,
            &cache.bytes,
            cache.geo.num_state_slots as i32,
            cache.geo.block_stride as i32,
            None,
        )
    }

    /// DeepInfer's `DFlashAttention.update_main_cache`, the same pinned
    /// ring store with the draft layer's `kv_norm` and RoPE, reading one 512-column slice
    /// of the merged main-key projection at its row pitch.
    pub(super) fn store_swa_rows(
        &self,
        cache: &SwaCache,
        input: &Buffer,
        norm: &Buffer,
        rope: &Buffer,
        positions: &Buffer,
        slots: &Buffer,
    ) -> Result<(), String> {
        if cache.geo.ring != self.swa.page_rows || cache.geo.token_bytes != 528 {
            return Err("Native SWA row store requires the pinned FP8 ring".into());
        }
        self.swa.run(
            input,
            norm,
            rope,
            positions,
            slots,
            &cache.bytes,
            cache.geo.num_state_slots as i32,
            cache.geo.block_stride as i32,
            None,
        )
    }

    pub(super) fn store_main(
        &self,
        cache: &PackedCache,
        input: &Buffer,
        norm: &Buffer,
        rope: &Buffer,
        positions: &Buffer,
        slots: &Buffer,
    ) -> Result<Buffer, String> {
        let store = match cache.page {
            128 => &self.main_r1,
            64 => &self.main_r2,
            _ => return Err("Native decode compressed store requires C1 or C2 pages".into()),
        };
        let output = crate::decbuf::buffer(
            "batch.native_compressed_pre_rope",
            &input.shape,
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        );
        store.run(
            input,
            norm,
            rope,
            positions,
            slots,
            &cache.bytes,
            cache.num_blocks as i32,
            cache.block_stride as i32,
            Some(&output),
        )?;
        Ok(output)
    }

    pub(super) fn compress_r2(
        &self,
        score: &Buffer,
        latent: &Buffer,
        state: &Buffer,
        slot_ids: &Buffer,
        lengths: &Buffer,
    ) -> Result<Buffer, String> {
        let n = lengths.shape.first().copied().unwrap_or_default();
        if !(1..=192).contains(&n)
            || lengths.shape != [n]
            || slot_ids.shape != [n]
            || lengths.dtype != dtype::I32
            || slot_ids.dtype != dtype::I32
            || !compress_projection(score, n)
            || !compress_projection(latent, n)
            || score.tensor.stride[0] != latent.tensor.stride[0]
            || state.shape.len() != 4
            || state.shape[1..] != [crate::decode40::decode_scheduler::r11_compressor_state_ring(), 2, KV_HEAD_DIM]
            || state.dtype != dtype::F32
            || [state, slot_ids, lengths]
                .iter()
                .any(|b| !b.is_device() || !b.is_contiguous())
        {
            return Err(
                "Native ratio-2 decode compressor descriptors do not match the pinned layout"
                    .into(),
            );
        }
        let output = crate::decbuf::buffer(
            "batch.native_compressed_kv",
            &[n, KV_HEAD_DIM],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        );
        let mut score_ptr = score.tensor.data;
        let mut latent_ptr = latent.tensor.data;
        let mut state_ptr = state.tensor.data;
        let mut slots_ptr = slot_ids.tensor.data;
        let mut lengths_ptr = lengths.tensor.data;
        let mut output_ptr = output.tensor.data;
        let mut score_stride = score.tensor.stride[0];
        let mut latent_stride = latent.tensor.stride[0];
        let mut state_stride = state.tensor.stride[0];
        let mut ring = state.shape[1] as i32;
        let mut rows = n as i32;
        // Each grid row names one request's independent ring.
        self.compressor.launch(
            self.compressor_store,
            n as u32,
            32,
            0,
            &mut args![
                lengths_ptr,
                output_ptr,
                latent_ptr,
                score_ptr,
                slots_ptr,
                state_ptr,
                latent_stride,
                score_stride,
                ring,
                state_stride,
                rows,
            ],
            "native ratio-2 decode compressor store",
        )?;
        self.compressor.launch(
            self.compressor_reduce,
            n as u32,
            128,
            0,
            &mut args![
                lengths_ptr,
                output_ptr,
                slots_ptr,
                state_ptr,
                ring,
                state_stride,
                rows,
            ],
            "native ratio-2 decode compressor reduction",
        )?;
        Ok(output)
    }
}

/// The pinned fused store's `x_stride_n` for `input`, or `None` when the descriptor does not
/// match. Every caller other than the DSpark main-key store hands dense `[n, 512]` bf16 rows
/// (stride 512). The SWA instance additionally takes a wider row pitch, as long as its
/// 256-bit row loads stay aligned: the DSpark main keys are 512-column slices of the
/// `[n, 1536]` projection.
fn swa_input_stride(input: &Buffer, rows: usize, swa: bool) -> Option<i32> {
    if input.shape != [rows, KV_HEAD_DIM] || input.dtype != dtype::BF16 || !input.is_device() {
        return None;
    }
    if input.is_contiguous() {
        return Some(KV_HEAD_DIM as i32);
    }
    let pitch = input.tensor.stride[0];
    let strided = swa
        && input.tensor.ndim == 2
        && input.tensor.stride[1] == 1
        && pitch > KV_HEAD_DIM as i64
        && pitch % 16 == 0
        && input.address() % 32 == 0;
    strided.then(|| i32::try_from(pitch).ok()).flatten()
}

/// The original store kernel takes independent i64 token strides. The
/// merged projection aliases only the first two logical 512-column parts.
fn compress_projection(input: &Buffer, rows: usize) -> bool {
    let pitch = input.tensor.stride[0];
    if input.shape != [rows, KV_HEAD_DIM] || input.tensor.ndim != 2 || input.dtype != dtype::F32
        || !input.is_device() || input.address() % 32 != 0 || input.tensor.stride[1] != 1
        || !matches!(pitch, 512 | 1056)
    {
        return false;
    }
    rows.checked_sub(1)
        .and_then(|rows| rows.checked_mul(pitch as usize))
        .and_then(|span| span.checked_add(KV_HEAD_DIM))
        .and_then(|span| span.checked_mul(size_of::<f32>()))
        == Some(input.bytes_len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_compressor_accepts_each_full_strided_projection_span() {
        let _device = crate::cudamem::fake::enter_device();
        for rows in [1, 8, 32] {
            let dense = Buffer::zeros(&[rows, 512], dtype::F32);
            assert!(compress_projection(&dense, rows));
            let output = Buffer::zeros(&[rows, 1056], dtype::F32);
            for first in [0, 512] {
                let view = Buffer::reinterpreted_at(&output, first * size_of::<f32>(), &[rows, 512], &[1056, 1]);
                assert!(compress_projection(&view, rows));
                assert_eq!(view.bytes_len(), ((rows - 1) * 1056 + 512) * size_of::<f32>());
            }
            let whole = Buffer::reinterpreted(&output, &[rows, 512], &[1056, 1]);
            assert!(!compress_projection(&whole, rows));
            let wrong = Buffer::reinterpreted_at(&output, 0, &[rows, 512], &[1024, 1]);
            assert!(!compress_projection(&wrong, rows));
        }
    }

    #[test]
    fn swa_store_takes_dense_rows_and_only_the_swa_instance_takes_a_row_pitch() {
        let _device = crate::cudamem::fake::enter_device();
        for rows in [1, 8, 192] {
            let dense = Buffer::overwritten(&[rows, KV_HEAD_DIM], dtype::BF16);
            assert_eq!(swa_input_stride(&dense, rows, true), Some(512));
            assert_eq!(swa_input_stride(&dense, rows, false), Some(512));
            assert_eq!(swa_input_stride(&dense, rows + 1, true), None);
            let merged = Buffer::overwritten(&[rows, 3 * KV_HEAD_DIM], dtype::BF16);
            for part in 0..3 {
                let view = Buffer::reinterpreted_at(&merged, part * KV_HEAD_DIM * 2, &[rows, KV_HEAD_DIM], &[1536, 1]);
                assert_eq!(swa_input_stride(&view, rows, true), Some(1536));
                assert_eq!(swa_input_stride(&view, rows, false), None);
            }
            let unaligned = Buffer::reinterpreted_at(&merged, 2, &[rows, KV_HEAD_DIM], &[1536, 1]);
            assert_eq!(swa_input_stride(&unaligned, rows, true), None);
            let wrong = Buffer::overwritten(&[rows, KV_HEAD_DIM], dtype::F32);
            assert_eq!(swa_input_stride(&wrong, rows, true), None);
        }
        crate::cudamem::fake::leave_device_mode();
    }

    #[test]
    fn driver_launch_layout_matches_cuda_header() {
        assert_eq!(size_of::<LaunchAttribute>(), 72);
        assert_eq!(std::mem::offset_of!(LaunchAttribute, value), 8);
        assert_eq!(size_of::<LaunchConfig>(), 56);
        assert_eq!(std::mem::offset_of!(LaunchConfig, stream), 32);
        assert_eq!(std::mem::offset_of!(LaunchConfig, attrs), 40);
        assert_eq!(std::mem::offset_of!(LaunchConfig, attr_count), 48);
    }
}
