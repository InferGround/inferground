//! Original full-row ATen Q absorption and strided value restoration.
//! No SDK registry, legacy cache, Python interpreter or mathematical kernel.
//!
//! With `batch_invariant` on (measured on one GPU against the other candidates): the same bmm by
//! DeepGEMM's deterministic einsum "bhr,hdr->bhd" (no split-K, invariant in the rows at
//! every kernel it picks, independent of the user's cuBLAS) on the same memory and layouts; off,
//! `at::bmm_out` as derived.
use super::*;
use crate::forward_device::sync_kernel_writes;
use hy4f_kernels::CaptureGuard;
use std::marker::PhantomData;
use std::rc::Rc;

const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
const LIBRARY: &str = "libcapacity_absorb.so";
/// hy4f's builds of the library with the BF16 kv_b preparation (`hy4f_mla_prepare_absorb_bf16`),
/// by an internal build script at 4,096 rows: the plain build and the
/// release asset (relative source paths, `$ORIGIN` RUNPATH; the same host code). The source line's
/// builds lack that entry and are refused.
const LIBRARY_PINS: [(usize, &str); 2] = [
    (106_960, "a92a6a0393f445b2146c88e0d326409de4fb3ac0815a7db87bc6417ef8bfe6be"),
    (106_960, "cf44b9d0a36a6d3f8a6cd12606c28e0e3d331c58c2f4d7e49b4c78e5ba76c7b7"),
];
const WEIGHT_BYTES: usize = {
    let dsa = crate::hy4f_contract::FULL_LAYERS.len();
    let swa = LAYERS - dsa;
    (dsa * crate::hy4f_contract::DSA_HEADS as usize + swa * crate::hy4f_contract::SWA_HEADS as usize)
        * LATENT
        * (192 + VALUE)
        * 2
};
/// The banks with DFly2 on: the trunk's 42 and the five draft layers' at 42 to 46.
pub(crate) const DFLY_BANK_LAYERS: usize = LAYERS + crate::forward_device::capacity_dfly_weights::DFLY_LAYERS;
/// One 64-head layer's absorbed bank (its key and value halves, BF16): 29,360,128 B.
pub(crate) const LAYER_BANK_BYTES: usize = HEADS * LATENT * (192 + VALUE) * 2;
/// One 32-head layer's absorbed bank (DSA or DFly2, BF16): 14,680,064 B.
pub(crate) const DSA_LAYER_BANK_BYTES: usize =
    crate::hy4f_contract::DSA_HEADS as usize * LATENT * (192 + VALUE) * 2;
/// Absorbed KV-B bank bytes for a layer with `heads` attention heads (BF16).
pub(crate) const fn layer_bank_bytes(heads: usize) -> usize {
    heads * LATENT * (192 + VALUE) * 2
}

fn bank_heads_for_layer(layer: usize) -> usize {
    if layer >= LAYERS || crate::hy4f_contract::is_dsa_layer(layer) {
        crate::hy4f_contract::DSA_HEADS as usize
    } else {
        crate::hy4f_contract::SWA_HEADS as usize
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Buffer {
    data: Raw,
    bytes: u64,
}
fn buffer(value: &DeviceBuf) -> Buffer {
    Buffer {
        data: raw(value),
        bytes: value.bytes() as u64,
    }
}
#[repr(C)]
struct Args {
    stream: Raw,
    rank: u32,
    rows: u32,
    value_path: u32,
    reserved: u32,
    input: Buffer,
    weight: Buffer,
    output: Buffer,
}
type PrepareBf16Heads = unsafe extern "C" fn(i32, Raw, i64, Raw, Raw, Raw) -> i32;
type FullBmm = unsafe extern "C" fn(*const Args) -> i32;
type FullBmmHeads = unsafe extern "C" fn(*const Args, u32) -> i32;
struct Ops {
    prepare: PrepareBf16,
    prepare_heads: Option<PrepareBf16Heads>,
    bmm: FullBmm,
    bmm_heads: Option<FullBmmHeads>,
    diagnostic: AbsorbError,
}

pub(crate) fn required_bytes(max_rows: usize) -> Result<usize> {
    if !(1..=MAX_ROWS).contains(&max_rows) {
        return Err(error("full-row projection capacity refused"));
    }
    Ok(WEIGHT_BYTES + max_rows * HEADS * (LATENT + VALUE) * 2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PathKind {
    Query,
    Value,
}

/// Resident banks and fixed outputs; backend temporary memory is separate.
pub(crate) struct Bank {
    ops: Ops,
    pointer: usize,
    rank: i32,
    actor: ThreadId,
    max_rows: usize,
    layers: Vec<Layer>,
    query: DeviceBuf,
    value: DeviceBuf,
    poisoned: bool,
    module: Module,
    /// `batch_invariant` on: the head group's `libhy4f_bf16.so` einsum; off: `None`, `at::bmm_out`.
    einsum: Option<crate::forward_device::r5_native_bf16::Bf16Gemm>,
    _stream: Arc<Mutex<Stream>>,
    _actor_local: PhantomData<Rc<()>>,
}
impl Bank {
    /// Open the fixed native Torch bridge and prepare all real checkpoint banks.
    ///
    /// # Safety
    /// The Arc must own the actual stream and its value must not be replaced.
    /// The weight callback must return each layer's real BF16 `kv_b_proj.weight` device buffer on
    /// this rank ([64 * (192 + 256), 512]; Hy4f ships it in BF16 with no block scale).
    pub(crate) unsafe fn open(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        byte_budget: usize,
        weight: impl FnMut(u16) -> Result<DeviceBuf>,
    ) -> Result<Self> {
        unsafe { Self::open_layers(directory, stream, rank, max_rows, byte_budget, LAYERS, weight) }
    }
    /// [`Self::open`] over `layers` banks: 78, 79 with the MTP layer 78, or 83 with DFly2's five
    /// draft layers at 78 to 82 ([`DFLY_BANK_LAYERS`]; the callback returns their `kv_b_proj`
    /// dequantised to BF16, `capacity_dfly_weights::DflyCheckpoint::kv_b_device`). A bank past the
    /// trunk (28 MiB each) is outside the fixed trunk budget.
    ///
    /// # Safety
    /// As [`Self::open`].
    pub(crate) unsafe fn open_layers(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        byte_budget: usize,
        layers: usize,
        mut weight: impl FnMut(u16) -> Result<DeviceBuf>,
    ) -> Result<Self> {
        if layers != LAYERS && layers != LAYERS + 1 && layers != DFLY_BANK_LAYERS {
            return Err(error("projection banks cover the trunk and at most the MTP layer or DFly2's draft layers"));
        }
        if hy4f_kernels::is_stub_build() {
            return Err(error("full-row projections require a CUDA build"));
        }
        if !(0..8).contains(&rank)
            || current_device_index() != rank
            || required_bytes(max_rows)? > byte_budget
            || CaptureGuard::active()
        {
            return Err(error("full-row projection cold owner or budget refused"));
        }
        let bytes = std::fs::read(directory.join(LIBRARY)).map_err(error)?;
        let sha = crate::mtp_head::sha256_hex(&bytes);
        let manifest_path = directory.join("manifest.json");
        let manifest_ok = if manifest_path.is_file() {
            let m: Value = serde_json::from_slice(&std::fs::read(&manifest_path).map_err(error)?).map_err(error)?;
            let row = &m["modules"][LIBRARY];
            row["bytes"].as_u64() == Some(bytes.len() as u64)
                && row["sha256"].as_str() == Some(sha.as_str())
        } else {
            false
        };
        if !manifest_ok && !LIBRARY_PINS.iter().any(|&(size, pin)| size == bytes.len() && pin == sha) {
            return Err(error("full-row native Torch bridge identity changed"));
        }
        let module = Module::open(
            directory,
            Identity {
                file: LIBRARY,
                bytes: bytes.len(),
                fnv1a64: crate::forward_device::fnv1a64_bytes(&bytes),
            },
        )?;
        let guard = stream.lock().map_err(error)?;
        if guard.as_raw().is_null() || guard.is_capturing().map_err(error)? {
            return Err(error("full-row projection cold stream refused"));
        }
        let pointer = guard.as_raw() as usize;
        let bind = symbol!(module, "r5_mla_bind_compute_stream", Bind);
        stage(
            unsafe { bind(rank, guard.as_raw()) },
            "full-row bind compute stream",
        )?;
        drop(guard);
        let ops = Ops {
            prepare: symbol!(module, "hy4f_mla_prepare_absorb_bf16", PrepareBf16),
            prepare_heads: module
                .symbol(b"hy4f_mla_prepare_absorb_bf16_heads\0")
                .ok()
                .map(|s| unsafe { std::mem::transmute::<Raw, PrepareBf16Heads>(s) }),
            bmm: symbol!(module, "hy4f_capacity_absorb_bmm", FullBmm),
            bmm_heads: module
                .symbol(b"hy4f_capacity_absorb_bmm_heads\0")
                .ok()
                .map(|s| unsafe { std::mem::transmute::<Raw, FullBmmHeads>(s) }),
            diagnostic: symbol!(module, "r5_mla_absorb_last_error", AbsorbError),
        };
        let mut bank = Self {
            ops,
            pointer,
            rank,
            actor: thread::current().id(),
            max_rows,
            layers: Vec::with_capacity(layers),
            query: alloc(max_rows * HEADS * LATENT * 2)?,
            value: alloc(max_rows * HEADS * VALUE * 2)?,
            poisoned: false,
            module,
            einsum: None,
            _stream: stream,
            _actor_local: PhantomData,
        };
        for layer in 0..layers {
            let num_heads = bank_heads_for_layer(layer);
            let bf16 = weight(layer as u16)?;
            if bf16.device() != rank || bf16.bytes() != num_heads * (192 + VALUE) * LATENT * 2 {
                return Err(error(format!(
                    "full-row checkpoint bank extent or device refused on layer {layer} (heads={num_heads}, got {} B)",
                    bf16.bytes()
                )));
            }
            let entry = Layer {
                key: alloc(num_heads * LATENT * 192 * 2)?,
                value: alloc(num_heads * LATENT * VALUE * 2)?,
            };
            let guard = bank._stream.lock().map_err(error)?;
            bank.check(&guard)?;
            let status = if let Some(prepare_heads) = bank.ops.prepare_heads {
                unsafe {
                    prepare_heads(
                        rank,
                        guard.as_raw(),
                        num_heads as i64,
                        raw(&bf16),
                        raw(&entry.key),
                        raw(&entry.value),
                    )
                }
            } else if num_heads == HEADS {
                unsafe {
                    (bank.ops.prepare)(rank, guard.as_raw(), raw(&bf16), raw(&entry.key), raw(&entry.value))
                }
            } else {
                return Err(error("libcapacity_absorb.so lacks hy4f_mla_prepare_absorb_bf16_heads for 32-head layers"));
            };
            // Keep the source tensor and both destinations live on any API error.
            bank.drain(&guard);
            if status != 0 {
                bank.poisoned = true;
                return Err(bank.diagnostic(status, "prepare full-row checkpoint weights"));
            }
            drop(guard);
            bank.layers.push(entry);
        }
        Ok(bank)
    }
    /// `batch_invariant`: DeepGEMM's deterministic einsum for both paths (`Some`), or the derived
    /// `at::bmm_out` (`None`). Before any launch or graph capture.
    pub(crate) fn set_batch_invariant(&mut self, einsum: Option<crate::forward_device::r5_native_bf16::Bf16Gemm>) {
        self.einsum = einsum;
    }
    fn diagnostic(&self, status: i32, stage: &str) -> Error {
        let text = unsafe { (self.ops.diagnostic)() };
        let detail = if text.is_null() {
            "no native diagnostic".into()
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        };
        error(format!("{stage} returned {status}: {detail}"))
    }
    fn check(&self, stream: &Stream) -> Result<()> {
        self.module.check_owner()?;
        if self.poisoned
            || self.actor != thread::current().id()
            || current_device_index() != self.rank
            || self.pointer != stream.as_raw() as usize
            || CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("poisoned, foreign or captured projection owner"));
        }
        Ok(())
    }
    fn drain(&self, stream: &Stream) {
        if sync_kernel_writes(stream, "full-row projection final reader").is_err() {
            eprintln!("full-row projection: unknown completion; aborting with owners live");
            std::process::abort();
        }
    }
    /// Run exactly one original full-row BMM on the actual owning stream.
    ///
    /// Asynchronous: the BMM is ordered after its producers and before its readers by
    /// the owner stream alone (it runs on that stream through the bound c10 guard), so
    /// the host does not wait for it.
    ///
    /// # Safety
    /// Submit all readers of the returned view on this stream before dropping it.
    pub(crate) unsafe fn project(
        &mut self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        path: PathKind,
    ) -> Result<View<'_>> {
        self.check(stream)?;
        if !(1..=self.max_rows).contains(&rows) || usize::from(layer) >= self.layers.len() {
            return Err(error("full-row projection layer or live row count refused"));
        }
        let value_path = path == PathKind::Value;
        let num_heads = bank_heads_for_layer(usize::from(layer));
        let bank = &self.layers[usize::from(layer)];
        let weight = if value_path { &bank.value } else { &bank.key };
        let output = if value_path { &self.value } else { &self.query };
        let source = if value_path { LATENT } else { QUERY };
        let outer = if value_path { VALUE } else { LATENT };
        validate_buffers(
            [input, weight, output],
            [
                rows * num_heads * source * 2,
                weight.bytes(),
                rows * num_heads * outer * 2,
            ],
            self.rank,
        )?;
        let args = Args {
            stream: stream.as_raw(),
            rank: self.rank as u32,
            rows: rows as u32,
            value_path: u32::from(value_path),
            reserved: 0,
            input: buffer(input),
            weight: buffer(weight),
            output: buffer(output),
        };
        if let Some(einsum) = &self.einsum {
            if let Err(e) = einsum.absorb_einsum_heads(
                stream,
                value_path,
                num_heads,
                raw(input),
                raw(weight),
                raw(output),
                rows,
            ) {
                self.poisoned = true;
                return Err(e);
            }
        } else {
            let status = if let Some(bmm_heads) = self.ops.bmm_heads {
                unsafe { bmm_heads(&args, num_heads as u32) }
            } else if num_heads == HEADS {
                unsafe { (self.ops.bmm)(&args) }
            } else {
                return Err(error("libcapacity_absorb.so lacks hy4f_capacity_absorb_bmm_heads for 32-head layers"));
            };
            if status != 0 {
                self.poisoned = true;
                return Err(self.diagnostic(status, "original full-row absorbed BMM"));
            }
        }
        let live = logical_span_heads(output, rows, num_heads, path)?;
        Ok(View {
            owner: self,
            live,
            rows,
            layer,
            path,
        })
    }
}
fn validate_buffers(buffers: [&DeviceBuf; 3], sizes: [usize; 3], rank: i32) -> Result<()> {
    let mut ranges = Vec::with_capacity(3);
    for (buffer, required) in buffers.into_iter().zip(sizes) {
        let start = buffer.ptr() as usize;
        if buffer.device() != rank || buffer.bytes() < required || start == 0 || !start.is_multiple_of(16) {
            return Err(error(
                "projection input extent, device or alignment refused",
            ));
        }
        let end = start
            .checked_add(buffer.bytes())
            .ok_or_else(|| error("projection pointer overflow"))?;
        if ranges.iter().any(|&(lo, hi)| start < hi && lo < end) {
            return Err(error("projection buffers overlap before BMM"));
        }
        ranges.push((start, end));
    }
    Ok(())
}
impl Drop for Bank {
    fn drop(&mut self) {
        if self.actor != thread::current().id() || current_device_index() != self.rank {
            eprintln!("full-row projection: foreign final owner; aborting with all owners live");
            std::process::abort();
        }
        // The retained Arc owns this non-owning alias; never re-enter its mutex.
        self.drain(&Stream::from_raw(self.pointer as Raw));
    }
}
fn logical_span_heads(storage: &DeviceBuf, rows: usize, heads: usize, path: PathKind) -> Result<DeviceBuf> {
    let width = if path == PathKind::Query {
        LATENT
    } else {
        VALUE
    };
    let bytes = rows
        .checked_mul(heads * width * 2)
        .filter(|&bytes| rows > 0 && bytes <= storage.bytes())
        .ok_or_else(|| error("projection logical rows exceed backing storage"))?;
    Ok(DeviceBuf::from_dev_ptr(storage.ptr().cast_mut(), bytes))
}
#[cfg(test)]
fn logical_span(storage: &DeviceBuf, rows: usize, path: PathKind) -> Result<DeviceBuf> {
    logical_span_heads(storage, rows, HEADS, path)
}

pub(crate) struct View<'a> {
    owner: &'a Bank,
    live: DeviceBuf,
    rows: usize,
    layer: u16,
    path: PathKind,
}
impl View<'_> {
    /// # Safety
    /// All consumers must be submitted on this stream before releasing the borrow.
    pub(crate) unsafe fn buffer(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        path: PathKind,
    ) -> Result<&DeviceBuf> {
        self.owner.check(stream)?;
        if (self.layer, self.rows, self.path) != (layer, rows, path) {
            return Err(error("projection view layer, rows or path differs"));
        }
        Ok(&self.live)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_row_projection_abi_and_resident_budget_are_explicit() {
        assert_eq!(std::mem::size_of::<Buffer>(), 16);
        assert_eq!(std::mem::size_of::<Args>(), 72);
        assert_eq!(std::mem::offset_of!(Args, input), 24);
        assert_eq!(required_bytes(1024).unwrap(), WEIGHT_BYTES + (96 << 20));
        assert_eq!(
            required_bytes(1).unwrap(),
            WEIGHT_BYTES + HEADS * (LATENT + VALUE) * 2
        );
        assert!(required_bytes(0).is_err());
        assert!(required_bytes(MAX_ROWS + 1).is_err());
    }
    #[test]
    fn logical_rows_borrow_the_same_backing_pointer_without_exposing_capacity() {
        for path in [PathKind::Query, PathKind::Value] {
            let width = if path == PathKind::Query {
                LATENT
            } else {
                VALUE
            };
            for capacity in [64, 1024] {
                let storage = DeviceBuf::from_dev_ptr(16usize as Raw, capacity * HEADS * width * 2);
                for rows in [1, 8, 64, capacity] {
                    let live = logical_span(&storage, rows, path).unwrap();
                    assert_eq!(live.ptr(), storage.ptr());
                    assert_eq!(live.bytes(), rows * HEADS * width * 2);
                    assert_eq!(live.device(), storage.device());
                    assert!(!live.owns_device_storage());
                    assert_eq!(storage.bytes(), capacity * HEADS * width * 2);
                }
                assert!(logical_span(&storage, 0, path).is_err());
                assert!(logical_span(&storage, capacity + 1, path).is_err());
                assert!(logical_span(&storage, usize::MAX, path).is_err());
            }
        }
    }

    #[test]
    fn stub_refuses_before_loading_torch_or_allocating_a_bank() {
        if !hy4f_kernels::is_stub_build() {
            return;
        }
        let result = unsafe {
            Bank::open(
                Path::new("/missing-full-row-projection"),
                Arc::new(Mutex::new(Stream::from_raw(std::ptr::null_mut()))),
                0,
                1024,
                usize::MAX,
                |_| panic!("stub called the checkpoint reader"),
            )
        };
        assert!(result.is_err());
    }
}

pub(crate) mod qualification;

pub(crate) mod cpu_hash;

#[cfg(test)]
mod dfly_bank_layer_tests {
    #[test]
    fn dfly_adds_five_banks_of_the_trunks_size() {
        assert_eq!(super::DFLY_BANK_LAYERS, 47);
        assert_eq!(super::LAYER_BANK_BYTES, 29_360_128);
        assert_eq!(super::DSA_LAYER_BANK_BYTES, 14_680_064);
        assert_eq!(super::WEIGHT_BYTES, 12 * super::DSA_LAYER_BANK_BYTES + 30 * super::LAYER_BANK_BYTES);
    }
}
