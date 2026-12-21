//! Original full-row ATen Q absorption and strided value restoration.
//! No SDK registry, legacy cache, Python interpreter or mathematical kernel.
use super::*;
use crate::forward_device::sync_kernel_writes;
use mimo26f_kernels::CaptureGuard;
use std::marker::PhantomData;
use std::rc::Rc;

const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
const LIBRARY: &str = "libcapacity_absorb.so";
const LIBRARY_BYTES: usize = 106_720;
/// The 1,024-row build, the same source built for 4,096 rows (built by
/// `scripts/mimo26f/capacity-build-leaves-rows.py`), and that build with relative source paths
/// and a `$ORIGIN` RUNPATH (the same host code and SASS, function by function).
const LIBRARY_SHA: [&str; 3] = [
    "2ff548cc03eebadaa7869d3a330fe9acbb6b776759880a39f90827daaf08d646",
    "a78ccc0f53734a61451dc69c34f9fc08b34ab2d80fa88e4c9885da5ff8a45c85",
    "1679be606894c860b5614624064aaf9185db71d2abcb4a0eeed8ecf05d7d54c1",
];
const WEIGHT_BYTES: usize = HEADS * LATENT * (192 + VALUE) * 2 * LAYERS;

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
type FullBmm = unsafe extern "C" fn(*const Args) -> i32;
struct Ops {
    prepare: Prepare,
    bmm: FullBmm,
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
    _stream: Arc<Mutex<Stream>>,
    _actor_local: PhantomData<Rc<()>>,
}
impl Bank {
    /// Open the fixed native Torch bridge and prepare all real checkpoint banks.
    ///
    /// # Safety
    /// The Arc must own the actual stream and its value must not be replaced.
    /// Weight callbacks must return real checkpoint device buffers on this rank.
    pub(crate) unsafe fn open(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        byte_budget: usize,
        weight: impl FnMut(u16) -> Result<(DeviceBuf, DeviceBuf)>,
    ) -> Result<Self> {
        unsafe { Self::open_layers(directory, stream, rank, max_rows, byte_budget, LAYERS, weight) }
    }
    /// [`Self::open`] over `layers` banks: 78, or 79 with the MTP layer 78, whose
    /// 28 MiB bank is outside the fixed trunk budget.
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
        mut weight: impl FnMut(u16) -> Result<(DeviceBuf, DeviceBuf)>,
    ) -> Result<Self> {
        if layers != LAYERS && layers != LAYERS + 1 {
            return Err(error("projection banks cover the trunk and at most the MTP layer"));
        }
        if mimo26f_kernels::is_stub_build() {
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
        if bytes.len() != LIBRARY_BYTES
            || !LIBRARY_SHA.contains(&crate::mtp_head::sha256_hex(&bytes).as_str())
        {
            return Err(error("full-row native Torch bridge identity changed"));
        }
        let module = Module::open(
            directory,
            Identity {
                file: LIBRARY,
                bytes: LIBRARY_BYTES,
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
            prepare: symbol!(module, "r5_mla_prepare_absorb_weights", Prepare),
            bmm: symbol!(module, "mimo26f_capacity_absorb_bmm", FullBmm),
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
            _stream: stream,
            _actor_local: PhantomData,
        };
        for layer in 0..layers {
            let (fp8, scales) = weight(layer as u16)?;
            if fp8.device() != rank
                || scales.device() != rank
                || fp8.bytes() != HEADS * (192 + VALUE) * LATENT
                || scales.bytes() != 224 * 4 * 4
            {
                return Err(error("full-row checkpoint bank extent or device refused"));
            }
            let entry = Layer {
                key: alloc(HEADS * LATENT * 192 * 2)?,
                value: alloc(HEADS * LATENT * VALUE * 2)?,
            };
            let guard = bank._stream.lock().map_err(error)?;
            bank.check(&guard)?;
            let status = unsafe {
                (bank.ops.prepare)(
                    rank,
                    guard.as_raw(),
                    raw(&fp8),
                    raw(&scales),
                    raw(&entry.key),
                    raw(&entry.value),
                )
            };
            // Keep both source tensors and all destinations live on any API error.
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
        let bank = &self.layers[usize::from(layer)];
        let weight = if value_path { &bank.value } else { &bank.key };
        let output = if value_path { &self.value } else { &self.query };
        let source = if value_path { LATENT } else { QUERY };
        let outer = if value_path { VALUE } else { LATENT };
        validate_buffers(
            [input, weight, output],
            [
                rows * HEADS * source * 2,
                weight.bytes(),
                rows * HEADS * outer * 2,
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
        let status = unsafe { (self.ops.bmm)(&args) };
        if status != 0 {
            self.poisoned = true;
            return Err(self.diagnostic(status, "original full-row absorbed BMM"));
        }
        let live = logical_span(output, rows, path)?;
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
        if buffer.device() != rank || buffer.bytes() < required || start == 0 || start % 16 != 0 {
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
fn logical_span(storage: &DeviceBuf, rows: usize, path: PathKind) -> Result<DeviceBuf> {
    let width = if path == PathKind::Query {
        LATENT
    } else {
        VALUE
    };
    let bytes = rows
        .checked_mul(HEADS * width * 2)
        .filter(|&bytes| rows > 0 && bytes <= storage.bytes())
        .ok_or_else(|| error("projection logical rows exceed backing storage"))?;
    Ok(DeviceBuf::from_dev_ptr(storage.ptr().cast_mut(), bytes))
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
        if !mimo26f_kernels::is_stub_build() {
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
