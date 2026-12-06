//! Exact pinned Query Norm+RoPE boundary for one fresh full prefill.
use super::*;

const FULL_ROWS: usize = 8192;
const ROW_WIDTH: usize = Q_HEADS * HEAD_DIM;

#[repr(C)]
struct Query {
    input: Buffer,
    output: Buffer,
    rotary: Buffer,
    positions: Buffer,
    rotary_rows: i64,
}

type Launch = unsafe extern "C" fn(*mut c_void, *const Query, i32, *mut c_void, f32) -> c_int;

#[repr(C)]
struct Inverse {
    attended: Buffer,
    rotary: Buffer,
    positions: Buffer,
    rotary_rows: i64,
}

type InverseLaunch = unsafe extern "C" fn(*mut c_void, *const Inverse, i32, *mut c_void) -> c_int;

/// The selected worker owns the verified TVM module, one position vector,
/// and the output stream. The packed rank keeps the rotary tables resident.
pub(in crate::real) struct ProPackedFullQuery {
    query: Writer<Launch>,
    inverse: Writer<InverseLaunch>,
    positions: DeviceBuf,
    rank: ProRank,
    _writers: Rc<Writers>,
}

impl ProPackedAttentionRank {
    pub(super) fn allocate_full_query(
        &self, artifact: ProPackedArtifact<'_>, inverse_artifact: ProPackedArtifact<'_>,
    ) -> Result<ProPackedFullQuery> {
        self.owner.check()?;
        if self.max_context < FULL_ROWS {
            return Err("Pro full query needs an 8192-token context".into());
        }
        artifact.verify()?;
        inverse_artifact.verify()?;
        let library = &self.writers._library;
        let open = library.symbol(c"ds_pro_packed_query_open")?;
        let launch = library.symbol(c"ds_pro_packed_query_m8192")?;
        let close = library.symbol(c"ds_pro_packed_query_close")?;
        let inverse = library.symbol(c"ds_pro_packed_inverse_rope_m8192")?;
        let open = unsafe { std::mem::transmute::<*mut c_void, OpenSwa>(open.as_ptr()) };
        let launch = unsafe { std::mem::transmute::<*mut c_void, Launch>(launch.as_ptr()) };
        let close = unsafe { std::mem::transmute::<*mut c_void, Close>(close.as_ptr()) };
        let inverse = unsafe { std::mem::transmute::<*mut c_void, InverseLaunch>(inverse.as_ptr()) };
        let path = CString::new(artifact.path.as_os_str().as_bytes())?;
        let inverse_path = CString::new(inverse_artifact.path.as_os_str().as_bytes())?;
        let positions = (0..FULL_ROWS as i64).flat_map(i64::to_le_bytes).collect::<Vec<_>>();
        let positions = upload(&self.owner, &positions)?;
        let mut handle = null_mut();
        writer_status(unsafe { open(path.as_ptr(), &mut handle) }, self.writers.last_error)?;
        let query = Writer {
            handle: NonNull::new(handle).ok_or("Pro full query factory returned no module")?,
            launch,
            close,
        };
        let mut handle = null_mut();
        writer_status(unsafe { open(inverse_path.as_ptr(), &mut handle) }, self.writers.last_error)?;
        let inverse = Writer {
            handle: NonNull::new(handle).ok_or("Pro full inverse RoPE factory returned no module")?,
            launch: inverse,
            close,
        };
        Ok(ProPackedFullQuery {
            query,
            inverse,
            positions,
            rank: self.rank,
            _writers: Rc::clone(&self.writers),
        })
    }
}

type LaunchRows = unsafe extern "C" fn(u32, *mut c_void, *const Query, i32, *mut c_void, f32) -> c_int;
type InverseRows = unsafe extern "C" fn(u32, *mut c_void, *const Inverse, i32, *mut c_void) -> c_int;

enum DecodeLaunch {
    B32(Launch, InverseLaunch),
    Dynamic(LaunchRows, InverseRows),
}

#[allow(dead_code)]
pub(in crate::real) struct ProPackedB32Query<'a> {
    modules: &'a ProPackedFullQuery,
    launch: DecodeLaunch,
    rows: usize,
    /// R2 D-4a-3: the 64-row verify attention launches the 32-row module
    /// once per half (the R1 bridge accepts at most 32 rows).
    halves: usize,
    /// The instance whose rotary tables the query and inverse RoPE read (the long one covers
    /// every position to 1,048,576).
    geometry: AttentionGeometry,
}

/// R2 E-7b: see [`ProPackedFullQuery::bind_decode_rows`].
fn query_single_pass() -> bool {
    static SINGLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SINGLE.get_or_init(|| std::env::var("IG_PRO_QUERY_SINGLE_PASS").as_deref() == Ok("1"))
}

/// A non-owning view of the `half`-th of `halves` equal parts of `buffer`.
fn half_view(buffer: &DeviceBuf, half: usize, halves: usize) -> DeviceBuf {
    let bytes = buffer.bytes() / halves;
    DeviceBuf::from_dev_ptr(buffer.ptr_at(half * bytes).cast_mut(), bytes)
}

impl ProPackedFullQuery {
    #[allow(dead_code)]
    pub(in crate::real) fn bind_b32(&self) -> Result<ProPackedB32Query<'_>> {
        self.bind_decode_rows(32)
    }

    pub(in crate::real) fn bind_decode_rows(&self, rows: usize) -> Result<ProPackedB32Query<'_>> {
        if !crate::pro_schedule::graph_attention_rows_supported(rows) {
            return Err("Pro packed query needs a physical decode bucket".into());
        }
        // R2 E-7b (`IG_PRO_QUERY_SINGLE_PASS=1`, needs a packed writer bridge
        // whose decode entries take 64 rows): one Q norm-RoPE and one inverse
        // RoPE launch for the 64-row verify bucket instead of two 32-row halves.
        let halves = if rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS && query_single_pass() {
            1
        } else {
            crate::pro_schedule::graph_attention_halves(rows)
        };
        let library = &self._writers._library;
        let launch = unsafe {
            if rows / halves == 32 {
                let forward = library.symbol(c"ds_pro_packed_query_b32")?;
                let inverse = library.symbol(c"ds_pro_packed_inverse_rope_b32")?;
                DecodeLaunch::B32(std::mem::transmute::<*mut c_void, Launch>(forward.as_ptr()),
                                  std::mem::transmute::<*mut c_void, InverseLaunch>(inverse.as_ptr()))
            } else {
                let forward = library.symbol(c"ds_pro_packed_query_decode_rows")?;
                let inverse = library.symbol(c"ds_pro_packed_inverse_rope_decode_rows")?;
                DecodeLaunch::Dynamic(std::mem::transmute::<*mut c_void, LaunchRows>(forward.as_ptr()),
                                      std::mem::transmute::<*mut c_void, InverseRows>(inverse.as_ptr()))
            }
        };
        Ok(ProPackedB32Query { modules: self, launch, rows, halves, geometry: AttentionGeometry::Short })
    }
}

#[allow(dead_code)]
impl ProPackedB32Query<'_> {
    /// Bind the long instance's rotary tables (a long graph's query and inverse RoPE).
    pub(in crate::real) fn with_geometry(self, geometry: AttentionGeometry) -> Self {
        Self { geometry, ..self }
    }

    /// The rotary table of `ratio`'s layers and the rows it covers, of this query's instance.
    fn rotary<'r>(&self, runtime: &'r ProPackedAttentionRank, ratio: usize) -> Result<(&'r DeviceBuf, usize)> {
        let short = self.modules.rotary(runtime, ratio)?;
        match self.geometry {
            AttentionGeometry::Short => Ok((short, runtime.max_context)),
            AttentionGeometry::Long => {
                let compression = if ratio == 0 { Compression::None } else { Compression::C128 };
                runtime.rope_for(compression, AttentionGeometry::Long)
            }
        }
    }

    /// # Safety
    /// The caller keeps all spans and the stream alive until completion or
    /// graph destruction. Positions must be within the runtime RoPE table.
    pub(in crate::real) unsafe fn enqueue_forward(
        &self, runtime: &ProPackedAttentionRank, input: &DeviceBuf, output: &mut DeviceBuf,
        positions: &DeviceBuf, ratio: usize, epsilon: f32, stream: *mut c_void,
    ) -> Result<()> {
        let (rotary, rotary_rows) = self.rotary(runtime, ratio)?;
        device_span(&runtime.owner, input, self.rows * ROW_WIDTH * 2)?;
        device_span(&runtime.owner, output, self.rows * ROW_WIDTH * 2)?;
        device_span(&runtime.owner, positions, self.rows * 8)?;
        let rows = self.rows / self.halves;
        for half in 0..self.halves {
            let (input, mut output, positions) = (
                half_view(input, half, self.halves), half_view(output, half, self.halves),
                half_view(positions, half, self.halves),
            );
            let args = Query {
                input: Buffer::read(&input),
                output: Buffer::write(&mut output),
                rotary: Buffer::read(rotary),
                positions: Buffer::read(&positions),
                rotary_rows: rotary_rows as i64,
            };
            writer_status(
                unsafe { match self.launch {
                    DecodeLaunch::B32(launch, _) => launch(self.modules.query.handle.as_ptr(), &args,
                                                          runtime.owner.device, stream, epsilon),
                    DecodeLaunch::Dynamic(launch, _) => launch(rows as u32, self.modules.query.handle.as_ptr(),
                                                              &args, runtime.owner.device, stream, epsilon),
                } },
                runtime.writers.last_error,
            )?;
        }
        Ok(())
    }

    /// R3-2b: [`Self::enqueue_inverse`]'s rotary table and `positions`, for a
    /// WoA quant that rotates the attention output itself.
    pub(in crate::real) fn woa_rope<'a>(
        &'a self, runtime: &'a ProPackedAttentionRank, positions: &'a DeviceBuf, ratio: usize,
    ) -> Result<crate::real::pro_woa_fp8::WoaRope<'a>> {
        device_span(&runtime.owner, positions, self.rows * 8)?;
        let (rotary, rotary_rows) = self.rotary(runtime, ratio)?;
        Ok(crate::real::pro_woa_fp8::WoaRope { rotary, rotary_rows, positions })
    }

    /// # Safety
    /// The attention output and positions belong to the same captured stream.
    /// Their addresses must remain fixed until destruction.
    pub(in crate::real) unsafe fn enqueue_inverse(
        &self, runtime: &ProPackedAttentionRank, attended: &mut DeviceBuf,
        positions: &DeviceBuf, ratio: usize, stream: *mut c_void,
    ) -> Result<()> {
        let (rotary, rotary_rows) = self.rotary(runtime, ratio)?;
        device_span(&runtime.owner, attended, self.rows * ROW_WIDTH * 2)?;
        device_span(&runtime.owner, positions, self.rows * 8)?;
        let rows = self.rows / self.halves;
        for half in 0..self.halves {
            let (mut attended, positions) =
                (half_view(attended, half, self.halves), half_view(positions, half, self.halves));
            let args = Inverse {
                attended: Buffer::write(&mut attended),
                rotary: Buffer::read(rotary),
                positions: Buffer::read(&positions),
                rotary_rows: rotary_rows as i64,
            };
            writer_status(
                unsafe { match self.launch {
                    DecodeLaunch::B32(_, launch) => launch(self.modules.inverse.handle.as_ptr(), &args,
                                                          runtime.owner.device, stream),
                    DecodeLaunch::Dynamic(_, launch) => launch(rows as u32, self.modules.inverse.handle.as_ptr(),
                                                              &args, runtime.owner.device, stream),
                } },
                runtime.writers.last_error,
            )?;
        }
        Ok(())
    }
}

/// H5 (`IG_PRO_VARLEN_FUSED_QUERY`): the varlen prefill query head norm + RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) enum VarlenFusedQuery {
    /// The checkpoint-BF16 query norm, then the BF16 RoPE (two kernels).
    Off,
    /// SGLang's fused head norm + RoPE (the decode / full prefill kernel).
    On,
    /// Both; the step continues with the two-kernel result and the difference is logged
    /// (diagnostic: it drains every layer).
    Check,
}

pub(in crate::real) fn varlen_fused_query() -> VarlenFusedQuery {
    static MODE: std::sync::OnceLock<VarlenFusedQuery> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("IG_PRO_VARLEN_FUSED_QUERY").as_deref() {
        Ok("1") => VarlenFusedQuery::On,
        Ok("check") => VarlenFusedQuery::Check,
        _ => VarlenFusedQuery::Off,
    })
}

/// Rows of one launch of the decode-rows entry: the shipped writer bridge (r3u's
/// `r2-writer-bridge`, sha 10e9cc52) accepts 1..=64 (the repository source's later 128 is not
/// in the assets).
const VARLEN_QUERY_LAUNCH_ROWS: usize = 64;

/// The row ranges of a varlen block's fused query launches.
pub(in crate::real) fn varlen_query_launches(rows: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..rows).step_by(VARLEN_QUERY_LAUNCH_ROWS).map(move |start| start..rows.min(start + VARLEN_QUERY_LAUNCH_ROWS))
}

thread_local! {
    /// H5: the step's varlen positions (`i64` per row) on the device, shared by its layers.
    static VARLEN_POSITIONS: std::cell::RefCell<Option<(Vec<u32>, DeviceBuf)>> = const { std::cell::RefCell::new(None) };
}

impl ProPackedFullQuery {
    /// H5: SGLang's fused query head norm + RoPE over a varlen block of `positions.len()`
    /// rows (`[rows, 128 * 512]` BF16 in and out), one launch of the bridge's decode-rows
    /// entry per 64 rows, on this thread's stream. `ratio` picks the RoPE table as for the
    /// decode graphs.
    pub(in crate::real) fn enqueue_varlen(
        &self, runtime: &ProPackedAttentionRank, input: &DeviceBuf, output: &mut DeviceBuf, positions: &[u32],
        ratio: usize, epsilon: f32,
    ) -> Result<()> {
        let rows = positions.len();
        // Long geometry: a long step's rows rotate with the long instance's tables.
        let (rotary, rotary_rows) = if runtime.step_geometry() == AttentionGeometry::Long {
            let compression = if ratio == 0 { Compression::None } else { Compression::C128 };
            runtime.rope_for(compression, AttentionGeometry::Long)?
        } else {
            (self.rotary(runtime, ratio)?, runtime.max_context)
        };
        if rows == 0 || positions.iter().any(|&p| p as usize >= rotary_rows) {
            return Err("Pro varlen fused query needs rows within the RoPE table".into());
        }
        device_span(&runtime.owner, input, rows * ROW_WIDTH * 2)?;
        device_span(&runtime.owner, output, rows * ROW_WIDTH * 2)?;
        let launch = unsafe {
            let symbol = self._writers._library.symbol(c"ds_pro_packed_query_decode_rows")?;
            std::mem::transmute::<*mut c_void, LaunchRows>(symbol.as_ptr())
        };
        VARLEN_POSITIONS.with(|cell| -> Result<()> {
            let mut cell = cell.borrow_mut();
            if cell.as_ref().is_none_or(|(staged, _)| staged.as_slice() != positions) {
                let bytes: Vec<u8> = positions.iter().flat_map(|&p| i64::from(p).to_le_bytes()).collect();
                *cell = Some((positions.to_vec(), upload(&runtime.owner, &bytes)?));
            }
            let (_, staged) = cell.as_ref().expect("staged above");
            for range in varlen_query_launches(rows) {
                let view = |buffer: &DeviceBuf, row_bytes: usize|
                    DeviceBuf::from_dev_ptr(buffer.ptr_at(range.start * row_bytes).cast_mut(), range.len() * row_bytes);
                let input = view(input, ROW_WIDTH * 2);
                let mut out = view(output, ROW_WIDTH * 2);
                let positions = view(staged, 8);
                let args = Query {
                    input: Buffer::read(&input),
                    output: Buffer::write(&mut out),
                    rotary: Buffer::read(rotary),
                    positions: Buffer::read(&positions),
                    rotary_rows: rotary_rows as i64,
                };
                // SAFETY: the views stay inside `input`, `output` and the staged positions,
                // which outlive the launch on this thread's stream (the caller keeps the
                // activations; the positions stay until the next step's differ).
                writer_status(
                    unsafe { launch(range.len() as u32, self.query.handle.as_ptr(), &args, runtime.owner.device,
                                    PER_THREAD_STREAM, epsilon) },
                    runtime.writers.last_error,
                )?;
            }
            Ok(())
        })
    }
}

/// `cudaStreamPerThread`: the stream the varlen layer's other operators use.
const PER_THREAD_STREAM: *mut c_void = 0x2 as *mut c_void;

impl ProPackedFullQuery {
    /// R3-2b: the rotary table and positions of the full prefill inverse RoPE,
    /// for a WoA quant that rotates the attention output itself.
    pub(in crate::real) fn woa_rope<'a>(
        &'a self, runtime: &'a ProPackedAttentionRank, ratio: usize,
    ) -> Result<crate::real::pro_woa_fp8::WoaRope<'a>> {
        Ok(crate::real::pro_woa_fp8::WoaRope {
            rotary: self.rotary(runtime, ratio)?,
            rotary_rows: runtime.max_context,
            positions: &self.positions,
        })
    }

    pub(in crate::real) const ROW_COLUMNS: usize = ROW_WIDTH;
    pub(super) const BYTES: usize = FULL_ROWS * ROW_WIDTH * 2;

    fn rotary<'a>(&self, runtime: &'a ProPackedAttentionRank, ratio: usize) -> Result<&'a DeviceBuf> {
        runtime.owner.check()?;
        if self.rank != runtime.rank || !Rc::ptr_eq(&self._writers, &runtime.writers) {
            return Err("Pro full query requires its own rank runtime".into());
        }
        match ratio {
            0 => Ok(&runtime.main_rope),
            4 | 128 => Ok(runtime.compressed_rope.as_ref()),
            _ => Err("Pro full query compression ratio differs".into()),
        }
    }

    pub(in crate::real) fn inverse_rope(
        &self, runtime: &ProPackedAttentionRank, attended: &mut DeviceBuf, ratio: usize,
    ) -> Result<()> {
        let rotary = self.rotary(runtime, ratio)?;
        device_span(&runtime.owner, attended, FULL_ROWS * ROW_WIDTH * 2)?;
        let args = Inverse {
            attended: Buffer::write(attended),
            rotary: Buffer::read(rotary),
            positions: Buffer::read(&self.positions),
            rotary_rows: runtime.max_context as i64,
        };
        let status = unsafe { (self.inverse.launch)(
            self.inverse.handle.as_ptr(), &args, runtime.owner.device, PER_THREAD_STREAM,
        ) };
        drain_prefill_copies();
        writer_status(status, runtime.writers.last_error)
    }

    /// # Safety
    /// The caller retains the rank runtime, module and both compact BF16 spans
    /// until the per-thread stream drains, including when launch returns an error.
    pub(in crate::real) unsafe fn enqueue_full_into(
        &self, runtime: &ProPackedAttentionRank, input: &DeviceBuf, output: &mut DeviceBuf,
        ratio: usize, epsilon: f32,
    ) -> Result<()> {
        let rotary = self.rotary(runtime, ratio)?;
        device_span(&runtime.owner, input, Self::BYTES)?;
        device_span(&runtime.owner, output, Self::BYTES)?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("Pro full query needs a positive finite epsilon".into());
        }
        let args = Query {
            input: Buffer::read(input),
            output: Buffer::write(output),
            rotary: Buffer::read(rotary),
            positions: Buffer::read(&self.positions),
            rotary_rows: runtime.max_context as i64,
        };
        let status = unsafe { (self.query.launch)(
            self.query.handle.as_ptr(), &args, runtime.owner.device, PER_THREAD_STREAM, epsilon,
        ) };
        writer_status(status, runtime.writers.last_error)
    }
}

impl ProPackedAttentionLayer {
    /// Same full prefill gather and FlashMLA for a layer with SWA alone.
    /// The producer retains fused QKV until the writer has completely drained.
    pub(in crate::real) fn execute_swa_full_prefill<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        metadata: &mut ProPackedFullQuery,
        workspace: &'a mut ProPackedBf16Prefill,
        query: &DeviceBuf,
        qkv: &DeviceBuf,
        sink: &DeviceBuf,
    ) -> Result<&'a mut DeviceBuf> {
        self.owner.check()?;
        workspace.check(runtime, pages)?;
        if self.poisoned || self.compression != Compression::None || self.extra.is_some()
            || metadata.rank != runtime.rank || !Rc::ptr_eq(&metadata._writers, &runtime.writers)
            || self.owner.device != runtime.owner.device || workspace.query_cap() != FULL_ROWS
            || self.swa.layout != pages.layout(CachePool::Swa)
            || self.last_step.is_some_and(|last| (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Full SWA prefill requires the matching fresh uncompressed layer".into());
        }
        device_span(&self.owner, query, FULL_ROWS * ROW_WIDTH * 2)?;
        device_span(&self.owner, qkv, FULL_ROWS * 2048 * 2)?;
        device_span(&self.owner, sink, Q_HEADS * 4)?;
        let (swa_slots, _) = workspace.full_dense_slots(pages, step)?;
        let offset = 1536 * 2;
        let write = SwaWrite {
            projection: Buffer { ptr: qkv.ptr_at(offset).cast_mut(), bytes: (qkv.bytes() - offset) as u64 },
            norm_weight: Buffer::read(&self.norm_bf16),
            rotary: Buffer::read(&runtime.main_rope),
            positions: Buffer::read(&metadata.positions),
            slots: swa_slots,
            pages: Buffer::write(&mut self.swa.bytes),
            rows: FULL_ROWS as i64,
            projection_row_stride: 2048,
            rotary_rows: runtime.max_context as i64,
            page_count: self.swa.layout.pages as i64,
        };
        self.poisoned = true;
        let writer = &runtime.writers.swa;
        let status = unsafe {
            (writer.launch)(writer.handle.as_ptr(), &write, self.owner.device, PER_THREAD_STREAM, self.epsilon)
        };
        drain_prefill_copies();
        writer_status(status, runtime.writers.last_error)?;
        let output = workspace.attend_full_dense(pages, step, &self.swa, None, query, sink)?;
        self.last_step = Some(step);
        self.poisoned = false;
        Ok(output)
    }
}

#[cfg(test)]
mod varlen_query_tests {
    use super::*;

    /// H5: a varlen block's fused query launches tile its rows in order, at most 64 a launch
    /// (the shipped bridge refuses more).
    #[test]
    fn varlen_query_launches_tile_the_block_within_the_bridge_limit() {
        for rows in [1, 8, 55, 63, 64, 65, 128, 823, 1024, 8192] {
            let launches: Vec<_> = varlen_query_launches(rows).collect();
            assert!(launches.iter().all(|range| (1..=64).contains(&range.len())), "{rows}");
            assert_eq!(launches.first().map(|range| range.start), Some(0));
            assert_eq!(launches.last().map(|range| range.end), Some(rows));
            assert!(launches.windows(2).all(|pair| pair[0].end == pair[1].start));
        }
        assert_eq!(varlen_query_launches(0).count(), 0);
    }
}
