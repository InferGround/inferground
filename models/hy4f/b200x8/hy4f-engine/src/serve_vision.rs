//! Image requests in the served path (P6).
//!
//! A request carries at most one image. The front end's image hook has already decoded and
//! resized it and expanded its placeholder, so the prompt holds the image start token, `rows *
//! cols` pads and the image end token ([`ImageLayout`]); the resized RGB bytes travel to the
//! rank worker in the submit frame's `image` object ([`image_frame`], [`parse_image_frame`]).
//!
//! On the rank that owns the request:
//! 1. **encode step**: after admission the request is held out of the plans until its image is
//!    encoded. Each step boundary encodes at most [`ENCODES_PER_STEP`] image, first come first
//!    served, before the step exchange, so the encode delays this rank's arrival at the exchange
//!    and nothing else: no rank waits on another rank's image, only on the exchange every step
//!    already has (the expert-parallel collectives need every rank in every step; see the
//!    V4.1-Flash line's barrier hang);
//! 2. **encode cache**: the vision tower's output, `[pads, 6144]` BF16 on the device, is copied
//!    into one of [`ENCODE_CACHE_IMAGES`] slots and kept until the request's prefill has passed
//!    the whole pad span (or the request ends); with every slot taken, further image requests
//!    wait in admission order, never fail;
//! 3. **embedding replacement**: after the text embedding of a step, the rows of the step that
//!    are pads of a cached image are overwritten by device-to-device copies from the slot, one
//!    copy per contiguous piece ([`embedding_pieces`]), so a span cut by a chunk boundary is
//!    copied a slice per step;
//! 4. **mRoPE**: the request's rope positions are its [`crate::mrope::MropePositions`], set at
//!    admission (prefill rows from the closed form, decode rows `length + delta`);
//! 5. image requests neither read nor write the prefix cache.
//!
//! Everything here except the encoder adapter is host logic, tested on the CPU.

use serde_json::{json, Value};

use crate::mrope::{ImageGrid, MropePositions, IMAGE_END, IMAGE_PAD, IMAGE_START};
use crate::{Error, Result};

/// Image slots of one rank's encode cache. Short of device memory, set it to 1 (about 176 MiB
/// less device memory, at the cost of image requests queueing behind each other's prefill).
pub const ENCODE_CACHE_IMAGES: usize = 4;
/// Images one rank encodes per step.
pub const ENCODES_PER_STEP: usize = 1;
/// Images per request: the official recipe's `--limit-mm-per-prompt '{"image":1}'`.
pub const MAX_IMAGES_PER_REQUEST: usize = 1;
/// Most patches of one image (2048 x 2048 / 16 x 16; `hy4f_vit::config::MAX_PATCHES`).
pub const MAX_IMAGE_PATCHES: u32 = 16_384;
/// The resized sides are multiples of this (patch 16 times merge 2).
pub const IMAGE_FACTOR: u32 = 32;
/// Vision tower patch side.
pub const PATCH_SIDE: u32 = 16;
/// Width of one vision output row: the text hidden size.
pub const VISION_ROW_ELEMS: usize = crate::hy4f_contract::HIDDEN;
/// Bytes of one vision output row (BF16).
pub const VISION_ROW_BYTES: usize = 2 * VISION_ROW_ELEMS;

// The vision tower's geometry is the one this module schedules for.
const _: () = assert!(MAX_IMAGE_PATCHES as usize == hy4f_vit::config::MAX_PATCHES);
const _: () = assert!(VISION_ROW_ELEMS == hy4f_vit::config::OUT_HIDDEN);
const _: () = assert!(PATCH_SIDE as usize == hy4f_vit::config::PATCH);
const _: () = assert!(IMAGE_FACTOR as usize == hy4f_vit::config::PATCH * hy4f_vit::config::MERGE);
const _: () = assert!(IMAGE_START == hy4f_image::IMAGE_START_TOKEN_ID);
const _: () = assert!(IMAGE_END == hy4f_image::IMAGE_END_TOKEN_ID);
const _: () = assert!(IMAGE_PAD == hy4f_image::IMAGE_TOKEN_ID);

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serve-vision: {message}"))
}

/// Where one image sits in its prompt and how large it is (hy4f's `MmInput` layout):
/// `height` x `width` RGB after the resize, both multiples of 32; the token
/// range `begin..end` holds the start token at `begin`, `rows * cols` pads, and the end token at
/// `end - 1`, with `rows = height / 32` and `cols = width / 32 + 1` (the newline column is a pad).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    pub height: u32,
    pub width: u32,
    /// Index of the image start token (`MmInput.token_range.start`).
    pub begin: u32,
    /// One past the image end token (`MmInput.token_range.end`).
    pub end: u32,
}

impl ImageLayout {
    /// Merged rows: `height / 32`.
    pub fn rows(&self) -> u32 {
        self.height / IMAGE_FACTOR
    }
    /// Merged columns with the newline column: `width / 32 + 1`.
    pub fn cols(&self) -> u32 {
        self.width / IMAGE_FACTOR + 1
    }
    /// Pads of the span, which is also the vision tower's output rows.
    pub fn pads(&self) -> u32 {
        self.rows() * self.cols()
    }
    /// Sequence index of the first pad.
    pub fn pads_begin(&self) -> u32 {
        self.begin + 1
    }
    /// One past the sequence index of the last pad.
    pub fn pads_end(&self) -> u32 {
        self.pads_begin() + self.pads()
    }
    /// The patch grid `(height / 16, width / 16)`.
    pub fn patch_grid(&self) -> (u32, u32) {
        (self.height / PATCH_SIDE, self.width / PATCH_SIDE)
    }
    /// Patches of the image (the vision tower's input rows).
    pub fn patches(&self) -> u32 {
        let (gh, gw) = self.patch_grid();
        gh * gw
    }
    /// The merged grid the mRoPE positions use.
    pub fn grid(&self) -> ImageGrid {
        ImageGrid { rows: self.rows(), cols: self.cols() }
    }
    /// Bytes of the resized RGB image.
    pub fn rgb_bytes(&self) -> usize {
        self.height as usize * self.width as usize * 3
    }
}

/// Checks one image's layout against its prompt, the same rules on the front end (which answers a
/// refusal with 400 and the message) and on the worker (where a refusal is a malformed frame):
/// - both sides positive multiples of 32, at most [`MAX_IMAGE_PATCHES`] patches;
/// - `prompt[begin]` the start token, `prompt[end - 1]` the end token, exactly `rows * cols` pads
///   between them;
/// - no image start, end or pad token elsewhere in the prompt (one image per request);
/// - the mRoPE positions of the prompt can be built ([`MropePositions::prompt`]).
///
/// The messages are short and carry no path or image byte (they may reach a client).
pub fn check_image_layout(prompt: &[u32], height: u32, width: u32, begin: u32, end: u32) -> std::result::Result<ImageLayout, String> {
    if height == 0 || width == 0 || !height.is_multiple_of(IMAGE_FACTOR) || !width.is_multiple_of(IMAGE_FACTOR) {
        return Err(format!("image size {width}x{height} is not a positive multiple of {IMAGE_FACTOR} on both sides"));
    }
    let layout = ImageLayout { height, width, begin, end };
    let patches = u64::from(height / PATCH_SIDE) * u64::from(width / PATCH_SIDE);
    if patches > u64::from(MAX_IMAGE_PATCHES) {
        return Err(format!("image of {patches} patches exceeds the limit of {MAX_IMAGE_PATCHES}"));
    }
    let len = prompt.len() as u64;
    if begin >= end || u64::from(end) > len {
        return Err("the image token range does not lie in the prompt".into());
    }
    let pads = u64::from(layout.rows()) * u64::from(layout.cols());
    let framed = prompt[begin as usize] == IMAGE_START
        && prompt[end as usize - 1] == IMAGE_END
        && u64::from(end - begin) == pads + 2
        && prompt[begin as usize + 1..end as usize - 1].iter().all(|&t| t == IMAGE_PAD);
    if !framed {
        return Err(format!("the image token range is not the image start token, {pads} pads and the image end token"));
    }
    let outside = prompt[..begin as usize]
        .iter()
        .chain(&prompt[end as usize..])
        .any(|&t| t == IMAGE_START || t == IMAGE_END || t == IMAGE_PAD);
    if outside {
        return Err("the prompt has image tokens outside the image's token range".into());
    }
    MropePositions::prompt(prompt, &[layout.grid()]).map_err(|e| format!("image positions refused: {e}"))?;
    Ok(layout)
}

/// Fields of the submit frame's `image` object, exactly these.
pub const IMAGE_FRAME_FIELDS: [&str; 6] = ["height", "width", "begin", "end", "hash", "rgb"];

/// The submit frame's `image` object (front end to worker):
/// `{"height":H,"width":W,"begin":s,"end":e,"hash":"<64 hex>","rgb":"<base64>"}`, with the
/// layout of [`ImageLayout`], `hash` the `MmInput.hash` (hex sha256 of `H (u32 LE) ‖ W (u32 LE) ‖
/// rgb`, recorded, not checked) and `rgb` the standard base64 of the `H * W * 3` resized bytes
/// (row-major HWC). The largest image is 12 MiB, 16 MiB of base64 (the worker's line limit is
/// [`MAX_FRAME_BYTES`]).
pub fn image_frame(layout: &ImageLayout, hash: &str, rgb: &[u8]) -> Value {
    use base64::Engine;
    json!({
        "height": layout.height,
        "width": layout.width,
        "begin": layout.begin,
        "end": layout.end,
        "hash": hash,
        "rgb": base64::engine::general_purpose::STANDARD.encode(rgb),
    })
}

/// Largest submit line the worker reads: a full-context prompt (about 7.3 MB of JSON) plus the
/// base64 of the largest image (16 MiB).
pub const MAX_FRAME_BYTES: u64 = 32 << 20;

/// One image as the worker receives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireImage {
    pub layout: ImageLayout,
    pub hash: String,
    /// `height * width * 3` bytes, row-major HWC.
    pub rgb: Vec<u8>,
}

/// The worker's reading of [`image_frame`] for `prompt` (every field required, nothing else;
/// the layout checked by [`check_image_layout`]).
pub fn parse_image_frame(v: &Value, prompt: &[u32]) -> Result<WireImage> {
    use base64::Engine;
    let m = v.as_object().ok_or_else(|| error("the submit image must be an object"))?;
    if m.len() != IMAGE_FRAME_FIELDS.len() || IMAGE_FRAME_FIELDS.iter().any(|k| !m.contains_key(*k)) {
        return Err(error("the submit image needs exactly height, width, begin, end, hash and rgb"));
    }
    let number = |k: &str| {
        m[k].as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| error(format!("submit image {k} refused")))
    };
    let (height, width, begin, end) = (number("height")?, number("width")?, number("begin")?, number("end")?);
    let layout = check_image_layout(prompt, height, width, begin, end).map_err(error)?;
    let hash = m["hash"]
        .as_str()
        .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        .ok_or_else(|| error("submit image hash must be 64 lowercase hex digits"))?
        .to_owned();
    let text = m["rgb"].as_str().ok_or_else(|| error("submit image rgb must be a base64 string"))?;
    let rgb = base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| error("submit image rgb is not base64"))?;
    if rgb.len() != layout.rgb_bytes() {
        return Err(error(format!("submit image rgb has {} bytes, a {width}x{height} image has {}", rgb.len(), layout.rgb_bytes())));
    }
    Ok(WireImage { layout, hash, rgb })
}

// ---------------------------------------------------------------- the encode stage

/// One image on its rank, ready for the vision tower: its layout, its `MmInput.hash` (recorded)
/// and its patches, `[patches, 768]` BF16 bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageJob {
    pub layout: ImageLayout,
    pub hash: String,
    pub patches: Vec<u16>,
}

/// The worker-side normalization and patching of a received image (`hy4f_image::patches_bf16`):
/// runs where the frame is read, off the step loop.
pub fn image_job(params: &hy4f_image::HyV4VisionParams, image: WireImage) -> Result<ImageJob> {
    let l = image.layout;
    let patches = hy4f_image::patches_bf16(params, l.height, l.width, &image.rgb).map_err(error)?;
    if patches.len() != l.patches() as usize * hy4f_vit::config::PATCH_ELEMS {
        return Err(error("the patched image has an unexpected size"));
    }
    Ok(ImageJob { layout: l, hash: image.hash, patches })
}

/// What the encode stage needs of a device. [`VitDevice`] is the vision tower over
/// `libhy4f_vit.so`; tests use host stand-ins.
pub trait VisionDevice {
    /// Runs the vision tower on one image: `patches` `[gh * gw, 768]` BF16 bits of the patch grid
    /// `(gh, gw)`. Returns the device address of the output, `[rows * cols, 6144]` BF16 row-major,
    /// complete when this returns and valid until the next call.
    fn encode(&mut self, patches: &[u16], grid: (u32, u32)) -> Result<u64>;
    /// Copies `rows` output rows from `src` into slot `slot`, complete when this returns.
    fn store(&mut self, slot: usize, src: u64, rows: usize) -> Result<()>;
    /// Device address of row 0 of slot `slot`.
    fn slot_address(&self, slot: usize) -> u64;
    /// Slots of the encode cache.
    fn slots(&self) -> usize;
}

/// One step boundary's encode, for the step records.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeRecord {
    pub key: u64,
    pub request_id: u32,
    pub patches: u32,
    pub pads: u32,
    pub slot: usize,
    /// Host wall time of the encode and the copy into the slot, both complete.
    pub ms: f64,
}

impl EncodeRecord {
    /// `[key, patches, ms]`, the step event's entry.
    pub fn json(&self) -> Value {
        json!([self.key, self.patches, (self.ms * 1000.0).round() / 1000.0])
    }
}

/// An encoded image the next steps copy from: the pads of `request_id` at sequence indices
/// `pads_begin..pads_begin + pads` are the rows at `src` (device address, `VISION_ROW_BYTES`
/// apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSpan {
    pub request_id: u32,
    pub pads_begin: u32,
    pub pads: u32,
    pub src: u64,
}

/// One device-to-device copy of the embedding replacement: `rows` rows from `src` over the step's
/// local embedding rows `dst_row..dst_row + rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingPiece {
    pub dst_row: usize,
    pub src: u64,
    pub rows: usize,
}

/// One sequence of a step on this rank, as the embedding replacement sees it: its request, its
/// first local row, the sequence index of that row, and its row count (rows and indices are
/// consecutive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSequence {
    pub request_id: u32,
    pub first_row: usize,
    pub first_position: u32,
    pub rows: usize,
}

/// The sequences of `rank` in a packed step, with local row indices (row 0 is the rank's first
/// row of the step, `plan.rank_rows()[rank].start`): what the forward hands
/// [`embedding_pieces`].
pub fn step_sequences<D: crate::rank_arena::ArenaDevice>(plan: &crate::serving_batch::PackedBatch<'_, D>, rank: usize) -> Vec<StepSequence> {
    let local = plan.rank_rows()[rank].start;
    let rows = plan.rows();
    plan.sequences()
        .iter()
        .filter(|s| usize::from(s.rank) == rank && !s.rows.is_empty())
        .map(|s| StepSequence {
            request_id: s.request_id,
            first_row: s.rows.start - local,
            first_position: rows[s.rows.start].position,
            rows: s.rows.len(),
        })
        .collect()
}

/// The copies that put the vision rows over the step's pad rows: per sequence, the part of its
/// rows inside its image's pad span, one contiguous piece (a span cut by a chunk boundary is
/// copied a slice per step).
pub fn embedding_pieces(sequences: &[StepSequence], spans: &[VisionSpan]) -> Vec<EmbeddingPiece> {
    let mut pieces = Vec::new();
    for s in sequences {
        for span in spans.iter().filter(|span| span.request_id == s.request_id) {
            let first = u64::from(s.first_position);
            let lo = first.max(u64::from(span.pads_begin));
            let hi = (first + s.rows as u64).min(u64::from(span.pads_begin) + u64::from(span.pads));
            if lo < hi {
                pieces.push(EmbeddingPiece {
                    dst_row: s.first_row + (lo - first) as usize,
                    src: span.src + (lo - u64::from(span.pads_begin)) * VISION_ROW_BYTES as u64,
                    rows: (hi - lo) as usize,
                });
            }
        }
    }
    pieces
}

/// Checks a step's pieces against its local row count before any copy: inside the rows and
/// pairwise disjoint.
pub fn check_pieces(pieces: &[EmbeddingPiece], local_rows: usize) -> Result<()> {
    let mut covered: Vec<(usize, usize)> = pieces.iter().map(|p| (p.dst_row, p.dst_row + p.rows)).collect();
    covered.sort_unstable();
    if covered.iter().any(|&(lo, hi)| lo >= hi || hi > local_rows) || covered.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(error("embedding replacement rows are empty, overlap or lie outside the step"));
    }
    Ok(())
}

/// Applies `pieces` with `copy(dst_offset_bytes, src_address, bytes)`: the engine passes its
/// device copy on the step's stream, tests a host copy.
pub fn apply_pieces(pieces: &[EmbeddingPiece], mut copy: impl FnMut(usize, u64, usize) -> Result<()>) -> Result<()> {
    for p in pieces {
        copy(p.dst_row * VISION_ROW_BYTES, p.src, p.rows * VISION_ROW_BYTES)?;
    }
    Ok(())
}

#[derive(Debug)]
struct Entry {
    layout: ImageLayout,
    hash: String,
    /// Until encoded.
    patches: Option<Vec<u16>>,
    /// From admission.
    request_id: Option<u32>,
    /// While cached.
    slot: Option<usize>,
}

/// One rank's encode stage and encode cache (see the module docs). Keys are the front end's
/// request keys; a key is known from its submission until [`Self::forget`].
pub struct EncodeStage<D: VisionDevice> {
    device: D,
    slots: Vec<Option<u64>>,
    /// Admitted, not yet encoded, in admission order.
    waiting: std::collections::VecDeque<u64>,
    entries: std::collections::HashMap<u64, Entry>,
    encodes: u64,
}

impl<D: VisionDevice> EncodeStage<D> {
    pub fn new(device: D) -> Result<Self> {
        let slots = device.slots();
        if slots == 0 {
            return Err(error("the encode cache needs at least one slot"));
        }
        Ok(Self { device, slots: vec![None; slots], waiting: Default::default(), entries: Default::default(), encodes: 0 })
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    /// A submitted image request (before admission).
    pub fn submit(&mut self, key: u64, job: ImageJob) -> Result<()> {
        if self.entries.contains_key(&key) {
            return Err(error("an image is submitted twice for one key"));
        }
        let entry = Entry { layout: job.layout, hash: job.hash, patches: Some(job.patches), request_id: None, slot: None };
        self.entries.insert(key, entry);
        Ok(())
    }

    /// Whether `key` is an image request (submitted and not forgotten).
    pub fn has_image(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn layout(&self, key: u64) -> Option<ImageLayout> {
        self.entries.get(&key).map(|e| e.layout)
    }

    pub fn hash(&self, key: u64) -> Option<&str> {
        self.entries.get(&key).map(|e| e.hash.as_str())
    }

    /// `key` entered the ledger as `request_id`: it waits for its encode, after every image
    /// admitted before it.
    pub fn admitted(&mut self, key: u64, request_id: u32) -> Result<()> {
        let entry = self.entries.get_mut(&key).ok_or_else(|| error("an admitted image request was never submitted"))?;
        if entry.request_id.is_some() {
            return Err(error("an image request is admitted twice"));
        }
        entry.request_id = Some(request_id);
        self.waiting.push_back(key);
        Ok(())
    }

    /// The encode of one step boundary: the first waiting image, when a slot is free (at most
    /// [`ENCODES_PER_STEP`]). The caller releases the returned key into the plans.
    pub fn encode_next(&mut self) -> Result<Option<EncodeRecord>> {
        let Some(slot) = self.slots.iter().position(Option::is_none) else {
            return Ok(None);
        };
        let Some(key) = self.waiting.pop_front() else {
            return Ok(None);
        };
        let entry = self.entries.get_mut(&key).ok_or_else(|| error("a waiting image has no entry"))?;
        let patches = entry.patches.take().ok_or_else(|| error("a waiting image has no patches"))?;
        let request_id = entry.request_id.ok_or_else(|| error("a waiting image has no request"))?;
        let layout = entry.layout;
        let started = std::time::Instant::now();
        let out = self.device.encode(&patches, layout.patch_grid())?;
        self.device.store(slot, out, layout.pads() as usize)?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        entry.slot = Some(slot);
        self.slots[slot] = Some(key);
        self.encodes += 1;
        Ok(Some(EncodeRecord { key, request_id, patches: layout.patches(), pads: layout.pads(), slot, ms }))
    }

    /// The cached images the next step may copy from.
    pub fn spans(&self) -> Vec<VisionSpan> {
        let mut spans: Vec<VisionSpan> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, key)| {
                let entry = self.entries.get(key.as_ref()?)?;
                Some(VisionSpan {
                    request_id: entry.request_id?,
                    pads_begin: entry.layout.pads_begin(),
                    pads: entry.layout.pads(),
                    src: self.device.slot_address(slot),
                })
            })
            .collect();
        spans.sort_by_key(|s| s.request_id);
        spans
    }

    /// Whether the chunk of `key` covering sequence indices `start..start + len` may run: a chunk
    /// that reaches into the image's pads needs the image cached.
    pub fn chunk_ready(&self, key: u64, start: u32, len: usize) -> bool {
        let Some(entry) = self.entries.get(&key) else { return true };
        let end = u64::from(start) + len as u64;
        let touches = u64::from(start) < u64::from(entry.layout.pads_end()) && end > u64::from(entry.layout.pads_begin());
        !touches || entry.slot.is_some()
    }

    /// Frees the slot of every cached image whose request's committed prefix (`prefix(request
    /// id)`) has passed its pad span. Returns how many were freed.
    pub fn release_passed(&mut self, mut prefix: impl FnMut(u32) -> Result<u32>) -> Result<usize> {
        let mut freed = 0;
        for slot in 0..self.slots.len() {
            let Some(key) = self.slots[slot] else { continue };
            let entry = self.entries.get_mut(&key).ok_or_else(|| error("a cached image has no entry"))?;
            let request_id = entry.request_id.ok_or_else(|| error("a cached image has no request"))?;
            if prefix(request_id)? >= entry.layout.pads_end() {
                entry.slot = None;
                self.slots[slot] = None;
                freed += 1;
            }
        }
        Ok(freed)
    }

    /// `key` ended (retired, cancelled before admission, or failed): its slot and its place in
    /// the queue go. Unknown keys are ignored.
    pub fn forget(&mut self, key: u64) {
        if let Some(entry) = self.entries.remove(&key) {
            if let Some(slot) = entry.slot {
                self.slots[slot] = None;
            }
            self.waiting.retain(|&k| k != key);
        }
    }

    /// Slots holding an image.
    pub fn occupancy(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Admitted image requests waiting for their encode.
    pub fn queued(&self) -> usize {
        self.waiting.len()
    }

    /// Image requests submitted and not yet admitted.
    pub fn pending(&self) -> usize {
        self.entries.values().filter(|e| e.request_id.is_none()).count()
    }

    /// Images encoded so far.
    pub fn encodes(&self) -> u64 {
        self.encodes
    }
}

// ---------------------------------------------------------------- startup and device memory

/// Bytes of the libhy4f_vit.so runtime beyond its weights and workspace: the attention module,
/// the cuBLASLt handle and plans, the streams. Lease L1 measured 8.7 MB (peak 4,214,947,840 B =
/// baseline 656 MB + weights 2,672,316,160 B + workspace 877,879,552 B + the rest); this
/// reserves 64 MiB.
pub const VISION_RUNTIME_BYTES: u64 = 64 << 20;

/// The device memory the vision path takes on one rank, from the sizes the vision tower
/// allocates (hy4f-vit `engine.rs`). The startup bound of the KV pool and the other owners
/// (`capacity_forward`'s cache bound) adds [`Self::total`], so a rank that cannot hold both
/// refuses to start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionBudget {
    /// The weight arena: `device_weight_bytes()` plus 256 bytes of alignment per tensor
    /// (`VitEngine::load`, hy4f-vit engine.rs:305-306).
    pub weights: u64,
    /// The workspace for the largest image (`Workspace::bytes(Capacity::for_patches(16384))`).
    pub workspace: u64,
    /// The encode cache: [`ENCODE_CACHE_IMAGES`] slots of [`Self::slot_bytes`].
    pub cache: u64,
    /// [`VISION_RUNTIME_BYTES`].
    pub runtime: u64,
}

impl VisionBudget {
    /// The budget of a vision tower sized for the largest image.
    pub fn for_largest_image() -> Self {
        use hy4f_vit::config::{LAYERS, MAX_PATCHES};
        let weights = hy4f_vit::weights::device_weight_bytes() + 256 * (LAYERS * 12 + 7);
        let workspace = hy4f_vit::engine::Workspace::bytes(hy4f_vit::engine::Capacity::for_patches(MAX_PATCHES));
        Self {
            weights: weights as u64,
            workspace: workspace as u64,
            cache: ENCODE_CACHE_IMAGES as u64 * Self::slot_bytes(),
            runtime: VISION_RUNTIME_BYTES,
        }
    }

    /// One encode cache slot: the output rows of the largest image the workspace takes
    /// (`Capacity::tokens`, a bound on `rows * cols`), 256-byte aligned.
    pub fn slot_bytes() -> u64 {
        let tokens = hy4f_vit::engine::Capacity::for_patches(hy4f_vit::config::MAX_PATCHES).tokens;
        ((tokens * VISION_ROW_BYTES) as u64).div_ceil(256) * 256
    }

    pub fn total(&self) -> u64 {
        self.weights + self.workspace + self.cache + self.runtime
    }

    /// Refuses the start when `free` device bytes (after the KV pool and the other owners
    /// opened) cannot hold the budget, naming every term.
    pub fn check_fits(&self, free: u64) -> Result<()> {
        if free < self.total() {
            return Err(error(format!(
                "the vision path needs {} device bytes (weights {}, workspace {}, encode cache {}, runtime {}); {free} are free after the KV pool and the other owners opened",
                self.total(),
                self.weights,
                self.workspace,
                self.cache,
                self.runtime
            )));
        }
        Ok(())
    }

    pub fn json(&self) -> Value {
        json!({"weights":self.weights,"workspace":self.workspace,"cache":self.cache,"runtime":self.runtime,
               "total":self.total(),"cache_images":ENCODE_CACHE_IMAGES})
    }
}

/// The parts of a rank's vision path, checked at startup before any device memory is taken.
pub struct VisionParts {
    pub kernels: hy4f_vit::engine::KernelDir,
    pub lib: std::sync::Arc<hy4f_vit::native::Lib>,
    pub params: hy4f_image::HyV4VisionParams,
}

/// The startup checks of a rank whose vision is on, in order, each refusal naming its part:
/// 1. the GPUs are visible (`hy4f_vit::guard`, before anything opens CUDA; `var` reads the
///    process environment in the worker);
/// 2. the vision kernel group `kernels` (`inferground-kernels/hy4f/vit`): the manifest, the
///    library against its build record (bytes, sha256), the record's device digest against the
///    manifest's pin, and the attention cubin (`hy4f_vit::engine::kernel_dir`);
/// 3. the checkpoint's `vision_config` against the tower's geometry, its image processor
///    configuration, and its 649 `vit.*` tensors (names and shapes from the index and headers);
/// 4. the library opened and every export resolved with dlsym (`hy4f_vit::native::Lib::open`).
pub fn check_vision_parts(kernels: &std::path::Path, checkpoint: &std::path::Path, var: impl Fn(&str) -> Option<String>) -> Result<VisionParts> {
    hy4f_vit::guard::refuse_hidden_gpus(var).map_err(error)?;
    let fix = crate::serve_launch::VISION_FIX;
    let group = |e| error(format!("vision kernel group {}: {e:#}; {fix}", kernels.display()));
    if !kernels.is_dir() {
        return Err(error(format!("vision kernel group is not installed ({}): {fix}", kernels.display())));
    }
    let dir = hy4f_vit::engine::kernel_dir(kernels).map_err(group)?;
    let ckpt = |e| error(format!("vision checkpoint {}: {e:#}", checkpoint.display()));
    hy4f_vit::config::check_checkpoint(checkpoint).map_err(ckpt)?;
    let raw = std::fs::read(checkpoint.join("config.json")).map_err(|e| error(format!("vision checkpoint: config.json: {e}")))?;
    let config: Value = serde_json::from_slice(&raw).map_err(|e| error(format!("vision checkpoint: config.json: {e}")))?;
    let params = hy4f_image::checkpoint::vision_params(checkpoint, &config).map_err(ckpt)?;
    hy4f_image::checkpoint::check_vit_tensors(checkpoint).map_err(ckpt)?;
    let lib = hy4f_vit::native::Lib::open(&dir.lib).map_err(group)?;
    Ok(VisionParts { kernels: dir, lib: std::sync::Arc::new(lib), params })
}

/// The encode cache's device memory: [`ENCODE_CACHE_IMAGES`] slots of
/// [`VisionBudget::slot_bytes`], allocated once, and a stream of its own for the copies into
/// them (each copy waits for its completion).
pub struct SlotMemory {
    lib: std::sync::Arc<hy4f_vit::native::Lib>,
    stream: *mut std::ffi::c_void,
    slots: Vec<hy4f_vit::engine::DevBuf>,
    slot_bytes: usize,
}

impl SlotMemory {
    pub fn alloc(lib: &std::sync::Arc<hy4f_vit::native::Lib>, count: usize, slot_bytes: usize) -> Result<Self> {
        let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a C entry writing one handle.
        lib.check(unsafe { (lib.rt_stream_create)(&mut stream) }, "encode cache stream").map_err(|e| error(format!("{e:#}")))?;
        let mut memory = Self { lib: lib.clone(), stream, slots: Vec::with_capacity(count), slot_bytes };
        for _ in 0..count {
            let slot = hy4f_vit::engine::DevBuf::alloc(lib, slot_bytes).map_err(|e| error(format!("encode cache slot: {e:#}")))?;
            memory.slots.push(slot);
        }
        Ok(memory)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn address(&self, slot: usize) -> u64 {
        self.slots[slot].ptr() as u64
    }

    /// Copies `bytes` from the device address `src` into slot `slot` and waits for it.
    pub fn store(&mut self, slot: usize, src: u64, bytes: usize) -> Result<()> {
        if slot >= self.slots.len() || bytes == 0 || bytes > self.slot_bytes || src == 0 {
            return Err(error("encode cache copy refused"));
        }
        let lib = &self.lib;
        let dst = self.slots[slot].ptr();
        // SAFETY: dst holds slot_bytes >= bytes; src is a live device output of at least `bytes`.
        let rc = unsafe { (lib.rt_d2d_2d)(dst, bytes, src as *const std::ffi::c_void, bytes, bytes, 1, self.stream) };
        lib.check(rc, "encode cache copy").map_err(|e| error(format!("{e:#}")))?;
        // SAFETY: the stream is live.
        lib.check(unsafe { (lib.rt_stream_sync)(self.stream) }, "encode cache copy").map_err(|e| error(format!("{e:#}")))?;
        // SAFETY: a plain C entry.
        lib.check(unsafe { (lib.rt_last_error)() }, "encode cache copy").map_err(|e| error(format!("{e:#}")))
    }
}

impl Drop for SlotMemory {
    fn drop(&mut self) {
        // SAFETY: the stream is released once, after it drained; the slots drop after.
        unsafe {
            (self.lib.rt_stream_sync)(self.stream);
            (self.lib.rt_stream_destroy)(self.stream);
        }
    }
}

/// The vision tower and the encode cache of one rank.
pub struct VitDevice {
    engine: hy4f_vit::engine::VitEngine,
    slots: SlotMemory,
}

impl VisionDevice for VitDevice {
    fn encode(&mut self, patches: &[u16], (gh, gw): (u32, u32)) -> Result<u64> {
        let grid = hy4f_vit::engine::Grid { gh: gh as usize, gw: gw as usize };
        // `encode` waits for the forward on the tower's stream (`VitEngine::run`).
        self.engine.encode(patches, grid, &mut hy4f_vit::engine::NoSink).map_err(|e| error(format!("vision tower: {e:#}")))?;
        Ok(self.engine.output(grid).0 as u64)
    }
    fn store(&mut self, slot: usize, src: u64, rows: usize) -> Result<()> {
        self.slots.store(slot, src, rows * VISION_ROW_BYTES)
    }
    fn slot_address(&self, slot: usize) -> u64 {
        self.slots.address(slot)
    }
    fn slots(&self) -> usize {
        self.slots.len()
    }
}

impl VitDevice {
    /// Loads the tower on `device` (the rank's) after [`check_vision_parts`], when `free` (device
    /// bytes free now) holds `budget`; checks that what the tower allocated is the budget's
    /// weights and workspace. Returns the device and its load record.
    pub fn load(parts: &VisionParts, checkpoint: &std::path::Path, device: i32, budget: &VisionBudget, free: u64) -> Result<(Self, Value)> {
        budget.check_fits(free)?;
        let started = std::time::Instant::now();
        let index = hy4f_vit::safetensors::VitIndex::open(checkpoint).map_err(|e| error(format!("vision checkpoint: {e:#}")))?;
        let capacity = hy4f_vit::engine::Capacity::for_patches(hy4f_vit::config::MAX_PATCHES);
        let engine = hy4f_vit::engine::VitEngine::load(parts.lib.clone(), device, &index, &parts.kernels.cubin, capacity)
            .map_err(|e| error(format!("vision tower load: {e:#}")))?;
        let weights: usize = engine.allocations.iter().filter(|(w, _)| w == "weights").map(|(_, b)| b).sum();
        let workspace: usize = engine.allocations.iter().filter(|(w, _)| w != "weights").map(|(_, b)| b).sum();
        if weights as u64 != budget.weights || workspace as u64 != budget.workspace {
            return Err(error(format!(
                "the vision tower allocated weights {weights} and workspace {workspace}, the startup budget has {} and {}",
                budget.weights, budget.workspace
            )));
        }
        let slots = SlotMemory::alloc(&parts.lib, ENCODE_CACHE_IMAGES, VisionBudget::slot_bytes() as usize)?;
        let record = json!({"budget":budget.json(),"load_ms":started.elapsed().as_millis() as u64,
            "kernels":{"library_sha256":parts.kernels.record["sha256"],"device_digest":parts.kernels.record["device_digest"]}});
        Ok((Self { engine, slots }, record))
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    const TEXT: u32 = 1000;

    /// `before` text tokens, the image of `height` x `width`, `after` text tokens.
    pub(crate) fn prompt_with_image(before: usize, height: u32, width: u32, after: usize) -> (Vec<u32>, ImageLayout) {
        let rows = height / IMAGE_FACTOR;
        let cols = width / IMAGE_FACTOR + 1;
        let mut ids = vec![TEXT; before];
        let begin = ids.len() as u32;
        ids.push(IMAGE_START);
        ids.extend(std::iter::repeat_n(IMAGE_PAD, (rows * cols) as usize));
        ids.push(IMAGE_END);
        let end = ids.len() as u32;
        ids.extend(std::iter::repeat_n(TEXT + 1, after));
        (ids, ImageLayout { height, width, begin, end })
    }

    #[test]
    fn a_framed_image_is_accepted_and_its_geometry_follows_the_size() {
        let (ids, want) = prompt_with_image(5, 384, 512, 7);
        let got = check_image_layout(&ids, 384, 512, want.begin, want.end).unwrap();
        assert_eq!(got, want);
        assert_eq!((got.rows(), got.cols(), got.pads()), (12, 17, 204));
        assert_eq!((got.pads_begin(), got.pads_end()), (6, 6 + 204));
        assert_eq!((got.patch_grid(), got.patches()), ((24, 32), 768));
        assert_eq!(got.rgb_bytes(), 384 * 512 * 3);
        // The largest image: 2048 x 2048, 16,384 patches.
        let (ids, l) = prompt_with_image(1, 2048, 2048, 1);
        assert_eq!(check_image_layout(&ids, 2048, 2048, l.begin, l.end).unwrap().pads(), 4160);
    }

    #[test]
    fn malformed_layouts_are_refused_with_short_messages() {
        let (ids, l) = prompt_with_image(3, 64, 96, 2);
        let refuse = |ids: &[u32], h: u32, w: u32, b: u32, e: u32| check_image_layout(ids, h, w, b, e).unwrap_err();
        assert!(refuse(&ids, 60, 96, l.begin, l.end).contains("multiple of 32"));
        assert!(refuse(&ids, 0, 96, l.begin, l.end).contains("multiple of 32"));
        assert!(refuse(&ids, 64, 96, l.begin, ids.len() as u32 + 1).contains("does not lie in the prompt"));
        assert!(refuse(&ids, 64, 96, l.begin, l.end + 1).contains("is not the image start token"));
        assert!(refuse(&ids, 64, 96, l.begin + 1, l.end).contains("is not the image start token"));
        // A size whose pad count differs from the prompt's.
        assert!(refuse(&ids, 96, 96, l.begin, l.end).contains("is not the image start token"));
        let mut extra = ids.clone();
        extra[0] = IMAGE_PAD;
        assert!(refuse(&extra, 64, 96, l.begin, l.end).contains("outside the image's token range"));
        let (big, b) = prompt_with_image(0, 4096, 2048, 0);
        assert!(refuse(&big, 4096, 2048, b.begin, b.end).contains("exceeds the limit of 16384"));
        for m in [refuse(&ids, 60, 96, l.begin, l.end), refuse(&extra, 64, 96, l.begin, l.end)] {
            assert!(m.len() < 120 && !m.contains('/'), "{m}");
        }
    }

    #[test]
    fn the_frame_round_trips_and_is_checked() {
        let (ids, l) = prompt_with_image(2, 64, 64, 3);
        let rgb: Vec<u8> = (0..l.rgb_bytes()).map(|i| (i * 7 % 251) as u8).collect();
        let hash = "ab".repeat(32);
        let frame = image_frame(&l, &hash, &rgb);
        let got = parse_image_frame(&frame, &ids).unwrap();
        assert_eq!(got, WireImage { layout: l, hash: hash.clone(), rgb: rgb.clone() });

        let mut short = frame.clone();
        short["rgb"] = json!(base64_of(&rgb[1..]));
        assert!(parse_image_frame(&short, &ids).unwrap_err().to_string().contains("rgb has"));
        let mut extra = frame.clone();
        extra["extra"] = json!(1);
        assert!(parse_image_frame(&extra, &ids).is_err());
        let mut upper = frame.clone();
        upper["hash"] = json!("AB".repeat(32));
        assert!(parse_image_frame(&upper, &ids).unwrap_err().to_string().contains("hash"));
        let mut moved = frame;
        moved["begin"] = json!(l.begin + 1);
        assert!(parse_image_frame(&moved, &ids).is_err());
    }

    fn base64_of(bytes: &[u8]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }
}

/// Host stand-ins and fixtures of the P6 tests (also used by capacity_requests' tests).
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::path::PathBuf;

    /// hy4f-image's checkpoint view (the image fields of Hy4f-FP8's `config.json` and its
    /// `processor_config.json`).
    pub fn checkpoint_view() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../hy4f-image/tests/fixtures/checkpoint-min")
    }

    /// The checked image parameters of that view.
    pub fn params() -> hy4f_image::HyV4VisionParams {
        let dir = checkpoint_view();
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        hy4f_image::checkpoint::vision_params(&dir, &config).unwrap()
    }

    /// A synthetic resized image (`height` x `width` RGB, both multiples of 32, at most 256
    /// patches), different for each `seed`.
    pub fn rgb(height: u32, width: u32, seed: u32) -> Vec<u8> {
        (0..height * width * 3).map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) ^ seed.wrapping_mul(97)) as u8).collect()
    }

    /// `text` then one image of `height` x `width` then `tail`, expanded by hy4f-image's hook
    /// (the template's start + pad + end, the pad expanded to rows x cols), with the image's
    /// layout checked as the front end and the worker check it, and its wire frame.
    pub fn image_prompt(text: &[u32], height: u32, width: u32, tail: &[u32], seed: u32) -> (Vec<u32>, ImageLayout, Value) {
        let mut ids = text.to_vec();
        ids.extend([IMAGE_START, IMAGE_PAD, IMAGE_END]);
        ids.extend_from_slice(tail);
        let image = hy4f_image::ResizedImage { height, width, data: rgb(height, width, seed), orig_size: [width, height] };
        let (ids, mm) = hy4f_image::expand(&params(), ids, vec![image]).unwrap();
        let m = &mm[0];
        let layout = check_image_layout(&ids, m.shape[0], m.shape[1], m.token_range.start, m.token_range.end).unwrap();
        let frame = image_frame(&layout, &m.hash, &m.data);
        (ids, layout, frame)
    }

    /// The worker's job of that frame: read and patched as the frame reader does.
    pub fn job_of(frame: &Value, prompt: &[u32]) -> ImageJob {
        image_job(&params(), parse_image_frame(frame, prompt).unwrap()).unwrap()
    }

    /// Element `c` of output row `r` of the stand-in tower for an image's patches: a function of
    /// the image's own patches, so rows of different images, and different rows, differ.
    pub fn vision_value(patches: &[u16], r: usize, c: usize) -> u16 {
        patches[(r * 7 + c * 13) % patches.len()] ^ (r as u16).wrapping_mul(31) ^ (c as u16)
    }

    /// The vision tower and encode cache on the host: `encode` writes [`vision_value`] rows,
    /// slots are host buffers of `slot_rows` rows. Records every encode's grid.
    pub struct HostDevice {
        out: Vec<u16>,
        slots: Vec<Vec<u16>>,
        pub encodes: Vec<(u32, u32)>,
    }

    impl HostDevice {
        pub fn new(slots: usize, slot_rows: usize) -> Self {
            Self { out: Vec::new(), slots: (0..slots).map(|_| vec![0xffff; slot_rows * VISION_ROW_ELEMS]).collect(), encodes: Vec::new() }
        }
        pub fn slot(&self, slot: usize) -> &[u16] {
            &self.slots[slot]
        }
    }

    impl VisionDevice for HostDevice {
        fn encode(&mut self, patches: &[u16], (gh, gw): (u32, u32)) -> Result<u64> {
            assert_eq!(patches.len(), (gh * gw) as usize * hy4f_vit::config::PATCH_ELEMS, "patches of the grid");
            let tokens = (gh / 2 * (gw / 2 + 1)) as usize;
            self.out = (0..tokens * VISION_ROW_ELEMS).map(|i| vision_value(patches, i / VISION_ROW_ELEMS, i % VISION_ROW_ELEMS)).collect();
            self.encodes.push((gh, gw));
            Ok(self.out.as_ptr() as u64)
        }
        fn store(&mut self, slot: usize, src: u64, rows: usize) -> Result<()> {
            let n = rows * VISION_ROW_ELEMS;
            assert!(n <= self.slots[slot].len() && src == self.out.as_ptr() as u64 && n <= self.out.len());
            self.slots[slot][..n].copy_from_slice(&self.out[..n]);
            Ok(())
        }
        fn slot_address(&self, slot: usize) -> u64 {
            self.slots[slot].as_ptr() as u64
        }
        fn slots(&self) -> usize {
            self.slots.len()
        }
    }

    /// The host side of a device copy in [`apply_pieces`]: `bytes` from the host address `src`
    /// into `dst` at byte offset `offset`.
    pub fn host_copy(dst: &mut [u16], offset: usize, src: u64, bytes: usize) {
        assert!(offset.is_multiple_of(2) && bytes.is_multiple_of(2) && offset + bytes <= 2 * dst.len());
        // SAFETY: `src` is the address of a live host buffer of the stand-in device holding at
        // least `bytes` (the pieces stay inside the cached span).
        let source = unsafe { std::slice::from_raw_parts(src as *const u16, bytes / 2) };
        dst[offset / 2..(offset + bytes) / 2].copy_from_slice(source);
    }
}

#[cfg(test)]
mod stage_tests {
    use super::test_support::*;
    use super::*;
    use crate::serve_scheduler::{Census, Limits, Phase, Policy, RankScheduler, Readiness};
    use std::collections::{HashMap, HashSet};

    /// A burst of image requests arriving at once on two ranks, beside text requests on every
    /// rank, driven through the per-rank schedulers as the service drives them (retire, admit and
    /// hold the image requests, one encode per boundary, readiness, the common phase, plan,
    /// complete, free the slots whose span the prefill passed). Every boundary encodes at most one
    /// image per rank and only on the rank that owns it; every rank steps in every step (the
    /// phase is common); a text request on a rank with waiting images completes before the last
    /// of them is encoded; the cache never holds more than its slots; images are encoded in
    /// admission order; every chunk that reaches into pads runs with its image cached; nothing
    /// fails and every request completes.
    #[test]
    fn one_image_per_rank_per_step_while_every_rank_keeps_stepping() {
        let limits = Limits { active_per_rank: 8, chunk_rows: 16, resident_tokens: 8192 };
        let mut ranks: Vec<RankScheduler> = (0..8).map(|_| RankScheduler::new_with(limits, 0, Policy::Compatible).unwrap()).collect();
        let mut stages: Vec<EncodeStage<HostDevice>> =
            (0..8).map(|_| EncodeStage::new(HostDevice::new(ENCODE_CACHE_IMAGES, 64)).unwrap()).collect();
        let mut rank_of = HashMap::new();
        let text: Vec<u32> = (10..15).collect();
        for r in 0..8u32 {
            let key = u64::from(r);
            ranks[r as usize].submit(key, (0..20).map(|i| 1000 + i + r).collect(), 3);
            rank_of.insert(key, r as usize);
        }
        let mut images = Vec::new();
        for (rank, first, count) in [(2usize, 100u64, 10u64), (5, 200, 3)] {
            for key in first..first + count {
                let width = if key % 2 == 0 { 64 } else { 128 };
                let (prompt, _, frame) = image_prompt(&text, 64, width, &[7, 8, 9, 10], key as u32);
                stages[rank].submit(key, job_of(&frame, &prompt)).unwrap();
                ranks[rank].submit(key, prompt, 2);
                rank_of.insert(key, rank);
                images.push(key);
            }
        }
        let mut prefix: HashMap<u64, u32> = HashMap::new();
        let mut done: HashSet<u64> = HashSet::new();
        let mut admitted_images: Vec<Vec<u64>> = vec![Vec::new(); 8];
        let mut encoded: Vec<Vec<u64>> = vec![Vec::new(); 8];
        let mut text_done_at = None;
        let mut last_encode_at = [0; 8];
        let mut steps = 0;
        for boundary in 0..2000 {
            let mut ready = Vec::with_capacity(8);
            for r in 0..8 {
                for key in ranks[r].retire_finished() {
                    stages[r].forget(key);
                    done.insert(key);
                    if key == 2 {
                        text_done_at = Some(boundary);
                    }
                }
                for key in ranks[r].admit() {
                    if stages[r].has_image(key) {
                        stages[r].admitted(key, key as u32).unwrap();
                        assert!(ranks[r].set_held(key, true));
                        admitted_images[r].push(key);
                    }
                }
                let before = stages[r].encodes();
                if let Some(record) = stages[r].encode_next().unwrap() {
                    assert_eq!(rank_of[&record.key], r, "an image is encoded on the rank that owns it");
                    assert!(ranks[r].set_held(record.key, false));
                    encoded[r].push(record.key);
                    last_encode_at[r] = boundary;
                }
                assert!(stages[r].encodes() - before <= ENCODES_PER_STEP as u64, "one image per rank per boundary");
                assert!(stages[r].occupancy() <= ENCODE_CACHE_IMAGES);
                ready.push(ranks[r].readiness());
            }
            if done.len() == rank_of.len() {
                break;
            }
            let all = ready.iter().fold(Readiness::default(), |a, &b| a.union(b));
            let census = Census {
                ranks: 8,
                extend_ranks: ready.iter().filter(|r| r.extend).count(),
                partial: ranks.iter().any(RankScheduler::partial),
            };
            let phases: Vec<Option<Phase>> = ranks.iter_mut().map(|r| r.decide_with(all, census)).collect();
            assert!(phases.windows(2).all(|w| w[0] == w[1]), "the ranks agree on every step");
            let Some(phase) = phases[0] else { continue };
            steps += 1;
            for r in 0..8 {
                let plan = ranks[r].plan_in(phase, census).unwrap();
                for chunk in &plan.chunks {
                    let start = prefix.get(&chunk.key).copied().unwrap_or(0);
                    if stages[r].has_image(chunk.key) {
                        assert!(stages[r].chunk_ready(chunk.key, start, chunk.tokens.len()), "a chunk reached an image that is not cached");
                    }
                    *prefix.entry(chunk.key).or_default() += chunk.tokens.len() as u32;
                }
                ranks[r].complete(&plan, &vec![7; plan.outputs.len()]).unwrap();
                stages[r].release_passed(|id| Ok(prefix.get(&u64::from(id)).copied().unwrap_or(0))).unwrap();
            }
        }
        assert_eq!(done.len(), rank_of.len(), "every request completed");
        assert!(steps > 0);
        for r in 0..8 {
            assert_eq!(encoded[r], admitted_images[r], "rank {r}: encoded in admission order");
            assert_eq!(stages[r].occupancy(), 0);
            assert_eq!((stages[r].queued(), stages[r].pending()), (0, 0));
        }
        assert_eq!(encoded[2].len(), 10);
        assert_eq!(encoded[5].len(), 3);
        assert!(encoded.iter().enumerate().all(|(r, e)| r == 2 || r == 5 || e.is_empty()), "ranks without images never encode");
        // The text request of rank 2 did not wait for that rank's ten images.
        assert_eq!(images.iter().filter(|k| rank_of[k] == 2).count(), 10);
        let text_done_at = text_done_at.expect("the text request of rank 2 completed");
        assert!(text_done_at < last_encode_at[2], "text done at {text_done_at}, last image encoded at {}", last_encode_at[2]);
    }

    /// With every slot taken, further admitted images wait (in order) and are encoded once a slot
    /// is freed; nothing fails. A waiting image that ends leaves the queue; a cached one frees its
    /// slot. The same with one slot (the one-slot fallback).
    #[test]
    fn a_full_cache_queues_images_and_never_fails() {
        for slots in [ENCODE_CACHE_IMAGES, 1] {
            let mut stage = EncodeStage::new(HostDevice::new(slots, 32)).unwrap();
            let mut prompts = HashMap::new();
            for key in 0..7u64 {
                let (prompt, layout, frame) = image_prompt(&[1, 2, 3], 64, 64, &[4], key as u32);
                stage.submit(key, job_of(&frame, &prompt)).unwrap();
                prompts.insert(key, layout);
            }
            assert!(stage.submit(3, stage_job(&prompts)).is_err(), "a key is submitted once");
            assert_eq!(stage.pending(), 7);
            for key in 0..7u64 {
                stage.admitted(key, key as u32 + 40).unwrap();
            }
            assert!(stage.admitted(0, 40).is_err(), "a key is admitted once");
            let mut order = Vec::new();
            while let Some(record) = stage.encode_next().unwrap() {
                order.push(record.key);
            }
            assert_eq!(order, (0..slots as u64).collect::<Vec<_>>(), "one per call until the slots are full");
            assert_eq!((stage.occupancy(), stage.queued()), (slots, 7 - slots));
            assert_eq!(stage.encode_next().unwrap(), None, "a full cache waits");
            // A waiting image that ends leaves the queue.
            stage.forget(6);
            assert_eq!(stage.queued(), 6 - slots);
            // The prefill of image 0 passes its span: its slot goes to the next waiting image.
            let pads_end = prompts[&0].pads_end();
            let prefixes = |passed: u32| move |id: u32| Ok(if id == 40 { passed } else { 0 });
            assert_eq!(stage.release_passed(prefixes(pads_end - 1)).unwrap(), 0, "not before the last pad");
            assert_eq!(stage.release_passed(prefixes(pads_end)).unwrap(), 1);
            assert_eq!(stage.encode_next().unwrap().map(|r| r.key), Some(slots as u64));
            // A cached image that ends frees its slot.
            if slots > 1 {
                stage.forget(1);
                assert_eq!(stage.encode_next().unwrap().map(|r| r.key), Some(slots as u64 + 1));
            }
            assert!(stage.occupancy() <= slots);
            assert_eq!(stage.device().encodes.len() as u64, stage.encodes());
        }
    }

    fn stage_job(prompts: &HashMap<u64, ImageLayout>) -> ImageJob {
        let l = prompts[&0];
        ImageJob { layout: l, hash: "00".repeat(32), patches: vec![0; l.patches() as usize * hy4f_vit::config::PATCH_ELEMS] }
    }

    /// The encode stores the tower's rows in the slot bit for bit, and the spans name them.
    #[test]
    fn an_encoded_image_is_cached_bit_for_bit() {
        let (prompt, layout, frame) = image_prompt(&[1, 2], 64, 128, &[3], 5);
        let job = job_of(&frame, &prompt);
        let patches = job.patches.clone();
        let mut stage = EncodeStage::new(HostDevice::new(2, 16)).unwrap();
        stage.submit(9, job).unwrap();
        stage.admitted(9, 3).unwrap();
        let record = stage.encode_next().unwrap().unwrap();
        assert_eq!((record.key, record.request_id, record.patches, record.pads), (9, 3, 32, 10));
        assert_eq!(record.json()[0], json!(9));
        let spans = stage.spans();
        assert_eq!(spans, vec![VisionSpan { request_id: 3, pads_begin: layout.pads_begin(), pads: 10, src: stage.device().slot_address(record.slot) }]);
        let slot = stage.device().slot(record.slot);
        for r in 0..10 {
            for c in [0, 1, VISION_ROW_ELEMS - 1] {
                assert_eq!(slot[r * VISION_ROW_ELEMS + c], vision_value(&patches, r, c));
            }
        }
    }

    /// Pieces: the part of each sequence inside its image's pads, cut where a chunk boundary
    /// cuts the span; sequences without a span and rows outside it get none.
    #[test]
    fn pieces_follow_the_pad_span_across_chunks() {
        let span = VisionSpan { request_id: 7, pads_begin: 10, pads: 20, src: 1 << 20 };
        let seq = |first_row, first_position, rows| StepSequence { request_id: 7, first_row, first_position, rows };
        let row = VISION_ROW_BYTES as u64;
        // A chunk ending inside the span, the next chunk starting there.
        assert_eq!(embedding_pieces(&[seq(3, 0, 16)], &[span]), vec![EmbeddingPiece { dst_row: 13, src: 1 << 20, rows: 6 }]);
        assert_eq!(embedding_pieces(&[seq(0, 16, 16)], &[span]), vec![EmbeddingPiece { dst_row: 0, src: (1 << 20) + 6 * row, rows: 14 }]);
        // Inside, and past the span.
        assert_eq!(embedding_pieces(&[seq(5, 12, 4)], &[span]), vec![EmbeddingPiece { dst_row: 5, src: (1 << 20) + 2 * row, rows: 4 }]);
        assert!(embedding_pieces(&[seq(0, 30, 8)], &[span]).is_empty());
        let other = StepSequence { request_id: 8, first_row: 0, first_position: 10, rows: 4 };
        assert!(embedding_pieces(&[other], &[span]).is_empty());
        // The checks: inside the step, disjoint.
        let p = |dst_row, rows| EmbeddingPiece { dst_row, src: 1, rows };
        check_pieces(&[p(0, 4), p(4, 4)], 8).unwrap();
        assert!(check_pieces(&[p(0, 4), p(3, 4)], 8).is_err());
        assert!(check_pieces(&[p(6, 4)], 8).is_err());
        assert!(check_pieces(&[p(2, 0)], 8).is_err());
    }

    /// The worker's patches are hy4f-image's normalization and patching of the frame's bytes.
    #[test]
    fn the_job_holds_the_patched_frame() {
        let (prompt, layout, frame) = image_prompt(&[1], 32, 96, &[], 3);
        let job = job_of(&frame, &prompt);
        assert_eq!(job.layout, layout);
        let want = hy4f_image::patches_bf16(&params(), 32, 96, &rgb(32, 96, 3)).unwrap();
        assert_eq!(job.patches, want);
        assert_eq!(job.patches.len(), 12 * 768);
    }

    /// The startup budget is the tower's own sizes: L1's measured weight arena and workspace
    /// (2,672,316,160 B and 877,879,552 B at 16,384 patches), four slots
    /// of the largest output, the runtime margin; a rank without that much free memory refuses,
    /// naming every term.
    #[test]
    fn the_budget_is_the_towers_sizes_and_refuses_when_short() {
        use hy4f_vit::config::{LAYERS, MAX_PATCHES};
        let b = VisionBudget::for_largest_image();
        let expected_weights = (hy4f_vit::weights::device_weight_bytes() + 256 * (LAYERS * 12 + 7)) as u64;
        let expected_workspace = hy4f_vit::engine::Workspace::bytes(hy4f_vit::engine::Capacity::for_patches(MAX_PATCHES)) as u64;
        assert_eq!(b.weights, expected_weights);
        assert_eq!(b.workspace, expected_workspace);
        assert_eq!(VisionBudget::slot_bytes(), 5001 * (VISION_ROW_BYTES as u64));
        assert_eq!(b.cache, ENCODE_CACHE_IMAGES as u64 * VisionBudget::slot_bytes());
        assert_eq!(b.total(), expected_weights + expected_workspace + b.cache + (64 << 20));
        b.check_fits(b.total()).unwrap();
        let err = b.check_fits(b.total() - 1).unwrap_err().to_string();
        for part in [
            format!("weights {expected_weights}"),
            format!("workspace {expected_workspace}"),
            "encode cache".to_string(),
            "runtime 67108864".to_string(),
        ] {
            assert!(err.contains(&part), "{err}");
        }
        assert_eq!(b.json()["total"], json!(b.total()));
    }
}

/// The startup checks of a rank with vision on, on stand-in directories (no CUDA library is
/// opened: the stand-in library bytes are never loaded, except by the `--ignored` tests, which
/// open the host stub of libhy4f_vit.so, `native/p6_vit/vit_host_stub.c`, built for the CPU and
/// named by HY4F_VIT_STUB_LIB and HY4F_VIT_STUB_NOID_LIB as in hy4f-vit's tests).
#[cfg(test)]
mod startup_tests {
    use super::test_support::checkpoint_view;
    use super::*;
    use std::path::{Path, PathBuf};

    const CUBIN: &[u8] = b"stand-in of the StaticContext cubin";
    const CUBIN_KEY: &str = "fmha/trtllm-gen/fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext.cubin";

    /// A fixed directory of these tests under the temporary directory, rewritten on every run.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("hy4f-engine-serve-vision").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The GPUs visible, as in a served worker.
    fn visible(_: &str) -> Option<String> {
        None
    }

    /// A checkpoint with the image path: hy4f-image's view (`config.json` with `vision_config`,
    /// `processor_config.json`) and a header-only shard of the 649 `vit.*` tensors.
    fn checkpoint(dir: &Path, drop_tensor: bool) -> PathBuf {
        let view = checkpoint_view();
        for name in ["config.json", "processor_config.json"] {
            std::fs::write(dir.join(name), std::fs::read(view.join(name)).unwrap()).unwrap();
        }
        let shard = "model-00001-of-00001.safetensors";
        let mut map = serde_json::Map::new();
        let mut header = json!({"__metadata__": {"format": "pt"}});
        let tensors = hy4f_image::checkpoint::vit_tensors();
        let keep = if drop_tensor { tensors.len() - 1 } else { tensors.len() };
        for (name, shape) in tensors.into_iter().take(keep) {
            map.insert(name.clone(), json!(shard));
            header[name] = json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
        }
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&json!({"weight_map": map})).unwrap()).unwrap();
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        std::fs::write(dir.join(shard), bytes).unwrap();
        dir.to_path_buf()
    }

    /// A vit kernel group as the native build installs it, with `library` as libhy4f_vit.so.
    fn vit_group(dir: &Path, library: &[u8]) -> PathBuf {
        let sha = hy4f_vit::engine::sha256_hex;
        let digest = "cd".repeat(32);
        std::fs::create_dir_all(dir.join("cubins")).unwrap();
        std::fs::write(dir.join("libhy4f_vit.so"), library).unwrap();
        let record = json!({"bytes": library.len(), "sha256": sha(library), "device_digest": digest});
        std::fs::write(dir.join("libhy4f_vit.so.json"), serde_json::to_vec(&record).unwrap()).unwrap();
        std::fs::write(dir.join("cubins").join(CUBIN_KEY.rsplit('/').next().unwrap()), CUBIN).unwrap();
        let manifest = json!({
            "modules": {"libhy4f_vit.so": {"built": "host", "device_digest": digest}},
            "cubins": [{"key": CUBIN_KEY, "bytes": CUBIN.len(), "sha256": sha(CUBIN)}],
        });
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        dir.to_path_buf()
    }

    fn refusal(kernels: &Path, checkpoint: &Path, var: impl Fn(&str) -> Option<String>) -> String {
        match check_vision_parts(kernels, checkpoint, var) {
            Ok(_) => panic!("accepted"),
            Err(e) => e.to_string(),
        }
    }

    /// Each part refuses the start by name, before any library is opened: hidden GPUs, the group
    /// not installed, a group whose library is not its record's or whose device code is not the
    /// pinned build, a checkpoint without the image path or missing a vision tensor.
    #[test]
    fn a_missing_or_altered_part_refuses_the_start_by_name() {
        let root = scratch("refusals");
        let ckpt = checkpoint(&root.join("ckpt-ok").tap_dir(), false);
        let group = vit_group(&root.join("vit-ok"), b"stand-in library bytes");
        // Under cpu-only.sh (IG_NO_CUDA=1) the process environment itself hides the GPUs.
        let hidden = refusal(&group, &ckpt, |k| (k == "IG_NO_CUDA").then(|| "1".to_owned()));
        assert!(hidden.contains(hy4f_vit::guard::HIDDEN_GPUS_REFUSAL), "{hidden}");
        let missing = refusal(&root.join("not-installed"), &ckpt, visible);
        assert!(missing.contains("vision kernel group is not installed") && missing.ends_with(crate::serve_launch::VISION_FIX), "{missing}");
        let altered = root.join("vit-altered");
        vit_group(&altered, b"stand-in library bytes");
        std::fs::write(altered.join("libhy4f_vit.so"), b"other library bytes").unwrap();
        let e = refusal(&altered, &ckpt, visible);
        assert!(e.contains("vision kernel group") && e.contains("is not the library its record"), "{e}");
        let pinned = root.join("vit-pin");
        vit_group(&pinned, b"stand-in library bytes");
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(pinned.join("manifest.json")).unwrap()).unwrap();
        manifest["modules"]["libhy4f_vit.so"]["device_digest"] = json!("ef".repeat(32));
        std::fs::write(pinned.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let e = refusal(&pinned, &ckpt, visible);
        assert!(e.contains("is not the pinned build"), "{e}");
        let no_manifest = root.join("vit-nomanifest");
        vit_group(&no_manifest, b"stand-in library bytes");
        std::fs::rename(no_manifest.join("manifest.json"), no_manifest.join("manifest.json.moved")).unwrap();
        assert!(refusal(&no_manifest, &ckpt, visible).contains("has no manifest.json"));
        // The checkpoint: text-only (no vision_config), no processor_config.json, a tensor short.
        let text_only = root.join("ckpt-text").tap_dir();
        std::fs::write(text_only.join("config.json"), br#"{"architectures":["HYV4ForCausalLM"]}"#).unwrap();
        let e = refusal(&group, &text_only, visible);
        assert!(e.contains("vision checkpoint") && e.contains("vision_config"), "{e}");
        let no_processor = checkpoint(&root.join("ckpt-noproc").tap_dir(), false);
        std::fs::rename(no_processor.join("processor_config.json"), no_processor.join("processor_config.json.moved")).unwrap();
        let e = refusal(&group, &no_processor, visible);
        assert!(e.contains("vision checkpoint") && e.contains("processor_config.json"), "{e}");
        let short = checkpoint(&root.join("ckpt-short").tap_dir(), true);
        let e = refusal(&group, &short, visible);
        assert!(e.contains("vision checkpoint") && e.contains("vit."), "{e}");
        // Every check passed: the last step opens the library, which these stand-in bytes are
        // not (the stub tests below open a real one).
        let e = refusal(&group, &ckpt, visible);
        assert!(e.contains("vision kernel group") && e.contains("cannot open"), "{e}");
    }

    trait TapDir {
        fn tap_dir(self) -> Self;
    }
    impl TapDir for PathBuf {
        fn tap_dir(self) -> Self {
            std::fs::create_dir_all(&self).unwrap();
            self
        }
    }

    fn stub(var: &str) -> Vec<u8> {
        let path = std::env::var_os(var).unwrap_or_else(|| panic!("{var} is not set (the CPU build of vit_host_stub.c)"));
        std::fs::read(path).unwrap()
    }

    /// With the host stub as the installed library every check passes and every export resolves;
    /// the stub built without one export is refused naming the symbol.
    #[test]
    #[ignore = "needs HY4F_VIT_STUB_LIB and HY4F_VIT_STUB_NOID_LIB (vit_host_stub.c built for the CPU)"]
    fn the_installed_library_opens_with_every_export_or_is_refused_by_symbol() {
        let root = scratch("stub-open");
        let ckpt = checkpoint(&root.join("ckpt").tap_dir(), false);
        let good = vit_group(&root.join("vit"), &stub("HY4F_VIT_STUB_LIB"));
        let parts = check_vision_parts(&good, &ckpt, visible).unwrap();
        assert_eq!(parts.kernels.cubin, CUBIN);
        assert_eq!(parts.params, super::test_support::params());
        assert!(!parts.lib.norm_act_identity().is_empty());
        let noid = vit_group(&root.join("vit-noid"), &stub("HY4F_VIT_STUB_NOID_LIB"));
        let e = refusal(&noid, &ckpt, visible);
        assert!(e.contains("libhy4f_vit.so has no symbol hy4f_vit_norm_act_identity"), "{e}");
    }

    /// The encode cache's slots through the library (the stub's "device" memory is host memory):
    /// a stored output is the source bit for bit, at the slot's address; copies outside a slot are
    /// refused.
    #[test]
    #[ignore = "needs HY4F_VIT_STUB_LIB (vit_host_stub.c built for the CPU)"]
    fn the_encode_cache_stores_rows_bit_for_bit_through_the_library() {
        let path = std::env::var_os("HY4F_VIT_STUB_LIB").expect("HY4F_VIT_STUB_LIB");
        let lib = std::sync::Arc::new(hy4f_vit::native::Lib::open(Path::new(&path)).unwrap());
        let rows = 10;
        let mut slots = SlotMemory::alloc(&lib, 2, 16 * VISION_ROW_BYTES).unwrap();
        assert_eq!(slots.len(), 2);
        let source = hy4f_vit::engine::DevBuf::alloc(&lib, rows * VISION_ROW_BYTES).unwrap();
        let values: Vec<u16> = (0..rows * VISION_ROW_ELEMS).map(|i| ((i * 2_654_435_761usize) >> 9) as u16).collect();
        let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: C entries of the stub writing a handle and copying host memory.
        unsafe {
            assert_eq!((lib.rt_stream_create)(&mut stream), 0);
            assert_eq!((lib.rt_h2d)(source.ptr(), values.as_ptr().cast(), values.len() * 2, stream), 0);
        }
        slots.store(1, source.ptr() as u64, rows * VISION_ROW_BYTES).unwrap();
        let mut back = vec![0u16; values.len()];
        // SAFETY: as above, from the slot's address.
        unsafe {
            assert_eq!((lib.rt_d2h)(back.as_mut_ptr().cast(), slots.address(1) as *const std::ffi::c_void, back.len() * 2, stream), 0);
            (lib.rt_stream_destroy)(stream);
        }
        assert_eq!(back, values);
        assert!(slots.store(2, source.ptr() as u64, 16).is_err(), "no third slot");
        assert!(slots.store(0, source.ptr() as u64, 17 * VISION_ROW_BYTES).is_err(), "larger than a slot");
        assert!(slots.store(0, 0, 16).is_err(), "a null source");
    }
}
