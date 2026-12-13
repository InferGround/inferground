//! Step 4c -- the assembled device DiT forward.
//!
//! # What this is
//!
//! [`DeviceSession::forward`] is the device twin of [`crate::dit::forward::forward`]: the
//! same inputs and the same [`DitForwardOutput`], assembled out of the step-2/3 device ops
//! in the design's order. [`DeviceSession::open`] opens one device, uploads
//! the weight table ONCE and prints the three-way memory reconciliation.
//!
//! # The host/device boundary
//!
//! Everything indexed by a packed-stream ROW runs on the device. The timestep tables
//! (`t_emb` and every AdaLN projection), the RoPE cos/sin cache, the `combined` modulation
//! index, the scatter inverse-index and keep tables, the selection index tables and the
//! int32 FMHA length tables are built by the HOST (reusing the host functions, so both sides'
//! tables are identical by definition) and uploaded once. They are never downloaded; there
//! is no host fallback anywhere -- every failure is a named `Err` that propagates.
//!
//! # The stream dtype
//!
//! The device path implements the bf16 PRODUCTION stream only.
//! [`dtype::StreamDtype::FP32`] is the host-side reference arm and is REFUSED
//! BY NAME: silently running it as bf16 would be a precision lie.
//!
//! # Both mutations
//!
//! [`DitForwardMutation::SkipFinalMaskZero`] drops the after-selection `row_mask_zero` pass.
//! [`DitForwardMutation::RefinerAfterBlocks`] runs the refiner on the post-block stream's
//! text rows through a `DeviceView` of `[..num_text * hidden]`. Accepting a mutation that was
//! not implemented would be silently wrong wiring.
//!
//! # The twelve seams
//!
//! Every call site below carries the seam note at the point where it would bite. The two that
//! are easiest to get silently wrong are inline: the HOST takes `(shift, scale)` while the
//! device op takes `(scale, shift)`, and `rms_norm` is called with `fp64_accum = true` to
//! match the host's fp64 variance.

use mxh3_kernels::fmha::FmhaMask;
use mxh3_kernels::ops::{
    checked_modulation_indices, checked_row_indices, DeviceBuf, DeviceSlice, Ops,
};

use crate::dit::device_tables::{self, FmhaHostTables};
use crate::dit::forward::{
    DitAdaln, DitBlock, DitForwardMutation, DitForwardOutput, DitInputs, DitWeights,
};
use crate::dit::weights_device::{DeviceAttention, DeviceBlock, DeviceMlp, DeviceWeights};
use crate::dit::{adaln, dtype, rope, DitArch, ADALN_MODALITY_NUM};

/// The FMHA length tables on the device, plus the geometry the entry point takes.
///
/// `pub(crate)` since step 4d: the device-SP forward (this module's sibling
/// [`crate::dit::forward_device_sp`]) reuses the SAME global table builder rather than
/// re-deriving the packed-document geometry. Its fields are the entry point's arguments.
pub(crate) struct FmhaTables {
    /// `cum_seq_lens_q` == `cum_seq_lens_kv` for H3's packed MHA sequence.
    pub(crate) cum: DeviceBuf,
    /// `seq_lens_kv`.
    pub(crate) lens: DeviceBuf,
    pub(crate) batch: i32,
    pub(crate) max_seq: i32,
    pub(crate) sum_seq: i32,
}

/// One block's six AdaLN modulation chunks, each `[m * modality_num, hidden]` bf16.
///
/// The names follow the host call sites: `shift_msa` is host `chunk(0)`, `scale_msa` is
/// `chunk(1)`, `gate_msa` is `chunk(2)`, and `shift_mlp` / `scale_mlp` / `gate_mlp` are
/// `chunk(3)` / `chunk(4)` / `chunk(5)`.
pub(crate) struct BlockTables {
    pub(crate) shift_msa: DeviceBuf,
    pub(crate) scale_msa: DeviceBuf,
    pub(crate) gate_msa: DeviceBuf,
    pub(crate) shift_mlp: DeviceBuf,
    pub(crate) scale_mlp: DeviceBuf,
    pub(crate) gate_mlp: DeviceBuf,
}

/// The final layer's two AdaLN chunks, each `[m, hidden]` bf16.
pub(crate) struct FinalTables {
    /// Host `chunk(0)`.
    pub(crate) shift: DeviceBuf,
    /// Host `chunk(1)`.
    pub(crate) scale: DeviceBuf,
}

/// Reusable bf16 activation buffers (allocated once per forward, sized for the packed rows).
///
/// The device-SP forward reuses this type with its own row count: every operator below takes
/// `rows` explicitly, so a buffer sized for the GLOBAL row count also serves a rank's shorter
/// row shard (the operators only touch `rows * width` elements).
pub(crate) struct Scratch {
    /// The running packed block stream, `[rows, hidden]`.
    pub(crate) hidden: DeviceBuf,
    /// The normalized row buffer, `[rows, hidden]`.
    pub(crate) normed: DeviceBuf,
    /// The sub-layer output (attention or MLP), `[rows, hidden]`.
    pub(crate) sublayer: DeviceBuf,
    /// The fused `fc1` output, `[rows, 2*ffn]`.
    pub(crate) mlp_fused: DeviceBuf,
    /// The `silu(gate) * up` buffer, `[rows, ffn]`.
    pub(crate) mlp_act: DeviceBuf,
    /// The fused qkv projection output, `[rows, 3*inner]` (PackedQkv layout).
    pub(crate) attn_packed: DeviceBuf,
    /// The attention output, `[rows, inner]`.
    pub(crate) attn_o: DeviceBuf,
    /// The concatenated `[text | video | audio]` scatter source, `[source_rows, hidden]`.
    pub(crate) scatter_src: DeviceBuf,
}

/// The fp32-island activation buffers.
struct Islands {
    /// `[num_img, video_width]` gathered rows.
    video_gather: DeviceBuf,
    /// `[num_img, hidden]` island output.
    video_embed: DeviceBuf,
    /// `[num_audio, audio_width]` gathered rows.
    audio_gather: DeviceBuf,
    /// `[num_audio, hidden]` island output.
    audio_embed: DeviceBuf,
    /// The final-layer bf16 stream widened to f32, `[rows, hidden]`.
    final_f32: DeviceBuf,
    /// `[rows, video_width]`.
    video_all: DeviceBuf,
    /// `[rows, audio_width]`.
    audio_all: DeviceBuf,
    /// `[k_video, video_width]`.
    video_sel: DeviceBuf,
    /// `[k_audio, audio_width]`.
    audio_sel: DeviceBuf,
    /// The rounded prompt embedding, `[num_text, text_dim]` bf16.
    prompt_bf16: DeviceBuf,
}

/// Allocates device memory and tracks the two accounting classes (activations, tables).
pub(crate) struct Arena<'o> {
    ops: &'o Ops,
    tables: usize,
    activations: usize,
}

impl<'o> Arena<'o> {
    pub(crate) fn new(ops: &'o Ops) -> Arena<'o> {
        Arena {
            ops,
            tables: 0,
            activations: 0,
        }
    }

    pub(crate) fn alloc(&mut self, bytes: usize, name: &str) -> Result<DeviceBuf, String> {
        self.ops.alloc(bytes).map_err(|reason| {
            format!("mxh3 device forward: {name}: mxh3_ops_alloc({bytes}): {reason}")
        })
    }

    /// A device activation buffer, counted in the `ACT` class.
    pub(crate) fn act(&mut self, bytes: usize, name: &str) -> Result<DeviceBuf, String> {
        let buffer = self.alloc(bytes, name)?;
        self.activations += bytes;
        Ok(buffer)
    }

    pub(crate) fn act_bf16(&mut self, elements: usize, name: &str) -> Result<DeviceBuf, String> {
        self.act(elements * 2, name)
    }

    pub(crate) fn act_f32(&mut self, elements: usize, name: &str) -> Result<DeviceBuf, String> {
        self.act(elements * 4, name)
    }

    /// Upload a host-table byte string, counted in the `TABLES` class.
    pub(crate) fn table_bytes(&mut self, bytes: &[u8], name: &str) -> Result<DeviceBuf, String> {
        let buffer = self.alloc(bytes.len(), name)?;
        self.ops
            .upload(&buffer, bytes)
            .map_err(|reason| format!("mxh3 device forward: {name}: mxh3_ops_upload: {reason}"))?;
        self.tables += bytes.len();
        Ok(buffer)
    }

    pub(crate) fn table_f32(&mut self, values: &[f32], name: &str) -> Result<DeviceBuf, String> {
        let bytes = device_tables::host_f32_bytes(values);
        self.table_bytes(&bytes, name)
    }

    pub(crate) fn table_bf16(&mut self, values: &[f32], name: &str) -> Result<DeviceBuf, String> {
        let bytes = device_tables::host_bf16_bytes(values);
        self.table_bytes(&bytes, name)
    }

    pub(crate) fn table_i64(&mut self, values: &[i64], name: &str) -> Result<DeviceBuf, String> {
        let bytes = device_tables::host_i64_bytes(values);
        self.table_bytes(&bytes, name)
    }

    pub(crate) fn table_i32(&mut self, values: &[i32], name: &str) -> Result<DeviceBuf, String> {
        let bytes = device_tables::host_i32_bytes(values);
        self.table_bytes(&bytes, name)
    }

    /// The `ACT`/`TABLES` accounting line the assembled forward prints.
    pub(crate) fn totals(&self) -> (usize, usize) {
        (self.activations, self.tables)
    }

    pub(crate) fn table_fmha(
        &mut self,
        host: &FmhaHostTables,
        prefix: &str,
    ) -> Result<FmhaTables, String> {
        Ok(FmhaTables {
            cum: self.table_i32(&host.cum, &format!("{prefix}.cum"))?,
            lens: self.table_i32(&host.lens, &format!("{prefix}.lens"))?,
            batch: host.batch,
            max_seq: host.max_seq,
            sum_seq: host.sum_seq,
        })
    }
}

/// The physical-card ordinal a [`DeviceSession`] is open on (P6.2 step 8, contract G1).
///
/// The "true eight cards" contract's D-A judgement requires
/// every rank to be able to print the card it actually opened, and the run to assert the
/// ordinals are distinct. This type carries that value; the distinctness assertion belongs to
/// the launcher, not to this slice.
///
/// The ordinal is NEVER defaulted. [`DeviceOrdinal::resolve`] is the only constructor the
/// production path uses, and it refuses an ordinal the build cannot reach BY NAME rather than
/// substituting 0 -- a session labelled "card 3" that is really on card 0 is the exact
/// falsehood D-A exists to prevent (this lane has already been burned once by a mislabelled
/// device framing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceOrdinal(u32);

impl DeviceOrdinal {
    /// The ordinal as the driver names it (`0` is the first card).
    pub(crate) fn get(self) -> u32 {
        self.0
    }

    /// Check `device` against the reachable range and refuse an unreachable ordinal BY NAME.
    ///
    /// `count` is the driver's own device count ([`Ops::device_count`]), or `None` when this
    /// build cannot enumerate devices at all (the declarations-only backend). `None` passes
    /// the ordinal through UNCHANGED: the refusal is then `Ops::open`'s own named one, which
    /// still carries the requested ordinal, and 0 is never substituted for it.
    pub(crate) fn resolve(device: u32, count: Option<i32>) -> Result<DeviceOrdinal, String> {
        let ordinal = i32::try_from(device).map_err(|_| {
            format!(
                "DeviceSession: device ordinal {device} does not fit the glue's i32 ordinal \
                 (mxh3_ops_open takes an i32); refused by name rather than truncated or \
                 replaced by ordinal 0"
            )
        })?;
        if let Some(count) = count {
            if ordinal >= count {
                return Err(format!(
                    "DeviceSession: device ordinal {device} is unreachable: the driver reports \
                     {count} device(s), so the reachable ordinals are 0..{count}. Refused by \
                     name; a session must never be labelled \"card {device}\" while sitting on \
                     another card (step8 contract D-A)"
                ));
            }
        }
        Ok(DeviceOrdinal(device))
    }
}

/// A session: one device context, the resident weight table, and a borrow of the host weight
/// table the host-built tables are derived from.
///
/// The host borrow exists because the timestep and position
/// tables are built on the HOST with the same functions the host forward uses. Those functions read the
/// host weights, so the session must be able to see them; cloning them instead would duplicate
/// tens of gigabytes at the shipped geometry (the AdaLN projections alone are ~52 GB in f32).
pub struct DeviceSession<'a> {
    ops: Ops,
    weights: DeviceWeights,
    host: &'a DitWeights,
    ordinal: DeviceOrdinal,
}

impl<'a> DeviceSession<'a> {
    /// Open the device session on ordinal 0, upload the weight table ONCE, print the
    /// three-way reconciliation.
    ///
    /// Prints `WEIGHTS bytes=<resident> tensors=<n>`, the `cudaMemGetInfo` free/total before
    /// and after the upload, and the per-tensor `describe()` lines. The device-memory delta is
    /// `free_before - free_after`; it is >= `resident_bytes()`, the difference coming from
    /// cuBLASLt workspace and stream overhead.
    ///
    /// This IS [`DeviceSession::open_on`]`(0, arch, weights)`: ordinal 0 is the historical
    /// default and every caller before P6.2 step 8 G1 keeps it unchanged.
    pub fn open(arch: &DitArch, weights: &'a DitWeights) -> Result<DeviceSession<'a>, String> {
        DeviceSession::open_on(0, arch, weights)
    }

    /// Open the device session on `device` (P6.2 step 8, contract G1).
    ///
    /// [`DeviceSession::open`] is `open_on(0, ...)`. The ordinal is checked against the
    /// driver's device count and an unreachable one is refused BY NAME, never silently
    /// replaced by 0: the step8 contract's D-A judgement needs every rank to print the card it
    /// is actually on. The ordinal the session was opened on is recorded and readable with
    /// [`DeviceSession::ordinal`].
    pub fn open_on(
        device: u32,
        arch: &DitArch,
        weights: &'a DitWeights,
    ) -> Result<DeviceSession<'a>, String> {
        DeviceSession::open_reported(device, Ops::device_count().ok(), arch, weights)
    }

    /// `open_on` with the driver's device count supplied explicitly.
    ///
    /// `None` is the declarations-only backend, which cannot enumerate devices at all
    /// ([`Ops::device_count`] refuses by name there). The count is a parameter rather than a
    /// call inside the guard so the ordinal guard is reachable without a device: the only
    /// sandbox-affordable geometries are also the ones the FMHA domain guard refuses, so no
    /// test on a CUDA-free host could otherwise exercise the guard through `open_on`.
    fn open_reported(
        device: u32,
        count: Option<i32>,
        arch: &DitArch,
        weights: &'a DitWeights,
    ) -> Result<DeviceSession<'a>, String> {
        // The DOMAIN check comes first, before a single byte is transferred. The device
        // attention path IS the vendored FMHA closure, a table of prebuilt cubins for a fixed
        // set of head dimensions (the P6.0 decision's coverage table).
        // Discovering that from inside the first attention call would mean uploading the whole
        // weight table -- about 66 GB at shipped scale -- only to fail. Note this is a
        // NECESSARY condition and deliberately not a claim that the configuration IS
        // supported: only the device can answer that, which is why the design puts a
        // real-machine gate behind it.
        if !device_tables::closure_supports_head_dim(arch.attention_head_dim) {
            return Err(format!(
                "DeviceSession::open: the device attention path is the vendored FMHA closure, \
                 whose kSM_100 cubin table covers head_dim {:?}; this arch has \
                 attention_head_dim={} (the reduced geometry's 16 cannot run it at all). \
                 Refused before the weight upload rather than from inside the first attention \
                 call.",
                device_tables::CLOSURE_HEAD_DIMS,
                arch.attention_head_dim
            ));
        }
        let ordinal = DeviceOrdinal::resolve(device, count)?;
        let ops = Ops::open(ordinal.get() as i32).map_err(|reason| {
            format!(
                "DeviceSession::open: mxh3_ops_open({}): {reason}",
                ordinal.get()
            )
        })?;
        let (free_before, total_before) = ops.mem_info().map_err(|reason| {
            format!("DeviceSession::open: mxh3_ops_mem_info (before): {reason}")
        })?;
        let device_weights = DeviceWeights::upload(&ops, arch, weights)?;
        let (free_after, total_after) = ops.mem_info().map_err(|reason| {
            format!("DeviceSession::open: mxh3_ops_mem_info (after): {reason}")
        })?;
        let resident = device_weights.resident_bytes();
        println!(
            "WEIGHTS bytes={resident} tensors={}",
            device_weights.tensor_count()
        );
        println!(
            "CUDA mem: before free={free_before} total={total_before} | after free={free_after} \
             total={total_after} | used_delta={} | resident_bytes={resident}",
            free_before.saturating_sub(free_after)
        );
        println!("{}", device_weights.describe());
        println!("DEVICE ordinal={}", ordinal.get());
        Ok(DeviceSession {
            ops,
            weights: device_weights,
            host: weights,
            ordinal,
        })
    }

    /// The ordinal this session actually opened, for the step8 contract's per-rank D-A print.
    ///
    /// The value is the resolved ordinal the session opened with, never an inference from the
    /// call site: a rank can print this and a run can assert the set is distinct.
    pub fn ordinal(&self) -> u32 {
        self.ordinal.get()
    }

    /// The device context, for the sibling device-SP forward (step 4d).
    pub(crate) fn ops(&self) -> &Ops {
        &self.ops
    }

    /// The resident weight table, for the sibling device-SP forward (step 4d).
    pub(crate) fn device_weights(&self) -> &DeviceWeights {
        &self.weights
    }

    /// The HOST weight table the session borrows, for the sibling device-SP forward (step 4d).
    pub(crate) fn host_weights(&self) -> &'a DitWeights {
        self.host
    }
}

/// The assembled device forward.
impl DeviceSession<'_> {
    /// Run the whole device forward. Same inputs and outputs as
    /// [`crate::dit::forward::forward`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        arch: &DitArch,
        inputs: &DitInputs<'_>,
        stream: dtype::StreamDtype,
        mutation: DitForwardMutation,
    ) -> Result<DitForwardOutput, String> {
        // The device path is the bf16 production stream. The fp32 parity
        // arm is the host-side reference and is refused by name.
        if stream != dtype::StreamDtype::BF16 {
            return Err(
                "mxh3 device forward: the device path implements the bf16 production stream \
                 only; dtype::StreamDtype::FP32 is the host-side reference arm (DESIGN sections \
                 2 and 8.2) and is refused rather than silently run as bf16"
                    .to_string(),
            );
        }
        let ops = &self.ops;
        let weights = &self.weights;
        let host = self.host;
        let rows = inputs.inverse_indices.len();
        if rows == 0 {
            return Err("mxh3 device forward: the packed stream is empty".to_string());
        }
        let hidden = arch.hidden_size as usize;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        let inner = arch.inner() as usize;
        let text_dim = arch.text_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let m = inputs.unique_timesteps.len();
        let num_text = inputs.text_pos.len();
        let num_img = inputs.img_pos.len();
        let num_audio = inputs.audio_pos.len();
        let k_video = inputs.infer_out_pos.len();
        let k_audio = inputs.audio_pos.len();

        // Shape preconditions, named. The host forward asserts; the device path returns Err.
        if inputs.x.len() < rows * video_width {
            return Err(format!(
                "mxh3 device forward: input.x holds {} values, need {} for {rows} rows of {video_width}",
                inputs.x.len(),
                rows * video_width
            ));
        }
        if inputs.audio_x.len() < rows * audio_width {
            return Err(format!(
                "mxh3 device forward: input.audio_x holds {} values, need {} for {rows} rows of {audio_width}",
                inputs.audio_x.len(),
                rows * audio_width
            ));
        }
        if inputs.prompt_embeds.len() != num_text * text_dim {
            return Err(format!(
                "mxh3 device forward: prompt_embeds holds {} values, need num_text * text_dim = {}",
                inputs.prompt_embeds.len(),
                num_text * text_dim
            ));
        }
        if inputs.img_position_ids.len() < rows * 3 {
            return Err(format!(
                "mxh3 device forward: img_position_ids holds {} values, need {}",
                inputs.img_position_ids.len(),
                rows * 3
            ));
        }
        if inputs.token_tags.len() < rows {
            return Err(format!(
                "mxh3 device forward: token_tags holds {} entries, need {rows}",
                inputs.token_tags.len()
            ));
        }
        if inputs.update_mask.len() < k_video {
            return Err(format!(
                "mxh3 device forward: update_mask holds {} entries, need {k_video}",
                inputs.update_mask.len()
            ));
        }
        if let Some(mask) = inputs.audio_update_mask {
            if mask.len() < k_audio {
                return Err(format!(
                    "mxh3 device forward: audio_update_mask holds {} entries, need {k_audio}",
                    mask.len()
                ));
            }
        }
        // The device op surface rejects a non-positive row count, so an empty modality or an
        // empty selection is a named precondition here rather than a confusing op refusal.
        if m == 0 || num_text == 0 || num_img == 0 || num_audio == 0 || k_video == 0 {
            return Err(format!(
                "mxh3 device forward: the device ops need a positive row count, got m={m} \
                 num_text={num_text} num_img={num_img} num_audio={num_audio} k_video={k_video}"
            ));
        }

        // ---- Host-built tables. Reuse the host functions. ----
        let positions_f64: Vec<f64> = inputs.img_position_ids[..rows * 3]
            .iter()
            .map(|value| *value as f64)
            .collect();
        let freqs = rope::rope_freqs(&positions_f64, rows, &host.inv_freq);
        // SEAM 2: the device op takes a cos/sin CACHE, not the host angle table.
        let (cos_host, sin_host) = device_tables::rope_cos_sin_tables(&freqs);
        let combined_host = adaln::combined_indices(
            inputs.inverse_indices,
            inputs.token_tags,
            ADALN_MODALITY_NUM,
        );
        let m_i64 = m as i64;
        checked_modulation_indices(&combined_host, m_i64 * ADALN_MODALITY_NUM)
            .map_err(|reason| format!("mxh3 device forward: combined table: {reason}"))?;
        checked_modulation_indices(inputs.inverse_indices, m_i64).map_err(|reason| {
            format!("mxh3 device forward: final-layer inverse_indices: {reason}")
        })?;
        // SEAM 8: the INVERSE of the host scatter, and the padding-row keep mask.
        let scatter = device_tables::scatter_gather_tables(
            inputs.text_pos,
            inputs.img_pos,
            inputs.audio_pos,
            rows,
        )?;
        checked_row_indices(&scatter.perm, scatter.source_rows)
            .map_err(|reason| format!("mxh3 device forward: scatter perm: {reason}"))?;
        checked_row_indices(inputs.img_pos, rows as i64)
            .map_err(|reason| format!("mxh3 device forward: img_pos: {reason}"))?;
        checked_row_indices(inputs.infer_out_pos, rows as i64)
            .map_err(|reason| format!("mxh3 device forward: infer_out_pos: {reason}"))?;
        checked_row_indices(inputs.audio_pos, rows as i64)
            .map_err(|reason| format!("mxh3 device forward: audio_pos: {reason}"))?;
        let main_fmha_host = device_tables::fmha_tables(inputs.cu_seqlens, rows, "cu_seqlens")?;
        let refiner_fmha_host =
            device_tables::fmha_tables(inputs.refiner_cu_seqlens, num_text, "refiner_cu_seqlens")?;
        let t_emb = adaln::sinusoidal_time_embed(
            arch,
            inputs.unique_timesteps,
            &host.time_proj_in.weight,
            host.time_proj_in.bias.as_deref().ok_or_else(|| {
                "mxh3 device forward: time_embedder.proj_in has no bias".to_string()
            })?,
            &host.time_proj_out.weight,
            host.time_proj_out.bias.as_deref().ok_or_else(|| {
                "mxh3 device forward: time_embedder.proj_out has no bias".to_string()
            })?,
        );

        // ---- Upload every table once. Nothing below downloads a table. ----
        let mut arena = Arena::new(ops);
        let x_full = arena.table_f32(&inputs.x[..rows * video_width], "table.input.x")?;
        let audio_x_full =
            arena.table_f32(&inputs.audio_x[..rows * audio_width], "table.input.audio_x")?;
        let prompt_full = arena.table_f32(inputs.prompt_embeds, "table.input.prompt_embeds")?;
        let cos_table = arena.table_f32(&cos_host, "table.rope.cos")?;
        let sin_table = arena.table_f32(&sin_host, "table.rope.sin")?;
        let combined_table = arena.table_i64(&combined_host, "table.combined")?;
        let inverse_table = arena.table_i64(inputs.inverse_indices, "table.inverse_indices")?;
        let perm_table = arena.table_i64(&scatter.perm, "table.scatter.perm")?;
        let keep_table = arena.table_i64(&scatter.keep, "table.scatter.keep")?;
        let img_pos_table = arena.table_i64(inputs.img_pos, "table.img_pos")?;
        let audio_pos_table = arena.table_i64(inputs.audio_pos, "table.audio_pos")?;
        let infer_pos_table = arena.table_i64(inputs.infer_out_pos, "table.infer_out_pos")?;
        let update_mask_table =
            arena.table_i64(&inputs.update_mask[..k_video], "table.update_mask")?;
        let audio_mask_table = match inputs.audio_update_mask {
            Some(mask) => Some(arena.table_i64(&mask[..k_audio], "table.audio_update_mask")?),
            None => None,
        };
        let main_fmha = arena.table_fmha(&main_fmha_host, "table.main_fmha")?;
        let refiner_fmha = arena.table_fmha(&refiner_fmha_host, "table.refiner_fmha")?;

        let mut block_tables = Vec::with_capacity(host.blocks.len());
        for (index, host_layer) in host.blocks.iter().enumerate() {
            block_tables.push(build_block_tables(
                &mut arena,
                arch,
                &t_emb,
                m,
                host_layer,
                &format!("table.block{index}"),
                stream,
            )?);
        }
        let final_tables =
            build_final_tables(&mut arena, arch, &t_emb, m, &host.final_adaln, stream)?;

        // ---- Activations, allocated once. ----
        let scratch = Scratch {
            hidden: arena.act_bf16(rows * hidden, "act.hidden")?,
            normed: arena.act_bf16(rows * hidden, "act.normed")?,
            sublayer: arena.act_bf16(rows * hidden, "act.sublayer")?,
            mlp_fused: arena.act_bf16(rows * 2 * ffn, "act.mlp_fused")?,
            mlp_act: arena.act_bf16(rows * ffn, "act.mlp_act")?,
            attn_packed: arena.act_bf16(rows * 3 * inner, "act.attn_packed")?,
            attn_o: arena.act_bf16(rows * inner, "act.attn_o")?,
            scatter_src: arena
                .act_bf16(scatter.source_rows as usize * hidden, "act.scatter_src")?,
        };
        let islands = Islands {
            video_gather: arena.act_f32(num_img * video_width, "act.video_gather")?,
            video_embed: arena.act_f32(num_img * hidden, "act.video_embed")?,
            audio_gather: arena.act_f32(num_audio * audio_width, "act.audio_gather")?,
            audio_embed: arena.act_f32(num_audio * hidden, "act.audio_embed")?,
            final_f32: arena.act_f32(rows * hidden, "act.final_f32")?,
            video_all: arena.act_f32(rows * video_width, "act.video_all")?,
            audio_all: arena.act_f32(rows * audio_width, "act.audio_all")?,
            video_sel: arena.act_f32(k_video * video_width, "act.video_sel")?,
            audio_sel: arena.act_f32(k_audio * audio_width, "act.audio_sel")?,
            prompt_bf16: arena.act_bf16(num_text * text_dim, "act.prompt_bf16")?,
        };

        // ---- Packed prefix: patch projections, condition_proj, refiner, three-way scatter. ----
        let text_bytes = num_text * hidden * 2;
        let video_bytes = num_img * hidden * 2;
        let audio_bytes = num_audio * hidden * 2;
        let text_view = scratch
            .scatter_src
            .view(0, text_bytes)
            .map_err(|reason| format!("mxh3 device forward: scatter text view: {reason}"))?;
        let video_view = scratch
            .scatter_src
            .view(text_bytes, video_bytes)
            .map_err(|reason| format!("mxh3 device forward: scatter video view: {reason}"))?;
        let audio_view = scratch
            .scatter_src
            .view(text_bytes + video_bytes, audio_bytes)
            .map_err(|reason| format!("mxh3 device forward: scatter audio view: {reason}"))?;

        // `stream.apply(prompt)` then `condition_proj` (host `packed_stage`), bf16.
        ops.cast_f32_bf16(
            &islands.prompt_bf16,
            &prompt_full,
            (num_text * text_dim) as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: cast prompt_embeds to bf16: {reason}"))?;
        ops.gemm_bf16(
            &islands.prompt_bf16,
            &weights.condition_proj_weight_bf16,
            &text_view,
            num_text as i64,
            text_dim as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: condition_proj gemm: {reason}"))?;
        ops.add_row_broadcast_bf16(
            &text_view,
            &text_view,
            &weights.condition_proj_bias_bf16,
            num_text as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: condition_proj bias: {reason}"))?;

        // The refiner runs BEFORE the block stack unless the mutation moves it behind.
        if mutation != DitForwardMutation::RefinerAfterBlocks {
            refiner_stack(
                ops,
                arch,
                weights,
                &text_view,
                num_text,
                &scratch,
                &refiner_fmha,
            )?;
        }

        // The two patch projections are fp32 ISLANDS: gemm_f32, f32 bias, then ONE
        // `cast_f32_bf16` per stream at its own scatter (contract C4). Their weights are never
        // rounded on upload, so this is the only place their values meet the bf16 stream.
        ops.row_gather_f32(
            &islands.video_gather,
            &x_full,
            &img_pos_table,
            num_img as i64,
            video_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video patch row_gather: {reason}"))?;
        ops.gemm_f32(
            &islands.video_gather,
            &weights.video_patch_proj_weight_f32,
            &islands.video_embed,
            num_img as i64,
            video_width as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video_patch_proj gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &islands.video_embed,
            &islands.video_embed,
            &weights.video_patch_proj_bias_f32,
            num_img as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video_patch_proj bias: {reason}"))?;
        ops.cast_f32_bf16(&video_view, &islands.video_embed, (num_img * hidden) as i64)
            .map_err(|reason| {
                format!("mxh3 device forward: video island cast to bf16: {reason}")
            })?;

        ops.row_gather_f32(
            &islands.audio_gather,
            &audio_x_full,
            &audio_pos_table,
            num_audio as i64,
            audio_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio patch row_gather: {reason}"))?;
        ops.gemm_f32(
            &islands.audio_gather,
            &weights.audio_patch_proj_weight_f32,
            &islands.audio_embed,
            num_audio as i64,
            audio_width as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio_patch_proj gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &islands.audio_embed,
            &islands.audio_embed,
            &weights.audio_patch_proj_bias_f32,
            num_audio as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio_patch_proj bias: {reason}"))?;
        ops.cast_f32_bf16(
            &audio_view,
            &islands.audio_embed,
            (num_audio * hidden) as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio island cast to bf16: {reason}"))?;

        // SEAM 8: gather FIRST (it writes every row), mask zero SECOND (it zeroes the padding
        // rows the gather just filled). Reversing the order lets `perm` name a padding row's
        // source and the mask would be overwritten -- a silent wrong value, not an error.
        ops.row_gather_bf16(
            &scratch.hidden,
            &scratch.scatter_src,
            &perm_table,
            rows as i64,
            hidden as i64,
            scatter.source_rows,
        )
        .map_err(|reason| format!("mxh3 device forward: three-way scatter row_gather: {reason}"))?;
        ops.row_mask_zero_bf16(&scratch.hidden, &keep_table, rows as i64, hidden as i64)
            .map_err(|reason| {
                format!("mxh3 device forward: three-way scatter mask zero: {reason}")
            })?;

        // ---- Block stack. ----
        for (index, layer) in weights.blocks.iter().enumerate() {
            block(
                ops,
                arch,
                layer,
                &block_tables[index],
                &combined_table,
                &scratch,
                &main_fmha,
                &cos_table,
                &sin_table,
                rows,
                m_i64 * ADALN_MODALITY_NUM,
                &format!("block {index}"),
            )?;
        }

        // The mutated wiring: the refiner consumes the post-block stream's text rows.
        if mutation == DitForwardMutation::RefinerAfterBlocks {
            let running = scratch.hidden.view(0, text_bytes).map_err(|reason| {
                format!("mxh3 device forward: post-block refiner view: {reason}")
            })?;
            refiner_stack(
                ops,
                arch,
                weights,
                &running,
                num_text,
                &scratch,
                &refiner_fmha,
            )?;
        }

        // ---- Final layer: row-local half, two fp32 island heads, selection + mask zero. ----
        ops.rms_norm_bf16(
            &scratch.normed,
            &scratch.hidden,
            &weights.final_norm_bf16,
            rows as i64,
            hidden as i64,
            arch.final_norm_eps,
            true,
        )
        .map_err(|reason| format!("mxh3 device forward: final RMSNorm: {reason}"))?;
        // SEAM 1: host takes (shift, scale); the device op takes (scale, shift).
        ops.modulate_scale_shift_bf16(
            &scratch.normed,
            &final_tables.scale,
            &final_tables.shift,
            &inverse_table,
            rows as i64,
            hidden as i64,
            m_i64,
        )
        .map_err(|reason| format!("mxh3 device forward: final modulate_scale_shift: {reason}"))?;
        // The two output heads are fp32 islands: widen the bf16 stream once, then gemm_f32.
        ops.cast_bf16_f32(&islands.final_f32, &scratch.normed, (rows * hidden) as i64)
            .map_err(|reason| format!("mxh3 device forward: final cast bf16->f32: {reason}"))?;
        ops.gemm_f32(
            &islands.final_f32,
            &weights.video_out_weight_f32,
            &islands.video_all,
            rows as i64,
            hidden as i64,
            video_width as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video_out gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &islands.video_all,
            &islands.video_all,
            &weights.video_out_bias_f32,
            rows as i64,
            video_width as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video_out bias: {reason}"))?;
        ops.gemm_f32(
            &islands.final_f32,
            &weights.audio_out_weight_f32,
            &islands.audio_all,
            rows as i64,
            hidden as i64,
            audio_width as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio_out gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &islands.audio_all,
            &islands.audio_all,
            &weights.audio_out_bias_f32,
            rows as i64,
            audio_width as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio_out bias: {reason}"))?;

        ops.row_gather_f32(
            &islands.video_sel,
            &islands.video_all,
            &infer_pos_table,
            k_video as i64,
            video_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: video selection row_gather: {reason}"))?;
        ops.row_gather_f32(
            &islands.audio_sel,
            &islands.audio_all,
            &audio_pos_table,
            k_audio as i64,
            audio_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device forward: audio selection row_gather: {reason}"))?;
        if mutation != DitForwardMutation::SkipFinalMaskZero {
            ops.row_mask_zero_f32(
                &islands.video_sel,
                &update_mask_table,
                k_video as i64,
                video_width as i64,
            )
            .map_err(|reason| format!("mxh3 device forward: video mask zero: {reason}"))?;
            if let Some(mask) = &audio_mask_table {
                ops.row_mask_zero_f32(&islands.audio_sel, mask, k_audio as i64, audio_width as i64)
                    .map_err(|reason| format!("mxh3 device forward: audio mask zero: {reason}"))?;
            }
        }

        // ---- Download (the only sync point). ----
        let mut video_bytes_host = vec![0u8; k_video * video_width * 4];
        let mut audio_bytes_host = vec![0u8; k_audio * audio_width * 4];
        ops.download(&mut video_bytes_host, &islands.video_sel)
            .map_err(|reason| format!("mxh3 device forward: download video: {reason}"))?;
        ops.download(&mut audio_bytes_host, &islands.audio_sel)
            .map_err(|reason| format!("mxh3 device forward: download audio: {reason}"))?;
        ops.sync()
            .map_err(|reason| format!("mxh3 device forward: mxh3_ops_sync: {reason}"))?;
        println!(
            "ACT bytes={} tables_bytes={}",
            arena.activations, arena.tables
        );
        Ok(DitForwardOutput {
            video: device_tables::bytes_to_f32(&video_bytes_host),
            audio: device_tables::bytes_to_f32(&audio_bytes_host),
        })
    }
}

/// Open + run + close, the independent gate binary's entry point.
///
/// ONE SHOT ONLY. This opens a [`DeviceSession`] and therefore uploads the WHOLE weight table
/// every time it is called -- about 66 GB at the shipped geometry (the P6.1 device
/// budget). A denoise loop that called this once per step would re-transfer that 66 GB per step and
/// silently throw away the point of resident weights (the table's lifetime is
/// the PROCESS). Anything that runs the device forward more than once must hold a
/// [`DeviceSession`] across the calls instead; that is what the type is for, and it is why
/// the design assigns the pipeline-level wiring (and the session's lifetime across
/// the denoise loop) to the next slice rather than to this one.
pub fn forward_device(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
) -> Result<DitForwardOutput, String> {
    let session = DeviceSession::open(arch, weights)?;
    session.forward(arch, inputs, stream, mutation)
}

/// Build one block's six AdaLN chunks from the HOST weights.
///
/// This mirrors `DitAdaln::project`'s body (SiLU-activated projection, then the stream cast)
/// using the same host `adaln::adaln_project` the host forward calls, so the two tables are
/// identical by construction. It is a copy of that two-line body rather than a call into the
/// private method, which keeps `dit/forward.rs`'s diff additions-only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_block_tables(
    arena: &mut Arena<'_>,
    arch: &DitArch,
    t_emb: &[f32],
    m: usize,
    host_layer: &DitBlock,
    prefix: &str,
    stream: dtype::StreamDtype,
) -> Result<BlockTables, String> {
    let bias = host_layer.adaln.linear.bias.as_deref().ok_or_else(|| {
        format!("mxh3 device forward: {prefix}: the AdaLN projection has no bias")
    })?;
    let mut projected = adaln::adaln_project(
        t_emb,
        m as i64,
        arch.time_embed_dim,
        &host_layer.adaln.linear.weight,
        arch.adaln_out_features(),
        bias,
        true,
    );
    stream.apply(&mut projected);
    let chunk = |index: i64| {
        adaln::adaln_chunk(
            &projected,
            m as i64,
            ADALN_MODALITY_NUM,
            arch.hidden_size,
            6,
            index,
        )
    };
    Ok(BlockTables {
        shift_msa: arena.table_bf16(&chunk(0), &format!("{prefix}.shift_msa"))?,
        scale_msa: arena.table_bf16(&chunk(1), &format!("{prefix}.scale_msa"))?,
        gate_msa: arena.table_bf16(&chunk(2), &format!("{prefix}.gate_msa"))?,
        shift_mlp: arena.table_bf16(&chunk(3), &format!("{prefix}.shift_mlp"))?,
        scale_mlp: arena.table_bf16(&chunk(4), &format!("{prefix}.scale_mlp"))?,
        gate_mlp: arena.table_bf16(&chunk(5), &format!("{prefix}.gate_mlp"))?,
    })
}

/// Build the final layer's two AdaLN chunks from the HOST weights.
pub(crate) fn build_final_tables(
    arena: &mut Arena<'_>,
    arch: &DitArch,
    t_emb: &[f32],
    m: usize,
    host_adaln: &DitAdaln,
    stream: dtype::StreamDtype,
) -> Result<FinalTables, String> {
    let bias = host_adaln
        .linear
        .bias
        .as_deref()
        .ok_or_else(|| "mxh3 device forward: final_layer.adaln_proj has no bias".to_string())?;
    let mut projected = adaln::adaln_project(
        t_emb,
        m as i64,
        arch.time_embed_dim,
        &host_adaln.linear.weight,
        arch.final_adaln_out_features(),
        bias,
        true,
    );
    stream.apply(&mut projected);
    let shift = adaln::adaln_chunk(&projected, m as i64, 1, arch.hidden_size, 2, 0);
    let scale = adaln::adaln_chunk(&projected, m as i64, 1, arch.hidden_size, 2, 1);
    Ok(FinalTables {
        shift: arena.table_bf16(&shift, "table.final.shift")?,
        scale: arena.table_bf16(&scale, "table.final.scale")?,
    })
}

/// One packed attention call, on the device.
///
/// The fused qkv GEMM writes `[rows, 3*inner]` row-major, so row `r` holds `[q | k | v]`
/// contiguously and head `h` of q sits at `r*3*inner + h*head_dim`. That is the closure's
/// PackedQkv layout (`src_head = c % heads`) but NOT a contiguous range per section, so q and
/// k are normalized and rotated IN PLACE through the STRIDED variants,
/// addressed by the `(head_stride, row_stride)` pair from
/// [`device_tables::packed_qkv_view`]. Step 6j's defect was taking contiguous thirds here; a
/// contiguous view of the packed buffer covers only the first `rows/3` packed rows.
#[allow(clippy::too_many_arguments)]
fn attention(
    ops: &Ops,
    arch: &DitArch,
    weights: &DeviceAttention,
    input: &dyn DeviceSlice,
    rows: usize,
    rope: Option<(&DeviceBuf, &DeviceBuf)>,
    fmha: &FmhaTables,
    scratch: &Scratch,
    out: &DeviceBuf,
    what: &str,
) -> Result<(), String> {
    let hidden = arch.hidden_size as usize;
    let inner = arch.inner() as usize;
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let rot_dim = arch.rope_rot_dim() as usize;
    let rows_i = rows as i64;
    ops.gemm_bf16(
        input,
        &weights.qkv_weight_bf16,
        &scratch.attn_packed,
        rows_i,
        hidden as i64,
        (3 * inner) as i64,
    )
    .map_err(|reason| format!("{what}: qkv_proj gemm_bf16: {reason}"))?;
    // SEAM 11.13: the addressing is the single source `packed_qkv_view` (pinned by its unit
    // test); q's section base is 0 so the whole packed buffer is the q view, while k's view
    // starts at its section base `inner` elements in. The operator takes no `base` parameter:
    // the view supplies it.
    let q = device_tables::packed_qkv_view(
        heads as i64,
        head_dim as i64,
        device_tables::PackedQkvSection::Q,
    )
    .map_err(|reason| format!("{what}: q packed qkv view: {reason}"))?;
    let k = device_tables::packed_qkv_view(
        heads as i64,
        head_dim as i64,
        device_tables::PackedQkvSection::K,
    )
    .map_err(|reason| format!("{what}: k packed qkv view: {reason}"))?;
    let q_view = &scratch.attn_packed;
    let k_offset_bytes = k.base as usize * 2;
    let k_view = scratch
        .attn_packed
        .view(k_offset_bytes, scratch.attn_packed.bytes() - k_offset_bytes)
        .map_err(|reason| format!("{what}: qkv k view: {reason}"))?;
    match rope {
        Some((cos, sin)) => {
            // SEAM 4: `per_head_norm_*` takes `rows` (the strided kernel groups `heads`
            // head-rows per packed row internally).
            // SEAM 11.13: norm and RoPE are IN PLACE on the packed buffer. The norm kernel
            // owns one head-row at a time and the rope kernel reads both halves of each pair
            // before writing either, so `out == x` is exact.
            // SEAM 11: `fp64_accum = true` matches the host's fp64 variance.
            ops.per_head_norm_strided_bf16(
                q_view,
                q_view,
                &weights.q_norm_bf16,
                rows_i,
                heads as i64,
                head_dim as i64,
                q.head_stride,
                q.row_stride,
                arch.qk_norm_eps,
                true,
            )
            .map_err(|reason| format!("{what}: q per_head_norm_strided_bf16: {reason}"))?;
            ops.per_head_norm_strided_bf16(
                &k_view,
                &k_view,
                &weights.k_norm_bf16,
                rows_i,
                heads as i64,
                head_dim as i64,
                k.head_stride,
                k.row_stride,
                arch.qk_norm_eps,
                true,
            )
            .map_err(|reason| format!("{what}: k per_head_norm_strided_bf16: {reason}"))?;
            ops.rope_strided_bf16(
                q_view,
                q_view,
                cos,
                sin,
                rows_i,
                heads as i64,
                head_dim as i64,
                rot_dim as i64,
                q.head_stride,
                q.row_stride,
            )
            .map_err(|reason| format!("{what}: q rope_strided_bf16: {reason}"))?;
            ops.rope_strided_bf16(
                &k_view,
                &k_view,
                cos,
                sin,
                rows_i,
                heads as i64,
                head_dim as i64,
                rot_dim as i64,
                k.head_stride,
                k.row_stride,
            )
            .map_err(|reason| format!("{what}: k rope_strided_bf16: {reason}"))?;
        }
        None => {
            // The refiner has no RoPE. The norm is still in place on the packed buffer.
            ops.per_head_norm_strided_bf16(
                q_view,
                q_view,
                &weights.q_norm_bf16,
                rows_i,
                heads as i64,
                head_dim as i64,
                q.head_stride,
                q.row_stride,
                arch.qk_norm_eps,
                true,
            )
            .map_err(|reason| {
                format!("{what}: q per_head_norm_strided_bf16 (in place): {reason}")
            })?;
            ops.per_head_norm_strided_bf16(
                &k_view,
                &k_view,
                &weights.k_norm_bf16,
                rows_i,
                heads as i64,
                head_dim as i64,
                k.head_stride,
                k.row_stride,
                arch.qk_norm_eps,
                true,
            )
            .map_err(|reason| {
                format!("{what}: k per_head_norm_strided_bf16 (in place): {reason}")
            })?;
        }
    }
    ops.attention_packed_bf16(
        &scratch.attn_packed,
        &scratch.attn_o,
        &fmha.cum,
        &fmha.cum,
        &fmha.lens,
        fmha.batch,
        heads as i32,
        heads as i32,
        head_dim as i32,
        head_dim as i32,
        fmha.max_seq,
        fmha.max_seq,
        fmha.sum_seq,
        fmha.sum_seq,
        // SEAM 5: the closure's `scale_q` is a DIVISOR multiplier; plain attention is 1.0.
        1.0,
        FmhaMask::Dense,
    )
    .map_err(|reason| format!("{what}: attention_packed_bf16: {reason}"))?;
    ops.gemm_bf16(
        &scratch.attn_o,
        &weights.out_proj_weight_bf16,
        out,
        rows_i,
        inner as i64,
        hidden as i64,
    )
    .map_err(|reason| format!("{what}: out_proj gemm_bf16: {reason}"))?;
    Ok(())
}

/// `fc1 -> silu(gate) * up -> fc2` (SEAM 6: gate is the first half, up the second).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mlp(
    ops: &Ops,
    arch: &DitArch,
    weights: &DeviceMlp,
    input: &dyn DeviceSlice,
    rows: usize,
    scratch: &Scratch,
    out: &DeviceBuf,
    what: &str,
) -> Result<(), String> {
    let hidden = arch.hidden_size as usize;
    let ffn = arch.ffn_hidden_size as usize;
    let rows_i = rows as i64;
    ops.gemm_bf16(
        input,
        &weights.fc1_weight_bf16,
        &scratch.mlp_fused,
        rows_i,
        hidden as i64,
        (2 * ffn) as i64,
    )
    .map_err(|reason| format!("{what}: mlp fc1 gemm_bf16: {reason}"))?;
    ops.silu_and_mul_bf16(&scratch.mlp_act, &scratch.mlp_fused, rows_i, ffn as i64)
        .map_err(|reason| format!("{what}: silu_and_mul_bf16: {reason}"))?;
    ops.gemm_bf16(
        &scratch.mlp_act,
        &weights.fc2_weight_bf16,
        out,
        rows_i,
        ffn as i64,
        hidden as i64,
    )
    .map_err(|reason| format!("{what}: mlp fc2 gemm_bf16: {reason}"))?;
    Ok(())
}

/// The token refiner stack on the device: no AdaLN, no RoPE, its OWN `cu_seqlens`.
///
/// `running` is the refiner's stream buffer. Before the block stack it is the text rows of
/// the scatter source; for [`DitForwardMutation::RefinerAfterBlocks`] it is a `DeviceView` of
/// the post-block stream's `[..num_text * hidden]` rows, so the mutation reuses this code
/// instead of a second copy of it.
pub(crate) fn refiner_stack(
    ops: &Ops,
    arch: &DitArch,
    weights: &DeviceWeights,
    running: &dyn DeviceSlice,
    rows: usize,
    scratch: &Scratch,
    fmha: &FmhaTables,
) -> Result<(), String> {
    let hidden = arch.hidden_size as usize;
    let rows_i = rows as i64;
    let hidden_i = hidden as i64;
    for (index, layer) in weights.refiner.iter().enumerate() {
        let what = format!("refiner block {index}");
        ops.rms_norm_bf16(
            &scratch.normed,
            running,
            &layer.norm1_bf16,
            rows_i,
            hidden_i,
            arch.norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: norm1 rms_norm_bf16: {reason}"))?;
        attention(
            ops,
            arch,
            &layer.attn,
            &scratch.normed,
            rows,
            None,
            fmha,
            scratch,
            &scratch.sublayer,
            &what,
        )?;
        ops.add_bf16(running, running, &scratch.sublayer, (rows * hidden) as i64)
            .map_err(|reason| format!("{what}: attention residual add_bf16: {reason}"))?;
        ops.rms_norm_bf16(
            &scratch.normed,
            running,
            &layer.norm2_bf16,
            rows_i,
            hidden_i,
            arch.norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: norm2 rms_norm_bf16: {reason}"))?;
        mlp(
            ops,
            arch,
            &layer.mlp,
            &scratch.normed,
            rows,
            scratch,
            &scratch.sublayer,
            &what,
        )?;
        ops.add_bf16(running, running, &scratch.sublayer, (rows * hidden) as i64)
            .map_err(|reason| format!("{what}: mlp residual add_bf16: {reason}"))?;
    }
    ops.rms_norm_bf16(
        running,
        running,
        &weights.refiner_final_norm_bf16,
        rows_i,
        hidden_i,
        arch.final_norm_eps,
        true,
    )
    .map_err(|reason| format!("refiner final rms_norm_bf16: {reason}"))?;
    Ok(())
}

/// One DiT block (SEAM 1 and SEAM 7: the modulation argument orders).
#[allow(clippy::too_many_arguments)]
fn block(
    ops: &Ops,
    arch: &DitArch,
    weights: &DeviceBlock,
    tables: &BlockTables,
    combined: &dyn DeviceSlice,
    scratch: &Scratch,
    fmha: &FmhaTables,
    cos: &DeviceBuf,
    sin: &DeviceBuf,
    rows: usize,
    table_rows: i64,
    what: &str,
) -> Result<(), String> {
    let hidden = arch.hidden_size as usize;
    let rows_i = rows as i64;
    let width = hidden as i64;
    ops.rms_norm_bf16(
        &scratch.normed,
        &scratch.hidden,
        &weights.norm1_bf16,
        rows_i,
        width,
        arch.norm_eps,
        true,
    )
    .map_err(|reason| format!("{what}: norm1 rms_norm_bf16: {reason}"))?;
    // SEAM 1: host `chunk(0)` is SHIFT and `chunk(1)` is SCALE; the device op takes
    // `(scale, shift)`. Passing `(chunk(0), chunk(1))` here would swap them silently.
    ops.modulate_scale_shift_bf16(
        &scratch.normed,
        &tables.scale_msa,
        &tables.shift_msa,
        combined,
        rows_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: msa modulate_scale_shift_bf16: {reason}"))?;
    attention(
        ops,
        arch,
        &weights.attn,
        &scratch.normed,
        rows,
        Some((cos, sin)),
        fmha,
        scratch,
        &scratch.sublayer,
        what,
    )?;
    // SEAM 7: same semantics, each side's own argument order (residual, gate, other).
    ops.modulate_gate_bf16(
        &scratch.hidden,
        &tables.gate_msa,
        &scratch.sublayer,
        combined,
        rows_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: msa modulate_gate_bf16: {reason}"))?;
    ops.rms_norm_bf16(
        &scratch.normed,
        &scratch.hidden,
        &weights.norm2_bf16,
        rows_i,
        width,
        arch.norm_eps,
        true,
    )
    .map_err(|reason| format!("{what}: norm2 rms_norm_bf16: {reason}"))?;
    ops.modulate_scale_shift_bf16(
        &scratch.normed,
        &tables.scale_mlp,
        &tables.shift_mlp,
        combined,
        rows_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: mlp modulate_scale_shift_bf16: {reason}"))?;
    mlp(
        ops,
        arch,
        &weights.mlp,
        &scratch.normed,
        rows,
        scratch,
        &scratch.sublayer,
        what,
    )?;
    ops.modulate_gate_bf16(
        &scratch.hidden,
        &tables.gate_mlp,
        &scratch.sublayer,
        combined,
        rows_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: mlp modulate_gate_bf16: {reason}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::forward::DitWeights;

    /// The domain guard has to fire BEFORE the device is touched, and that is the whole reason
    /// it sits at the top of `open` instead of in the attention call: on a CUDA-free host the
    /// guard still runs, so this test can prove the refusal without a GPU and without
    /// transferring the weight table.
    #[test]
    fn opening_on_a_geometry_the_closure_cannot_serve_is_refused_by_name() {
        let arch = DitArch::reduced();
        assert_eq!(
            arch.attention_head_dim, 16,
            "the reduced geometry is head_dim 16, which the closure has no cubin for"
        );
        let weights = DitWeights::for_arch(&arch);
        let reason = DeviceSession::open(&arch, &weights)
            .err()
            .expect("a reduced-geometry session must not open");
        assert!(
            reason.contains("FMHA closure"),
            "names the closure: {reason}"
        );
        assert!(
            reason.contains("attention_head_dim=16"),
            "names the offending geometry: {reason}"
        );
        assert!(
            reason.contains("before the weight upload"),
            "says it refused before transferring anything: {reason}"
        );
    }

    /// The reduced geometry with a head_dim the FMHA closure serves, so the domain guard
    /// passes and the ordinal guard behind it is reachable on a CUDA-free host.
    ///
    /// The reduced geometry's own 16 is refused by the domain guard BEFORE the ordinal is
    /// resolved, so the ordinal tests cannot use it. Only `attention_head_dim` moves (16 ->
    /// 64, a `CLOSURE_HEAD_DIMS` member); every other dimension stays reduced, so
    /// `DitWeights::for_arch` stays small enough for a sandbox test.
    fn ordinal_test_arch() -> DitArch {
        let mut arch = DitArch::reduced();
        arch.attention_head_dim = 64;
        arch
    }

    /// The carrier read-back: the ordinal handed to the guard is the ordinal that comes back
    /// out, including a reachable non-zero ordinal and the declarations-only `None` count.
    #[test]
    fn device_ordinal_resolution_reads_back_the_requested_ordinal() {
        for (device, count) in [(0u32, 8i32), (1, 8), (7, 8)] {
            let resolved = DeviceOrdinal::resolve(device, Some(count)).unwrap_or_else(|reason| {
                panic!("ordinal {device} of {count} must resolve: {reason}")
            });
            assert_eq!(resolved.get(), device, "read-back of ordinal {device}");
        }
        // The declarations-only shape: no driver count to check against, still carried.
        assert_eq!(
            DeviceOrdinal::resolve(3, None)
                .expect("ordinal 3 must carry")
                .get(),
            3,
            "with no device count the ordinal is passed through, not zeroed"
        );
    }

    /// The RED counterpart to the read-back: an ordinal the driver cannot reach is refused BY
    /// NAME, and the refusal is not the silent fallback to ordinal 0.
    #[test]
    fn an_unreachable_ordinal_is_refused_by_name_not_defaulted_to_zero() {
        let reason =
            DeviceOrdinal::resolve(8, Some(8)).expect_err("ordinal 8 of 8 must not resolve");
        println!("ORDINAL REFUSAL: {reason}");
        assert!(
            reason.contains("ordinal 8"),
            "names the requested ordinal: {reason}"
        );
        assert!(
            reason.contains("0..8"),
            "names the reachable range: {reason}"
        );
        assert!(
            reason.contains("8 device(s)"),
            "names what the driver reported: {reason}"
        );
        // The red half: the value a "default to ordinal 0" implementation would return is the
        // resolved ordinal 0, and the guard must not produce it.
        let fallback_would_be = DeviceOrdinal::resolve(0, Some(8)).expect("ordinal 0 resolves");
        assert_ne!(
            DeviceOrdinal::resolve(8, Some(8)),
            Ok(fallback_would_be),
            "an unreachable ordinal must not resolve to the ordinal-0 fallback"
        );
        // An ordinal too large for the glue's i32 is refused by name too, never truncated.
        let reason =
            DeviceOrdinal::resolve(u32::MAX, Some(8)).expect_err("u32::MAX must not resolve");
        assert!(reason.contains("i32"), "names the i32 limit: {reason}");
        assert!(
            reason.contains(&u32::MAX.to_string()),
            "names the requested ordinal: {reason}"
        );
    }

    /// The existing entry point and the new one agree: `open` IS `open_on(0)`. On this host
    /// both reach the same refusal, and the only difference in the call is the ordinal.
    #[test]
    fn open_agrees_with_open_on_zero() {
        let arch = DitArch::reduced();
        let weights = DitWeights::for_arch(&arch);
        let via_open = DeviceSession::open(&arch, &weights)
            .err()
            .expect("the reduced geometry is refused");
        let via_open_on = DeviceSession::open_on(0, &arch, &weights)
            .err()
            .expect("the reduced geometry is refused");
        assert_eq!(via_open, via_open_on, "open must be open_on(0) exactly");
        assert!(
            via_open.contains("FMHA closure"),
            "the shared refusal is the domain guard: {via_open}"
        );
    }

    /// The pass-through proof on a CUDA-free host: the ordinal the caller asked for reaches
    /// `Ops::open` BY NAME, so a request for card 3 can never be served silently by card 0. On
    /// a device host the same call opens the session and the ordinal is read back from it.
    #[test]
    fn open_on_passes_its_ordinal_to_the_device_open_and_never_zeroes_it() {
        let arch = ordinal_test_arch();
        let weights = DitWeights::for_arch(&arch);
        match DeviceSession::open_reported(3, Some(8), &arch, &weights) {
            Ok(session) => {
                assert_eq!(session.ordinal(), 3, "live session read-back");
                println!(
                    "DEVICE ORDINAL: live session opened on ordinal {}",
                    session.ordinal()
                );
            }
            Err(reason) => {
                println!("DEVICE ORDINAL REFUSAL: {reason}");
                assert!(
                    reason.contains("mxh3_ops_open(3)"),
                    "the device open must name the requested ordinal 3: {reason}"
                );
                assert!(
                    !reason.contains("mxh3_ops_open(0)"),
                    "ordinal 3 must never be replaced by ordinal 0: {reason}"
                );
            }
        }
    }

    /// An unreachable ordinal is refused before the device is opened at all (the guard runs
    /// after the domain guard and before `Ops::open`), so the refusal carries no
    /// `mxh3_ops_open` message and the weight table is never touched.
    #[test]
    fn open_on_refuses_an_unreachable_ordinal_before_the_device_open() {
        let arch = ordinal_test_arch();
        let weights = DitWeights::for_arch(&arch);
        let reason = DeviceSession::open_reported(8, Some(8), &arch, &weights)
            .err()
            .expect("ordinal 8 of 8 must be refused");
        println!("DEVICE ORDINAL RANGE REFUSAL: {reason}");
        assert!(
            reason.contains("ordinal 8"),
            "names the requested ordinal: {reason}"
        );
        assert!(
            reason.contains("0..8"),
            "names the reachable range: {reason}"
        );
        assert!(
            !reason.contains("mxh3_ops_open"),
            "the range guard must fire before Ops::open: {reason}"
        );
    }
}

/// The machine-side attention sub-path probe.
///
/// Test-only (`#[cfg(test)]`), so it is never compiled into a production build; the caller is
/// the per-op gate's sibling test in [`crate::dit::device_ops_gate`].
///
/// # Mechanism R1b, and why it is the smaller diff
///
/// The CORRECT arm calls the EXISTING private [`attention()`] directly. R1b was chosen over
/// R1a (extracting the addressing-sensitive body of `attention()` into a shared helper) for two
/// reasons, and the first is the one DESIGN 11.13 asks for: it moves NO production line at all,
/// so `attention()` and every one of its call sites stay byte-identical and there is nothing in
/// the assembly to re-review. It is also the stronger of the two guarantees for this arm,
/// because the probe literally executes the assembly -- the qkv GEMM, `packed_qkv_view`'s
/// addressing, the strided in-place q/k norm and RoPE, the FMHA device entry and the out
/// projection -- rather than a helper the assembly only happens to call.
///
/// The deliberately WRONG arm cannot call `attention()` (the mutation IS the addressing inside
/// it), so [`attention_contiguous_thirds`] is a test-only reproduction of the pre-6j code path:
/// it reuses every operator the assembly uses and mutates ONLY the q/k view arithmetic. That
/// function is the mutation, not the instrument; the instrument's device side is [`attention()`].
#[cfg(test)]
pub(crate) mod attention_probe {
    // The probe is explicit index arithmetic: `base + r*row_stride + h*head_stride + d` IS the
    // addressing under test, so the loops that spell it out must stay loops (same reason
    // `device_ops_gate.rs` carries this allow at module level). An inner attribute must precede
    // every item in the module, `use` included.
    #![allow(clippy::needless_range_loop)]

    use super::{attention, Arena, FmhaTables, Scratch};
    use crate::dit::device_tables;
    use crate::dit::weights_device::DeviceAttention;
    use crate::dit::{rope, DitArch};
    use mxh3_kernels::fmha::FmhaMask;
    use mxh3_kernels::ops::{DeviceBuf, DeviceSlice, Ops};

    /// The probe's geometry and deterministic inputs, built once per test so the host baseline
    /// and the device arm cannot disagree about the fixture.
    pub(crate) struct Fixture {
        pub(crate) arch: DitArch,
        pub(crate) rows: usize,
        pub(crate) input: Vec<f32>,
        pub(crate) qkv_weight: Vec<f32>,
        pub(crate) q_norm: Vec<f32>,
        pub(crate) k_norm: Vec<f32>,
        pub(crate) out_proj: Vec<f32>,
        pub(crate) freqs: Vec<f32>,
        pub(crate) cu_seqlens: Vec<i64>,
    }

    /// The probe's two documents. These are NOT arbitrary: they are the exact pair the per-op
    /// gate's `attention_packed_bf16` arm already ran on a real B200 (48 packed rows, two
    /// documents of 32 and 16), so this probe reuses an FMHA geometry that is PROVEN to be
    /// accepted and numerically right on hardware. A smaller pair would be cheaper on paper but
    /// would make the closure's acceptance a second unknown inside the same lease, and a lease
    /// round trip costs far more than these 48 rows do.
    const DOC_LENS: [usize; 2] = [32, 16];
    /// `hidden` is NOT tied to `inner`. The closure geometry fixes `inner = heads*head_dim =
    /// 56*128 = 7168`, but the probe's qkv/out projections can be narrow, and 64 keeps every
    /// upload, download and host GEMM a few megabytes at most.
    const HIDDEN: usize = 64;
    /// The shipped `rope_inv_freq_len`; `rot_dim = 6*16 = 96 <= head_dim = 128`.
    const INV_FREQ_LEN: usize = 16;

    pub(crate) fn fixture() -> Fixture {
        let rows: usize = DOC_LENS.iter().sum();
        let mut arch = DitArch::shipped();
        // Of the fields below, only `num_attention_heads`, `attention_head_dim`,
        // `rope_inv_freq_len` and `qk_norm_eps` reach `attention()`; `hidden_size` is the probe's
        // narrow projection width and `ffn_hidden_size` only sizes the scratch fields that
        // `attention()` never touches.
        arch.hidden_size = HIDDEN as i64;
        arch.ffn_hidden_size = HIDDEN as i64;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let input = crate::h3rand::h3_rand_f32("probe.attention.input", rows * HIDDEN);
        let qkv_weight = crate::h3rand::h3_rand_f32("probe.attention.qkv", 3 * inner * HIDDEN);
        let q_norm = crate::h3rand::h3_rand_f32("probe.attention.q_norm", head_dim);
        let k_norm = crate::h3rand::h3_rand_f32("probe.attention.k_norm", head_dim);
        let out_proj = crate::h3rand::h3_rand_f32("probe.attention.out_proj", HIDDEN * inner);
        let positions: Vec<f64> = (0..rows * 3).map(|index| index as f64 * 0.5).collect();
        let inv_freq: Vec<f32> = (0..INV_FREQ_LEN)
            .map(|index| 0.5f32.powi(index as i32 + 1))
            .collect();
        let freqs = rope::rope_freqs(&positions, rows, &inv_freq);
        let mut cu_seqlens = Vec::with_capacity(DOC_LENS.len() + 1);
        cu_seqlens.push(0i64);
        for len in DOC_LENS {
            cu_seqlens.push(cu_seqlens.last().unwrap() + len as i64);
        }
        Fixture {
            arch,
            rows,
            input,
            qkv_weight,
            q_norm,
            k_norm,
            out_proj,
            freqs,
            cu_seqlens,
        }
    }

    /// What the sub-path produced: the packed `[rows, 3*inner]` buffer after the in-place q/k
    /// norm and RoPE (`v` untouched), and the out projection's `[rows, hidden]` output.
    pub(crate) struct SubpathOutput {
        pub(crate) packed: Vec<f32>,
        pub(crate) out: Vec<f32>,
    }

    fn upload_bf16(ops: &Ops, values: &[f32], what: &str) -> Result<DeviceBuf, String> {
        let buffer = ops
            .alloc(values.len() * 2)
            .map_err(|reason| format!("{what}: alloc: {reason}"))?;
        ops.upload(&buffer, &device_tables::host_bf16_bytes(values))
            .map_err(|reason| format!("{what}: upload: {reason}"))?;
        Ok(buffer)
    }

    fn upload_f32(ops: &Ops, values: &[f32], what: &str) -> Result<DeviceBuf, String> {
        let buffer = ops
            .alloc(values.len() * 4)
            .map_err(|reason| format!("{what}: alloc: {reason}"))?;
        ops.upload(&buffer, &device_tables::host_f32_bytes(values))
            .map_err(|reason| format!("{what}: upload: {reason}"))?;
        Ok(buffer)
    }

    fn upload_i32(ops: &Ops, values: &[i32], what: &str) -> Result<DeviceBuf, String> {
        let buffer = ops
            .alloc(values.len() * 4)
            .map_err(|reason| format!("{what}: alloc: {reason}"))?;
        ops.upload(&buffer, &device_tables::host_i32_bytes(values))
            .map_err(|reason| format!("{what}: upload: {reason}"))?;
        Ok(buffer)
    }

    fn read_bf16(
        ops: &Ops,
        buffer: &DeviceBuf,
        count: usize,
        what: &str,
    ) -> Result<Vec<f32>, String> {
        ops.sync()
            .map_err(|reason| format!("{what}: sync: {reason}"))?;
        let mut bytes = vec![0u8; count * 2];
        ops.download(&mut bytes, buffer)
            .map_err(|reason| format!("{what}: download: {reason}"))?;
        Ok(bytes
            .chunks_exact(2)
            .map(|chunk| f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16))
            .collect())
    }

    /// Run the attention sub-path ON THE DEVICE.
    ///
    /// `contiguous_thirds == false` drives the REAL assembly ([`attention()`]); `true` drives
    /// the deliberately wrong 6j reproduction below. The caller owns the [`Ops`] so the whole
    /// gate shares one device context.
    pub(crate) fn run_assembly(
        ops: &Ops,
        fixture: &Fixture,
        contiguous_thirds: bool,
    ) -> Result<SubpathOutput, String> {
        let arch = &fixture.arch;
        let rows = fixture.rows;
        let hidden = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let ffn = arch.ffn_hidden_size as usize;
        // Named shape preconditions, so a fixture mistake is a message and not a device fault.
        if fixture.input.len() != rows * hidden {
            return Err(format!(
                "attention probe: input holds {} values, need rows*hidden = {}",
                fixture.input.len(),
                rows * hidden
            ));
        }
        if fixture.qkv_weight.len() != 3 * inner * hidden {
            return Err(format!(
                "attention probe: qkv weight holds {} values, need 3*inner*hidden = {}",
                fixture.qkv_weight.len(),
                3 * inner * hidden
            ));
        }
        if fixture.q_norm.len() != head_dim || fixture.k_norm.len() != head_dim {
            return Err(format!(
                "attention probe: q/k norm must hold head_dim = {head_dim} values, got {}/{}",
                fixture.q_norm.len(),
                fixture.k_norm.len()
            ));
        }
        if fixture.out_proj.len() != hidden * inner {
            return Err(format!(
                "attention probe: out_proj weight holds {} values, need hidden*inner = {}",
                fixture.out_proj.len(),
                hidden * inner
            ));
        }
        if fixture.freqs.len() != rows * rot_dim {
            return Err(format!(
                "attention probe: rope table holds {} values, need rows*rot_dim = {}",
                fixture.freqs.len(),
                rows * rot_dim
            ));
        }

        let input = upload_bf16(ops, &fixture.input, "probe.input")?;
        let weights = DeviceAttention {
            qkv_weight_bf16: upload_bf16(ops, &fixture.qkv_weight, "probe.qkv_weight")?,
            q_norm_bf16: upload_bf16(ops, &fixture.q_norm, "probe.q_norm")?,
            k_norm_bf16: upload_bf16(ops, &fixture.k_norm, "probe.k_norm")?,
            out_proj_weight_bf16: upload_bf16(ops, &fixture.out_proj, "probe.out_proj")?,
        };
        // SEAM 2: the device RoPE takes the f32 cos/sin cache, built from the same angles the
        // host reference uses, so the table seam is out of scope for this probe.
        let (cos, sin) = device_tables::rope_cos_sin_tables(&fixture.freqs);
        let cos = upload_f32(ops, &cos, "probe.cos")?;
        let sin = upload_f32(ops, &sin, "probe.sin")?;
        let host_fmha = device_tables::fmha_tables(&fixture.cu_seqlens, rows, "attention probe")?;
        let fmha = FmhaTables {
            cum: upload_i32(ops, &host_fmha.cum, "probe.cum")?,
            lens: upload_i32(ops, &host_fmha.lens, "probe.lens")?,
            batch: host_fmha.batch,
            max_seq: host_fmha.max_seq,
            sum_seq: host_fmha.sum_seq,
        };
        // `attention()` reads only `attn_packed` / `attn_o`; the other scratch fields are sized
        // from the probe arch and left untouched, because `Scratch` is the assembly's own type.
        let mut arena = Arena::new(ops);
        let scratch = Scratch {
            hidden: arena.act_bf16(rows * hidden, "probe.hidden")?,
            normed: arena.act_bf16(rows * hidden, "probe.normed")?,
            sublayer: arena.act_bf16(rows * hidden, "probe.sublayer")?,
            mlp_fused: arena.act_bf16(rows * 2 * ffn, "probe.mlp_fused")?,
            mlp_act: arena.act_bf16(rows * ffn, "probe.mlp_act")?,
            attn_packed: arena.act_bf16(rows * 3 * inner, "probe.attn_packed")?,
            attn_o: arena.act_bf16(rows * inner, "probe.attn_o")?,
            scatter_src: arena.act_bf16(rows * hidden, "probe.scatter_src")?,
        };
        let out = arena.act_bf16(rows * hidden, "probe.out")?;
        if contiguous_thirds {
            attention_contiguous_thirds(
                ops,
                arch,
                &weights,
                &input,
                rows,
                Some((&cos, &sin)),
                &fmha,
                &scratch,
                &out,
                "attention probe (6j contiguous thirds)",
            )?;
        } else {
            attention(
                ops,
                arch,
                &weights,
                &input,
                rows,
                Some((&cos, &sin)),
                &fmha,
                &scratch,
                &out,
                "attention probe",
            )?;
        }
        let packed = read_bf16(
            ops,
            &scratch.attn_packed,
            rows * 3 * inner,
            "probe.attn_packed",
        )?;
        let out = read_bf16(ops, &out, rows * hidden, "probe.out")?;
        Ok(SubpathOutput { packed, out })
    }

    /// The 6j defect, reproduced for the MUTATION arm only.
    ///
    /// Every operator is the one the assembly uses; the single mutation is the addressing: q and
    /// k are the CONTIGUOUS first and middle thirds of the packed buffer (the pre-6j
    /// `view(0, rows*inner)` / `view(rows*inner, rows*inner)`), fed to the CONTIGUOUS
    /// `per_head_norm_bf16` / `rope_bf16`, instead of the strided `(head_stride, row_stride)`
    /// pair from `packed_qkv_view`. This is a mutation of the assembly's addressing, NOT the
    /// instrument; the instrument's device side is `attention()` above.
    #[allow(clippy::too_many_arguments)]
    fn attention_contiguous_thirds(
        ops: &Ops,
        arch: &DitArch,
        weights: &DeviceAttention,
        input: &dyn DeviceSlice,
        rows: usize,
        rope: Option<(&DeviceBuf, &DeviceBuf)>,
        fmha: &FmhaTables,
        scratch: &Scratch,
        out: &DeviceBuf,
        what: &str,
    ) -> Result<(), String> {
        let hidden = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let heads = arch.num_attention_heads as usize;
        let head_dim = arch.attention_head_dim as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let rows_i = rows as i64;
        ops.gemm_bf16(
            input,
            &weights.qkv_weight_bf16,
            &scratch.attn_packed,
            rows_i,
            hidden as i64,
            (3 * inner) as i64,
        )
        .map_err(|reason| format!("{what}: qkv_proj gemm_bf16: {reason}"))?;
        let third_bytes = rows * inner * 2;
        let q_view = scratch
            .attn_packed
            .view(0, third_bytes)
            .map_err(|reason| format!("{what}: q contiguous view: {reason}"))?;
        let k_view = scratch
            .attn_packed
            .view(third_bytes, third_bytes)
            .map_err(|reason| format!("{what}: k contiguous view: {reason}"))?;
        match rope {
            Some((cos, sin)) => {
                for (view, weight, tag) in [
                    (&q_view, &weights.q_norm_bf16, "q"),
                    (&k_view, &weights.k_norm_bf16, "k"),
                ] {
                    ops.per_head_norm_bf16(
                        view,
                        view,
                        weight,
                        rows_i,
                        heads as i64,
                        head_dim as i64,
                        arch.qk_norm_eps,
                        true,
                    )
                    .map_err(|reason| {
                        format!("{what}: {tag} per_head_norm_bf16 (contiguous): {reason}")
                    })?;
                    ops.rope_bf16(
                        view,
                        view,
                        cos,
                        sin,
                        rows_i,
                        heads as i64,
                        head_dim as i64,
                        rot_dim as i64,
                    )
                    .map_err(|reason| format!("{what}: {tag} rope_bf16 (contiguous): {reason}"))?;
                }
            }
            None => {
                for (view, weight, tag) in [
                    (&q_view, &weights.q_norm_bf16, "q"),
                    (&k_view, &weights.k_norm_bf16, "k"),
                ] {
                    ops.per_head_norm_bf16(
                        view,
                        view,
                        weight,
                        rows_i,
                        heads as i64,
                        head_dim as i64,
                        arch.qk_norm_eps,
                        true,
                    )
                    .map_err(|reason| {
                        format!("{what}: {tag} per_head_norm_bf16 (contiguous): {reason}")
                    })?;
                }
            }
        }
        ops.attention_packed_bf16(
            &scratch.attn_packed,
            &scratch.attn_o,
            &fmha.cum,
            &fmha.cum,
            &fmha.lens,
            fmha.batch,
            heads as i32,
            heads as i32,
            head_dim as i32,
            head_dim as i32,
            fmha.max_seq,
            fmha.max_seq,
            fmha.sum_seq,
            fmha.sum_seq,
            1.0,
            FmhaMask::Dense,
        )
        .map_err(|reason| format!("{what}: attention_packed_bf16: {reason}"))?;
        ops.gemm_bf16(
            &scratch.attn_o,
            &weights.out_proj_weight_bf16,
            out,
            rows_i,
            inner as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("{what}: out_proj gemm_bf16: {reason}"))?;
        Ok(())
    }
}
