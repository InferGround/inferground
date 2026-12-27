//! The layer dump: an env-gated raw dump of the capacity forward's per-layer activations,
//! for the layer-by-layer comparisons of stage B (against the float64 reference, per domain) and
//! stage E (against SGLang's observation of the same fixed batch). Inactive in normal serving:
//! without the switch the forward tests one cached flag per point.
//!
//! Interface (all three set, or none of them):
//! - `HY4F_CAPACITY_LAYER_DUMP=<absolute dir>`: the dump root, an absolute path without `.`, `..`
//!   or empty components. Every rank writes its own `rank-<r>/` under it (the ranks of a run share
//!   the environment). The root may exist only as a real directory holding nothing but `rank-<k>`
//!   entries, and the rank's own directory must not exist yet: a dump never mixes with older files.
//! - `HY4F_CAPACITY_LAYER_DUMP_LAYERS=0,1,2,3,77` (or `all`): trunk layers, each below 78, no repeats.
//! - `HY4F_CAPACITY_LAYER_DUMP_EPOCHS=1`: step epochs (they start at 1), no repeats.
//!
//! Layout: `<root>/rank-<r>/epoch-<e>/layer-<L>/<point>.bin` for a layer's points,
//! `<root>/rank-<r>/epoch-<e>/<point>.bin` for the step's, and `epoch-<e>/index.json`, written
//! atomically at the end of the step (the trunk head's `finish`): every file's dtype, shape, rows,
//! step rows, byte length and sha256, in stream order. An epoch directory without `index.json` is
//! incomplete. A file holds the device bytes as they are: row-major, its rows first, little-endian
//! BF16 (F32 for the post weights and the router's weights, I32 for the router's expert ids and the
//! routed gate/up row map and scale words, FP8 E4M3FN for the routed gate/up A rows). Before
//! each device-to-host copy the dump synchronizes the
//! forward's stream (as the MoE boundary observation does); it only reads (format 4 also marks the
//! scatter's per-expert ends before a dumped layer's MoE, a buffer the layer library rewrites before
//! it reads it), so no computed value changes. A dumped step runs eagerly: inside a graph capture or
//! as a graph replay it is refused.
//!
//! Rows (format 2): a file's `step_rows` is null when it holds every step row in order (file row i
//! = step row i). The head points (`x_final`, `head_reduced`, `final_norm`) hold only the rows that
//! produce logits (the head runs on those rows alone), in output order:
//! file row i is step row `step_rows[i]`, and the file's `rows` is `step_rows`' length. With the
//! MTP layer hosted the head runs on every row and their `step_rows` is null as well. Format 4 adds
//! each file's `row_space`: "step" for all of the above, "expert" for the routed gate/up points
//! below, whose rows are this rank's expert rows (`step_rows` null, not applicable).
//!
//! Router (format 3): every dumped MoE layer (1..=77) also holds the router's output, `router_ids`
//! [rows, 8] I32 and `router_weights` [rows, 8] F32 (slot k of a row: an expert id and its weight,
//! the unbiased sigmoid scores renormalised over the 8 chosen by the biased scores; the routed
//! scaling 2.827 is applied by the merge, not here). They are the buffers the router's top-k wrote,
//! read right after it on every path that routes, before the MoE reads them. The dense layer 0
//! has neither: its file set is format 2's.
//!
//! Merge operands (format 4): every dumped MoE layer also holds the two BF16 operands of
//! `moe_merge_bf16`, read in the MoE's merge consumer right before the merge: `routed_out` (the
//! routed experts' combined output, before the routed scaling) and `shared_out` (the shared expert's
//! output), each [rows, 6144] BF16, so that `mlp_out == bf16_rn(fmaf_rn(routed_out, 2.827f,
//! shared_out))` can be checked bit for bit on the host. The dump refuses the MoE boundary
//! observation (`HY4F_CAPACITY_MOE_OBSERVE=1`), which runs the F32 merge instead.
//!
//! Gate/up GEMM outputs (format 4), on every dumped MoE layer, read after the layer's MoE and merge:
//! - `shared_gate_up` [rows, 4096] BF16: the shared expert's fused gate/up GEMM output (gate columns
//!   first), the SwiGLU's input, from the dense owner's scratch. Every row a step row.
//! - The routed experts' gate/up GEMMs run inside the prefill layer library's one call, which hands
//!   back only the combine result; their output is reachable only in the expert-aligned workspace
//!   this engine passes the library (`r5_native_moe::ExpertWorkspace`). The dump reads it on extend
//!   passes (every step under batch-invariant on), on every rank, an idle one included (its experts
//!   serve the other ranks' rows), and writes this rank's routed rows: the expert-aligned rows of its
//!   32 experts that hold a routed row (each block's padding to 128 rows left out), block by block in
//!   workspace order. Within a block the scatter places the rows in arrival order (atomically), so
//!   a row's token is found by its A operand (the FP8 quantization of that token's `mlp_in` row on its
//!   own rank). Rows of no token: on an extend pass every idle rank (no rows this step) still sends the
//!   prefill layer one dummy row (`Prefill::dummy`: an all-zero F32 row routed to the global experts
//!   0..7 with zero weights), so rank 0's experts 0..7 hold one such row each per idle rank. Its A row
//!   is all zero bytes and its gate/up output all zeros; `routed_gate_up_rows` flags it (below). These
//!   files' rows are expert rows, not step rows (`row_space` "expert"); there may be none:
//!   - `routed_gate_up` [R, 4096] BF16: the gate/up GEMM's output rows;
//!   - `routed_gate_up_rows` [R, 3] I32: per row its workspace row, its local expert (0..32; the
//!     global expert is rank * 32 + local), the group the GEMM read, and 1 for an idle rank's dummy
//!     row, else 0. The flag is set on rank 0 for experts 0..7 when the A row is all zero bytes: every
//!     dummy row is; a token's row is only if its whole `mlp_in` row is zero (each 128-column group's
//!     scale follows its absolute maximum, so a nonzero group never quantizes to all zeros);
//!   - `routed_gate_up_input` [R, 6144] F8_E4M3FN: the GEMM's A rows (dtype `f8_e4m3fn`: float8_e4m3fn,
//!     finite to 448 with no infinities, as ml_dtypes' `float8_e4m3fn`, not its IEEE-style
//!     `float8_e4m3`);
//!   - `routed_gate_up_input_scales` [R, 12] I32: their UE8M0 scales, four per word (word w, byte j:
//!     the 128 columns from 512 w + 128 j), row-major here.
//!
//!   Decode and verify passes (batch-invariant off) run the masked or low-latency layer and have none
//!   of the four files.
//!
//!   A dumped extend step must stay within the workspace, 69,632 expert-aligned rows per rank
//!   (`budget::NORMAL_GROUPED`: every one of 1,024 rows on each of the 8 ranks routed here with all
//!   8 slots, plus up to 127 padding rows for each of the 32 experts). A round above it runs in a block
//!   the layer library allocates and frees, out of the dump's reach, so on a dumped layer the dump
//!   fails the step ("a round of N expert-aligned rows ran outside the 69632-row workspace") rather
//!   than write stale rows; the same step undumped is served. A step of at most 8,192 rows over all
//!   ranks, counting the one dummy row of each idle rank, can never exceed it (at most 65,536 routed
//!   rows on a rank, 8 per row, plus 4,064 padding rows); a larger step depends on its routing (4,096
//!   rows per rank needed about 51,000 on the benchmark corpus), so a harness that must not lose a
//!   dumped step keeps it within that count. `HY4F_DEBUG_PREFILL_GROUPED_ROWS`, which lowers the
//!   bound, fails every dumped extend layer.
use crate::forward_device::sync_kernel_writes;
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Stream};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) const DIR_ENV: &str = crate::serve_launch::LAYER_DUMP_ENV;
pub(super) const LAYERS_ENV: &str = "HY4F_CAPACITY_LAYER_DUMP_LAYERS";
pub(super) const EPOCHS_ENV: &str = "HY4F_CAPACITY_LAYER_DUMP_EPOCHS";
/// The index's format tag: a change of the layout or of the fields takes a new one (2: every
/// file's `step_rows`, the head points over the output rows only; 3: `router_ids` and
/// `router_weights` on every dumped MoE layer; 4: the merge operands `routed_out` and
/// `shared_out` and the gate/up GEMM outputs on every dumped MoE layer).
const FORMAT: &str = "hy4f-capacity-layer-dump-4";
const INDEX: &str = "index.json";
const HIDDEN: usize = crate::hy4f_contract::HIDDEN;
const HC: usize = crate::hy4f_contract::HC_MULT as usize;
const GATE: usize = crate::hy4f_contract::OUTPUT_GATE_WIDTH;
const TOP_K: usize = crate::hy4f_contract::TOP_K as usize;
/// The first MoE layer (the layers below it run the dense MLP and route nothing).
const FIRST_MOE: u16 = crate::hy4f_contract::FIRST_DENSE;
const TRUNK_LAYERS: u16 = crate::hy4f_contract::LAYERS as u16;
/// A gate/up GEMM output row: the gate and the up projection of one expert, side by side.
const GATE_UP: usize = 2 * crate::hy4f_contract::MOE_INTERMEDIATE as usize;
/// UE8M0 scale words of one FP8 row of the hidden width (four 128-column scales per word).
const SCALE_WORDS: usize = HIDDEN / 512;
/// One rank's routed experts.
const LOCAL_EXPERTS: usize = (crate::hy4f_contract::ROUTED_EXPERTS / 8) as usize;
/// DeepEP's per-expert row alignment of the expert-aligned workspace.
const EXPERT_ALIGNMENT: usize = 128;
/// A per-expert end as `mark_expert_ends` leaves it: no pass wrote it.
const UNWRITTEN_END: i32 = -1;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-layer-dump: {value}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dtype {
    Bf16,
    F32,
    I32,
    /// FP8 E4M3FN, `float8_e4m3fn` (format 4: the routed gate/up GEMM's A rows).
    F8E4m3Fn,
}

impl Dtype {
    fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::F8E4m3Fn => "f8_e4m3fn",
        }
    }

    fn size(self) -> usize {
        match self {
            Self::F8E4m3Fn => 1,
            Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
        }
    }
}

/// The dumped points, in the order the forward reaches them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Point {
    /// Step (`begin`): the embedding broadcast to the iHC streams, [rows, 4, 6144].
    X0,
    /// `prepare`: the iHC streams at the start of the layer, after the previous MLP's post.
    XIn,
    /// `prepare`: the attention pre's reduced row, before input_layernorm.
    AttnReduced,
    /// `prepare`: the attention set's post weights, [rows, 4] F32.
    PostAttn,
    /// `prepare`: input_layernorm's output, the input of q_a and of the output gate.
    AttnIn,
    /// `prepare`: the output gate's logits `linear_gate(attn_in)`, [rows, 16384].
    Gate,
    /// `finish_layer`: the attention output before the output gate (read before the in-place
    /// sigmoid-mul), [rows, 16384].
    AttnOut,
    /// `finish_layer`: `BF16(attn_out * sigmoid(gate))`, [rows, 16384].
    AttnGated,
    /// `finish_layer`: o_proj's output.
    AttnProj,
    /// `finish_layer`: the iHC streams after the attention post.
    XMid,
    /// `finish_layer`: the MLP pre's reduced row, before post_attention_layernorm.
    MlpReduced,
    /// `finish_layer`: the MLP set's post weights, [rows, 4] F32.
    PostMlp,
    /// `finish_layer`: post_attention_layernorm's output.
    MlpIn,
    /// `finish_layer` / `mlp_bf16`, MoE layers only (format 3): the router's expert ids, [rows, 8]
    /// I32, as its top-k wrote them, read before the MoE does.
    RouterIds,
    /// `finish_layer` / `mlp_bf16`, MoE layers only (format 3): the router's weights of those
    /// experts, slot by slot, [rows, 8] F32 (renormalised, without the routed scaling).
    RouterWeights,
    /// The MoE's merge consumer, MoE layers only (format 4): the routed experts' combined output
    /// `moe_merge_bf16` reads, before the routed scaling, [rows, 6144] BF16.
    RoutedOut,
    /// The MoE's merge consumer, MoE layers only (format 4): the shared expert's output
    /// `moe_merge_bf16` reads, [rows, 6144] BF16.
    SharedOut,
    /// After the MoE, MoE layers only (format 4): the shared expert's fused gate/up GEMM output,
    /// [rows, 4096] BF16 (gate columns first).
    SharedGateUp,
    /// After an extend pass's MoE, MoE layers only (format 4): this rank's routed gate/up GEMM
    /// output rows, [R, 4096] BF16 over expert rows (`row_space` "expert").
    RoutedGateUp,
    /// With [`Self::RoutedGateUp`]: per expert row its workspace row, local expert and dummy-row flag,
    /// [R, 3] I32.
    RoutedGateUpRows,
    /// With [`Self::RoutedGateUp`]: the GEMM's A rows, [R, 6144] FP8 E4M3FN.
    RoutedGateUpInput,
    /// With [`Self::RoutedGateUp`]: their UE8M0 scale words, [R, 12] I32.
    RoutedGateUpInputScales,
    /// `finish_layer`: the dense MLP's (layer 0) or the MoE's merged output.
    MlpOut,
    /// Step (`finish`): the iHC streams after the last layer's MLP post, over the output rows in
    /// output order (file row i = step row `step_rows[i]`; the post of layer 77's `x_mid`,
    /// `mlp_out` and `post_mlp` at those step rows).
    XFinal,
    /// Step (`finish`): the head's reduced row, before model.norm, over the output rows as `x_final`.
    HeadReduced,
    /// Step (`finish`): model.norm's output, the LM head's input, over the output rows as `x_final`.
    FinalNorm,
}

impl Point {
    /// The file stem and the index's `point`: the interface of the stage B and E scripts.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::X0 => "x0",
            Self::XIn => "x_in",
            Self::AttnReduced => "attn_reduced",
            Self::PostAttn => "post_attn",
            Self::AttnIn => "attn_in",
            Self::Gate => "gate",
            Self::AttnOut => "attn_out",
            Self::AttnGated => "attn_gated",
            Self::AttnProj => "attn_proj",
            Self::XMid => "x_mid",
            Self::MlpReduced => "mlp_reduced",
            Self::PostMlp => "post_mlp",
            Self::MlpIn => "mlp_in",
            Self::RouterIds => "router_ids",
            Self::RouterWeights => "router_weights",
            Self::RoutedOut => "routed_out",
            Self::SharedOut => "shared_out",
            Self::SharedGateUp => "shared_gate_up",
            Self::RoutedGateUp => "routed_gate_up",
            Self::RoutedGateUpRows => "routed_gate_up_rows",
            Self::RoutedGateUpInput => "routed_gate_up_input",
            Self::RoutedGateUpInputScales => "routed_gate_up_input_scales",
            Self::MlpOut => "mlp_out",
            Self::XFinal => "x_final",
            Self::HeadReduced => "head_reduced",
            Self::FinalNorm => "final_norm",
        }
    }

    /// Points written once per step, outside any layer.
    fn per_step(self) -> bool {
        matches!(self, Self::X0 | Self::XFinal | Self::HeadReduced | Self::FinalNorm)
    }

    /// The router's points, the merge operands and the gate/up outputs, written on the MoE layers only.
    fn moe_only(self) -> bool {
        matches!(
            self,
            Self::RouterIds
                | Self::RouterWeights
                | Self::RoutedOut
                | Self::SharedOut
                | Self::SharedGateUp
                | Self::RoutedGateUp
                | Self::RoutedGateUpRows
                | Self::RoutedGateUpInput
                | Self::RoutedGateUpInputScales
        )
    }

    /// The routed gate/up points, whose rows are this rank's expert rows, not the step's.
    fn expert_rows(self) -> bool {
        matches!(
            self,
            Self::RoutedGateUp | Self::RoutedGateUpRows | Self::RoutedGateUpInput | Self::RoutedGateUpInputScales
        )
    }

    /// The head's points, which may hold a subset of the step's rows (`step_rows`).
    fn takes_step_rows(self) -> bool {
        matches!(self, Self::XFinal | Self::HeadReduced | Self::FinalNorm)
    }

    fn dtype(self) -> Dtype {
        match self {
            Self::PostAttn | Self::PostMlp | Self::RouterWeights => Dtype::F32,
            Self::RouterIds | Self::RoutedGateUpRows | Self::RoutedGateUpInputScales => Dtype::I32,
            Self::RoutedGateUpInput => Dtype::F8E4m3Fn,
            _ => Dtype::Bf16,
        }
    }

    /// One row's shape: the file's shape is `[rows, ..row_shape]`.
    fn row_shape(self) -> &'static [usize] {
        match self {
            Self::X0 | Self::XIn | Self::XMid | Self::XFinal => &[HC, HIDDEN],
            Self::PostAttn | Self::PostMlp => &[HC],
            Self::RouterIds | Self::RouterWeights => &[TOP_K],
            Self::SharedGateUp | Self::RoutedGateUp => &[GATE_UP],
            Self::RoutedGateUpRows => &[3],
            Self::RoutedGateUpInputScales => &[SCALE_WORDS],
            Self::Gate | Self::AttnOut | Self::AttnGated => &[GATE],
            Self::AttnReduced
            | Self::AttnIn
            | Self::AttnProj
            | Self::MlpReduced
            | Self::MlpIn
            | Self::RoutedOut
            | Self::SharedOut
            | Self::RoutedGateUpInput
            | Self::MlpOut
            | Self::HeadReduced
            | Self::FinalNorm => &[HIDDEN],
        }
    }

    fn shape(self, rows: usize) -> Vec<usize> {
        std::iter::once(rows).chain(self.row_shape().iter().copied()).collect()
    }

    /// The point's byte length over `rows` rows.
    pub(super) fn bytes(self, rows: usize) -> usize {
        self.shape(rows).iter().product::<usize>() * self.dtype().size()
    }
}

/// The selection of one run, from the environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Config {
    root: PathBuf,
    /// Ascending, each below 78.
    layers: Vec<u16>,
    /// Ascending, each at least 1.
    epochs: Vec<u64>,
}

impl Config {
    fn selects_layer(&self, layer: u16) -> bool {
        self.layers.binary_search(&layer).is_ok()
    }

    fn selects_epoch(&self, epoch: u64) -> bool {
        self.epochs.binary_search(&epoch).is_ok()
    }
}

/// The dump's configuration from the environment: `None` when none of the three is set.
pub(super) fn requested() -> Result<Option<Config>> {
    let read = |name: &str| match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(error(format!("{name}: {e}"))),
    };
    parse(read(DIR_ENV)?.as_deref(), read(LAYERS_ENV)?.as_deref(), read(EPOCHS_ENV)?.as_deref())
}

fn parse(dir: Option<&str>, layers: Option<&str>, epochs: Option<&str>) -> Result<Option<Config>> {
    let (dir, layers, epochs) = match (dir, layers, epochs) {
        (None, None, None) => return Ok(None),
        (Some(dir), Some(layers), Some(epochs)) => (dir, layers, epochs),
        _ => {
            return Err(error(format!(
                "{DIR_ENV}, {LAYERS_ENV} and {EPOCHS_ENV} are set together or not at all"
            )));
        }
    };
    Ok(Some(Config {
        root: root(dir)?,
        layers: layer_list(layers)?,
        epochs: epoch_list(epochs)?,
    }))
}

/// An absolute path with no `.`, `..` or empty component (one trailing `/` aside), not `/`.
fn root(dir: &str) -> Result<PathBuf> {
    let trimmed = dir.strip_suffix('/').unwrap_or(dir);
    let mut components = trimmed.split('/');
    let admitted = !trimmed.is_empty()
        && components.next() == Some("")
        && components.all(|c| !c.is_empty() && c != "." && c != "..");
    if !admitted {
        return Err(error(format!(
            "{DIR_ENV} must be an absolute path without '.', '..' or empty components, not '/': {dir:?}"
        )));
    }
    Ok(PathBuf::from(trimmed))
}

fn layer_list(text: &str) -> Result<Vec<u16>> {
    if text == "all" {
        return Ok((0..TRUNK_LAYERS).collect());
    }
    let mut layers = numbers(LAYERS_ENV, text)?
        .into_iter()
        .map(|value| {
            u16::try_from(value)
                .ok()
                .filter(|&layer| layer < TRUNK_LAYERS)
                .ok_or_else(|| {
                    error(format!("{LAYERS_ENV}: unknown trunk layer {value} (0..={})", TRUNK_LAYERS - 1))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    layers.sort_unstable();
    Ok(layers)
}

fn epoch_list(text: &str) -> Result<Vec<u64>> {
    let mut epochs = numbers(EPOCHS_ENV, text)?;
    if epochs.contains(&0) {
        return Err(error(format!("{EPOCHS_ENV}: step epochs start at 1")));
    }
    epochs.sort_unstable();
    Ok(epochs)
}

/// Comma-separated canonical decimal numbers (no sign, blank or leading zero), no repeats.
fn numbers(name: &str, text: &str) -> Result<Vec<u64>> {
    let mut values = Vec::new();
    for token in text.split(',') {
        let value = token
            .parse::<u64>()
            .ok()
            .filter(|value| value.to_string() == token)
            .ok_or_else(|| error(format!("{name}: {token:?} is not a decimal number")))?;
        if values.contains(&value) {
            return Err(error(format!("{name}: {value} repeats")));
        }
        values.push(value);
    }
    Ok(values)
}

fn rank_directory(rank: i32) -> String {
    format!("rank-{rank}")
}

/// The rank a `rank-<k>` directory name stands for (canonical decimal only).
fn rank_of(name: &str) -> Option<u32> {
    let rank = name.strip_prefix("rank-")?.parse::<u32>().ok()?;
    (format!("rank-{rank}") == name).then_some(rank)
}

fn epoch_directory(epoch: u64) -> String {
    format!("epoch-{epoch}")
}

/// A point's file under its epoch directory: `layer-<L>/<point>.bin`, or `<point>.bin` for a
/// step point (which takes no layer, as a layer point takes one; a router point takes an MoE layer).
fn relative_path(layer: Option<u16>, point: Point) -> Result<String> {
    match (layer, point.per_step()) {
        (None, true) => Ok(format!("{}.bin", point.name())),
        (Some(layer), false) if layer < TRUNK_LAYERS && (layer >= FIRST_MOE || !point.moe_only()) => {
            Ok(format!("layer-{layer}/{}.bin", point.name()))
        }
        _ => Err(error(format!("point {} refused at layer {layer:?}", point.name()))),
    }
}

/// The root exists as a real directory (created if absent) that holds only rank directories.
fn admit_root(root: &Path) -> Result<()> {
    let metadata = match std::fs::symlink_metadata(root) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return std::fs::create_dir_all(root).map_err(|e| error(format!("{}: {e}", root.display())));
        }
        Err(e) => return Err(error(format!("{}: {e}", root.display()))),
        Ok(metadata) => metadata,
    };
    if !metadata.is_dir() {
        return Err(error(format!("{} is not a real directory", root.display())));
    }
    for entry in std::fs::read_dir(root).map_err(error)? {
        let name = entry.map_err(error)?.file_name();
        if name.to_str().and_then(rank_of).is_none() {
            return Err(error(format!(
                "{} is not empty ({name:?}); it may hold only the run's rank directories",
                root.display()
            )));
        }
    }
    Ok(())
}

/// One written file, as the index lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    path: String,
    point: Point,
    layer: Option<u16>,
    /// The file's rows.
    rows: usize,
    /// None: the file holds every step row in order; else file row i is step row `step_rows[i]`.
    step_rows: Option<Vec<usize>>,
    bytes: usize,
    sha256: String,
}

impl Entry {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "path": self.path,
            "point": self.point.name(),
            "layer": self.layer,
            "dtype": self.point.dtype().name(),
            "shape": self.point.shape(self.rows),
            "rows": self.rows,
            "row_space": if self.point.expert_rows() { "expert" } else { "step" },
            "step_rows": self.step_rows,
            "bytes": self.bytes,
            "sha256": self.sha256,
        })
    }
}

/// The rows of a file over `step_rows` (None: all `step` rows in order): at least one, each a
/// row of the step, no repeats, and a subset only for the head's points. The routed gate/up points
/// hold expert rows instead (`Dump::store_expert_rows`).
fn file_rows(point: Point, step: usize, step_rows: Option<&[usize]>) -> Result<usize> {
    if point.expert_rows() {
        return Err(error(format!("point {} holds expert rows, not step rows", point.name())));
    }
    let Some(rows) = step_rows else {
        return Ok(step);
    };
    let distinct = rows.iter().enumerate().all(|(i, row)| !rows[..i].contains(row));
    if !point.takes_step_rows() || rows.is_empty() || rows.iter().any(|&row| row >= step) || !distinct {
        return Err(error(format!("point {} refuses step rows {rows:?} of {step}", point.name())));
    }
    Ok(rows.len())
}

/// One local expert's block of the expert-aligned workspace: its routed rows `start..end`, then
/// padding up to `aligned_end` (the next block's start).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExpertBlock {
    start: usize,
    end: usize,
    aligned_end: usize,
}

/// The blocks of the 32 local experts from the scatter's ends after a pass (each expert's start,
/// advanced once per routed row): block 0 starts at row 0, and each next block starts at the
/// previous end rounded up to DeepEP's 128-row alignment. `None`: every end still carries
/// `mark_expert_ends`' mark, the pass gave this rank no rows. Refused: a partly marked or
/// decreasing set, and a round beyond the workspace's `capacity` rows (it ran in a block the layer
/// library allocated and freed, out of reach).
fn expert_blocks(ends: &[i32], capacity: usize) -> Result<Option<Vec<ExpertBlock>>> {
    if ends.len() != LOCAL_EXPERTS {
        return Err(error("the scatter's ends are one per local expert"));
    }
    if ends.iter().all(|&end| end == UNWRITTEN_END) {
        return Ok(None);
    }
    let mut blocks = Vec::with_capacity(LOCAL_EXPERTS);
    let mut start = 0usize;
    for (expert, &end) in ends.iter().enumerate() {
        let end = usize::try_from(end)
            .ok()
            .filter(|&end| end >= start)
            .ok_or_else(|| error(format!("expert {expert}'s end {end} is before its start {start}")))?;
        let aligned_end = end.div_ceil(EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT;
        blocks.push(ExpertBlock { start, end, aligned_end });
        start = aligned_end;
    }
    if start == 0 {
        return Err(error("the scatter's ends were written without a routed row"));
    }
    if start > capacity {
        return Err(error(format!(
            "a round of {start} expert-aligned rows ran outside the {capacity}-row workspace: its routed gate/up output is out of reach"
        )));
    }
    Ok(Some(blocks))
}

/// The grouped GEMMs' group map over the round's rows agrees with the blocks: every row of block e,
/// padding included, belongs to local expert e (the scatter's initialization writes exactly that).
fn check_groups(blocks: &[ExpertBlock], groups: &[i32]) -> Result<()> {
    let total = blocks.last().map_or(0, |block| block.aligned_end);
    if groups.len() != total {
        return Err(error("the group map covers the round's rows"));
    }
    for (expert, block) in blocks.iter().enumerate() {
        if let Some(row) = (block.start..block.aligned_end).find(|&row| groups[row] != expert as i32) {
            return Err(error(format!(
                "workspace row {row} belongs to expert {} in the group map, not {expert}: the ends and the map disagree",
                groups[row]
            )));
        }
    }
    Ok(())
}

/// The routed rows of the blocks in workspace order, each with its local expert.
fn routed_rows(blocks: &[ExpertBlock]) -> Vec<(usize, usize)> {
    blocks
        .iter()
        .enumerate()
        .flat_map(|(expert, block)| (block.start..block.end).map(move |row| (row, expert)))
        .collect()
}

/// The global experts an idle rank's dummy row routes to on an extend pass (`Prefill::dummy`: ids
/// 0..8, zero weights): rank 0's local experts 0..8.
const DUMMY_EXPERTS: usize = TOP_K;

/// `routed_gate_up_rows`: per routed row its workspace row, its local expert and whether it is an idle
/// rank's dummy row (on rank 0, experts 0..8, an all-zero A row; `input` holds the rows' A rows in
/// order), as little-endian I32 [rows, 3].
fn row_map(rank: i32, rows: &[(usize, usize)], input: &[u8]) -> Result<Vec<u8>> {
    if input.len() != rows.len() * HIDDEN {
        return Err(error("the A rows do not match the routed rows"));
    }
    let map = rows.iter().zip(input.chunks_exact(HIDDEN)).flat_map(|(&(row, expert), a)| {
        let dummy = rank == 0 && expert < DUMMY_EXPERTS && a.iter().all(|&byte| byte == 0);
        [row as i32, expert as i32, i32::from(dummy)]
    });
    Ok(map.flat_map(i32::to_le_bytes).collect())
}

/// The scale words of `rows`, row-major [rows, 12], from the workspace's MN-major words (word w of
/// row r at `w * total + r`, little-endian I32).
fn gather_scale_words(words: &[u8], total: usize, rows: &[(usize, usize)]) -> Result<Vec<u8>> {
    if words.len() != total * SCALE_WORDS * 4 || rows.iter().any(|&(row, _)| row >= total) {
        return Err(error("scale words do not cover the round's rows"));
    }
    let mut out = Vec::with_capacity(rows.len() * SCALE_WORDS * 4);
    for &(row, _) in rows {
        for word in 0..SCALE_WORDS {
            let at = (word * total + row) * 4;
            out.extend_from_slice(&words[at..at + 4]);
        }
    }
    Ok(out)
}

fn little_endian_i32(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks_exact(4).map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect()
}

/// The dumped step being written.
struct Epoch {
    epoch: u64,
    directory: PathBuf,
    rows: usize,
    extend: bool,
    token_ids: Vec<u32>,
    files: Vec<Entry>,
}

fn index_json(rank: i32, layers: &[u16], epoch: &Epoch) -> serde_json::Value {
    serde_json::json!({
        "format": FORMAT,
        "rank": rank,
        "epoch": epoch.epoch,
        "rows": epoch.rows,
        "extend": epoch.extend,
        "token_ids": epoch.token_ids,
        "layers": layers,
        "byte_order": "little",
        "files": epoch.files.iter().map(Entry::json).collect::<Vec<_>>(),
    })
}

/// `name` in `directory` appears complete or not at all: written to a sibling, synced, renamed.
fn write_atomically(directory: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let target = directory.join(name);
    if std::fs::symlink_metadata(&target).is_ok() {
        return Err(error(format!("{} already exists", target.display())));
    }
    let partial = directory.join(format!("{name}.partial"));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)
        .map_err(|e| error(format!("{}: {e}", partial.display())))?;
    file.write_all(bytes).map_err(error)?;
    file.sync_all().map_err(error)?;
    drop(file);
    std::fs::rename(&partial, &target).map_err(error)?;
    std::fs::File::open(directory).and_then(|d| d.sync_all()).map_err(error)
}

/// One rank's dump: its directory and the dumped step being written.
pub(super) struct Dump {
    config: Config,
    rank: i32,
    directory: PathBuf,
    current: Option<Epoch>,
}

impl Dump {
    /// Create the rank's directory under the root (refusals in the module documentation).
    pub(super) fn open(config: Config, rank: i32) -> Result<Self> {
        if rank < 0 {
            return Err(error("negative rank"));
        }
        admit_root(&config.root)?;
        let directory = config.root.join(rank_directory(rank));
        std::fs::create_dir(&directory).map_err(|e| {
            error(format!("{}: {e} (the rank's dump directory must not exist yet)", directory.display()))
        })?;
        Ok(Self {
            config,
            rank,
            directory,
            current: None,
        })
    }

    pub(super) fn selects_layer(&self, layer: u16) -> bool {
        self.config.selects_layer(layer)
    }

    pub(super) fn selects_epoch(&self, epoch: u64) -> bool {
        self.config.selects_epoch(epoch)
    }

    /// Start step `epoch` of `token_ids.len()` rows; true when it is dumped (its directory is then
    /// created). A previous dumped step left without its index stays incomplete.
    pub(super) fn begin_epoch(&mut self, epoch: u64, token_ids: &[u32], extend: bool) -> Result<bool> {
        self.current = None;
        if !self.selects_epoch(epoch) {
            return Ok(false);
        }
        if hy4f_kernels::CaptureGuard::active() {
            return Err(error("a dumped step must run eagerly, not inside a graph capture"));
        }
        let directory = self.directory.join(epoch_directory(epoch));
        std::fs::create_dir(&directory).map_err(|e| error(format!("{}: {e}", directory.display())))?;
        self.current = Some(Epoch {
            epoch,
            directory,
            rows: token_ids.len(),
            extend,
            token_ids: token_ids.to_vec(),
            files: Vec::new(),
        });
        Ok(true)
    }

    /// Copy `value` (the point over the step's rows) to the host after everything the stream
    /// queued so far, and write it.
    pub(super) fn capture(
        &mut self,
        stream: &Stream,
        layer: Option<u16>,
        point: Point,
        value: &DeviceBuf,
    ) -> Result<()> {
        self.capture_rows(stream, layer, point, value, None)
    }

    /// [`Self::capture`] of a head point over `step_rows` (None: every step row in order; else
    /// `value`'s row i is step row `step_rows[i]`), which the index records.
    pub(super) fn capture_rows(
        &mut self,
        stream: &Stream,
        layer: Option<u16>,
        point: Point,
        value: &DeviceBuf,
        step_rows: Option<&[usize]>,
    ) -> Result<()> {
        let step = self
            .current
            .as_ref()
            .map(|epoch| epoch.rows)
            .ok_or_else(|| error("no dumped step is open"))?;
        if value.bytes() != point.bytes(file_rows(point, step, step_rows)?) {
            return Err(error(format!("point {} extent changed", point.name())));
        }
        // A synchronization inside a capture would invalidate it.
        if hy4f_kernels::CaptureGuard::active() || stream.is_capturing().map_err(error)? {
            return Err(error("a dumped step must run eagerly, not inside a graph capture"));
        }
        if sync_kernel_writes(stream, "capacity layer dump").is_err() {
            eprintln!("capacity-layer-dump: unknown completion; abort with all owners live");
            std::process::abort();
        }
        let mut bytes = vec![0; value.bytes()];
        value.read(0, &mut bytes).map_err(error)?;
        self.store_rows(layer, point, &bytes, step_rows)
    }

    /// Write one point's host bytes over every step row into a new file and record it.
    #[cfg(test)]
    fn store(&mut self, layer: Option<u16>, point: Point, bytes: &[u8]) -> Result<()> {
        self.store_rows(layer, point, bytes, None)
    }

    /// Write one point's host bytes over `step_rows` into a new file and record it.
    fn store_rows(&mut self, layer: Option<u16>, point: Point, bytes: &[u8], step_rows: Option<&[usize]>) -> Result<()> {
        let epoch = self
            .current
            .as_mut()
            .ok_or_else(|| error("no dumped step is open"))?;
        let rows = file_rows(point, epoch.rows, step_rows)?;
        if epoch.rows == 0 || bytes.len() != point.bytes(rows) {
            return Err(error(format!("point {} extent refused", point.name())));
        }
        if layer.is_some_and(|layer| !self.config.selects_layer(layer)) {
            return Err(error(format!("layer {layer:?} is not selected")));
        }
        let path = relative_path(layer, point)?;
        let file = epoch.directory.join(&path);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent).map_err(error)?;
        }
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&file)
            .map_err(|e| error(format!("{}: {e}", file.display())))?;
        out.write_all(bytes).map_err(error)?;
        out.sync_all().map_err(error)?;
        epoch.files.push(Entry {
            path,
            point,
            layer,
            rows,
            step_rows: step_rows.map(<[usize]>::to_vec),
            bytes: bytes.len(),
            sha256: crate::mtp_head::sha256_hex(bytes),
        });
        Ok(())
    }

    /// Format 4: this rank's routed gate/up rows from the extend layer's expert-aligned workspace
    /// after the layer's MoE (on `stream`, the MoE's own; see the module documentation): the
    /// output rows, their workspace rows and experts, the A rows and their scales. Runs on an idle
    /// rank too (a step of no rows).
    pub(super) fn capture_expert_rows(
        &mut self,
        stream: &Stream,
        layer: u16,
        workspace: &crate::r5_native_moe::ExpertWorkspace<'_>,
    ) -> Result<()> {
        if self.current.is_none() {
            return Err(error("no dumped step is open"));
        }
        if hy4f_kernels::CaptureGuard::active() || stream.is_capturing().map_err(error)? {
            return Err(error("a dumped step must run eagerly, not inside a graph capture"));
        }
        if sync_kernel_writes(stream, "capacity layer dump").is_err() {
            eprintln!("capacity-layer-dump: unknown completion; abort with all owners live");
            std::process::abort();
        }
        let read = |buffer: &DeviceBuf, offset: usize, bytes: usize| -> Result<Vec<u8>> {
            if offset + bytes > buffer.bytes() {
                return Err(error("an expert row read beyond its workspace buffer"));
            }
            let mut out = vec![0; bytes];
            buffer.read(offset, &mut out).map_err(error)?;
            Ok(out)
        };
        let ends = little_endian_i32(&read(workspace.ends, 0, LOCAL_EXPERTS * 4)?);
        let (rows, gate_up, input, scales) = match expert_blocks(&ends, workspace.capacity)? {
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            Some(blocks) => {
                let total = blocks.last().map_or(0, |block| block.aligned_end);
                check_groups(&blocks, &little_endian_i32(&read(workspace.groups, 0, total * 4)?))?;
                let (mut gate_up, mut input) = (Vec::new(), Vec::new());
                for block in blocks.iter().filter(|block| block.end > block.start) {
                    let count = block.end - block.start;
                    gate_up.extend(read(workspace.gate_up, block.start * GATE_UP * 2, count * GATE_UP * 2)?);
                    input.extend(read(workspace.input, block.start * HIDDEN, count * HIDDEN)?);
                }
                let rows = routed_rows(&blocks);
                let scales = gather_scale_words(&read(workspace.scales, 0, total * SCALE_WORDS * 4)?, total, &rows)?;
                (rows, gate_up, input, scales)
            }
        };
        let count = rows.len();
        let row_map = row_map(self.rank, &rows, &input)?;
        self.store_expert_rows(layer, Point::RoutedGateUp, &gate_up, count)?;
        self.store_expert_rows(layer, Point::RoutedGateUpRows, &row_map, count)?;
        self.store_expert_rows(layer, Point::RoutedGateUpInput, &input, count)?;
        self.store_expert_rows(layer, Point::RoutedGateUpInputScales, &scales, count)
    }

    /// Write one routed gate/up point over `rows` expert rows (possibly none) into a new file and
    /// record it; also on a step of no rows.
    fn store_expert_rows(&mut self, layer: u16, point: Point, bytes: &[u8], rows: usize) -> Result<()> {
        let epoch = self
            .current
            .as_mut()
            .ok_or_else(|| error("no dumped step is open"))?;
        if !point.expert_rows() || bytes.len() != point.bytes(rows) {
            return Err(error(format!("point {} expert row extent refused", point.name())));
        }
        if !self.config.selects_layer(layer) {
            return Err(error(format!("layer {layer} is not selected")));
        }
        let path = relative_path(Some(layer), point)?;
        let file = epoch.directory.join(&path);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent).map_err(error)?;
        }
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&file)
            .map_err(|e| error(format!("{}: {e}", file.display())))?;
        out.write_all(bytes).map_err(error)?;
        out.sync_all().map_err(error)?;
        epoch.files.push(Entry {
            path,
            point,
            layer: Some(layer),
            rows,
            step_rows: None,
            bytes: bytes.len(),
            sha256: crate::mtp_head::sha256_hex(bytes),
        });
        Ok(())
    }

    /// End the dumped step: its `index.json`, written atomically.
    pub(super) fn finish_epoch(&mut self) -> Result<()> {
        let epoch = self
            .current
            .take()
            .ok_or_else(|| error("no dumped step is open"))?;
        let index = index_json(self.rank, &self.config.layers, &epoch);
        let bytes = serde_json::to_vec_pretty(&index).map_err(error)?;
        write_atomically(&epoch.directory, INDEX, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Point; 26] = [
        Point::X0,
        Point::XIn,
        Point::AttnReduced,
        Point::PostAttn,
        Point::AttnIn,
        Point::Gate,
        Point::AttnOut,
        Point::AttnGated,
        Point::AttnProj,
        Point::XMid,
        Point::MlpReduced,
        Point::PostMlp,
        Point::MlpIn,
        Point::RouterIds,
        Point::RouterWeights,
        Point::RoutedOut,
        Point::SharedOut,
        Point::SharedGateUp,
        Point::RoutedGateUp,
        Point::RoutedGateUpRows,
        Point::RoutedGateUpInput,
        Point::RoutedGateUpInputScales,
        Point::MlpOut,
        Point::XFinal,
        Point::HeadReduced,
        Point::FinalNorm,
    ];

    fn config(dir: &str, layers: &str, epochs: &str) -> Result<Option<Config>> {
        parse(Some(dir), Some(layers), Some(epochs))
    }

    #[test]
    fn the_switch_takes_all_three_or_none() {
        assert_eq!(parse(None, None, None).unwrap(), None);
        for (dir, layers, epochs) in [
            (Some("/data/dump"), None, None),
            (None, Some("0"), Some("1")),
            (Some("/data/dump"), Some("0"), None),
            (Some("/data/dump"), None, Some("1")),
        ] {
            assert!(parse(dir, layers, epochs).is_err(), "{dir:?} {layers:?} {epochs:?}");
        }
        let got = config("/data/dump/", "41,0,2,1", "3,1").unwrap().unwrap();
        assert_eq!(
            got,
            Config {
                root: PathBuf::from("/data/dump"),
                layers: vec![0, 1, 2, 41],
                epochs: vec![1, 3],
            }
        );
        assert!(got.selects_layer(41) && !got.selects_layer(3) && !got.selects_layer(42));
        assert!(got.selects_epoch(3) && !got.selects_epoch(2) && !got.selects_epoch(0));
        let all = config("/data/dump", "all", "1").unwrap().unwrap();
        assert_eq!(all.layers, (0..TRUNK_LAYERS).collect::<Vec<u16>>());
    }

    #[test]
    fn the_root_must_be_absolute_and_plain() {
        for dir in ["", "/", "//", "dump", "./dump", "data/dump", "/data/../dump", "/data/./dump", "/data//dump", "/data/dump/.."] {
            assert!(config(dir, "0", "1").is_err(), "{dir:?}");
        }
        for (dir, root) in [("/data/dump", "/data/dump"), ("/data/dump/", "/data/dump"), ("/d", "/d")] {
            assert_eq!(config(dir, "0", "1").unwrap().unwrap().root, PathBuf::from(root));
        }
    }

    #[test]
    fn unknown_layers_and_epochs_are_refused() {
        for layers in ["", "78", "65535", "100000", "-1", "+1", " 1", "1 ", "01", "1,", ",1", "1,,2", "1,1", "x", "ALL", "0-3"] {
            assert!(config("/data/dump", layers, "1").is_err(), "layers {layers:?}");
        }
        for epochs in ["", "0", "1,0", "-1", "+2", "02", "1,1", "1,", "18446744073709551616", "one"] {
            assert!(config("/data/dump", "0", epochs).is_err(), "epochs {epochs:?}");
        }
        assert_eq!(config("/data/dump", "0", "18446744073709551615").unwrap().unwrap().epochs, vec![u64::MAX]);
    }

    /// The names are the interface of the stage B and E scripts: fixed, unique, in forward order.
    #[test]
    fn points_names_shapes_and_files() {
        let names: Vec<&str> = ALL.iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            [
                "x0", "x_in", "attn_reduced", "post_attn", "attn_in", "gate", "attn_out", "attn_gated", "attn_proj",
                "x_mid", "mlp_reduced", "post_mlp", "mlp_in", "router_ids", "router_weights", "routed_out",
                "shared_out", "shared_gate_up", "routed_gate_up", "routed_gate_up_rows", "routed_gate_up_input",
                "routed_gate_up_input_scales", "mlp_out", "x_final", "head_reduced", "final_norm",
            ]
        );
        let step: Vec<&str> = ALL.iter().filter(|p| p.per_step()).map(|p| p.name()).collect();
        assert_eq!(step, ["x0", "x_final", "head_reduced", "final_norm"]);
        for (point, shape, dtype) in [
            (Point::X0, vec![3, 4, HIDDEN], "bf16"),
            (Point::XIn, vec![3, 4, HIDDEN], "bf16"),
            (Point::XMid, vec![3, 4, HIDDEN], "bf16"),
            (Point::XFinal, vec![3, 4, HIDDEN], "bf16"),
            (Point::PostAttn, vec![3, 4], "f32"),
            (Point::PostMlp, vec![3, 4], "f32"),
            (Point::Gate, vec![3, GATE], "bf16"),
            (Point::AttnOut, vec![3, GATE], "bf16"),
            (Point::AttnGated, vec![3, GATE], "bf16"),
            (Point::AttnIn, vec![3, HIDDEN], "bf16"),
            (Point::AttnProj, vec![3, HIDDEN], "bf16"),
            (Point::MlpIn, vec![3, HIDDEN], "bf16"),
            (Point::MlpOut, vec![3, HIDDEN], "bf16"),
            (Point::AttnReduced, vec![3, HIDDEN], "bf16"),
            (Point::MlpReduced, vec![3, HIDDEN], "bf16"),
            (Point::HeadReduced, vec![3, HIDDEN], "bf16"),
            (Point::FinalNorm, vec![3, HIDDEN], "bf16"),
            (Point::RouterIds, vec![3, TOP_K], "i32"),
            (Point::RouterWeights, vec![3, TOP_K], "f32"),
            (Point::RoutedOut, vec![3, HIDDEN], "bf16"),
            (Point::SharedOut, vec![3, HIDDEN], "bf16"),
            (Point::SharedGateUp, vec![3, GATE_UP], "bf16"),
            (Point::RoutedGateUp, vec![3, GATE_UP], "bf16"),
            (Point::RoutedGateUpRows, vec![3, 3], "i32"),
            (Point::RoutedGateUpInput, vec![3, HIDDEN], "f8_e4m3fn"),
            (Point::RoutedGateUpInputScales, vec![3, SCALE_WORDS], "i32"),
        ] {
            assert_eq!((point.shape(3), point.dtype().name()), (shape.clone(), dtype), "{point:?}");
            let size = match dtype {
                "bf16" => 2,
                "f8_e4m3fn" => 1,
                _ => 4,
            };
            assert_eq!(point.bytes(3), shape.iter().product::<usize>() * size);
        }
        assert_eq!(Point::XIn.bytes(4096), 4096 * 4 * HIDDEN * 2, "the iHC streams of a full step");
        assert_eq!(relative_path(Some(41), Point::XIn).unwrap(), "layer-41/x_in.bin");
        assert_eq!(relative_path(Some(0), Point::PostMlp).unwrap(), "layer-0/post_mlp.bin");
        assert_eq!(relative_path(None, Point::FinalNorm).unwrap(), "final_norm.bin");
        assert!(relative_path(None, Point::XIn).is_err(), "a layer point takes a layer");
        assert!(relative_path(Some(1), Point::X0).is_err(), "a step point takes none");
        assert!(relative_path(Some(TRUNK_LAYERS), Point::XIn).is_err(), "no layer beyond the trunk");
        assert_eq!(relative_path(Some(1), Point::RouterIds).unwrap(), "layer-1/router_ids.bin");
        assert_eq!(relative_path(Some(41), Point::RouterWeights).unwrap(), "layer-41/router_weights.bin");
        assert!(relative_path(Some(0), Point::RouterIds).is_err(), "the dense layer 0 routes nothing");
        assert!(relative_path(None, Point::RouterWeights).is_err(), "a router point takes a layer");
        assert_eq!((epoch_directory(1), rank_directory(7)), ("epoch-1".to_string(), "rank-7".to_string()));
        assert_eq!((rank_of("rank-0"), rank_of("rank-12")), (Some(0), Some(12)));
        for name in ["rank-", "rank-01", "rank--1", "rank-+1", "rank-x", "epoch-1", "index.json"] {
            assert_eq!(rank_of(name), None, "{name}");
        }
    }

    /// The points a layer's file set holds, in forward order (the ones `relative_path` admits there).
    fn layer_points(layer: u16) -> Vec<Point> {
        ALL.into_iter().filter(|&p| relative_path(Some(layer), p).is_ok()).collect()
    }

    /// Format 3: the router's two points belong to every MoE layer (between mlp_in and mlp_out, where
    /// the forward routes) and to no dense layer; layer 0's file set is format 2's. Format 4: so do
    /// the merge operands and the gate/up outputs, between the router's points and mlp_out.
    #[test]
    fn the_router_points_are_listed_for_moe_layers_only() {
        let names = |layer| layer_points(layer).iter().map(|p| p.name()).collect::<Vec<_>>();
        let dense = [
            "x_in", "attn_reduced", "post_attn", "attn_in", "gate", "attn_out", "attn_gated", "attn_proj", "x_mid",
            "mlp_reduced", "post_mlp", "mlp_in", "mlp_out",
        ];
        assert_eq!(names(0), dense);
        let format4 = [
            "routed_out", "shared_out", "shared_gate_up", "routed_gate_up", "routed_gate_up_rows",
            "routed_gate_up_input", "routed_gate_up_input_scales",
        ];
        let moe = [&dense[..12], &["router_ids", "router_weights"], &format4, &dense[12..]].concat();
        for layer in [1, 2, 3, 41] {
            assert_eq!(names(layer), moe, "layer {layer}");
        }
        assert!(layer_points(TRUNK_LAYERS).is_empty(), "no layer beyond the trunk");
        assert_eq!(FIRST_MOE, 1);
        for (point, dtype) in [(Point::RouterIds, Dtype::I32), (Point::RouterWeights, Dtype::F32)] {
            assert!(point.moe_only() && !point.per_step() && !point.takes_step_rows());
            assert_eq!((point.dtype(), point.row_shape()), (dtype, &[TOP_K][..]), "{point:?}");
            assert_eq!(point.bytes(1024), 1024 * TOP_K * 4);
        }
        for point in [Point::RoutedOut, Point::SharedOut] {
            assert!(point.moe_only() && !point.per_step() && !point.takes_step_rows());
            assert_eq!((point.dtype(), point.row_shape()), (Dtype::Bf16, &[HIDDEN][..]), "{point:?}");
            assert_eq!(point.bytes(1024), Point::MlpOut.bytes(1024));
        }
        assert!(relative_path(Some(0), Point::RoutedOut).is_err() && relative_path(Some(0), Point::SharedOut).is_err());
        assert_eq!(relative_path(Some(1), Point::SharedOut).unwrap(), "layer-1/shared_out.bin");
        assert_eq!(relative_path(Some(41), Point::RoutedGateUpInputScales).unwrap(), "layer-41/routed_gate_up_input_scales.bin");
        assert!(relative_path(Some(0), Point::SharedGateUp).is_err() && relative_path(Some(0), Point::RoutedGateUp).is_err());
        assert_eq!(ALL.iter().filter(|p| p.moe_only()).count(), 9);
        let expert: Vec<&str> = ALL.iter().filter(|p| p.expert_rows()).map(|p| p.name()).collect();
        assert_eq!(expert, ["routed_gate_up", "routed_gate_up_rows", "routed_gate_up_input", "routed_gate_up_input_scales"]);
        assert!(ALL.iter().filter(|p| p.expert_rows()).all(|p| p.moe_only() && !p.per_step() && !p.takes_step_rows()));
        assert_eq!(Point::RoutedGateUp.bytes(5) + Point::RoutedGateUpInput.bytes(5), 5 * (GATE_UP * 2 + HIDDEN));
        assert_eq!(Point::RoutedGateUpInputScales.bytes(0), 0);
    }

    #[test]
    fn the_index_lists_every_file_with_dtype_shape_rows_bytes_and_sha256() {
        let epoch = Epoch {
            epoch: 1,
            directory: PathBuf::from("/unused"),
            rows: 1,
            extend: true,
            token_ids: vec![7],
            files: vec![
                Entry {
                    path: "layer-2/post_attn.bin".into(),
                    point: Point::PostAttn,
                    layer: Some(2),
                    rows: 1,
                    step_rows: None,
                    bytes: 16,
                    sha256: crate::mtp_head::sha256_hex(&[0; 16]),
                },
                Entry {
                    path: "layer-2/router_ids.bin".into(),
                    point: Point::RouterIds,
                    layer: Some(2),
                    rows: 1,
                    step_rows: None,
                    bytes: 32,
                    sha256: "1".repeat(64),
                },
                Entry {
                    path: "layer-2/routed_gate_up_input.bin".into(),
                    point: Point::RoutedGateUpInput,
                    layer: Some(2),
                    rows: 3,
                    step_rows: None,
                    bytes: 18432,
                    sha256: "2".repeat(64),
                },
                Entry {
                    path: "final_norm.bin".into(),
                    point: Point::FinalNorm,
                    layer: None,
                    rows: 1,
                    step_rows: Some(vec![0]),
                    bytes: 12288,
                    sha256: "0".repeat(64),
                },
            ],
        };
        let index = index_json(3, &[0, 2], &epoch);
        assert_eq!(
            index,
            serde_json::json!({
                "format": "hy4f-capacity-layer-dump-4",
                "rank": 3,
                "epoch": 1,
                "rows": 1,
                "extend": true,
                "token_ids": [7],
                "layers": [0, 2],
                "byte_order": "little",
                "files": [
                    {"path": "layer-2/post_attn.bin", "point": "post_attn", "layer": 2, "dtype": "f32",
                     "shape": [1, 4], "rows": 1, "row_space": "step", "step_rows": null, "bytes": 16,
                     "sha256": "374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"},
                    {"path": "layer-2/router_ids.bin", "point": "router_ids", "layer": 2, "dtype": "i32",
                     "shape": [1, TOP_K], "rows": 1, "row_space": "step", "step_rows": null, "bytes": 32, "sha256": "1".repeat(64)},
                    {"path": "layer-2/routed_gate_up_input.bin", "point": "routed_gate_up_input", "layer": 2,
                     "dtype": "f8_e4m3fn", "shape": [3, HIDDEN], "rows": 3, "row_space": "expert", "step_rows": null,
                     "bytes": 18432, "sha256": "2".repeat(64)},
                    {"path": "final_norm.bin", "point": "final_norm", "layer": null, "dtype": "bf16",
                     "shape": [1, HIDDEN], "rows": 1, "row_space": "step", "step_rows": [0], "bytes": 12288, "sha256": "0".repeat(64)},
                ],
            })
        );
    }

    /// Format 2: only the head's points take a subset of the step's rows (distinct step rows, at
    /// least one); the file's rows and shape follow the subset, every other point keeps all rows.
    #[test]
    fn only_the_head_points_take_step_rows() {
        for point in ALL.into_iter().filter(|p| !p.expert_rows()) {
            assert_eq!(file_rows(point, 5, None).unwrap(), 5, "{point:?}");
            let compact = file_rows(point, 5, Some(&[4, 0, 2]));
            assert_eq!(compact.is_ok(), point.takes_step_rows(), "{point:?}");
        }
        // Format 4: the routed gate/up points hold expert rows, never step rows.
        for point in ALL.into_iter().filter(|p| p.expert_rows()) {
            assert!(file_rows(point, 5, None).is_err() && file_rows(point, 5, Some(&[0])).is_err(), "{point:?}");
        }
        let head: Vec<&str> = ALL.iter().filter(|p| p.takes_step_rows()).map(|p| p.name()).collect();
        assert_eq!(head, ["x_final", "head_reduced", "final_norm"]);
        assert_eq!(file_rows(Point::XFinal, 5, Some(&[4, 0, 2])).unwrap(), 3);
        assert_eq!(file_rows(Point::FinalNorm, 1, Some(&[0])).unwrap(), 1);
        for rows in [&[][..], &[5], &[1, 1], &[0, 3, 0]] {
            assert!(file_rows(Point::HeadReduced, 5, Some(rows)).is_err(), "{rows:?}");
        }
    }

    /// On the host filesystem (TMPDIR; cpu-only.sh points it under /data): the refusals of the
    /// root and the rank directory, the files of a dumped step and its atomic index.
    #[test]
    fn a_dumped_step_writes_its_files_and_index_and_never_reuses_a_directory() {
        let base = std::env::temp_dir().join(format!(
            "hy4f-capacity-layer-dump-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&base).unwrap();
        let root = base.join("dump");
        let open = |rank: i32| {
            Dump::open(config(root.to_str().unwrap(), "0,41", "1").unwrap().unwrap(), rank)
        };
        let mut dump = open(0).unwrap();
        assert!(root.join("rank-0").is_dir());
        assert!(open(0).is_err(), "the rank's directory exists");
        drop(open(1).unwrap());
        std::fs::write(root.join("stale.bin"), b"x").unwrap();
        assert!(open(2).is_err(), "the root holds a foreign file");
        std::fs::remove_file(root.join("stale.bin")).unwrap();
        let file_root = base.join("file");
        std::fs::write(&file_root, b"x").unwrap();
        assert!(Dump::open(config(file_root.to_str().unwrap(), "0", "1").unwrap().unwrap(), 0).is_err());
        #[cfg(unix)]
        {
            let link = base.join("link");
            std::os::unix::fs::symlink(&root, &link).unwrap();
            assert!(Dump::open(config(link.to_str().unwrap(), "0", "1").unwrap().unwrap(), 3).is_err());
        }
        assert!(open(-1).is_err());

        assert!(dump.store(None, Point::X0, &vec![0; Point::X0.bytes(2)]).is_err(), "no step is open");
        assert!(!dump.begin_epoch(2, &[1, 2], false).unwrap(), "epoch 2 is not selected");
        assert!(!root.join("rank-0/epoch-2").exists());
        assert!(dump.begin_epoch(1, &[5, 9], true).unwrap());
        let x0: Vec<u8> = (0..Point::X0.bytes(2)).map(|i| i as u8).collect();
        assert!(dump.store(None, Point::X0, &x0[1..]).is_err(), "short");
        assert!(dump.store(Some(1), Point::XIn, &x0).is_err(), "layer 1 is not selected");
        assert!(dump.store(Some(0), Point::X0, &x0).is_err(), "a step point at a layer");
        dump.store(None, Point::X0, &x0).unwrap();
        let post = vec![0u8; Point::PostAttn.bytes(2)];
        dump.store(Some(41), Point::PostAttn, &post).unwrap();
        assert!(dump.store(Some(41), Point::PostAttn, &post).is_err(), "written once");
        // Format 3: the router's ids and weights on the MoE layer 41, none on the dense layer 0.
        let ids: Vec<u8> = (0..(2 * TOP_K) as u32).flat_map(|i| (i * 31 % 256).to_le_bytes()).collect();
        let weights: Vec<u8> = (0..(2 * TOP_K)).flat_map(|i| (0.125f32 + i as f32 / 1024.0).to_le_bytes()).collect();
        assert!(dump.store(Some(0), Point::RouterIds, &ids).is_err(), "layer 0 is dense");
        assert!(dump.store(Some(0), Point::RouterWeights, &weights).is_err(), "layer 0 is dense");
        assert!(dump.store(Some(41), Point::RouterIds, &ids[4..]).is_err(), "short");
        dump.store(Some(41), Point::RouterIds, &ids).unwrap();
        dump.store(Some(41), Point::RouterWeights, &weights).unwrap();
        // Format 4: the merge operands on the MoE layer 41, none on the dense layer 0.
        let routed: Vec<u8> = (0..Point::RoutedOut.bytes(2)).map(|i| (i * 7) as u8).collect();
        let shared: Vec<u8> = (0..Point::SharedOut.bytes(2)).map(|i| (i * 13) as u8).collect();
        assert!(dump.store(Some(0), Point::RoutedOut, &routed).is_err(), "layer 0 is dense");
        assert!(dump.store(Some(41), Point::SharedOut, &shared[2..]).is_err(), "short");
        dump.store(Some(41), Point::RoutedOut, &routed).unwrap();
        dump.store(Some(41), Point::SharedOut, &shared).unwrap();
        // Format 4: the shared gate/up over the step rows, the routed gate/up over 3 expert rows.
        let shared_gate_up: Vec<u8> = (0..Point::SharedGateUp.bytes(2)).map(|i| (i * 3) as u8).collect();
        dump.store(Some(41), Point::SharedGateUp, &shared_gate_up).unwrap();
        let routed_gate_up: Vec<u8> = (0..Point::RoutedGateUp.bytes(3)).map(|i| (i * 5) as u8).collect();
        assert!(dump.store(Some(41), Point::RoutedGateUp, &routed_gate_up).is_err(), "expert rows are not step rows");
        assert!(dump.store_expert_rows(0, Point::RoutedGateUp, &routed_gate_up, 3).is_err(), "layer 0 is dense");
        assert!(dump.store_expert_rows(41, Point::SharedGateUp, &shared_gate_up, 2).is_err(), "step rows");
        assert!(dump.store_expert_rows(41, Point::RoutedGateUp, &routed_gate_up[1..], 3).is_err(), "short");
        dump.store_expert_rows(41, Point::RoutedGateUp, &routed_gate_up, 3).unwrap();
        // The head's points over the output rows only: step row 1 alone.
        let head = vec![7u8; Point::FinalNorm.bytes(1)];
        assert!(dump.store(None, Point::FinalNorm, &head).is_err(), "one row is not the step's two");
        assert!(dump.store_rows(None, Point::FinalNorm, &head, Some(&[2])).is_err(), "no step row 2");
        assert!(dump.store_rows(Some(0), Point::XIn, &x0[..Point::XIn.bytes(1)], Some(&[1])).is_err());
        dump.store_rows(None, Point::FinalNorm, &head, Some(&[1])).unwrap();
        dump.finish_epoch().unwrap();
        assert!(dump.finish_epoch().is_err(), "the step is closed");

        let epoch = root.join("rank-0/epoch-1");
        assert_eq!(std::fs::read(epoch.join("x0.bin")).unwrap(), x0);
        assert_eq!(std::fs::read(epoch.join("layer-41/post_attn.bin")).unwrap(), post);
        assert!(!epoch.join("index.json.partial").exists());
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(epoch.join("index.json")).unwrap()).unwrap();
        assert_eq!(
            (&index["format"], &index["rank"], &index["epoch"], &index["rows"], &index["extend"]),
            (&serde_json::json!(FORMAT), &serde_json::json!(0), &serde_json::json!(1), &serde_json::json!(2), &serde_json::json!(true))
        );
        assert_eq!((&index["token_ids"], &index["layers"]), (&serde_json::json!([5, 9]), &serde_json::json!([0, 41])));
        let files = index["files"].as_array().unwrap();
        assert_eq!(files.len(), 9);
        for file in files {
            let bytes = std::fs::read(epoch.join(file["path"].as_str().unwrap())).unwrap();
            assert_eq!(file["bytes"].as_u64(), Some(bytes.len() as u64));
            assert_eq!(file["sha256"].as_str(), Some(crate::mtp_head::sha256_hex(&bytes).as_str()));
            let shape: usize = file["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).product();
            let size = if file["dtype"] == "bf16" { 2 } else { 4 };
            assert_eq!(shape * size, bytes.len());
        }
        assert_eq!(files[1]["shape"], serde_json::json!([2, 4]));
        assert_eq!((&files[0]["step_rows"], &files[1]["step_rows"]), (&serde_json::Value::Null, &serde_json::Value::Null));
        for (file, point, dtype, bytes) in [(&files[2], "router_ids", "i32", &ids), (&files[3], "router_weights", "f32", &weights)] {
            assert_eq!(
                (&file["path"], &file["point"], &file["layer"], &file["dtype"], &file["shape"], &file["step_rows"]),
                (
                    &serde_json::json!(format!("layer-41/{point}.bin")),
                    &serde_json::json!(point),
                    &serde_json::json!(41),
                    &serde_json::json!(dtype),
                    &serde_json::json!([2, TOP_K]),
                    &serde_json::Value::Null
                )
            );
            assert_eq!(&std::fs::read(epoch.join(format!("layer-41/{point}.bin"))).unwrap(), bytes);
        }
        assert!(!files.iter().any(|f| f["layer"] == 0 && f["point"].as_str().unwrap().starts_with("router")));
        for (file, point, bytes) in [(&files[4], "routed_out", &routed), (&files[5], "shared_out", &shared)] {
            assert_eq!(
                (&file["path"], &file["point"], &file["layer"], &file["dtype"], &file["shape"], &file["step_rows"]),
                (
                    &serde_json::json!(format!("layer-41/{point}.bin")),
                    &serde_json::json!(point),
                    &serde_json::json!(41),
                    &serde_json::json!("bf16"),
                    &serde_json::json!([2, HIDDEN]),
                    &serde_json::Value::Null
                )
            );
            assert_eq!(&std::fs::read(epoch.join(format!("layer-41/{point}.bin"))).unwrap(), bytes);
        }
        assert_eq!(
            (&files[6]["point"], &files[6]["shape"], &files[6]["row_space"]),
            (&serde_json::json!("shared_gate_up"), &serde_json::json!([2, GATE_UP]), &serde_json::json!("step"))
        );
        assert_eq!(
            (&files[7]["point"], &files[7]["rows"], &files[7]["shape"], &files[7]["row_space"], &files[7]["step_rows"]),
            (
                &serde_json::json!("routed_gate_up"),
                &serde_json::json!(3),
                &serde_json::json!([3, GATE_UP]),
                &serde_json::json!("expert"),
                &serde_json::Value::Null
            )
        );
        assert_eq!(std::fs::read(epoch.join("layer-41/routed_gate_up.bin")).unwrap(), routed_gate_up);
        assert_eq!(
            (&files[8]["path"], &files[8]["rows"], &files[8]["shape"], &files[8]["step_rows"]),
            (&serde_json::json!("final_norm.bin"), &serde_json::json!(1), &serde_json::json!([1, HIDDEN]), &serde_json::json!([1]))
        );
        assert_eq!(std::fs::read(epoch.join("final_norm.bin")).unwrap(), head);
        // A step of no rows (an idle rank) still leaves its index.
        let mut idle = Dump::open(config(root.to_str().unwrap(), "0,1", "4").unwrap().unwrap(), 5).unwrap();
        assert!(idle.begin_epoch(4, &[], false).unwrap());
        assert!(idle.store(Some(0), Point::XIn, &[]).is_err());
        // Format 4: an idle rank's experts may still hold other ranks' rows, or none.
        idle.store_expert_rows(1, Point::RoutedGateUp, &[], 0).unwrap();
        idle.store_expert_rows(1, Point::RoutedGateUpRows, &[7; 12], 1).unwrap();
        idle.finish_epoch().unwrap();
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("rank-5/epoch-4/index.json")).unwrap()).unwrap();
        let files = index["files"].as_array().unwrap();
        assert_eq!((&index["rows"], files.len()), (&serde_json::json!(0), 2));
        assert_eq!((&files[0]["shape"], &files[0]["bytes"]), (&serde_json::json!([0, GATE_UP]), &serde_json::json!(0)));
        assert_eq!(files[0]["sha256"], crate::mtp_head::sha256_hex(&[]));
        assert_eq!((&files[1]["shape"], &files[1]["row_space"]), (&serde_json::json!([1, 3]), &serde_json::json!("expert")));
        let mut empty = Dump::open(config(root.to_str().unwrap(), "0", "4").unwrap().unwrap(), 6).unwrap();
        assert!(empty.begin_epoch(4, &[], false).unwrap());
        empty.finish_epoch().unwrap();
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("rank-6/epoch-4/index.json")).unwrap()).unwrap();
        assert_eq!((&index["rows"], &index["files"]), (&serde_json::json!(0), &serde_json::json!([])));
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn ends_of(counts: &[usize]) -> Vec<i32> {
        let mut start = 0;
        counts
            .iter()
            .map(|&count| {
                let end = start + count;
                start = end.div_ceil(128) * 128;
                end as i32
            })
            .collect()
    }

    /// Format 4: the blocks follow the scatter's ends (each expert's start advanced once per routed
    /// row) with DeepEP's 128-row alignment; marked ends mean no rows; anything else is refused.
    #[test]
    fn expert_blocks_follow_the_scatters_ends() {
        let mut counts = [0usize; LOCAL_EXPERTS];
        counts[0] = 3;
        counts[2] = 128;
        counts[5] = 129;
        counts[LOCAL_EXPERTS - 1] = 1;
        let ends = ends_of(&counts);
        let blocks = expert_blocks(&ends, 139_264).unwrap().unwrap();
        assert_eq!(blocks[0], ExpertBlock { start: 0, end: 3, aligned_end: 128 });
        assert_eq!(blocks[1], ExpertBlock { start: 128, end: 128, aligned_end: 128 });
        assert_eq!(blocks[2], ExpertBlock { start: 128, end: 256, aligned_end: 256 });
        assert_eq!(blocks[5], ExpertBlock { start: 256, end: 385, aligned_end: 512 });
        assert_eq!(blocks[LOCAL_EXPERTS - 1], ExpertBlock { start: 512, end: 513, aligned_end: 640 });
        assert_eq!(routed_rows(&blocks).len(), 3 + 128 + 129 + 1);
        assert_eq!(&routed_rows(&blocks)[..4], &[(0, 0), (1, 0), (2, 0), (128, 2)]);
        assert_eq!(routed_rows(&blocks).last(), Some(&(512, LOCAL_EXPERTS - 1)));
        assert_eq!(expert_blocks(&[UNWRITTEN_END; LOCAL_EXPERTS], 139_264).unwrap(), None, "no rows this pass");
        assert!(expert_blocks(&ends, 639).is_err(), "a round beyond the workspace");
        assert_eq!(expert_blocks(&ends, 640).unwrap().unwrap().last().unwrap().aligned_end, 640);
        let mut partly = ends.clone();
        partly[7] = UNWRITTEN_END;
        assert!(expert_blocks(&partly, 139_264).is_err(), "a partly marked set");
        let mut decreasing = ends.clone();
        decreasing[6] = 300;
        assert!(expert_blocks(&decreasing, 139_264).is_err(), "an end before its start");
        assert!(expert_blocks(&[0; LOCAL_EXPERTS], 139_264).is_err(), "written ends without a routed row");
        assert!(expert_blocks(&ends[..LOCAL_EXPERTS - 1], 139_264).is_err());
    }

    /// Format 4: the group map must name each block's expert on every row of the block, padding
    /// included; a disagreement (another alignment, stale ends) is refused.
    #[test]
    fn the_group_map_must_agree_with_the_blocks() {
        let mut counts = [0usize; LOCAL_EXPERTS];
        counts[1] = 2;
        counts[4] = 130;
        let blocks = expert_blocks(&ends_of(&counts), 139_264).unwrap().unwrap();
        let mut groups: Vec<i32> = vec![1; 128];
        groups.extend(std::iter::repeat_n(4, 256));
        check_groups(&blocks, &groups).unwrap();
        assert!(check_groups(&blocks, &groups[..383]).is_err());
        let mut wrong = groups.clone();
        wrong[200] = 5;
        assert!(check_groups(&blocks, &wrong).is_err());
        let mut padding = groups.clone();
        padding[127] = -1;
        assert!(check_groups(&blocks, &padding).is_err(), "padding rows belong to the block's expert");
    }

    /// Format 4: an idle rank's dummy row (all-zero A, routed to the global experts 0..TOP_K) is flagged
    /// on rank 0's experts 0..TOP_K only; a nonzero A row, another expert or another rank is not.
    #[test]
    fn the_row_map_flags_the_idle_ranks_dummy_rows() {
        let last_dummy = TOP_K - 1;
        let rows = [(0, 0), (1, 0), (128, last_dummy), (256, TOP_K), (384, LOCAL_EXPERTS - 1)];
        let mut input = vec![0u8; rows.len() * HIDDEN];
        input[HIDDEN + HIDDEN - 1] = 0x38; // row 1: one nonzero element (1.0)
        let flags = |rank| -> Vec<i32> { little_endian_i32(&row_map(rank, &rows, &input).unwrap()) };
        let last_i = last_dummy as i32;
        assert_eq!(flags(0), [0, 0, 1, 1, 0, 0, 128, last_i, 1, 256, TOP_K as i32, 0, 384, (LOCAL_EXPERTS - 1) as i32, 0]);
        assert_eq!(flags(3), [0, 0, 0, 1, 0, 0, 128, last_i, 0, 256, TOP_K as i32, 0, 384, (LOCAL_EXPERTS - 1) as i32, 0]);
        assert!(row_map(0, &rows, &input[1..]).is_err());
        assert_eq!(row_map(0, &[], &[]).unwrap(), Vec::<u8>::new());
        assert_eq!(Point::RoutedGateUpRows.bytes(5), 5 * 3 * 4);
    }

    /// Format 4: the scale words of the routed rows, row-major, from the MN-major workspace layout.
    #[test]
    fn scale_words_are_gathered_row_major_from_the_mn_major_layout() {
        let total = 256;
        // Word w of row r holds w * 1000 + r.
        let words: Vec<u8> = (0..SCALE_WORDS * total)
            .flat_map(|i| ((i / total * 1000 + i % total) as i32).to_le_bytes())
            .collect();
        let out = little_endian_i32(&gather_scale_words(&words, total, &[(5, 0), (130, 3)]).unwrap());
        let want: Vec<i32> = [5, 130].iter().flat_map(|&r| (0..SCALE_WORDS as i32).map(move |w| w * 1000 + r)).collect();
        assert_eq!(out, want);
        assert!(gather_scale_words(&words, total, &[(256, 0)]).is_err());
        assert!(gather_scale_words(&words[4..], total, &[(0, 0)]).is_err());
        assert_eq!(gather_scale_words(&words, total, &[]).unwrap(), Vec::<u8>::new());
    }
}
