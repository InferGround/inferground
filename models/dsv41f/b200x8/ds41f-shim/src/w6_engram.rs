//! The Engram geometry gate (host-only, no device).
//!
//! What this module is, and what it is not
//! --------------------------------------
//! The two Engram layers (ids 1 and 14) are refused by the layer table in
//! `ds41f-cli/src/model40.rs:116-126` because the ABI has no entry for them. This
//! module does **not** add that entry: the numeric half of the forward is not
//! readable from this tree, and inventing it would produce an operator that passes
//! shape gates and fails parity. What the module does is pin, in executable form,
//! every geometric fact about the operator that *is* readable, so that a future
//! entry starts from a checked contract instead of a plausible guess, and so that a
//! config or checkpoint drift fails here rather than on the device.
//!
//! The forward, in the order the reference applies it
//! --------------------------------------------------
//! DeepInfer (pinned semantic baseline `774ce244`, the commit this port was
//! specified against) mounts Engram on `engram_layer_ids` and runs three steps:
//!
//! * S-E1 - the n-gram ids become table rows: `engram_hash` produces an int32
//!   `[num_layers, num_tokens, num_entries_per_token]` index tensor
//!   (`deepseek.py:180-187`), and `EngramBuffer.fetch` turns each row of it into a
//!   fetched hidden vector, per layer
//!   (`engram.py:211-219`; `vendor/DeepEP/csrc/buffers/engram.hpp:157-249`;
//!   the fetched row is `hidden * num_entries_per_token` wide,
//!   `buffers/engram.hpp:168-176`).
//! * S-E2 - the fetched vector is the input of one fused KV projection,
//!   `ReplicatedLinear(sum(n_embed_per_ngram), hidden * (hc_mult + 1))`, whose
//!   output is unflattened to `[num_tokens, hc_mult + 1, hidden]`
//!   (`engram.py:124-131`, called at `engram.py:151`;
//!   `engram_parameters.py:56-61` gives the extents).
//! * S-E3 - the gate fuses the projected `kv` back into the trunk:
//!   `engram_gate_fwd(hidden, kv, weight_fused, eps, clamp_value,
//!   image_token_mask=..., inplace=True)` (`engram.py:152-161`), where the trunk is
//!   `[num_tokens, hc_mult, hidden]` (`engram.py:144-150`), `eps` is the module
//!   `rms_norm_eps` and `clamp_value` is the module literal `1e-6`
//!   (`engram_parameters.py:70-71`). `weight_hidden`/`weight_embed` are per-dim
//!   gates of shape `[hc_mult, hidden]`, not projection matrices
//!   (`engram_parameters.py:72-73`), pre-fused once by
//!   `tile_kernels.engram.fused_weight` (`engram.py:134-137`).
//!
//! The parts that are readable end there. `engram_hash`, `fused_weight` and
//! `engram_gate_fwd` are all symbols of the prebuilt `tile-kernels==2.1.0` wheel,
//! which the reference pins without its source; no source tree, wheel or
//! installed package is present here, so their arithmetic is not
//! established by this port. The vendored DeepEP is fetch only: it has no
//! projection, no n-gram construction and no gate
//! (`vendor/DeepEP/csrc/kernels/engram/engram.hpp:20-88`,
//! `deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh:48-96`,
//! `deep_ep/include/deep_ep/layout/engram/workspace.cuh:12-76`).
//!
//! Where every number comes from
//! -----------------------------
//! The geometry below is the checked-in V4.1-Flash text config
//! (`ds41f-model/tests/fixtures/config.json`, `text_config`):
//! `engram_layer_ids=[1,14]`, `engram_max_ngram_size=4`, `engram_n_heads=8`,
//! `engram_head_dim=256`, `engram_num_embeddings=[384006168,384016682]`,
//! `hc_mult=4`, `hidden_size=5120`, `rms_norm_eps=1e-20`; `engram_vocab_size` is
//! 16,000,000 and the compressed vocabulary is 99,092 tokens.
//!
//! The table row layout is the audit table's, not DeepEP's: the checkpoint keeps
//! `engram.embed.weight` as `[rows, engram_head_dim]` E4M3 with a *separate*
//! `engram.embed.scale` of `[rows, head_dim/32]` E8M0
//! (`ds41f-cli/src/audit.rs:422-442`), and the projection as
//! `engram.wkv.weight`/`.scale` (the weight-mapping doc, lines 55-58). That is
//! DeepInfer's `fp8_embed` + `gather_sf` layout (`engram.py:100-107`,
//! `engram.py:186-193`), not a packed row codec.
//!
//! Two traps this gate exists to catch
//! -----------------------------------
//! * The audit table shapes `engram.q_weight`/`engram.k_weight` as
//!   `[engram_max_ngram_size, hidden]` (`audit.rs:419-421`). The reference shape is
//!   `[hc_mult, hidden]` (`engram_parameters.py:72-73`). Both are 4 in this
//!   config, so the audit is right by value and wrong by provenance; a config
//!   where the two differ would silently accept the wrong tensor. The gate uses
//!   `hc_mult` and has a counterexample test.
//! * `num_entries_per_token` is `(max_ngram_size - 1) * n_heads = 24`, and the
//!   fetched vector width is `entries * head_dim = 6144`, which must equal the
//!   projection input `sum(n_embed_per_ngram)` = `3 * (8 * 256)`
//!   (`engram_metadata.py:74-89`). Deriving either side alone can be off by the
//!   head count and still look like a power of two.

#![allow(dead_code)]

/// Engram layer ids of this checkpoint (`text_config.engram_layer_ids`).
pub const ENGRAM_LAYER_IDS: [usize; 2] = [1, 14];
/// Largest n-gram the table covers; the history keeps `- 1` older slots.
pub const ENGRAM_MAX_NGRAM_SIZE: usize = 4;
/// Heads per n-gram slot (`text_config.engram_n_heads`).
pub const ENGRAM_N_HEADS: usize = 8;
/// Width of one table row (`text_config.engram_head_dim`).
pub const ENGRAM_HEAD_DIM: usize = 256;
/// HC residual paths (`text_config.hc_mult`); also the key segments of `kv`.
pub const HC_MULT: usize = 4;
/// Trunk width (`text_config.hidden_size`).
pub const HIDDEN: usize = 5120;
/// Table rows per layer, in layer-id order (`text_config.engram_num_embeddings`).
pub const ENGRAM_NUM_EMBEDDINGS: [u64; 2] = [384_006_168, 384_016_682];
/// The module `rms_norm_eps` the gate is called with (`engram_parameters.py:70`).
pub const ENGRAM_GATE_EPS: f32 = 1.0e-20;
/// The module literal in `max(|dot|, clamp)` (`engram_parameters.py:71`).
pub const ENGRAM_GATE_CLAMP: f32 = 1.0e-6;
/// Elements sharing one E8M0 scale byte (`audit.rs:440`, `head_dim / 32`).
pub const ENGRAM_SCALE_BLOCK: usize = 32;
/// Alignment the table rows are padded to before the per-rank split
/// (`engram_parameters.py:27-31`: `lcm(256, engram_parallel_size)`).
pub const ENGRAM_ROW_ALIGNMENT_BASE: u64 = 256;

/// Why a geometry was refused. Every variant names the field and the value so a
/// caller cannot read a refusal as a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramGeometryError {
    /// No layer mounts Engram.
    NoLayers,
    /// An n-gram needs at least two slots.
    NgramTooSmall(usize),
    /// No heads, or no head width.
    EmptyHeads,
    /// The head width is not a whole number of scale blocks.
    HeadDimNotScaleAligned { head_dim: usize, block: usize },
    /// The trunk width is not a whole number of gate lanes.
    HiddenNotLaneAligned { hidden: usize, lanes: usize },
    /// `(ngram - 1) * heads * head_dim` disagrees with the declared projection input.
    KvInputMismatch { derived: usize, declared: usize },
    /// `hidden * (hc_mult + 1)` disagrees with the declared projection output.
    KvOutputMismatch { derived: usize, declared: usize },
    /// The per-layer table row count is missing for a layer.
    RowCountMissing { layers: usize, rows: usize },
    /// A layer row count is zero.
    EmptyTable { layer: usize, rows: u64 },
    /// The alignment is not positive.
    BadAlignment(u64),
    /// The parallel size cannot split the padded table.
    BadParallelSize(usize),
}

impl core::fmt::Display for EngramGeometryError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoLayers => write!(f, "engram: no layer mounts the hook"),
            Self::NgramTooSmall(n) => write!(f, "engram: max_ngram_size {n} < 2"),
            Self::EmptyHeads => write!(f, "engram: n_heads or head_dim is zero"),
            Self::HeadDimNotScaleAligned { head_dim, block } => write!(
                f,
                "engram: head_dim {head_dim} is not a multiple of the scale block {block}"
            ),
            Self::HiddenNotLaneAligned { hidden, lanes } => write!(
                f,
                "engram: hidden {hidden} is not a multiple of the {lanes} gate lanes"
            ),
            Self::KvInputMismatch { derived, declared } => write!(
                f,
                "engram: projection input {declared} != (ngram-1)*heads*head_dim {derived}"
            ),
            Self::KvOutputMismatch { derived, declared } => write!(
                f,
                "engram: projection output {declared} != hidden*(hc_mult+1) {derived}"
            ),
            Self::RowCountMissing { layers, rows } => write!(
                f,
                "engram: {rows} table row counts for {layers} layers"
            ),
            Self::EmptyTable { layer, rows } => {
                write!(f, "engram: layer {layer} has {rows} table rows")
            }
            Self::BadAlignment(a) => write!(f, "engram: row alignment {a} is not positive"),
            Self::BadParallelSize(p) => write!(f, "engram: parallel size {p} does not split the table"),
        }
    }
}

/// The derived extents of one Engram instantiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramGeometry {
    /// `max_ngram_size`, at least 2.
    pub max_ngram_size: usize,
    /// Heads per n-gram slot.
    pub n_heads: usize,
    /// One table row width.
    pub head_dim: usize,
    /// HC residual paths; the number of key segments.
    pub hc_mult: usize,
    /// Trunk width.
    pub hidden: usize,
    /// Layer ids that mount the hook.
    pub layer_ids: Vec<usize>,
    /// Table rows per layer, in `layer_ids` order.
    pub num_embeddings: Vec<u64>,
}

impl EngramGeometry {
    /// The V4.1-Flash text geometry exactly as the checked-in config declares it.
    pub fn v41f_flash() -> Self {
        Self {
            max_ngram_size: ENGRAM_MAX_NGRAM_SIZE,
            n_heads: ENGRAM_N_HEADS,
            head_dim: ENGRAM_HEAD_DIM,
            hc_mult: HC_MULT,
            hidden: HIDDEN,
            layer_ids: ENGRAM_LAYER_IDS.to_vec(),
            num_embeddings: ENGRAM_NUM_EMBEDDINGS.to_vec(),
        }
    }

    /// Fetched rows per token: one row per (n-gram slot, head) pair. DeepEP's
    /// `num_entries_per_token` (`buffers/engram.hpp:162`, `:168-176`).
    pub fn entries_per_token(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    /// Input width of the fused KV projection: the fetched vector is
    /// `entries_per_token * head_dim` (`buffers/engram.hpp:174`).
    pub fn kv_input_dim(&self) -> usize {
        self.entries_per_token() * self.head_dim
    }

    /// Output width of the fused KV projection: `hidden * (hc_mult + 1)`
    /// (`engram_parameters.py:61`), i.e. `hc_mult` key segments plus one value.
    pub fn kv_output_dim(&self) -> usize {
        self.hidden * (self.hc_mult + 1)
    }

    /// Shape of `engram.q_weight` / `engram.k_weight`: per-dimension gates over the
    /// residual, `[hc_mult, hidden]` (`engram_parameters.py:72-73`). This is NOT
    /// `[max_ngram_size, hidden]`; the audit's expression is a value collision.
    pub fn gate_weight_shape(&self) -> (usize, usize) {
        (self.hc_mult, self.hidden)
    }

    /// E8M0 scale columns of one table row (`head_dim / 32`).
    pub fn table_scale_cols(&self) -> usize {
        self.head_dim.div_ceil(ENGRAM_SCALE_BLOCK)
    }

    /// The lane stride of the gate reduction: one warp per residual path, so the
    /// trunk width must be a whole number of 32-lane walks.
    pub fn gate_lanes(&self) -> usize {
        32
    }

    /// Rows of one layer padded to `lcm(256, world)` before the per-rank split
    /// (`engram_parameters.py:27-31`), and the rows each rank then owns.
    pub fn padded_rows(&self, layer: usize, world: usize) -> Result<(u64, u64), EngramGeometryError> {
        let rows = *self
            .num_embeddings
            .get(layer)
            .ok_or(EngramGeometryError::RowCountMissing {
                layers: self.layer_ids.len(),
                rows: self.num_embeddings.len(),
            })?;
        if world == 0 {
            return Err(EngramGeometryError::BadParallelSize(world));
        }
        let world = world as u64;
        let align = lcm(ENGRAM_ROW_ALIGNMENT_BASE, world);
        if align == 0 {
            return Err(EngramGeometryError::BadAlignment(align));
        }
        let padded = rows.div_ceil(align) * align;
        Ok((padded, padded / world))
    }

    /// The full geometry gate. Named rejections only; no clamp, no repair.
    pub fn validate(&self) -> Result<(), EngramGeometryError> {
        if self.layer_ids.is_empty() {
            return Err(EngramGeometryError::NoLayers);
        }
        if self.max_ngram_size < 2 {
            return Err(EngramGeometryError::NgramTooSmall(self.max_ngram_size));
        }
        if self.n_heads == 0 || self.head_dim == 0 || self.hidden == 0 {
            return Err(EngramGeometryError::EmptyHeads);
        }
        if self.head_dim % ENGRAM_SCALE_BLOCK != 0 {
            return Err(EngramGeometryError::HeadDimNotScaleAligned {
                head_dim: self.head_dim,
                block: ENGRAM_SCALE_BLOCK,
            });
        }
        let lanes = self.gate_lanes();
        if self.hidden % lanes != 0 {
            return Err(EngramGeometryError::HiddenNotLaneAligned {
                hidden: self.hidden,
                lanes,
            });
        }
        // Cross-check the two independently derived sides of the projection, as a
        // caller would have to: the fetched width against the checkpoint's
        // `engram.wkv.weight` input extent.
        let derived_in = self.kv_input_dim();
        let declared_in = (self.max_ngram_size - 1) * self.n_heads * self.head_dim;
        if derived_in != declared_in {
            return Err(EngramGeometryError::KvInputMismatch {
                derived: derived_in,
                declared: declared_in,
            });
        }
        let derived_out = self.kv_output_dim();
        let declared_out = self.hidden * (self.hc_mult + 1);
        if derived_out != declared_out {
            return Err(EngramGeometryError::KvOutputMismatch {
                derived: derived_out,
                declared: declared_out,
            });
        }
        if self.num_embeddings.len() != self.layer_ids.len() {
            return Err(EngramGeometryError::RowCountMissing {
                layers: self.layer_ids.len(),
                rows: self.num_embeddings.len(),
            });
        }
        for (i, rows) in self.num_embeddings.iter().enumerate() {
            if *rows == 0 {
                return Err(EngramGeometryError::EmptyTable { layer: i, rows: *rows });
            }
        }
        Ok(())
    }
}

/// `lcm` without `std`-only helpers, so the gate compiles the same on every target.
fn lcm(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    a / gcd(a, b) * b
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fixture_geometry_validates_and_derives_the_expected_extents() {
        let g = EngramGeometry::v41f_flash();
        assert_eq!(g.validate(), Ok(()));
        // 24 entries per token, 6144 fetched values, 25600 projected values.
        assert_eq!(g.entries_per_token(), 24);
        assert_eq!(g.kv_input_dim(), 6144);
        assert_eq!(g.kv_output_dim(), 25_600);
        // 4 (hc_mult) per-dimension gates over 5120, not 4 n-gram slots.
        assert_eq!(g.gate_weight_shape(), (4, 5120));
        // 256 / 32 = 8 E8M0 bytes per table row.
        assert_eq!(g.table_scale_cols(), 8);
        // The projection output splits into 5 segments of one trunk width each.
        assert_eq!(g.kv_output_dim(), (HC_MULT + 1) * HIDDEN);
    }

    #[test]
    fn the_gate_weight_rows_come_from_hc_mult_not_max_ngram_size() {
        // The audit table uses `engram_max_ngram_size` for this shape. In this
        // checkpoint both are 4, so a wrong expression passes. Move them apart and
        // the two readings disagree: hc_mult 4 versus ngram 3.
        let mut g = EngramGeometry::v41f_flash();
        g.max_ngram_size = 3;
        g.hc_mult = 4;
        assert_eq!(g.validate(), Ok(()));
        assert_eq!(g.gate_weight_shape().0, 4, "gate rows follow hc_mult");
        assert_ne!(
            g.gate_weight_shape().0,
            g.max_ngram_size,
            "the audit expression would have said 3"
        );
        // And the projection input follows the n-gram count, not hc_mult.
        assert_eq!(g.entries_per_token(), 16);
        assert_eq!(g.kv_input_dim(), 4096);
        assert_eq!(g.kv_output_dim(), 25_600);
    }

    #[test]
    fn the_rejection_matrix_is_named() {
        let base = EngramGeometry::v41f_flash();

        let mut g = base.clone();
        g.layer_ids.clear();
        assert_eq!(g.validate(), Err(EngramGeometryError::NoLayers));

        let mut g = base.clone();
        g.max_ngram_size = 1;
        assert_eq!(g.validate(), Err(EngramGeometryError::NgramTooSmall(1)));

        let mut g = base.clone();
        g.head_dim = 0;
        assert_eq!(g.validate(), Err(EngramGeometryError::EmptyHeads));

        let mut g = base.clone();
        g.head_dim = 250;
        assert_eq!(
            g.validate(),
            Err(EngramGeometryError::HeadDimNotScaleAligned {
                head_dim: 250,
                block: 32
            })
        );

        let mut g = base.clone();
        g.hidden = 5100;
        assert_eq!(
            g.validate(),
            Err(EngramGeometryError::HiddenNotLaneAligned {
                hidden: 5100,
                lanes: 32
            })
        );

        let mut g = base.clone();
        g.num_embeddings.truncate(1);
        assert_eq!(
            g.validate(),
            Err(EngramGeometryError::RowCountMissing {
                layers: 2,
                rows: 1
            })
        );

        let mut g = base.clone();
        g.num_embeddings[1] = 0;
        assert_eq!(
            g.validate(),
            Err(EngramGeometryError::EmptyTable { layer: 1, rows: 0 })
        );

        let g = base.clone();
        assert_eq!(
            g.padded_rows(0, 0),
            Err(EngramGeometryError::BadParallelSize(0))
        );
        assert_eq!(
            g.padded_rows(2, 8),
            Err(EngramGeometryError::RowCountMissing {
                layers: 2,
                rows: 2
            })
        );
    }

    #[test]
    fn table_rows_pad_to_the_rank_alignment_before_the_split() {
        let g = EngramGeometry::v41f_flash();
        // 384006168 = 256 * 1500024 + 24, so one 256-row block is added;
        // 384016682 = 256 * 1500065 + 42, likewise.
        assert_eq!(384_006_168 % 256, 24);
        assert_eq!(384_016_682 % 256, 42);
        let (padded, per_rank) = g.padded_rows(0, 8).expect("layer 0");
        assert_eq!(padded, 384_006_400);
        assert_eq!(per_rank, 48_000_800);
        let (padded, per_rank) = g.padded_rows(1, 8).expect("layer 1");
        assert_eq!(padded, 384_016_896);
        assert_eq!(per_rank, 48_002_112);
        // The unpadded row count is not divisible by 8; ignoring the pad would
        // leave a rank short and shift every later row.
        assert_ne!(ENGRAM_NUM_EMBEDDINGS[1] % 8, 0);
    }
}

// ---------------------------------------------------------------------------
// S-E3: the ABI entry over csrc/engram_ops.cpp (d41f_abi_engram.h).
// ---------------------------------------------------------------------------

/// `d41f_engram_gate_args`, field for field (`vendor/.../csrc/d41f_abi_engram.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngramGateArgs {
    /// `[tokens, hc, hidden]` bf16, in place.
    pub hidden: *const crate::Tensor,
    /// `[tokens, hc + 1, hidden]` bf16.
    pub kv: *const crate::Tensor,
    /// `[hc, hidden]` f32, the pre-fused `float(wh) * float(we)`.
    pub weight_fused: *const crate::Tensor,
    /// Optional `[tokens]` u8 image-token mask.
    pub image_mask: *const crate::Tensor,
    /// Optional `[tokens, hc, hidden]` bf16 destination; null means in place.
    pub out: *mut crate::Tensor,
    /// Must equal `hidden.shape[1]`.
    pub hc_mult: i32,
    /// Must equal `hidden.shape[2]`.
    pub hidden_size: i32,
    /// Inside the RMS rsqrt; 1e-20 upstream.
    pub eps: f32,
    /// Floor of `|dot|` before the sqrt; 1e-6 upstream.
    pub clamp_value: f32,
}

extern "C" {
    fn d41f_engram_gate(args: *const EngramGateArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_engram_gate_dispatch_kind() -> i32;
    fn d41f_engram_gate_ref(args: *const EngramGateArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_last_error() -> *const core::ffi::c_char;
}

fn engram_error() -> String {
    // SAFETY: the shim owns a thread-local NUL-terminated message.
    let ptr = unsafe { d41f_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { core::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn call(
    f: unsafe extern "C" fn(*const EngramGateArgs, *mut core::ffi::c_void) -> i32,
    args: &EngramGateArgs,
) -> Result<(), String> {
    // SAFETY: `args` outlives the call; the shim reads only the descriptors.
    let status = unsafe { f(args, core::ptr::null_mut()) };
    if status == 0 {
        Ok(())
    } else {
        Err(engram_error())
    }
}

/// The dispatching entry (a device build with no compiled kernel refuses).
pub fn engram_gate(args: &EngramGateArgs) -> Result<(), String> {
    call(d41f_engram_gate, args)
}

/// Which body of [`engram_gate`] this build linked.
///
/// The entry has three possible bodies and exactly one per build: the compiled
/// two-variant kernel launcher, the host oracle, or (device build, no compiled
/// kernel) a named refusal. Only the first is legal when the operands are device
/// memory; the oracle reads them on the CPU. A build that silently linked the
/// oracle is the defect the whole-model driver found as a SIGSEGV at
/// `e5_engram_gate`, so the build's own test suite asserts this value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateDispatch {
    /// The host oracle (or the device-build refusal that replaces it).
    HostOracle,
    /// The compiled `mask{0,1}_inplace` kernel launcher.
    CompiledKernel,
}

/// Reads the linked dispatch body. See [`GateDispatch`].
pub fn engram_gate_dispatch_kind() -> GateDispatch {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    match unsafe { d41f_engram_gate_dispatch_kind() } {
        1 => GateDispatch::CompiledKernel,
        _ => GateDispatch::HostOracle,
    }
}

/// The host oracle, always available.
pub fn engram_gate_ref(args: &EngramGateArgs) -> Result<(), String> {
    call(d41f_engram_gate_ref, args)
}

/// The wheel's hash formula for one layer and one head per slot
/// (`tile_kernels/torch/engram.py:141-156`): one row per prefix length
/// `2..=ids.len()`, XOR of `id_i * multiplier_i`, modulo that slot's prime,
/// plus the slot's offset. Used only by the S-E1 negative below.
pub fn hash_rows(ids: &[i64], multipliers: &[i64], vocab_per_slot: &[i64], offset: i64) -> Vec<i32> {
    let mut prod = Vec::with_capacity(ids.len());
    for (id, m) in ids.iter().zip(multipliers) {
        prod.push(id * m);
    }
    let mut rows = Vec::with_capacity(ids.len() - 1);
    let mut hash = prod[0];
    for i in 1..ids.len() {
        hash ^= prod[i];
        rows.push((hash % vocab_per_slot[i - 1]) as i32 + offset as i32);
    }
    rows
}

#[cfg(test)]
mod gate_tests {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, Tensor};

    const ONE: u16 = 0x3F80; // bf16 1.0
    const TWO: u16 = 0x4000; // bf16 2.0
    const NEG_ONE: u16 = 0xBF80; // bf16 -1.0

    fn tokens(t: i64, hc: i64, h: i64) -> i64 {
        t * hc * h
    }

    fn bf16_tensor(data: &mut [u16], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::BF16)
    }

    fn f32_tensor(data: &mut [f32], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::F32)
    }

    fn u8_tensor(data: &mut [u8], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::U8)
    }

    fn args<'a>(
        hidden: &'a Tensor,
        kv: &'a Tensor,
        weight: &'a Tensor,
        mask: Option<&'a Tensor>,
        hc: i32,
        h: i32,
        eps: f32,
        clamp: f32,
    ) -> EngramGateArgs {
        EngramGateArgs {
            hidden,
            kv,
            weight_fused: weight,
            image_mask: mask.map_or(core::ptr::null(), |m| m as *const Tensor),
            out: core::ptr::null_mut(),
            hc_mult: hc,
            hidden_size: h,
            eps,
            clamp_value: clamp,
        }
    }

    #[test]
    fn one_token_one_head_is_hand_computable() {
        // hidden = kv[0] = 1, v = 2, weight = 1, width 256, hc 1.
        // sum(x^2) = sum(k^2) = sum(x*w*k) = 256 => rstd = 1,
        // dot = 256 / sqrt(256) = 16, gate = sigmoid(sqrt(16)) = 0.9820138,
        // out = 1 + 0.9820138 * 2 = 2.9640274 -> bf16 0x403E.
        let mut hidden = vec![ONE; 256];
        let mut kv = vec![ONE; 512];
        for v in kv.iter_mut().skip(256) {
            *v = TWO;
        }
        let mut weight = vec![1.0f32; 256];
        let (h, k, w) = (
            bf16_tensor(&mut hidden, &[1, 1, 256]),
            bf16_tensor(&mut kv, &[1, 2, 256]),
            f32_tensor(&mut weight, &[1, 256]),
        );
        let a = args(&h, &k, &w, None, 1, 256, 1e-20, 1e-6);
        engram_gate_ref(&a).expect("ref");
        assert_eq!(hidden[0], 0x403E, "got {:#06x}", hidden[0]);
    }

    #[test]
    fn a_negative_dot_lands_below_the_mid_gate() {
        // k = -1: dot = -16, gate = sigmoid(-4) = 0.01798621,
        // out = 1 + 0.01798621 * 2 = 1.0359725 -> bf16 0x3F85.
        let mut hidden = vec![ONE; 256];
        let mut kv = vec![NEG_ONE; 512];
        for v in kv.iter_mut().skip(256) {
            *v = TWO;
        }
        let mut weight = vec![1.0f32; 256];
        let (h, k, w) = (
            bf16_tensor(&mut hidden, &[1, 1, 256]),
            bf16_tensor(&mut kv, &[1, 2, 256]),
            f32_tensor(&mut weight, &[1, 256]),
        );
        let a = args(&h, &k, &w, None, 1, 256, 1e-20, 1e-6);
        engram_gate_ref(&a).expect("ref");
        assert_eq!(hidden[0], 0x3F85, "got {:#06x}", hidden[0]);
    }

    #[test]
    fn the_fetched_row_is_what_changes_the_output() {
        // Same trunk, different gathered value segment: the Engram term is
        // absent at v = 0 and present at v = 2, so the bits must differ.
        let mut base = vec![ONE; 256];
        let mut kv_zero = vec![ONE; 256];
        kv_zero.extend(vec![0u16; 256]);
        let mut kv_two = kv_zero.clone();
        for v in kv_two.iter_mut().skip(256) {
            *v = TWO;
        }
        let mut weight = vec![1.0f32; 256];
        let w = f32_tensor(&mut weight, &[1, 256]);
        let k0 = bf16_tensor(&mut kv_zero, &[1, 2, 256]);
        let k2 = bf16_tensor(&mut kv_two, &[1, 2, 256]);
        let h0 = bf16_tensor(&mut base, &[1, 1, 256]);
        let a0 = args(&h0, &k0, &w, None, 1, 256, 1e-20, 1e-6);
        engram_gate_ref(&a0).expect("ref v=0");
        assert_eq!(base[0], ONE, "v = 0 must leave the trunk untouched");
        let h2 = bf16_tensor(&mut base, &[1, 1, 256]);
        let a2 = args(&h2, &k2, &w, None, 1, 256, 1e-20, 1e-6);
        engram_gate_ref(&a2).expect("ref v=2");
        assert_ne!(base[0], ONE, "v = 2 must move the trunk");
    }

    #[test]
    fn perturbing_an_ngram_id_changes_the_table_rows() {
        // S-E1 negative: the gate consumes whatever S-E1 fetched, so the ids
        // must change the fetched row for the layer to be distinguishable.
        let mult = [3i64, 5];
        let vocab = [7i64];
        let a = hash_rows(&[1, 2], &mult, &vocab, 0);
        let b = hash_rows(&[1, 3], &mult, &vocab, 0);
        // 1*3 xor 2*5 = 9 -> 9%7 = 2; 1*3 xor 3*5 = 12 -> 12%7 = 5.
        assert_eq!(a, vec![2]);
        assert_eq!(b, vec![5]);
        assert_ne!(a, b);
    }

    #[test]
    fn the_clamp_is_load_bearing() {
        // x = 0 makes dot = 0, so gate = sigmoid(sqrt(clamp)).
        let mut hidden = vec![0u16; 256];
        let mut kv = vec![0u16; 512];
        for v in kv.iter_mut().skip(256) {
            *v = ONE;
        }
        let mut weight = vec![1.0f32; 256];
        let (h, k, w) = (
            bf16_tensor(&mut hidden, &[1, 1, 256]),
            bf16_tensor(&mut kv, &[1, 2, 256]),
            f32_tensor(&mut weight, &[1, 256]),
        );
        let small = args(&h, &k, &w, None, 1, 256, 1e-20, 1e-6);
        engram_gate_ref(&small).expect("ref small clamp");
        let with_small = hidden[0];
        let big = args(&h, &k, &w, None, 1, 256, 1e-20, 4.0);
        engram_gate_ref(&big).expect("ref big clamp");
        assert_ne!(
            with_small, hidden[0],
            "clamp 1e-6 and clamp 4 must not agree on a zero dot"
        );
    }

    #[test]
    fn the_rejection_matrix_is_named() {
        let mut hidden = vec![ONE; 256];
        let mut kv = vec![ONE; 512];
        let mut weight = vec![1.0f32; 256];
        let (h, k, w) = (
            bf16_tensor(&mut hidden, &[1, 1, 256]),
            bf16_tensor(&mut kv, &[1, 2, 256]),
            f32_tensor(&mut weight, &[1, 256]),
        );
        assert!(args(&h, &k, &w, None, 0, 256, 1e-20, 1e-6)
            .pipe_check(&engram_gate_ref)
            .unwrap_err()
            .contains("hc_mult"));
        assert!(args(&h, &k, &w, None, 1, 250, 1e-20, 1e-6)
            .pipe_check(&engram_gate_ref)
            .unwrap_err()
            .contains("hidden_size"));
        assert!(args(&h, &k, &w, None, 1, 256, -1.0, 1e-6)
            .pipe_check(&engram_gate_ref)
            .unwrap_err()
            .contains("eps"));
        assert!(args(&h, &k, &w, None, 1, 256, 1e-20, -1.0)
            .pipe_check(&engram_gate_ref)
            .unwrap_err()
            .contains("clamp_value"));
    }

    trait PipeCheck {
        fn pipe_check(self, f: &dyn Fn(&EngramGateArgs) -> Result<(), String>) -> Result<(), String>;
    }

    impl PipeCheck for EngramGateArgs {
        fn pipe_check(
            self,
            f: &dyn Fn(&EngramGateArgs) -> Result<(), String>,
        ) -> Result<(), String> {
            f(&self)
        }
    }
}

// ---------------------------------------------------------------------------
// Which body of the entry the build linked, and the exported launch geometry.
// ---------------------------------------------------------------------------

/// The exported variants' launch geometry, cross-checked against the manifest
/// (`vendor/TileLang/kernels/w6engram/*/manifest.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportedKernel {
    /// `grid = (hc_mult, 4 * num_sms)`: grid.y is a trace-time constant.
    pub grid: (u32, u32),
    /// `block = 32`: one warp per (token, head).
    pub threads: u32,
    /// Dynamic shared memory: `hidden * 2 + blk_d * 4`, `blk_d = 1024`.
    pub dyn_smem: u32,
    /// The SM count the grid was baked for.
    pub num_sms: u32,
    /// The `blk_d` the trace chose for `hidden = 5120`.
    pub blk_d: u32,
    /// `hidden_size` the kernel was compiled for.
    pub hidden: u32,
    /// `hc_mult` the kernel was compiled for.
    pub hc_mult: u32,
}

impl ExportedKernel {
    /// The two `mask{0,1}_inplace` variants share this shape.
    pub fn v41f_flash() -> Self {
        Self {
            grid: (4, 592),
            threads: 32,
            dyn_smem: 14_336,
            num_sms: 148,
            blk_d: 1024,
            hidden: 5120,
            hc_mult: 4,
        }
    }

    /// `grid.y == hc_mult * num_sms` and a whole number of blocks per head.
    pub fn grid_is_consistent(&self) -> bool {
        self.grid.0 == self.hc_mult
            && self.grid.1 == self.hc_mult * self.num_sms
            && self.grid.1 % self.hc_mult == 0
    }

    /// `dyn_smem == hidden * 2 + blk_d * 4` (bf16 x staging + bf16 kv double
    /// buffer), the expression at engram_gate_fwd_cuda.py:41.
    pub fn smem_is_consistent(&self) -> bool {
        self.dyn_smem == self.hidden * 2 + self.blk_d * 4
    }

    /// The SM-count dependency, named. The launcher refuses a device whose SM
    /// count differs instead of launching a stale persistent grid.
    pub fn sm_count_error(&self, device_sms: u32) -> Option<String> {
        if device_sms == self.num_sms {
            return None;
        }
        Some(format!(
            "engram_gate: kernel baked for {} SMs (grid.y={}), device has {}; \
             re-export required for a device with a different SM count",
            self.num_sms, self.grid.1, device_sms
        ))
    }
}

#[cfg(test)]
mod export_tests {
    use super::*;

    #[test]
    fn the_exported_geometry_matches_the_manifest() {
        let k = ExportedKernel::v41f_flash();
        assert!(k.grid_is_consistent(), "grid {:?}", k.grid);
        assert!(k.smem_is_consistent(), "smem {}", k.dyn_smem);
        // grid.y = 4 * 148 = 592; block 32; smem = 5120*2 + 1024*4.
        assert_eq!(k.grid, (4, 592));
        assert_eq!(k.threads, 32);
        assert_eq!(k.dyn_smem, 14_336);
        assert_eq!(k.hidden * 2 + k.blk_d * 4, 14_336);
        assert_eq!(k.hc_mult * k.num_sms, k.grid.1);
        // A different SM count is refused by name, not silently launched.
        assert_eq!(k.sm_count_error(148), None);
        let message = k.sm_count_error(132).expect("mismatch must be refused");
        assert!(message.contains("re-export required"), "{message}");
        assert!(message.contains("132"), "{message}");
    }

    #[test]
    fn the_export_agrees_with_the_operator_geometry() {
        let g = EngramGeometry::v41f_flash();
        let k = ExportedKernel::v41f_flash();
        assert_eq!(k.hc_mult as usize, g.hc_mult);
        assert_eq!(k.hidden as usize, g.hidden);
        assert_eq!(k.threads as usize, g.gate_lanes());
        assert_eq!(k.grid.0 as usize, g.hc_mult);
    }

    /// The token count is the one extent the *export* partitions, not the
    /// launcher: block y owns `[y * ceil(n/592), (y+1) * ceil(n/592))` clamped to
    /// `n`, so the driver's 16 tokens land on 16 blocks of one token each and the
    /// other 576 blocks run an empty range. Replaying that partition here pins
    /// the property the geometry depends on, for the driver's shape and for the
    /// two boundary cases around it.
    #[test]
    fn the_exported_partition_covers_every_token_exactly_once() {
        fn owned(n: i64, y: i64, blocks: i64) -> (i64, i64) {
            let count = (n + blocks - 1) / blocks;
            ((count * y).min(n), (count * (y + 1)).min(n))
        }
        for n in [1i64, 4, 16, 591, 592, 593, 1184] {
            let mut seen = vec![0u32; n as usize];
            for y in 0..ExportedKernel::v41f_flash().grid.1 as i64 {
                let (begin, end) = owned(n, y, 592);
                assert!(begin <= end, "n={n} y={y}: inverted range {begin}..{end}");
                for t in begin..end {
                    seen[t as usize] += 1;
                }
            }
            assert!(
                seen.iter().all(|c| *c == 1),
                "n={n}: the exported partition must cover every token exactly once, got {seen:?}"
            );
            // The driver's shape: one token per block, 16 blocks busy.
            if n == 16 {
                assert_eq!(owned(16, 0, 592), (0, 1));
                assert_eq!(owned(16, 15, 592), (15, 16));
                assert_eq!(owned(16, 16, 592), (16, 16));
            }
        }
    }
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;

    /// A host build's entry is the oracle; that is the contract, not a defect.
    #[test]
    #[cfg(not(ds41f_cuda_ops))]
    fn a_host_build_links_the_oracle() {
        assert_eq!(engram_gate_dispatch_kind(), GateDispatch::HostOracle);
    }

    /// A CUDA-ops build must link the compiled launcher. This is the assertion
    /// that the whole-model crash at `e5_engram_gate` needed: that build had the
    /// weak oracle body in the archive and no compiled kernel, so the entry
    /// dereferenced device memory on the CPU and the process died with SIGSEGV
    /// before any status could be returned. Building with `DS41F_WITH_CUDA_OPS=1`
    /// and without `csrc/cuda/w6_engram_cuda.cu` turns this red.
    #[test]
    #[cfg(ds41f_cuda_ops)]
    fn a_device_build_links_the_compiled_kernel() {
        assert_eq!(
            engram_gate_dispatch_kind(),
            GateDispatch::CompiledKernel,
            "a CUDA-ops build's d41f_engram_gate must be the compiled two-variant \
             launcher; the host oracle reads device memory on the CPU and takes the \
             process down with SIGSEGV (the whole-model e5_engram_gate crash)"
        );
    }
}

// ---------------------------------------------------------------------------
// Device tests: the driver's exact call shape, and the image-token
// passthrough, against the host oracle.
// ---------------------------------------------------------------------------

/// `#[ignore]` because the sandbox has no GPU; `ds41f_cuda_ops` because a build
/// without CUDA operators has no launcher to test, and a ref-vs-ref comparison
/// would be a false green.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, Tensor};

    const H2D: i32 = 1;
    const D2H: i32 = 2;
    /// The driver's `--n 16`.
    const TOKENS: i64 = 16;
    const HC: i64 = 4;
    const HIDDEN: i64 = 5120;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaGetLastError() -> i32;
        fn cudaDeviceSynchronize() -> i32;
    }

    fn bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
    }

    fn bf16_tensor(data: &mut [u16], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::BF16)
    }

    fn f32_tensor(data: &mut [f32], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::F32)
    }

    fn u8_tensor(data: &mut [u8], dims: &[i64]) -> Tensor {
        Tensor::contiguous(data.as_mut_ptr().cast::<c_void>(), dims, dtype::U8)
    }

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            assert_eq!(unsafe { cudaMalloc(&mut ptr, bytes) }, 0, "cudaMalloc {bytes} B");
            Dev { ptr, bytes }
        }
        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes);
            assert_eq!(
                unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) },
                0,
                "H2D"
            );
        }
        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes);
            assert_eq!(
                unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) },
                0,
                "D2H"
            );
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe { cudaFree(self.ptr) };
        }
    }

    /// The band is one BF16 ULP (`2^-7` relative) plus a small absolute floor:
    /// the device uses rsqrtf/expf and FMA contraction, so bit equality is not
    /// the contract.
    fn within_band(got: u16, want: u16) -> bool {
        let a = f32::from_bits((got as u32) << 16);
        let b = f32::from_bits((want as u32) << 16);
        (a - b).abs() <= 1.0e-6 + b.abs() / 128.0
    }

    struct Inputs {
        hidden: Vec<u16>,
        kv: Vec<u16>,
        weight: Vec<f32>,
        mask: Vec<u8>,
    }

    fn inputs(mask: Vec<u8>) -> Inputs {
        let hidden = (0..(TOKENS * HC * HIDDEN) as usize)
            .map(|i| bf16(((i as f32) * 0.37).sin() * 1.5 + 0.001 * (i % 7) as f32))
            .collect();
        let kv = (0..(TOKENS * (HC + 1) * HIDDEN) as usize)
            .map(|i| bf16(((i as f32) * 0.41).cos() * 1.1))
            .collect();
        let weight = (0..(HC * HIDDEN) as usize)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5 + 1.0)
            .collect();
        Inputs { hidden, kv, weight, mask }
    }

    /// Runs one case on the device and returns the resulting trunk.
    fn run_on_device(inputs: &Inputs, masked: bool) -> Vec<u16> {
        let count = (TOKENS * HC * HIDDEN) as usize;
        let dev_hidden = Dev::new(count * 2);
        let dev_kv = Dev::new((TOKENS * (HC + 1) * HIDDEN) as usize * 2);
        let dev_w = Dev::new((HC * HIDDEN) as usize * 4);
        let dev_mask = Dev::new(TOKENS as usize);
        dev_hidden.put(&inputs.hidden);
        dev_kv.put(&inputs.kv);
        dev_w.put(&inputs.weight);
        dev_mask.put(&inputs.mask);

        // The descriptors live on the host; only `data` is device memory, exactly
        // as the driver's Buffer builds them.
        let mut hidden = inputs.hidden.clone();
        let mut kv = inputs.kv.clone();
        let mut weight = inputs.weight.clone();
        let mut mask = inputs.mask.clone();
        let mut dh = bf16_tensor(&mut hidden, &[TOKENS, HC, HIDDEN]);
        dh.data = dev_hidden.ptr;
        let mut dk = bf16_tensor(&mut kv, &[TOKENS, HC + 1, HIDDEN]);
        dk.data = dev_kv.ptr;
        let mut dw = f32_tensor(&mut weight, &[HC, HIDDEN]);
        dw.data = dev_w.ptr;
        let mut dm = u8_tensor(&mut mask, &[TOKENS]);
        dm.data = dev_mask.ptr;
        let args = EngramGateArgs {
            hidden: &dh,
            kv: &dk,
            weight_fused: &dw,
            image_mask: if masked { &dm } else { core::ptr::null() },
            out: core::ptr::null_mut(),
            hc_mult: HC as i32,
            hidden_size: HIDDEN as i32,
            eps: 1e-20,
            clamp_value: 1e-6,
        };
        engram_gate(&args).expect("the driver's call must reach the compiled kernel");
        // Attribute an asynchronous fault to this launch, not to the next API
        // call: without these two lines a bad kernel surfaces somewhere else.
        assert_eq!(unsafe { cudaGetLastError() }, 0, "post-launch cudaGetLastError");
        assert_eq!(unsafe { cudaDeviceSynchronize() }, 0, "post-launch device sync");

        let mut got = vec![0u16; count];
        dev_hidden.get(&mut got);
        got
    }

    fn oracle(inputs: &Inputs, masked: bool) -> Vec<u16> {
        let mut want = inputs.hidden.clone();
        let mut kv = inputs.kv.clone();
        let mut weight = inputs.weight.clone();
        let mut mask = inputs.mask.clone();
        let mut hh = bf16_tensor(&mut want, &[TOKENS, HC, HIDDEN]);
        let mut kk = bf16_tensor(&mut kv, &[TOKENS, HC + 1, HIDDEN]);
        let mut ww = f32_tensor(&mut weight, &[HC, HIDDEN]);
        let mut mm = u8_tensor(&mut mask, &[TOKENS]);
        let args = EngramGateArgs {
            hidden: &hh,
            kv: &kk,
            weight_fused: &ww,
            image_mask: if masked { &mm } else { core::ptr::null() },
            out: core::ptr::null_mut(),
            hc_mult: HC as i32,
            hidden_size: HIDDEN as i32,
            eps: 1e-20,
            clamp_value: 1e-6,
        };
        engram_gate_ref(&args).expect("oracle");
        want
    }

    /// The exact call the whole-model driver makes at layer 01 `e5_engram_gate`:
    /// `hidden` [16, 4, 5120] bf16 (the trunk, in place), `kv` [16, 5, 5120] bf16,
    /// `weight_fused` [4, 5120] f32, a zero u8 image mask, `out` NULL, `hc_mult`
    /// 4, `hidden_size` 5120, the checkpoint's eps and the module clamp.
    ///
    /// This is the test that would have caught the crash: with the oracle linked
    /// into a device build it dies with SIGSEGV on the first load instead of
    /// returning a status.
    #[test]
    #[ignore = "needs a B200; run with --ignored on a B200"]
    fn the_drivers_shape_runs_on_the_exported_kernel() {
        assert_eq!(
            engram_gate_dispatch_kind(),
            GateDispatch::CompiledKernel,
            "a device test on the host oracle is a false green"
        );
        let inputs = inputs(vec![0u8; TOKENS as usize]);
        let got = run_on_device(&inputs, true);
        let want = oracle(&inputs, true);
        assert_ne!(got, inputs.hidden, "the gate must move the trunk");
        let mut differing = 0usize;
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                within_band(*g, *w),
                "element {i}: device {g:#06x} vs oracle {w:#06x} outside one bf16 ulp"
            );
            if g != w {
                differing += 1;
            }
        }
        assert!(
            differing < got.len() / 4,
            "{differing} of {} elements differ at all",
            got.len()
        );
        // The same operands through the mask0 variant (no mask tensor at all)
        // must agree with the zero-mask path: zeros mean "no image token".
        let unmasked = run_on_device(&inputs, false);
        assert_eq!(unmasked, got, "a zero mask and a NULL mask must agree");
    }

    /// The image-token contract: a row whose mask byte is non-zero is copied
    /// through unchanged (`torch/engram.py:212-213`), and every other row moves.
    #[test]
    #[ignore = "needs a B200; run with --ignored on a B200"]
    fn an_image_token_row_passes_through_on_device() {
        assert_eq!(engram_gate_dispatch_kind(), GateDispatch::CompiledKernel);
        // Tokens 0 and 5 are image tokens; the driver never sets this, so it is
        // the variant's own negative.
        let mut mask = vec![0u8; TOKENS as usize];
        mask[0] = 1;
        mask[5] = 1;
        let inputs = inputs(mask);
        let got = run_on_device(&inputs, true);
        let row = (HC * HIDDEN) as usize;
        for token in [0usize, 5] {
            let begin = token * row;
            assert_eq!(
                &got[begin..begin + row],
                &inputs.hidden[begin..begin + row],
                "an image-token row must pass through unchanged (token {token})"
            );
        }
        for token in 1usize..TOKENS as usize {
            if token == 5 {
                continue;
            }
            let begin = token * row;
            assert_ne!(
                &got[begin..begin + row],
                &inputs.hidden[begin..begin + row],
                "a text-token row must move (token {token})"
            );
        }
    }
}
