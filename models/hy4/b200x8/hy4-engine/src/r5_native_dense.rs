//! Rank-owned, prepacked SGLang DeepGEMM projections for the GLM-5.3 trunk.
use crate::forward_device::{r5_widen_on_decode_stream, sync_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::weights::RevertSet;
use crate::{Error, Result};
use hy4_kernels::hy4::{elementwise, r4_group_rows};
use hy4_kernels::host::{DeviceBuf, Event, Stream, current_device_index, d2d_2d_async, d2d_async};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const MAX_ROWS: usize = 64;
/// GLM-5.3 hidden width: the row width of the MoE input frame.
const HIDDEN: usize = 6144;
/// Largest reduction width of a packed projection. 18432 is the Hy4 dense down
/// projection (intermediate width). Only host code depends on it: the three activation
/// scratch buffers of `Scratch::open` and the geometry check of `pack`. The wrapper
/// (`native/r5_deepgemm/dense.c`) takes 512 <= k <= 32768 with k a multiple of 512, and
/// DeepGEMM takes k as a run-time argument (no compiled K, no K-dependent configuration).
/// Extra scratch at 4096 rows: 4096 * 2048 * (2 + 1 +
/// 1/128) bytes, about 25 MB per scratch.
const MAX_K: usize = 18432;
/// Widest output of a packed projection, and the row width of the output scratch: Hy4's dense gate
/// and up (the dense intermediate, 18432), its widest projection. The GLM-5.3 value it replaces,
/// 28672 (an FP8 kv_b, which Hy4 keeps BF16 and never packs), held 80 MiB more scratch at 4096 rows.
pub(crate) const MAX_N: usize = crate::hy4_contract::DENSE_INTERMEDIATE as usize;
const _: () = assert!(MAX_N == 18432);
/// One packed projection's device bytes: the FP8 weight plus one UE8M0 scale byte per row
/// and 128-column block (`pack` allocates `n * k` and `n * (k / 128)`).
pub(crate) const fn packed_bytes(n: usize, k: usize) -> usize {
    n * k + n * (k / 128)
}

/// One BF16 bank's device bytes ([`Runtime::pack_bf16`]): the checkpoint's BF16 weight `[n, k]`.
pub(crate) const fn bf16_bank_bytes(n: usize, k: usize) -> usize {
    n * k * 2
}

/// Every role the capacity path packs for `layer`, from the model contract: QkvA (q_a + kv_a, 2624 x
/// 6144), QueryB (16384 x 2048), AttentionOut (6144 x 16384), AttentionGate (linear_gate, 16384 x
/// 6144) and Down on every layer; on the dense layer DenseGate and DenseUp (18432 x 6144 each) and its
/// Down 6144 x 18432; on the MoE layers the shared expert's GateUp (4096 x 6144) and Down (6144 x
/// 2048); IndexQuery (4096 x 2048) on the full-indexer layers.
pub(crate) const PACKED_ROLES: [Role; 9] = [
    Role::QkvA,
    Role::QueryB,
    Role::AttentionOut,
    Role::AttentionGate,
    Role::Down,
    Role::DenseGate,
    Role::DenseUp,
    Role::GateUp,
    Role::IndexQuery,
];

/// The (n, k) of `role` on `layer` as the capacity path packs it, or `None` where the layer has no
/// such role.
pub(crate) const fn bank_shape(layer: u16, role: Role) -> Option<(usize, usize)> {
    use crate::hy4_contract as c;
    let dense = layer < c::FIRST_DENSE;
    let (dense_inter, moe_inter) = (c::DENSE_INTERMEDIATE as usize, c::MOE_INTERMEDIATE as usize);
    match role {
        Role::QkvA => Some(((c::Q_LORA_RANK + c::KV_LORA_RANK + c::ROPE_DIM) as usize, HIDDEN)),
        Role::QueryB => Some(((c::ATTENTION_HEADS * (c::QK_NOPE_DIM + c::ROPE_DIM)) as usize, c::Q_LORA_RANK as usize)),
        Role::AttentionOut => Some((HIDDEN, c::OUTPUT_GATE_WIDTH)),
        Role::AttentionGate => Some((c::OUTPUT_GATE_WIDTH, HIDDEN)),
        Role::Down => Some((HIDDEN, if dense { dense_inter } else { moe_inter })),
        Role::DenseGate | Role::DenseUp => if dense { Some((dense_inter, HIDDEN)) } else { None },
        Role::GateUp => if dense { None } else { Some((2 * moe_inter, HIDDEN)) },
        Role::IndexQuery => {
            if crate::weights::full_indexer_layer(layer) {
                Some(((c::INDEX_HEADS * c::INDEX_HEAD_DIM) as usize, c::Q_LORA_RANK as usize))
            } else {
                None
            }
        }
        Role::KvB | Role::Fusion | Role::CorrectionGate | Role::CorrectionUp | Role::CorrectionDown => None,
    }
}

/// The revert-table family (`weights::Bf16Family`) whose checkpoint tensors `role` packs on `layer`.
pub(crate) const fn role_family(layer: u16, role: Role) -> Option<crate::weights::Bf16Family> {
    use crate::weights::Bf16Family;
    match role {
        Role::QkvA => Some(Bf16Family::QkvA),
        Role::QueryB => Some(Bf16Family::QueryB),
        Role::AttentionOut | Role::AttentionGate => Some(Bf16Family::OutGate),
        Role::DenseGate | Role::DenseUp => Some(Bf16Family::DenseMlp),
        Role::Down => Some(if layer < crate::hy4_contract::FIRST_DENSE {
            Bf16Family::DenseMlp
        } else {
            Bf16Family::SharedExperts
        }),
        Role::GateUp => Some(Bf16Family::SharedExperts),
        Role::IndexQuery => Some(Bf16Family::Indexer),
        Role::KvB | Role::Fusion | Role::CorrectionGate | Role::CorrectionUp | Role::CorrectionDown => None,
    }
}

/// Whether `role` of `layer` is a BF16 bank: the process's revert table
/// (`weights::active_revert_set`) serves its checkpoint tensors at BF16 (`weights::reverted`), every
/// other packed role is an FP8 pack.
pub(crate) fn role_is_bf16(layer: u16, role: Role) -> bool {
    role_is_bf16_in(crate::weights::active_revert_set(), layer, role)
}

/// [`role_is_bf16`] under the revert table of `set`.
pub(crate) const fn role_is_bf16_in(set: RevertSet, layer: u16, role: Role) -> bool {
    role_is_bf16_in_table(set.table(), layer, role)
}

/// [`role_is_bf16`] under any revert `table` (the measured startups' table among them).
pub(crate) const fn role_is_bf16_in_table(table: &[crate::weights::Bf16Revert], layer: u16, role: Role) -> bool {
    // The draft model's keys (DFly2, 78 and up) are FP8 packs, whatever the revert table says.
    if layer as u32 >= crate::hy4_contract::LAYERS {
        return false;
    }
    match (bank_shape(layer, role), role_family(layer, role)) {
        (Some(_), Some(family)) => crate::weights::reverted_in(table, layer, family),
        _ => false,
    }
}

/// The capacity path's bank for Hy4 under the revert table of `set`: every packed role of every
/// layer, a BF16 bank of the checkpoint's weight ([`bf16_bank_bytes`]) where the table serves it at
/// BF16 (`bf16`), an FP8 pack ([`packed_bytes`]) everywhere else (every role with `bf16` false). The
/// dense layer's BF16 SwiGLU input rows are a view of the MoE owner's gate/up workspace
/// ([`Runtime::adopt_dense_gate_up`]), not part of the bank. With every role an FP8 pack it is
/// 23,180,470,272 B (21.59 GiB; without linear_gate it was 14.22 GiB, under the former fixed 20 GiB,
/// which linear_gate exceeds); the BF16 banks add [`bf16_bank_extra_bytes_in`] (the shipped table, the
/// shared experts' GateUp and Down on layers 1 to 77: 2,883,944,448 B, 26,064,414,720 B in all; the
/// attention-inputs table, every BF16 role of layer 0 and QkvA, QueryB and the shared experts on layers 1
/// to 77: 7,273,584,640 B, 30,454,054,912 B in all).
const fn bank_bytes_in(set: RevertSet, bf16: bool) -> usize {
    bank_bytes_in_table(set.table(), bf16)
}

/// [`bank_bytes_in`] under any revert `table`.
const fn bank_bytes_in_table(table: &[crate::weights::Bf16Revert], bf16: bool) -> usize {
    use crate::hy4_contract as c;
    let mut total = 0;
    let mut layer = 0u16;
    while (layer as u32) < c::LAYERS {
        let mut r = 0;
        while r < PACKED_ROLES.len() {
            let role = PACKED_ROLES[r];
            if let Some((n, k)) = bank_shape(layer, role) {
                total += if bf16 && role_is_bf16_in_table(table, layer, role) {
                    bf16_bank_bytes(n, k)
                } else {
                    packed_bytes(n, k)
                };
            }
            r += 1;
        }
        layer += 1;
    }
    total
}

/// What the BF16 banks of the revert table of `set` hold beyond the FP8 packs of the same roles, per
/// rank (computed at compile time for both sets).
pub(crate) const fn bf16_bank_extra_bytes_in(set: RevertSet) -> usize {
    BF16_BANK_EXTRA[set.index()]
}

/// How many (layer, role) banks a revert `table` holds at BF16 (the shipped table: the shared
/// experts' GateUp and Down on layers 1 to 77, 154 banks).
pub(crate) const fn bf16_bank_count_in_table(table: &[crate::weights::Bf16Revert]) -> usize {
    let mut count = 0;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4_contract::LAYERS {
        let mut r = 0;
        while r < PACKED_ROLES.len() {
            if role_is_bf16_in_table(table, layer, PACKED_ROLES[r]) {
                count += 1;
            }
            r += 1;
        }
        layer += 1;
    }
    count
}

/// The device bytes of every BF16 bank of the process's revert table (their weights; the SwiGLU input
/// buffer not included).
pub(crate) fn bf16_bank_total_bytes() -> usize {
    bf16_bank_total_bytes_in(crate::weights::active_revert_set())
}

/// [`bf16_bank_total_bytes`] under the revert table of `set` (computed at compile time).
pub(crate) const fn bf16_bank_total_bytes_in(set: RevertSet) -> usize {
    BF16_BANK_TOTAL[set.index()]
}

const fn bf16_bank_total_of(set: RevertSet) -> usize {
    let mut total = 0;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4_contract::LAYERS {
        let mut r = 0;
        while r < PACKED_ROLES.len() {
            let role = PACKED_ROLES[r];
            if let (Some((n, k)), true) = (bank_shape(layer, role), role_is_bf16_in(set, layer, role)) {
                total += bf16_bank_bytes(n, k);
            }
            r += 1;
        }
        layer += 1;
    }
    total
}

/// Every (layer, role) the process's revert table holds as a BF16 bank.
pub(crate) fn bf16_banks() -> Vec<(u16, Role)> {
    bf16_banks_in(crate::weights::active_revert_set())
}

/// [`bf16_banks`] under the revert table of `set`.
pub(crate) fn bf16_banks_in(set: RevertSet) -> Vec<(u16, Role)> {
    (0..crate::hy4_contract::LAYERS as u16)
        .flat_map(|layer| PACKED_ROLES.into_iter().map(move |role| (layer, role)))
        .filter(|&(layer, role)| role_is_bf16_in(set, layer, role))
        .collect()
}

/// The target's bank budget under the revert table of `set` ([`bank_bytes_in`] with its BF16 banks),
/// computed at compile time for both sets.
const fn bank_budget(set: RevertSet) -> usize {
    BANK_BUDGET[set.index()]
}
const BANK_BUDGET: [usize; 2] =
    [bank_bytes_in(RevertSet::Shipped, true), bank_bytes_in(RevertSet::AttentionInputs, true)];
const BF16_BANK_EXTRA: [usize; 2] = [
    bank_bytes_in(RevertSet::Shipped, true) - bank_bytes_in(RevertSet::Shipped, false),
    bank_bytes_in(RevertSet::AttentionInputs, true) - bank_bytes_in(RevertSet::AttentionInputs, false),
];
const BF16_BANK_TOTAL: [usize; 2] =
    [bf16_bank_total_of(RevertSet::Shipped), bf16_bank_total_of(RevertSet::AttentionInputs)];

/// The roles DFly2 packs on each of its five draft layers (keys 78 to 82): the target's attention
/// roles and a dense MLP (gate and up packed apart, as on the target's dense layer 0).
pub(crate) const DFLY_LAYER_ROLES: [Role; 7] = [
    Role::QkvA,
    Role::QueryB,
    Role::AttentionGate,
    Role::AttentionOut,
    Role::DenseGate,
    Role::DenseUp,
    Role::Down,
];

/// The roles DFly2 packs on its shared key (83): the slot-0 fusion projection `eh_proj`
/// (6144 x 12288, the checkpoint's BF16 cast to FP8 at load) and the hidden correction's gate, up
/// (6144 x 12288 each) and down (6144 x 6144).
pub(crate) const DFLY_SHARED_ROLES: [Role; 4] =
    [Role::Fusion, Role::CorrectionGate, Role::CorrectionUp, Role::CorrectionDown];

/// The (n, k) of `role` on the DFly2 key `key` (draft layer i at 78 + i, the shared projections at
/// 83), or `None` where DFly2 packs no such role there. Every DFly2 bank is an FP8 pack.
pub(crate) const fn dfly_bank_shape(key: u16, role: Role) -> Option<(usize, usize)> {
    use crate::forward_device::capacity_dfly_weights::{DFLY_FIRST_KEY, DFLY_LAYERS, DFLY_SHARED_KEY};
    use crate::hy4_contract as c;
    let inter = c::DENSE_INTERMEDIATE as usize;
    if key >= DFLY_FIRST_KEY && key < DFLY_FIRST_KEY + DFLY_LAYERS as u16 {
        return match role {
            Role::QkvA => Some(((c::Q_LORA_RANK + c::KV_LORA_RANK + c::ROPE_DIM) as usize, HIDDEN)),
            Role::QueryB => {
                Some(((c::ATTENTION_HEADS * (c::QK_NOPE_DIM + c::ROPE_DIM)) as usize, c::Q_LORA_RANK as usize))
            }
            Role::AttentionGate => Some((c::OUTPUT_GATE_WIDTH, HIDDEN)),
            Role::AttentionOut => Some((HIDDEN, c::OUTPUT_GATE_WIDTH)),
            Role::DenseGate | Role::DenseUp => Some((inter, HIDDEN)),
            Role::Down => Some((HIDDEN, inter)),
            _ => None,
        };
    }
    if key == DFLY_SHARED_KEY {
        return match role {
            Role::Fusion | Role::CorrectionGate | Role::CorrectionUp => Some((HIDDEN, 2 * HIDDEN)),
            Role::CorrectionDown => Some((HIDDEN, HIDDEN)),
            _ => None,
        };
    }
    None
}

/// The device bytes of every DFly2 bank ([`packed_bytes`] of each [`dfly_bank_shape`]): 595,356,672 B
/// per draft layer and 266,305,536 B on the shared key, 3,243,088,896 B in all (per rank, with
/// DFly2 on; nothing with it off).
pub(crate) const fn dfly_bank_bytes() -> usize {
    use crate::forward_device::capacity_dfly_weights::{DFLY_FIRST_KEY, DFLY_SHARED_KEY};
    let mut total = 0;
    let mut key = DFLY_FIRST_KEY;
    while key <= DFLY_SHARED_KEY {
        let roles: &[Role] = if key == DFLY_SHARED_KEY { &DFLY_SHARED_ROLES } else { &DFLY_LAYER_ROLES };
        let mut r = 0;
        while r < roles.len() {
            if let Some((n, k)) = dfly_bank_shape(key, roles[r]) {
                total += packed_bytes(n, k);
            }
            r += 1;
        }
        key += 1;
    }
    total
}

/// The DFly2 banks' own budget, apart from the target's [`bank_budget`] (with DFly2 off nothing is
/// packed against it).
const DFLY_BANK_BUDGET: usize = dfly_bank_bytes();
const _: () = assert!(DFLY_BANK_BUDGET == 3_243_088_896);

/// Whether `key` is a DFly2 key (78 to 83): its banks count against [`DFLY_BANK_BUDGET`].
const fn is_dfly_key(key: u16) -> bool {
    use crate::forward_device::capacity_dfly_weights::{DFLY_FIRST_KEY, DFLY_SHARED_KEY};
    key >= DFLY_FIRST_KEY && key <= DFLY_SHARED_KEY
}
type Raw = *mut c_void;
type SetStream = unsafe extern "C" fn(i32, i32, Raw, *mut Raw) -> i32;
type Launch =
    unsafe extern "C" fn(Raw, Raw, SetStream, Raw, *const [Raw; 6], i32, i64, i64, i64) -> i32;
type Activate = unsafe extern "C" fn(Raw, SetStream, Raw, i32, i64, i64, Raw, Raw) -> i32;
type Pack = unsafe extern "C" fn(i32, Raw, i64, i64, Raw, Raw, Raw, Raw) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
/// The combine-overlap entries of the prefill bundle's `libprefill.so`.
type QuantizeRows = unsafe extern "C" fn(Raw, SetStream, i32, Raw, i64, i64, Raw, Raw, Raw) -> i32;
type DenseGemm = unsafe extern "C" fn(Raw, *const [Raw; 5], i32, i64, i64, i64) -> i32;
type DenseGemmOnStream =
    unsafe extern "C" fn(DenseGemm, Raw, SetStream, *const [Raw; 5], i32, i64, i64, i64, Raw) -> i32;
type SetNumSms = unsafe extern "C" fn(Raw, i32, i32) -> i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Role {
    QkvA,
    QueryB,
    KvB,
    AttentionOut,
    /// `self_attn.linear_gate` (16384 x 6144): the attention output gate's projection of the
    /// normed hidden, the input q_a takes.
    AttentionGate,
    IndexQuery,
    GateUp,
    /// A dense layer's gate and up projections, packed apart: the
    /// two together (2 x 18432) are wider than MAX_N and the wrapper's 32768, and neither the
    /// kernel nor the checks change. Two GEMMs instead of one; see `project_dense_split_on`.
    DenseGate,
    DenseUp,
    Down,
    /// DFly2's slot-0 fusion projection `mtp_fusion.eh_proj` (6144 x 12288) on the shared key 83.
    Fusion,
    /// DFly2's hidden correction `gate_proj` (6144 x 12288) on the shared key 83.
    CorrectionGate,
    /// DFly2's hidden correction `up_proj` (6144 x 12288) on the shared key 83.
    CorrectionUp,
    /// DFly2's hidden correction `down_proj` (6144 x 6144) on the shared key 83.
    CorrectionDown,
}

pub(super) struct Input {
    pub(super) weight: DeviceBuf,
    pub(super) scales: DeviceBuf,
    pub(super) n: usize,
    pub(super) k: usize,
}

/// The BF16 projection weights of one layer ([`Runtime::pack_bf16`]): the checkpoint's BF16
/// tensors, `[n, k]` each; a split role's parts (q_a then kv_a) side by side in that order.
pub(super) struct Bf16Input {
    pub(super) weight: DeviceBuf,
    pub(super) n: usize,
    pub(super) k: usize,
}

struct Weight {
    weight: DeviceBuf,
    /// The FP8 pack's UE8M0 scales, or `None` for a BF16 bank: the checkpoint's BF16 weight, run
    /// through DeepGEMM's deterministic BF16 GEMM (BF16 out) with the BF16 activation as it is.
    scales: Option<DeviceBuf>,
    left: usize,
    right: usize,
    k: usize,
}

impl Weight {
    fn fp8_scales(&self) -> Result<&DeviceBuf> {
        self.scales
            .as_ref()
            .ok_or_else(|| error("a BF16 bank has no FP8 operand; this path takes FP8 packs only"))
    }
}

struct Activation {
    _module: Module,
    entry: Raw,
    launch: Activate,
}

/// The shared expert computed beside the MoE combine, with DeepGEMM limited to the SMs the
/// combine leaves: an FP8 one from the MoE input frame, a BF16 one from its BF16 rows.
struct CombineOverlap {
    _module: Module,
    quantize: QuantizeRows,
    gemm: DenseGemmOnStream,
    dense: DenseGemm,
    set_sms: SetNumSms,
    set_sms_entry: Raw,
}

/// The GEMM-only entry [`Runtime::project_capacity_pair_bf16_to`] runs its second projection on:
/// the prefill bundle's `libprefill.so` `r10_dense_gemm_on_stream` (the C10 and TVM stream set as
/// `r5_deepgemm_quant_dense_on_stream` sets them) over libdense's `r5_deepgemm_dense`, the GEMM that
/// entry calls after its quantizer.
struct GemmOnly {
    _module: Module,
    gemm: DenseGemmOnStream,
    dense: DenseGemm,
}

struct Scratch {
    bf16: DeviceBuf,
    fp8: DeviceBuf,
    scale: DeviceBuf,
    output: DeviceBuf,
}

impl Scratch {
    fn open(max_rows: usize) -> Result<Self> {
        Ok(Self {
            bf16: alloc(max_rows * MAX_K * 2)?,
            fp8: alloc(max_rows * MAX_K)?,
            scale: alloc(max_rows * MAX_K / 128)?,
            output: alloc(max_rows * MAX_N * 2)?,
        })
    }
}

struct SharedStream {
    stream: Stream,
    begin: Event,
    done: Event,
    scratch: Scratch,
    early_fork: bool,
    ticket: crate::r7_shared_fork::Ticket,
}

pub(super) struct Runtime {
    _modules: [Module; 3],
    stream: Arc<Mutex<Stream>>,
    pointer: usize,
    owner: ThreadId,
    rank: i32,
    bank: BTreeMap<(u16, Role), Weight>,
    bank_bytes: usize,
    /// The part of `bank_bytes` the DFly2 keys hold (checked against [`DFLY_BANK_BUDGET`]).
    dfly_bytes: usize,
    max_rows: usize,
    scratch: Scratch,
    shared: Option<SharedStream>,
    /// Rows the shared stream's private scratch holds.
    shared_rows: usize,
    /// `[max_rows, 2 * width]` BF16: a dense layer's gate and up outputs side by side, the
    /// SwiGLU input layout (gate first). Set by [`Self::adopt_dense_gate_up`].
    dense_gate_up: Option<DeviceBuf>,
    /// DeepGEMM's deterministic BF16 GEMM (BF16 out) of the head group's `libhy4_bf16.so`, for the
    /// BF16 banks ([`Self::configure_bf16_gemm`], before the first BF16 bank is packed).
    bf16: Option<crate::forward_device::r5_native_bf16::Bf16Gemm>,
    launch: Launch,
    activation: Option<Activation>,
    overlap: Option<CombineOverlap>,
    gemm_only: Option<GemmOnly>,
    pack: Pack,
    pack_error: LastError,
    quant: Raw,
    gemm: Raw,
    set_stream: SetStream,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-dense: {message}"))
}

fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}

fn view(buffer: &DeviceBuf, bytes: usize) -> DeviceBuf {
    assert!(bytes <= buffer.bytes());
    DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes)
}

fn module(directory: &Path, manifest: &serde_json::Value, file: &'static str) -> Result<Module> {
    let item = &manifest["modules"][file];
    let field = |key| {
        item[key]
            .as_u64()
            .ok_or_else(|| error(format!("missing {file} {key}")))
    };
    Module::open(
        directory,
        Identity {
            file,
            bytes: usize::try_from(field("bytes")?).map_err(error)?,
            fnv1a64: field("fnv1a64")?,
        },
    )
}

impl Runtime {
    pub(super) fn open(directory: &Path, stream: Arc<Mutex<Stream>>) -> Result<Self> {
        Self::open_capacity(directory, stream, MAX_ROWS)
    }
    pub(super) fn open_capacity(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        max_rows: usize,
    ) -> Result<Self> {
        if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows) {
            return Err(error("invalid explicit projection row budget"));
        }

        let rank = current_device_index();
        if !(0..8).contains(&rank) {
            return Err(error("rank is outside DP8"));
        }
        let pointer = stream.lock().map_err(error)?.as_raw() as usize;
        if pointer == 0 {
            return Err(error("explicit rank stream is required"));
        }
        let data = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&data).map_err(error)?;
        let dense = module(directory, &manifest, "libdense.so")?;
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    dense.symbol(b"r5_deepgemm_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native module capacity is smaller than the explicit row budget",
                ));
            }
        }

        let flat = module(directory, &manifest, "libflat.so")?;
        let packing = module(directory, &manifest, "libpack.so")?;
        let launch = unsafe {
            std::mem::transmute::<Raw, Launch>(
                dense.symbol(b"r5_deepgemm_quant_dense_on_stream\0")?,
            )
        };
        let pack = unsafe {
            std::mem::transmute::<Raw, Pack>(packing.symbol(b"r5_moe_pack_projection_weights\0")?)
        };
        let pack_error = unsafe {
            std::mem::transmute::<Raw, LastError>(
                packing.symbol(b"r5_moe_weight_pack_last_error\0")?,
            )
        };
        let quant = flat.symbol(b"__tvm_ffi_per_token_group_quant\0")?;
        let gemm = Module::process_symbol(b"__tvm_ffi_fp8_fp4_gemm_nt\0")?;
        let set_stream = unsafe {
            std::mem::transmute::<Raw, SetStream>(Module::process_symbol(b"TVMFFIEnvSetStream\0")?)
        };
        Ok(Self {
            _modules: [dense, flat, packing],
            stream,
            pointer,
            owner: thread::current().id(),
            rank,
            bank: BTreeMap::new(),
            bank_bytes: 0,
            dfly_bytes: 0,
            max_rows,
            scratch: Scratch::open(max_rows)?,
            shared: None,
            dense_gate_up: None,
            bf16: None,
            shared_rows: 0,
            launch,
            activation: None,
            overlap: None,
            gemm_only: None,
            pack,
            pack_error,
            quant,
            gemm,
            set_stream,
        })
    }

    pub(super) fn configure_bf16_mlp(&mut self, directory: &Path) -> Result<()> {
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let activation = module(directory, &manifest, "libactivation.so")?;
        let entry = activation.symbol(b"__tvm_ffi_run_activation\0")?;
        let launch = unsafe {
            std::mem::transmute::<Raw, Activate>(
                self._modules[0].symbol(b"r5_deepgemm_bf16_silu\0")?,
            )
        };
        self.activation = Some(Activation {
            _module: activation,
            entry,
            launch,
        });
        Ok(())
    }

    /// Take the BF16 GEMM the BF16 banks run on (once, before the first [`Self::pack_bf16`]): a
    /// handle of `libhy4_bf16.so` opened for this owner's row budget, used whether
    /// `batch_invariant` is on or off.
    pub(super) fn configure_bf16_gemm(&mut self, gemm: crate::forward_device::r5_native_bf16::Bf16Gemm) -> Result<()> {
        if self.bf16.is_some() || self.bank.values().any(|bank| bank.scales.is_none()) {
            return Err(error("the BF16 GEMM is configured once, before the first BF16 bank"));
        }
        self.bf16 = Some(gemm);
        Ok(())
    }

    /// Load the quantize-only and GEMM-only entries and DeepGEMM's SM limit.
    pub(super) fn configure_combine_overlap(&mut self, directory: &Path) -> Result<()> {
        if self.activation.is_none() || self.overlap.is_some() {
            return Err(error("the combine overlap requires one prepared BF16 activation owner"));
        }
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let layer = module(directory, &manifest, "libprefill.so")?;
        let overlap = unsafe {
            CombineOverlap {
                quantize: std::mem::transmute::<Raw, QuantizeRows>(
                    layer.symbol(b"r10_quantize_rows_on_stream\0")?,
                ),
                gemm: std::mem::transmute::<Raw, DenseGemmOnStream>(
                    layer.symbol(b"r10_dense_gemm_on_stream\0")?,
                ),
                set_sms: std::mem::transmute::<Raw, SetNumSms>(
                    layer.symbol(b"r10_deepgemm_set_num_sms\0")?,
                ),
                dense: std::mem::transmute::<Raw, DenseGemm>(
                    self._modules[0].symbol(b"r5_deepgemm_dense\0")?,
                ),
                set_sms_entry: Module::process_symbol(b"__tvm_ffi_set_num_sms\0")?,
                _module: layer,
            }
        };
        self.overlap = Some(overlap);
        Ok(())
    }

    /// Load the GEMM-only entry [`Self::project_capacity_pair_bf16_to`] shares a quantization with
    /// (once).
    pub(super) fn configure_gemm_only(&mut self, directory: &Path) -> Result<()> {
        if self.gemm_only.is_some() {
            return Err(error("the GEMM-only entry is configured once"));
        }
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let layer = module(directory, &manifest, "libprefill.so")?;
        let gemm_only = unsafe {
            GemmOnly {
                gemm: std::mem::transmute::<Raw, DenseGemmOnStream>(layer.symbol(b"r10_dense_gemm_on_stream\0")?),
                dense: std::mem::transmute::<Raw, DenseGemm>(self._modules[0].symbol(b"r5_deepgemm_dense\0")?),
                _module: layer,
            }
        };
        self.gemm_only = Some(gemm_only);
        Ok(())
    }

    /// DeepGEMM launches with programmatic dependent launch from now on (process
    /// wide; every DeepGEMM kernel this process launches waits before reading its inputs).
    pub(super) fn enable_deepgemm_pdl(&self, directory: &Path) -> Result<()> {
        type SetPdl = unsafe extern "C" fn(Raw, i32) -> i32;
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let layer = module(directory, &manifest, "libprefill.so")?;
        let set = unsafe { std::mem::transmute::<Raw, SetPdl>(layer.symbol(b"r10_deepgemm_set_pdl\0")?) };
        let entry = Module::process_symbol(b"__tvm_ffi_set_pdl\0")?;
        let status = unsafe { set(entry, 1) };
        // The prefill MoE owner keeps the same library loaded for the process lifetime.
        std::mem::forget(layer);
        if status != 0 {
            return Err(error(format!("DeepGEMM PDL switch returned {status}")));
        }
        Ok(())
    }

    pub(super) fn overlaps_combine(&self) -> bool {
        self.overlap.is_some()
    }

    /// Quantize the BF16 MLP input rows into the MoE frame (FP8 rows, UE8M0 scales
    /// MN-major with rows padded to 4) with this owner's gate/up quantizer.
    pub(super) fn quantize_into_frame(
        &self,
        stream: &Stream,
        rows: u32,
        input: &DeviceBuf,
        frame: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let overlap = self
            .overlap
            .as_ref()
            .ok_or_else(|| error("the combine overlap was not configured"))?;
        let m = rows as usize;
        let (fp8, scales) = frame;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * HIDDEN * 2
            || fp8.bytes() < m * HIDDEN
            || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4
        {
            return Err(error("invalid MoE frame quantization geometry"));
        }
        let status = unsafe {
            (overlap.quantize)(
                self.quant,
                self.set_stream,
                self.rank,
                stream.as_raw(),
                m as i64,
                HIDDEN as i64,
                raw(input),
                raw(fp8),
                raw(scales),
            )
        };
        if status != 0 {
            return Err(error(format!("MoE frame quantization returned {status}")));
        }
        Ok(())
    }

    /// The shared MLP from rows `quantize_into_frame` wrote, the down projection
    /// in BF16 into `output`, with DeepGEMM leaving `spare_sms` of the device's SMs to the
    /// communication kernels (every SM again afterwards).
    pub(super) fn project_bf16_mlp_from_frame(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        frame: (&DeviceBuf, &DeviceBuf),
        output: &mut DeviceBuf,
        spare_sms: i32,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let overlap = self
            .overlap
            .as_ref()
            .ok_or_else(|| error("the combine overlap was not configured"))?;
        self.beside_combine(overlap, spare_sms, || {
            self.project_from_frame(stream, overlap, layer, rows, frame, output)
        })
    }

    /// The shared MLP of a layer whose shared expert is a BF16 bank (gate/up and down), beside the
    /// MoE combine: the projection [`Self::project_bf16_mlp_to_bf16`] runs (the BF16 rows `input` as
    /// they are, nothing quantized into the MoE frame, the down projection in BF16 into `output`),
    /// with DeepGEMM leaving `spare_sms` of the device's SMs to the communication kernels (every SM
    /// again afterwards). `libhy4_bf16.so` runs a shared expert's two shapes at that count
    /// (`hy4_bf16_out_sms_rule`) with the same bits as at the device's, so `output` is bitwise the
    /// one the projection writes with every SM.
    pub(super) fn project_bf16_mlp_to_bf16_beside_combine(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        spare_sms: i32,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let overlap = self
            .overlap
            .as_ref()
            .ok_or_else(|| error("the combine overlap was not configured"))?;
        if !self.is_bf16(layer, Role::GateUp) || !self.is_bf16(layer, Role::Down) {
            return Err(error(format!("layer {layer}: the shared MLP beside the combine at BF16 needs BF16 banks")));
        }
        self.beside_combine(overlap, spare_sms, || {
            self.project_mlp_on(stream, &self.scratch, layer, rows, input, output, true, true, None)
        })
    }

    /// `launch` with DeepGEMM leaving `spare_sms` of the device's SMs to the communication kernels:
    /// the limit is set before and every SM restored after, whether `launch` succeeded or not.
    fn beside_combine(&self, overlap: &CombineOverlap, spare_sms: i32, launch: impl FnOnce() -> Result<()>) -> Result<()> {
        let limit = |sms| -> Result<()> {
            match unsafe { (overlap.set_sms)(overlap.set_sms_entry, self.rank, sms) } {
                0 => Ok(()),
                status => Err(error(format!("DeepGEMM SM limit {sms} returned {status}"))),
            }
        };
        if spare_sms <= 0 {
            return Err(error("the combine overlap must leave SMs to the combine"));
        }
        limit(-spare_sms)?;
        let result = launch();
        // 0 restores every SM of the device for the following DeepGEMM launches.
        let restored = limit(0);
        result.and(restored)
    }

    fn project_from_frame(
        &self,
        stream: &Stream,
        overlap: &CombineOverlap,
        layer: u16,
        rows: u32,
        frame: (&DeviceBuf, &DeviceBuf),
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let up = self
            .bank
            .get(&(layer, Role::GateUp))
            .ok_or_else(|| error("missing fused GateUp"))?;
        let down = self
            .bank
            .get(&(layer, Role::Down))
            .ok_or_else(|| error("missing Down"))?;
        let m = rows as usize;
        let width = up.left;
        let (fp8, scales) = frame;
        if !(1..=self.max_rows).contains(&m)
            || up.k != HIDDEN
            || width != up.right
            || width != down.k
            || down.left != up.k
            || down.right != 0
            || fp8.bytes() < m * HIDDEN
            || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4
            || output.bytes() != m * down.left * 2
        {
            return Err(error("invalid BF16 MLP geometry from the MoE frame"));
        }
        let n = up.left + up.right;
        let operands = [raw(fp8), raw(scales), raw(&up.weight), raw(up.fp8_scales()?), raw(&self.scratch.output)];
        let status = unsafe {
            (overlap.gemm)(
                overlap.dense,
                self.gemm,
                self.set_stream,
                &operands,
                self.rank,
                m as i64,
                n as i64,
                up.k as i64,
                stream.as_raw(),
            )
        };
        if status != 0 {
            return Err(error(format!("FP8 gate/up {m}x{n}x{} from the frame returned {status}", up.k)));
        }
        let activated = view(&self.scratch.bf16, m * width * 2);
        let status = unsafe {
            (activation.launch)(
                activation.entry,
                self.set_stream,
                stream.as_raw(),
                self.rank,
                m as i64,
                width as i64,
                raw(&self.scratch.output),
                raw(&activated),
            )
        };
        if status != 0 {
            return Err(error(format!("layer {layer} BF16 SwiGLU launch returned {status}")));
        }
        self.launch_bf16_to(stream, &self.scratch, down, m, &activated, output)
    }

    pub(super) fn configure_shared_overlap(&mut self) -> Result<()> {
        if self.activation.is_none() || self.shared.is_some() {
            return Err(error(
                "shared overlap requires one prepared BF16 activation owner",
            ));
        }
        self.shared = Some(SharedStream {
            stream: Stream::new_nonblocking().map_err(error)?,
            begin: Event::new_disable_timing().map_err(error)?,
            done: Event::new_disable_timing().map_err(error)?,
            scratch: Scratch::open(self.max_rows)?,
            early_fork: crate::r7_bf16_chain::requested(crate::r7_shared_fork::SWITCH)?,
            ticket: crate::r7_shared_fork::Ticket::default(),
        });
        self.shared_rows = self.max_rows;
        Ok(())
    }

    /// The shared stream for the shared MLP of verify passes, with a private
    /// scratch of `rows` rows (the largest verify pass) and no early shared-MLP fork.
    pub(super) fn configure_verify_shared_overlap(&mut self, rows: usize) -> Result<()> {
        if self.activation.is_none() || self.shared.is_some() || !(1..=self.max_rows).contains(&rows) {
            return Err(error(
                "verify shared overlap requires one prepared BF16 activation owner and a row budget",
            ));
        }
        self.shared = Some(SharedStream {
            stream: Stream::new_nonblocking().map_err(error)?,
            begin: Event::new_disable_timing().map_err(error)?,
            done: Event::new_disable_timing().map_err(error)?,
            scratch: Scratch::open(rows)?,
            early_fork: false,
            ticket: crate::r7_shared_fork::Ticket::default(),
        });
        self.shared_rows = rows;
        Ok(())
    }

    /// Rows a verify shared-MLP fork admits (0 without the shared stream).
    pub(super) fn verify_shared_rows(&self) -> usize {
        match &self.shared {
            Some(shared) if !shared.early_fork => self.shared_rows,
            _ => 0,
        }
    }

    /// Fork the shared MLP of a routed layer (the MTP layer included) onto the
    /// shared stream once `origin` has produced `input`: BF16 rows in, BF16 rows out, the
    /// same quantization, GEMMs and activation as `project_bf16_mlp_to_bf16`, from the shared
    /// stream's private scratch. `join_shared` makes `origin` wait for `output`.
    pub(super) fn fork_verify_shared_mlp(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| !shared.early_fork)
            .ok_or_else(|| error("the verify shared stream is not prepared"))?;
        if !(crate::hy4_contract::FIRST_DENSE..=78).contains(&layer) || rows == 0 || rows as usize > self.shared_rows {
            return Err(error("a verify shared fork needs a routed layer within the row budget"));
        }
        shared.begin.record(origin).map_err(error)?;
        shared.stream.wait(&shared.begin).map_err(error)?;
        let launch = self.project_mlp_on(
            &shared.stream,
            &shared.scratch,
            layer,
            rows,
            input,
            output,
            true,
            true,
            None,
        );
        let recorded = shared.done.record(&shared.stream).map_err(error);
        if launch.is_err() && recorded.is_ok() {
            // A partially submitted branch still belongs to the origin capture.
            let _ = origin.wait(&shared.done);
        }
        launch.and(recorded)
    }

    pub(super) fn prepare_shared_before_router(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| shared.early_fork)
            .ok_or_else(|| error("early shared-MLP dependency was not cold-prepared"))?;
        shared.ticket.prepare()?;
        let result = shared
            .begin
            .record(origin)
            .and_then(|_| shared.stream.wait(&shared.begin))
            .map_err(error);
        if result.is_err() {
            shared.ticket.cancel();
        }
        result
    }

    pub(super) fn cancel_shared_before_router(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| shared.early_fork)
            .ok_or_else(|| error("early shared-MLP dependency was not cold-prepared"))?;
        if shared.ticket.cancel() {
            // Join this epoch's wait-only branch, never a previous epoch's done event.
            shared.done.record(&shared.stream).map_err(error)?;
            origin.wait(&shared.done).map_err(error)?;
        }
        Ok(())
    }

    pub(super) fn overlaps_shared(&self) -> bool {
        self.shared.is_some()
    }

    pub(super) fn launch_shared(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.launch_shared_with_output(origin, layer, rows, input, output, input_bf16, false)
    }

    pub(super) fn launch_shared_bf16(
        &self,
        origin: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.launch_shared_with_output(origin, layer, 1, input, output, true, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_shared_with_output(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
        output_bf16: bool,
    ) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .ok_or_else(|| error("shared stream is not prepared"))?;
        if !(crate::hy4_contract::FIRST_DENSE..78).contains(&layer) || (output_bf16 && rows != 1) {
            return Err(error("shared stream requires a routed trunk layer"));
        }
        if shared.early_fork && output_bf16 {
            shared.ticket.consume()?;
        } else {
            shared.begin.record(origin).map_err(error)?;
            shared.stream.wait(&shared.begin).map_err(error)?;
        }
        let launch = self.project_mlp_on(
            &shared.stream,
            &shared.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            output_bf16,
            None,
        );
        let recorded = shared.done.record(&shared.stream).map_err(error);
        if launch.is_err() && recorded.is_ok() {
            // A partially submitted branch still belongs to the origin capture.
            let _ = origin.wait(&shared.done);
        }
        launch.and(recorded)
    }

    pub(super) fn join_shared(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .ok_or_else(|| error("shared stream is not prepared"))?;
        origin.wait(&shared.done).map_err(error)
    }

    /// The layer dump (format 4): the fused gate/up GEMM output of `layer`'s shared expert as its last
    /// MLP left it, [rows, gate | up] BF16 (gate first, the SwiGLU's input): in the main scratch,
    /// or with `fork` in the verify shared stream's own. Valid until that scratch's next projection.
    pub(super) fn shared_gate_up(&self, layer: u16, rows: usize, fork: bool) -> Result<DeviceBuf> {
        let up = self
            .bank
            .get(&(layer, Role::GateUp))
            .ok_or_else(|| error("no fused gate/up on this layer"))?;
        let scratch = if fork {
            &self
                .shared
                .as_ref()
                .filter(|shared| !shared.early_fork)
                .ok_or_else(|| error("the verify shared stream is not prepared"))?
                .scratch
        } else {
            &self.scratch
        };
        let bytes = rows * (up.left + up.right) * 2;
        if rows == 0 || bytes > scratch.output.bytes() {
            return Err(error("invalid shared gate/up extent"));
        }
        Ok(view(&scratch.output, bytes))
    }

    pub(super) fn has_bf16_mlp(&self) -> bool {
        self.activation.is_some()
    }

    pub(super) fn contains(&self, layer: u16, role: Role) -> bool {
        self.bank.contains_key(&(layer, role))
    }

    pub(super) fn bytes(&self) -> usize {
        self.bank_bytes
    }

    fn check_stream(&self, stream: &Stream) -> Result<()> {
        if self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.pointer
        {
            return Err(error("foreign rank actor or projection stream"));
        }
        Ok(())
    }

    pub(super) fn pack(
        &mut self,
        stream: &Stream,
        layer: u16,
        role: Role,
        sources: &[Input],
    ) -> Result<()> {
        self.check_stream(stream)?;
        if role_is_bf16(layer, role) {
            return Err(error(format!(
                "layer {layer} {role:?}: the revert table serves it at the checkpoint's BF16 (pack_bf16), never packed as FP8"
            )));
        }
        let split = matches!(role, Role::QkvA | Role::GateUp);
        if sources.len() != if split { 2 } else { 1 } || self.bank.contains_key(&(layer, role)) {
            return Err(error("invalid or duplicate projection role"));
        }
        let left = sources[0].n;
        let right = sources.get(1).map_or(0, |input| input.n);
        let k = sources[0].k;
        let n = left + right;
        let parts: Vec<PackPart> = sources
            .iter()
            .map(|input| (input.n, input.k, input.weight.bytes(), input.scales.bytes()))
            .collect();
        if !pack_geometry_ok(split, &parts) {
            return Err(error(format!(
                "invalid checkpoint geometry for layer {layer} {role:?}"
            )));
        }
        // A DFly2 key takes exactly its roles at their shapes; the DFly-only roles go nowhere else.
        let dfly = is_dfly_key(layer);
        if dfly && dfly_bank_shape(layer, role) != Some((n, k)) {
            return Err(error(format!("key {layer} {role:?} [{n}, {k}] is not a DFly2 bank")));
        }
        if !dfly && matches!(role, Role::Fusion | Role::CorrectionGate | Role::CorrectionUp | Role::CorrectionDown) {
            return Err(error(format!("{role:?} is a DFly2 role, packed on the shared key only")));
        }
        let weight = alloc(n * k)?;
        let scales = alloc(n * (k / 128))?;
        // A dense layer's split gate/up: the SwiGLU input buffer, once, sized for two halves of
        // this width.
        let added = weight.bytes() + scales.bytes();
        let total = self
            .bank_bytes
            .checked_add(added)
            .ok_or_else(|| error("weight budget overflow"))?;
        let dfly_total = self.dfly_bytes + if dfly { added } else { 0 };
        if total - dfly_total > bank_budget(crate::weights::active_revert_set()) || dfly_total > DFLY_BANK_BUDGET {
            return Err(error("resident packed projection budget exceeded"));
        }
        let merged = if split {
            let data = alloc(n * k)?;
            let scale = alloc(n.div_ceil(128) * (k / 128) * 4)?;
            // The first half ends on a checkpoint scale block boundary. Both
            // temporary owners remain live until the pack stream is drained.
            let first = &sources[0];
            let second = &sources[1];
            let copies = [
                (raw(&data), &first.weight),
                (
                    data.ptr_at(first.weight.bytes()).cast_mut().cast(),
                    &second.weight,
                ),
                (raw(&scale), &first.scales),
                (
                    scale.ptr_at(first.scales.bytes()).cast_mut().cast(),
                    &second.scales,
                ),
            ];
            for (to, from) in copies {
                if let Err(failure) = unsafe { d2d_async(stream, to, raw(from), from.bytes()) } {
                    drain_or_abort(stream);
                    return Err(error(failure));
                }
            }
            Some((data, scale))
        } else {
            None
        };
        let (source, source_scales) = merged
            .as_ref()
            .map_or((&sources[0].weight, &sources[0].scales), |(data, scale)| {
                (data, scale)
            });
        let code = unsafe {
            (self.pack)(
                self.rank,
                stream.as_raw(),
                n as i64,
                k as i64,
                raw(source),
                raw(source_scales),
                raw(&weight),
                raw(&scales),
            )
        };
        drain_or_abort(stream);
        if code != 0 {
            let message = unsafe { (self.pack_error)() };
            let text = if message.is_null() {
                "unknown pack failure".into()
            } else {
                unsafe { CStr::from_ptr(message) }.to_string_lossy()
            };
            return Err(error(format!("layer {layer} {role:?} pack failed: {text}")));
        }
        self.bank.insert(
            (layer, role),
            Weight {
                weight,
                scales: Some(scales),
                left,
                right,
                k,
            },
        );
        self.bank_bytes = total;
        self.dfly_bytes = dfly_total;
        Ok(())
    }

    /// The device bytes the DFly2 keys' banks hold (0 with DFly2 off).
    pub(super) fn dfly_bytes(&self) -> usize {
        self.dfly_bytes
    }

    /// Hold `role` of `layer` as a BF16 bank: the checkpoint's BF16 weight copied as it is (byte
    /// copies only, a split role's parts in order), no FP8 pack. Only the roles the revert table
    /// serves at BF16 ([`role_is_bf16`], `weights::active_revert_set`), after [`Self::configure_bf16_gemm`];
    /// every launch of the bank is DeepGEMM's deterministic BF16 GEMM at its (n, k), which must be
    /// one of the GEMM's BF16-out shapes.
    pub(super) fn pack_bf16(
        &mut self,
        stream: &Stream,
        layer: u16,
        role: Role,
        sources: &[Bf16Input],
    ) -> Result<()> {
        self.check_stream(stream)?;
        if self.bf16.is_none() {
            return Err(error("a BF16 bank needs the BF16 GEMM configured first"));
        }
        let split = matches!(role, Role::QkvA | Role::GateUp);
        if !role_is_bf16(layer, role)
            || sources.len() != if split { 2 } else { 1 }
            || self.bank.contains_key(&(layer, role))
        {
            return Err(error(format!("layer {layer} {role:?}: invalid or duplicate BF16 projection role")));
        }
        let left = sources[0].n;
        let right = sources.get(1).map_or(0, |input| input.n);
        let k = sources[0].k;
        let n = left + right;
        let parts: Vec<(usize, usize, usize)> = sources.iter().map(|input| (input.n, input.k, input.weight.bytes())).collect();
        if !bf16_pack_geometry_ok(layer, role, &parts) {
            return Err(error(format!("invalid checkpoint BF16 geometry for layer {layer} {role:?}: {parts:?}")));
        }
        let weight = alloc(bf16_bank_bytes(n, k))?;
        let total = self
            .bank_bytes
            .checked_add(weight.bytes())
            .ok_or_else(|| error("weight budget overflow"))?;
        if total - self.dfly_bytes > bank_budget(crate::weights::active_revert_set()) {
            return Err(error("resident packed projection budget exceeded"));
        }
        let mut offset = 0;
        for source in sources {
            let copied = unsafe {
                d2d_async(stream, weight.ptr_at(offset).cast_mut().cast(), raw(&source.weight), source.weight.bytes())
            };
            if let Err(failure) = copied {
                drain_or_abort(stream);
                return Err(error(failure));
            }
            offset += source.weight.bytes();
        }
        // The sources are views of the resident arena, retired after the NN opens: drained here.
        drain_or_abort(stream);
        self.bank.insert((layer, role), Weight { weight, scales: None, left, right, k });
        self.bank_bytes = total;
        Ok(())
    }

    /// The dense layer's SwiGLU input rows (`[max_rows, 2 x width]` BF16, gate first): `buffer`, a
    /// view of the MoE owner's gate/up workspace (slot 6, which the dense layer, having no MoE, never
    /// shares a step phase with: both run in order on the rank stream) when it is large enough, else
    /// an allocation of its own. Once, after the dense layer's gate and up are packed.
    pub(super) fn adopt_dense_gate_up(&mut self, buffer: DeviceBuf) -> Result<bool> {
        if self.dense_gate_up.is_some() {
            return Err(error("the dense SwiGLU input is set once"));
        }
        let widths: Vec<usize> = self
            .bank
            .iter()
            .filter(|((_, role), _)| *role == Role::DenseGate)
            .map(|(_, bank)| bank.left)
            .collect();
        let Some(&width) = widths.iter().max() else {
            return Ok(false);
        };
        let need = self.max_rows * 2 * width * 2;
        let shared = buffer.bytes() >= need;
        self.dense_gate_up = Some(if shared { buffer } else { alloc(need)? });
        Ok(shared)
    }

    /// Whether the BF16 GEMM the BF16 banks run on admits a shared expert's two shapes at the lowered SM
    /// count beside the MoE combine (a device of `device_sms` SMs); false without a BF16 GEMM.
    pub(super) fn bf16_admits_shared_overlap(&self, device_sms: i32) -> bool {
        self.bf16.as_ref().is_some_and(|gemm| gemm.admits_shared_overlap(device_sms))
    }

    /// Whether `role` of `layer` is a BF16 bank ([`Self::pack_bf16`]).
    pub(super) fn is_bf16(&self, layer: u16, role: Role) -> bool {
        self.bank.get(&(layer, role)).is_some_and(|bank| bank.scales.is_none())
    }

    /// The device bytes of every BF16 bank (their weights; the SwiGLU input buffer not included).
    pub(super) fn bf16_bytes(&self) -> usize {
        self.bank.values().filter(|bank| bank.scales.is_none()).map(|bank| bank.weight.bytes()).sum()
    }

    /// Project QKV and return its BF16 storage for the immediately following norms.
    pub(super) fn project_qkv(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        qa: &mut DeviceBuf,
        kva: &mut DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.project(stream, layer, Role::QkvA, rows, input, (qa, Some(kva)))?;
        Ok(view(&self.scratch.output, rows as usize * 2624 * 2))
    }

    pub(super) fn project(
        &self,
        stream: &Stream,
        layer: u16,
        role: Role,
        rows: u32,
        input: &DeviceBuf,
        output: (&mut DeviceBuf, Option<&mut DeviceBuf>),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, role))
            .ok_or_else(|| error(format!("missing layer {layer} {role:?}")))?;
        let m = rows as usize;
        let n = bank.left + bank.right;
        let k = bank.k;
        let (first, second) = output;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * k * 4
            || first.bytes() != m * bank.left * 4
            || second.as_ref().map(|buffer| buffer.bytes())
                != (bank.right > 0).then_some(m * bank.right * 4)
        {
            return Err(error(format!("invalid {role:?} projection extent")));
        }
        let mut bf16 = view(&self.scratch.bf16, m * k * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut bf16, m * k).map_err(error)?;
        self.launch_bf16(stream, bank, m, &bf16)?;
        let result = view(&self.scratch.output, m * n * 2);
        if let Some(second) = second {
            r4_group_rows::widen_split_projection(
                stream,
                &result,
                first,
                second,
                rows,
                bank.left as u32,
                bank.right as u32,
            )
            .map_err(error)
        } else {
            r5_widen_on_decode_stream(stream, &result, first, m * n).map_err(error)
        }
    }

    pub(super) fn project_qkv_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        query: &mut DeviceBuf,
        kv: &mut DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing QKV bank"))?;
        let m = rows as usize;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * bank.k * 2
            || query.bytes() != m * bank.left * 4
            || kv.bytes() != m * bank.right * 4
            || bank.left + bank.right != 2624
        {
            return Err(error("invalid BF16 QKV projection extent"));
        }
        self.launch_bf16(stream, bank, m, input)?;
        let output = view(&self.scratch.output, m * (bank.left + bank.right) * 2);
        r4_group_rows::widen_split_projection(
            stream,
            &output,
            query,
            kv,
            rows,
            bank.left as u32,
            bank.right as u32,
        )
        .map_err(error)?;
        Ok(output)
    }

    pub(super) fn project_qkv_packed_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing QKV bank"))?;
        if input.bytes() != bank.k * 2 || bank.left != 2048 || bank.right != 576 {
            return Err(error("invalid packed BF16 decode QKV projection"));
        }
        self.launch_bf16(stream, bank, 1, input)?;
        Ok(view(&self.scratch.output, 2624 * 2))
    }

    pub(super) fn project_qkv_persistent_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing persistent QKV bank"))?;
        if input.bytes() != bank.k * 2
            || output.bytes() != 2624 * 2
            || bank.left != 2048
            || bank.right != 576
        {
            return Err(error("invalid persistent BF16 QKV decode projection"));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, 1, input, output)
    }

    pub(super) fn project_query_b_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QueryB))
            .ok_or_else(|| error("missing QueryB bank"))?;
        if input.bytes() != bank.k * 2
            || output.bytes() != bank.left * 2
            || bank.left != 64 * 256
            || bank.right != 0
        {
            return Err(error("invalid direct BF16 QueryB projection"));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, 1, input, output)
    }

    /// Direct packed BF16 projections for the independently qualified capacity entry.
    /// The old one-row APIs and their exact geometry remain unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_capacity_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        role: Role,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let bank = self.capacity_bank(stream, layer, role, rows, input, output)?;
        self.launch_bf16_to(stream, &self.scratch, bank, rows, input, output)
    }

    /// The bank of a direct capacity projection, its geometry and the stream checked.
    fn capacity_bank(
        &self,
        stream: &Stream,
        layer: u16,
        role: Role,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<&Weight> {
        let (n, k) = capacity_projection_geometry_with_limit(
            role,
            rows,
            input.bytes(),
            output.bytes(),
            self.max_rows,
        )?;
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, role))
            .ok_or_else(|| error("capacity projection bank is not cold-prepared"))?;
        let expected_split = if role == Role::QkvA {
            (2048, 576)
        } else {
            (n, 0)
        };
        if (bank.left, bank.right) != expected_split || bank.k != k {
            return Err(error(
                "capacity projection role and actual checkpoint bank disagree",
            ));
        }
        Ok(bank)
    }

    /// Two direct capacity projections of the same BF16 rows `input`, `first` then `second`
    /// ((role, output) each, as [`Self::project_capacity_bf16_to`] takes them). With `share`, both
    /// banks FP8 packs of the same width and the GEMM-only entry configured, the second projection
    /// is the GEMM alone on the FP8 rows and scales the first one's quantization left in the scratch:
    /// the same quantizer on the same rows and the same GEMM call, so the bits of two projections
    /// with one quantization fewer. Otherwise two projections. Returns whether the quantization was
    /// shared.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_capacity_pair_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        first: (Role, &DeviceBuf),
        second: (Role, &DeviceBuf),
        share: bool,
    ) -> Result<bool> {
        let a = self.capacity_bank(stream, layer, first.0, rows, input, first.1)?;
        let b = self.capacity_bank(stream, layer, second.0, rows, input, second.1)?;
        let shared = self
            .gemm_only
            .as_ref()
            .filter(|_| share && a.scales.is_some() && b.scales.is_some() && a.k == b.k);
        let Some(entry) = shared else {
            self.launch_bf16_to(stream, &self.scratch, a, rows, input, first.1)?;
            self.launch_bf16_to(stream, &self.scratch, b, rows, input, second.1)?;
            return Ok(false);
        };
        self.launch_bf16_quantizing(stream, (&self.scratch.fp8, &self.scratch.scale), a, rows, input, first.1)?;
        let n = b.left + b.right;
        let operands = [
            raw(&self.scratch.fp8),
            raw(&self.scratch.scale),
            raw(&b.weight),
            raw(b.fp8_scales()?),
            raw(second.1),
        ];
        let status = unsafe {
            (entry.gemm)(
                entry.dense,
                self.gemm,
                self.set_stream,
                &operands,
                self.rank,
                rows as i64,
                n as i64,
                b.k as i64,
                stream.as_raw(),
            )
        };
        if status != 0 {
            return Err(error(format!("FP8 projection {rows}x{n}x{} from the shared quantization returned {status}", b.k)));
        }
        Ok(true)
    }

    pub(super) fn project_query_b_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QueryB))
            .ok_or_else(|| error("missing QueryB bank"))?;
        if input.bytes() != bank.k * 2 || output.bytes() != bank.left * 4 || bank.right != 0 {
            return Err(error("invalid BF16 QueryB projection extent"));
        }
        self.launch_bf16(stream, bank, 1, input)?;
        let result = view(&self.scratch.output, bank.left * 2);
        r5_widen_on_decode_stream(stream, &result, output, bank.left).map_err(error)
    }

    pub(super) fn project_attention_contribution(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::AttentionOut))
            .ok_or_else(|| error("missing output projection bank"))?;
        let m = rows as usize;
        let input_width = if input_bf16 { 2 } else { 4 };
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * bank.k * input_width
            || output.bytes() != m * bank.left * 2
            || bank.right != 0
        {
            return Err(error("invalid BF16 attention contribution extent"));
        }
        if input_bf16 {
            return self.launch_bf16_to(stream, &self.scratch, bank, m, input, output);
        }
        let mut bf16 = view(&self.scratch.bf16, m * bank.k * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut bf16, m * bank.k).map_err(error)?;
        self.launch_bf16_to(stream, &self.scratch, bank, m, &bf16, output)
    }

    fn launch_bf16(
        &self,
        stream: &Stream,
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
    ) -> Result<()> {
        self.launch_bf16_to(stream, &self.scratch, bank, m, bf16, &self.scratch.output)
    }

    fn launch_bf16_to(
        &self,
        stream: &Stream,
        scratch: &Scratch,
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.launch_bank(stream, (&scratch.fp8, &scratch.scale), bank, m, bf16, output)
    }

    /// Run `bank` on the BF16 rows `bf16` into the BF16 `output`: a BF16 bank through DeepGEMM's
    /// deterministic BF16 GEMM, the activation as it is; an FP8 pack by quantizing `bf16` into
    /// `quant` first ([`Self::launch_bf16_quantizing`]).
    fn launch_bank(
        &self,
        stream: &Stream,
        quant: (&DeviceBuf, &DeviceBuf),
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        if bank.scales.is_some() {
            return self.launch_bf16_quantizing(stream, quant, bank, m, bf16, output);
        }
        let n = bank.left + bank.right;
        let gemm = self.bf16.as_ref().ok_or_else(|| error("a BF16 bank without its BF16 GEMM"))?;
        if !(1..=self.max_rows).contains(&m) || bf16.bytes() < m * bank.k * 2 || output.bytes() < m * n * 2 {
            return Err(error(format!("BF16 projection {m}x{n}x{} extent refused before launch", bank.k)));
        }
        gemm.gemm_bf16(stream, raw(bf16), raw(&bank.weight), raw(output), m, n, bank.k)
    }

    /// Quantize `bf16` into `quant` (FP8 rows, scales) and run the projection from it.
    fn launch_bf16_quantizing(
        &self,
        stream: &Stream,
        quant: (&DeviceBuf, &DeviceBuf),
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let n = bank.left + bank.right;
        let operands = [
            raw(bf16),
            raw(quant.0),
            raw(quant.1),
            raw(&bank.weight),
            raw(bank.fp8_scales()?),
            raw(output),
        ];
        let status = unsafe {
            (self.launch)(
                self.quant,
                self.gemm,
                self.set_stream,
                stream.as_raw(),
                &operands,
                self.rank,
                m as i64,
                n as i64,
                bank.k as i64,
            )
        };
        if status != 0 {
            return Err(error(format!(
                "FP8 projection {m}x{n}x{} returned {status}",
                bank.k
            )));
        }
        Ok(())
    }

    /// Keep the packed GateUp, upstream SwiGLU and Down handoff in BF16.
    pub(super) fn project_bf16_mlp(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            false,
            None,
        )
    }

    /// [`Self::project_bf16_mlp`] with the down projection written as BF16 into
    /// `output` (no widening). `output` may alias `input`: only the gate/up GEMM reads it.
    pub(super) fn project_bf16_mlp_to_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            true,
            None,
        )
    }

    /// [`Self::project_bf16_mlp_to_bf16`] with the gate/up input quantized into
    /// `frame` (FP8 rows, UE8M0 scales MN-major with rows padded to 4) instead of the private
    /// scratch, so the MoE dispatch of the same rows reads it without quantizing again.
    pub(super) fn project_bf16_mlp_to_bf16_quantizing_into(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        frame: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let m = rows as usize;
        let (fp8, scales) = frame;
        if fp8.bytes() < m * HIDDEN || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4 {
            return Err(error("MoE input frame is smaller than the quantized rows"));
        }
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            true,
            true,
            Some(frame),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_mlp_on(
        &self,
        stream: &Stream,
        scratch: &Scratch,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
        output_bf16: bool,
        gate_up_quant: Option<(&DeviceBuf, &DeviceBuf)>,
    ) -> Result<()> {
        if self.bank.contains_key(&(layer, Role::DenseGate)) {
            if gate_up_quant.is_some() {
                return Err(error("a dense layer's gate/up input never feeds the MoE frame"));
            }
            return self.project_dense_split_on(stream, scratch, layer, rows, input, output, input_bf16, output_bf16);
        }
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let up = self
            .bank
            .get(&(layer, Role::GateUp))
            .ok_or_else(|| error("missing fused GateUp"))?;
        let down = self
            .bank
            .get(&(layer, Role::Down))
            .ok_or_else(|| error("missing Down"))?;
        let m = rows as usize;
        let width = up.left;
        if !(1..=self.max_rows).contains(&m)
            || width != up.right
            || width != down.k
            || down.left != up.k
            || down.right != 0
            || input.bytes() != m * up.k * (if input_bf16 { 2 } else { 4 })
            || output.bytes() != m * down.left * (if output_bf16 { 2 } else { 4 })
        {
            return Err(error("invalid BF16 MLP geometry"));
        }
        let bf16 = if input_bf16 {
            view(input, m * up.k * 2)
        } else {
            let mut converted = view(&scratch.bf16, m * up.k * 2);
            elementwise::narrow_f32_bf16_device(stream, input, &mut converted, m * up.k)
                .map_err(error)?;
            converted
        };
        let quant = gate_up_quant.unwrap_or((&scratch.fp8, &scratch.scale));
        if gate_up_quant.is_some() && up.k != HIDDEN {
            return Err(error("only a hidden-width gate/up input can feed the MoE frame"));
        }
        // A BF16 bank quantizes nothing, so it cannot write the MoE frame: its layer's MoE
        // quantizes its own rows (capacity_nn's mlp_bf16 asks so).
        if gate_up_quant.is_some() && up.scales.is_none() {
            return Err(error(format!("layer {layer}: a BF16 gate/up bank never feeds the MoE frame")));
        }
        self.launch_bank(stream, quant, up, m, &bf16, &scratch.output)?;
        let activated = view(&scratch.bf16, m * width * 2);
        let status = unsafe {
            (activation.launch)(
                activation.entry,
                self.set_stream,
                stream.as_raw(),
                self.rank,
                m as i64,
                width as i64,
                raw(&scratch.output),
                raw(&activated),
            )
        };
        if status != 0 {
            return Err(error(format!(
                "layer {layer} BF16 SwiGLU launch returned {status}"
            )));
        }
        if output_bf16 {
            return self.launch_bf16_to(stream, scratch, down, m, &activated, output);
        }
        self.launch_bf16_to(stream, scratch, down, m, &activated, &scratch.output)?;
        let result = view(&scratch.output, m * down.left * 2);
        r5_widen_on_decode_stream(stream, &result, output, m * down.left).map_err(error)
    }
}

impl Runtime {
    /// A dense layer's MLP with its gate and up projections packed apart: the BF16 input
    /// multiplied by the gate, then by the up projection (layer 0's BF16 banks: DeepGEMM's BF16 GEMM on
    /// the input as it is; an FP8 pack: the input quantized for each, the same
    /// quantization, recomputed), each output copied into its half of the layer's SwiGLU input
    /// rows (strided device copies; host code only), then the same SwiGLU and down projection
    /// as the fused path. Main stream only: the SwiGLU input buffer is the runtime's one.
    #[allow(clippy::too_many_arguments)]
    fn project_dense_split_on(
        &self,
        stream: &Stream,
        scratch: &Scratch,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
        output_bf16: bool,
    ) -> Result<()> {
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let (gate, up, down) = match (
            self.bank.get(&(layer, Role::DenseGate)),
            self.bank.get(&(layer, Role::DenseUp)),
            self.bank.get(&(layer, Role::Down)),
        ) {
            (Some(gate), Some(up), Some(down)) => (gate, up, down),
            _ => return Err(error("a dense layer needs its gate, up and down projections")),
        };
        let gate_up = self
            .dense_gate_up
            .as_ref()
            .ok_or_else(|| error("the dense SwiGLU input buffer is missing"))?;
        let m = rows as usize;
        let width = gate.left;
        if !std::ptr::eq(scratch, &self.scratch)
            || !(1..=self.max_rows).contains(&m)
            || gate.right != 0
            || up.right != 0
            || up.left != width
            || gate.k != up.k
            || down.k != width
            || down.left != gate.k
            || down.right != 0
            || gate_up.bytes() < m * 2 * width * 2
            || input.bytes() != m * gate.k * (if input_bf16 { 2 } else { 4 })
            || output.bytes() != m * down.left * (if output_bf16 { 2 } else { 4 })
        {
            return Err(error("invalid dense split MLP geometry or stream"));
        }
        let bf16 = if input_bf16 {
            view(input, m * gate.k * 2)
        } else {
            let mut converted = view(&scratch.bf16, m * gate.k * 2);
            elementwise::narrow_f32_bf16_device(stream, input, &mut converted, m * gate.k)
                .map_err(error)?;
            converted
        };
        let half = width * 2;
        for (part, bank) in [gate, up].into_iter().enumerate() {
            self.launch_bank(stream, (&scratch.fp8, &scratch.scale), bank, m, &bf16, &scratch.output)?;
            // Rows of `width` BF16 values into the gate (part 0) or up (part 1) half.
            unsafe {
                d2d_2d_async(
                    stream,
                    gate_up.ptr_at(part * half).cast_mut(),
                    2 * half,
                    scratch.output.ptr(),
                    half,
                    half,
                    m,
                )
            }
            .map_err(error)?;
        }
        let activated = view(&scratch.bf16, m * width * 2);
        let status = unsafe {
            (activation.launch)(
                activation.entry,
                self.set_stream,
                stream.as_raw(),
                self.rank,
                m as i64,
                width as i64,
                raw(gate_up),
                raw(&activated),
            )
        };
        if status != 0 {
            return Err(error(format!("layer {layer} dense SwiGLU launch returned {status}")));
        }
        if output_bf16 {
            return self.launch_bf16_to(stream, scratch, down, m, &activated, output);
        }
        self.launch_bf16_to(stream, scratch, down, m, &activated, &scratch.output)?;
        let result = view(&scratch.output, m * down.left * 2);
        r5_widen_on_decode_stream(stream, &result, output, m * down.left).map_err(error)
    }
}

impl Runtime {
    /// The packed projection `role` of `key` on `rows` BF16 rows: `input` `[rows, k]` BF16 is
    /// quantized per token (FP8, one UE8M0 scale per 128 columns, this owner's scratch) and multiplied
    /// by the FP8 pack into `output` `[rows, n]` BF16 (a BF16 bank: DeepGEMM's BF16 GEMM on the input
    /// as it is). Any packed bank; DFly2 uses it for the shared key's fusion projection (`Fusion`,
    /// 12288 -> 6144) and may use it for its draft layers' roles. `input` and `output` may be larger
    /// than `rows` rows (views of wider workspaces); neither may be a view of this owner's scratch.
    /// Main stream only.
    pub(super) fn project_generic_bf16_to(
        &self,
        stream: &Stream,
        key: u16,
        role: Role,
        input: &DeviceBuf,
        rows: usize,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(key, role))
            .ok_or_else(|| error(format!("missing key {key} {role:?}")))?;
        let n = bank.left + bank.right;
        if !generic_extent_ok(rows, self.max_rows, bank.k, n, input.bytes(), output.bytes()) {
            return Err(error(format!(
                "key {key} {role:?}: {rows} rows of [{n}, {}] with {} B in and {} B out refused before launch",
                bank.k,
                input.bytes(),
                output.bytes()
            )));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, rows, input, output)
    }

    /// DFly2's hidden correction MLP on `rows` rows: `output` `[rows, 6144]` BF16 =
    /// `down(silu(gate(input)) * up(input))` for `input` `[rows, 12288]` BF16 (the concatenation of
    /// `hidden_norm(h)` and `embed_norm(embed(token))`), with the shared key's `CorrectionGate`,
    /// `CorrectionUp` and `CorrectionDown` packs. The same steps as a dense layer's split MLP: each
    /// projection quantizes its input per token, the gate and up outputs go into the halves of the
    /// dense SwiGLU input rows (the buffer `adopt_dense_gate_up` set), then plain SiLU-and-mul (no
    /// clamp) and the down projection, BF16 out. Main stream only; `input` and `output` must not be
    /// views of this owner's scratch or of the SwiGLU input rows.
    pub(super) fn dfly_correction_mlp(
        &self,
        stream: &Stream,
        input: &DeviceBuf,
        rows: usize,
        output: &DeviceBuf,
    ) -> Result<()> {
        use crate::forward_device::capacity_dfly_weights::DFLY_SHARED_KEY as KEY;
        self.check_stream(stream)?;
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let (gate, up, down) = match (
            self.bank.get(&(KEY, Role::CorrectionGate)),
            self.bank.get(&(KEY, Role::CorrectionUp)),
            self.bank.get(&(KEY, Role::CorrectionDown)),
        ) {
            (Some(gate), Some(up), Some(down)) => (gate, up, down),
            _ => return Err(error("the DFly2 correction needs its gate, up and down packs")),
        };
        let gate_up = self
            .dense_gate_up
            .as_ref()
            .ok_or_else(|| error("the dense SwiGLU input buffer is missing"))?;
        let width = gate.left;
        if !correction_geometry_ok(
            (gate.left, gate.right, gate.k),
            (up.left, up.right, up.k),
            (down.left, down.right, down.k),
        ) || !(1..=self.max_rows).contains(&rows)
            || gate_up.bytes() < rows * 2 * width * 2
            || input.bytes() < rows * gate.k * 2
            || output.bytes() < rows * down.left * 2
        {
            return Err(error("invalid DFly2 correction MLP geometry"));
        }
        let scratch = &self.scratch;
        let half = width * 2;
        for (part, bank) in [gate, up].into_iter().enumerate() {
            self.launch_bank(stream, (&scratch.fp8, &scratch.scale), bank, rows, input, &scratch.output)?;
            // Rows of `width` BF16 values into the gate (part 0) or up (part 1) half.
            unsafe {
                d2d_2d_async(
                    stream,
                    gate_up.ptr_at(part * half).cast_mut(),
                    2 * half,
                    scratch.output.ptr(),
                    half,
                    half,
                    rows,
                )
            }
            .map_err(error)?;
        }
        let activated = view(&scratch.bf16, rows * width * 2);
        let status = unsafe {
            (activation.launch)(
                activation.entry,
                self.set_stream,
                stream.as_raw(),
                self.rank,
                rows as i64,
                width as i64,
                raw(gate_up),
                raw(&activated),
            )
        };
        if status != 0 {
            return Err(error(format!("DFly2 correction SiLU launch returned {status}")));
        }
        self.launch_bf16_to(stream, scratch, down, rows, &activated, output)
    }
}

/// [`Runtime::project_generic_bf16_to`]'s extents: 1 to `max_rows` rows, at least `rows` rows of
/// `k` BF16 values in and of `n` out.
fn generic_extent_ok(rows: usize, max_rows: usize, k: usize, n: usize, input: usize, output: usize) -> bool {
    (1..=max_rows).contains(&rows) && input >= rows * k * 2 && output >= rows * n * 2
}

/// [`Runtime::dfly_correction_mlp`]'s banks as (left, right, k): gate and up `[w, 2 h]` alone (no
/// split), down `[h, w]`, with h the hidden width (6144) and w the activation width.
fn correction_geometry_ok(gate: (usize, usize, usize), up: (usize, usize, usize), down: (usize, usize, usize)) -> bool {
    let width = gate.0;
    gate.1 == 0
        && up == gate
        && gate.2 == 2 * HIDDEN
        && down == (HIDDEN, 0, width)
        && width.is_multiple_of(512)
}

/// One checkpoint input of `pack` as plain extents: (n, k, weight bytes, scale bytes).
type PackPart = (usize, usize, usize, usize);

/// The checkpoint geometry `pack` accepts, checked before anything is allocated:
/// 512 <= k <= MAX_K with k a multiple of 512 (the wrapper packs four 128-column UE8M0
/// scales into one int32), 64 <= n <= MAX_N for the parts together, the left part of a
/// split role a multiple of 128 rows, and every part FP8 [n, k] (n a nonzero multiple of 64)
/// with F32 scales [ceil(n / 128), k / 128] and the same k.
fn pack_geometry_ok(split: bool, parts: &[PackPart]) -> bool {
    let Some(&(left, k, _, _)) = parts.first() else {
        return false;
    };
    let right = parts.get(1).map_or(0, |part| part.0);
    let n = left + right;
    (512..=MAX_K).contains(&k)
        && k.is_multiple_of(512)
        && (64..=MAX_N).contains(&n)
        && (!split || left.is_multiple_of(128))
        && parts.iter().all(|&(part_n, part_k, weight, scales)| {
            part_k == k
                && part_n != 0
                && part_n.is_multiple_of(64)
                && weight == part_n * k
                && scales == part_n.div_ceil(128) * (k / 128) * 4
        })
}

/// The checkpoint parts `[n, k]` of `role` on `layer`, in pack order: q_a then kv_a (QkvA), the
/// shared expert's gate then up (GateUp), one part for every other role. `None` where the layer has
/// no such role.
pub(crate) fn bf16_role_parts(layer: u16, role: Role) -> Option<Vec<(usize, usize)>> {
    use crate::hy4_contract as c;
    let (n, k) = bank_shape(layer, role)?;
    Some(match role {
        Role::QkvA => vec![(c::Q_LORA_RANK as usize, k), (n - c::Q_LORA_RANK as usize, k)],
        Role::GateUp => vec![(n / 2, k), (n / 2, k)],
        _ => vec![(n, k)],
    })
}

/// The checkpoint geometry [`Runtime::pack_bf16`] accepts, checked before anything is allocated:
/// a role the revert table holds as a BF16 bank on `layer`, its parts exactly
/// ([`bf16_role_parts`]), each a BF16 `[n, k]` of `2 n k` bytes, and its (n, k) one of the BF16
/// GEMM's BF16-out shapes.
fn bf16_pack_geometry_ok(layer: u16, role: Role, parts: &[(usize, usize, usize)]) -> bool {
    role_is_bf16(layer, role) && bf16_parts_ok(layer, role, parts)
}

/// [`bf16_pack_geometry_ok`] without the revert table: `parts` are `role`'s checkpoint BF16 parts on
/// `layer`, of a BF16-out shape.
fn bf16_parts_ok(layer: u16, role: Role, parts: &[(usize, usize, usize)]) -> bool {
    let Some(want) = bf16_role_parts(layer, role) else {
        return false;
    };
    let n: usize = want.iter().map(|&(n, _)| n).sum();
    parts.len() == want.len()
        && parts.iter().zip(&want).all(|(&(n, k, bytes), &(want_n, want_k))| {
            (n, k) == (want_n, want_k) && bytes == bf16_bank_bytes(n, k)
        })
        && crate::forward_device::r5_native_bf16::bf16_out_shape_known(n, want[0].1)
}

#[cfg(test)]
fn capacity_projection_geometry(
    role: Role,
    rows: usize,
    input_bytes: usize,
    output_bytes: usize,
) -> Result<(usize, usize)> {
    capacity_projection_geometry_with_limit(role, rows, input_bytes, output_bytes, MAX_ROWS)
}
fn capacity_projection_geometry_with_limit(
    role: Role,
    rows: usize,
    input_bytes: usize,
    output_bytes: usize,
    max_rows: usize,
) -> Result<(usize, usize)> {
    let (n, k) = match role {
        Role::QkvA => (2624, 6144),
        Role::QueryB => (16384, 2048),
        Role::IndexQuery => (4096, 2048),
        Role::AttentionGate => (crate::hy4_contract::OUTPUT_GATE_WIDTH, HIDDEN),
        _ => {
            return Err(error(
                "this role is outside the direct capacity projection interface",
            ));
        }
    };
    if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows)
        || !(1..=max_rows).contains(&rows)
        || input_bytes != rows * k * 2
        || output_bytes != rows * n * 2
    {
        return Err(error(
            "direct capacity BF16 projection extent refused before launch",
        ));
    }
    Ok((n, k))
}

fn drain_or_abort(stream: &Stream) {
    if sync_kernel_writes(stream, "native packed dense projection storage").is_err() {
        eprintln!("r5-native-dense: completion is unknown; aborting with owners live");
        std::process::abort();
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // The rank actor owns every submission. The Arc preserves the actual stream
        // even when an enclosing prepare call still holds its mutex on this actor.
        let _keep_stream = &self.stream;
        let stream = Stream::from_raw(self.pointer as Raw);
        if self.check_stream(&stream).is_err() {
            eprintln!("r5-native-dense: foreign actor attempted projection retirement");
            std::process::abort();
        }
        drain_or_abort(&stream);
        if let Some(shared) = &self.shared {
            drain_or_abort(&shared.stream);
        }
    }
}

#[cfg(test)]
mod capacity_projection_tests {
    #[test]
    fn explicit_large_projection_extents_preserve_the_legacy_65_row_rejection() {
        for (role, n, k) in [
            (super::Role::QkvA, 2624, 6144),
            (super::Role::QueryB, 16384, 2048),
            (super::Role::IndexQuery, 4096, 2048),
            (super::Role::AttentionGate, 16384, 6144),
        ] {
            for rows in [65usize, 127, 128, 1023, 1024] {
                assert_eq!(
                    super::capacity_projection_geometry_with_limit(
                        role,
                        rows,
                        rows * k * 2,
                        rows * n * 2,
                        1024
                    )
                    .unwrap(),
                    (n, k)
                );
                assert!(
                    super::capacity_projection_geometry(role, rows, rows * k * 2, rows * n * 2)
                        .is_err()
                );
                assert!(
                    super::capacity_projection_geometry_with_limit(
                        role,
                        rows,
                        rows * k * 2 - 2,
                        rows * n * 2,
                        1024
                    )
                    .is_err()
                );
            }
            assert!(
                super::capacity_projection_geometry_with_limit(
                    role,
                    1025,
                    1025 * k * 2,
                    1025 * n * 2,
                    1024
                )
                .is_err()
            );
        }
    }
    use super::*;
    #[test]
    fn direct_roles_preserve_checkpoint_axes_and_exact_bf16_row_extents() {
        for (role, n, k) in [
            (Role::QkvA, 2624, 6144),
            (Role::QueryB, 16384, 2048),
            (Role::IndexQuery, 4096, 2048),
            (Role::AttentionGate, 16384, 6144),
        ] {
            for rows in 1..=64 {
                assert_eq!(
                    capacity_projection_geometry(role, rows, rows * k * 2, rows * n * 2).unwrap(),
                    (n, k)
                );
                for (input, output) in [
                    (rows * k * 4, rows * n * 2),
                    (rows * k * 2, rows * n * 4),
                    (rows * k * 2 - 1, rows * n * 2),
                    (rows * k * 2, rows * n * 2 - 1),
                ] {
                    assert!(capacity_projection_geometry(role, rows, input, output).is_err());
                }
            }
            assert!(capacity_projection_geometry(role, 0, 0, 0).is_err());
            assert!(capacity_projection_geometry(role, 65, 65 * k * 2, 65 * n * 2).is_err());
            assert!(capacity_projection_geometry(role, usize::MAX, 0, 0).is_err());
        }
        for role in [Role::KvB, Role::AttentionOut, Role::GateUp, Role::Down] {
            assert!(capacity_projection_geometry(role, 1, 6144 * 2, 6144 * 2).is_err());
        }
    }
}

#[cfg(test)]
mod bank_budget_tests {
    use super::{
        bank_budget, bank_bytes_in, bank_shape, bf16_bank_bytes, bf16_bank_extra_bytes_in, bf16_bank_total_bytes,
        bf16_bank_total_bytes_in, bf16_banks, bf16_banks_in, bf16_pack_geometry_ok, bf16_parts_ok, bf16_role_parts,
        packed_bytes, pack_geometry_ok, role_is_bf16, role_is_bf16_in, Role, PACKED_ROLES,
    };
    use crate::weights::RevertSet;

    /// One role of a layer: whether it is a split role, and its checkpoint parts `[n, k]`.
    type RoleParts = (Role, bool, Vec<(usize, usize)>);

    /// The budget is Hy4's bank, recounted role by role the way the capacity path packs it
    /// (capacity_nn's role list): each set's revert table's roles as BF16 banks, every other one as an
    /// FP8 pack; every geometry passes its pack's own check.
    #[test]
    fn the_bank_budget_is_hy4s_packed_projections() {
        for set in RevertSet::ALL {
            bank_budget_recounted(set);
        }
        // The process's set (the shipped one in a test process) is what the packs check against.
        assert_eq!(crate::weights::active_revert_set(), RevertSet::Shipped);
        assert_eq!((bf16_banks(), bf16_bank_total_bytes()), (bf16_banks_in(RevertSet::Shipped), 5_813_305_344));
    }

    fn bank_budget_recounted(set: RevertSet) {
        use crate::hy4_contract as c;
        let mut total = 0usize;
        for layer in 0..c::LAYERS as u16 {
            let mut roles: Vec<RoleParts> = vec![
                (Role::QkvA, true, vec![(2048, 6144), (576, 6144)]),
                (Role::QueryB, false, vec![(16384, 2048)]),
                (Role::AttentionOut, false, vec![(6144, 16384)]),
                (Role::AttentionGate, false, vec![(16384, 6144)]),
            ];
            if layer < c::FIRST_DENSE {
                roles.push((Role::Down, false, vec![(6144, 18432)]));
                roles.push((Role::DenseGate, false, vec![(18432, 6144)]));
                roles.push((Role::DenseUp, false, vec![(18432, 6144)]));
            } else {
                roles.push((Role::Down, false, vec![(6144, 2048)]));
                roles.push((Role::GateUp, true, vec![(2048, 6144), (2048, 6144)]));
            }
            if c::FULL_LAYERS.contains(&layer) {
                roles.push((Role::IndexQuery, false, vec![(4096, 2048)]));
            }
            assert_eq!(
                PACKED_ROLES.iter().filter(|&&role| bank_shape(layer, role).is_some()).count(),
                roles.len(),
                "layer {layer}"
            );
            for (role, split, parts) in roles {
                let n: usize = parts.iter().map(|(n, _)| n).sum();
                let k = parts[0].1;
                assert_eq!(bank_shape(layer, role), Some((n, k)), "layer {layer} {role:?}");
                assert_eq!(bf16_role_parts(layer, role).unwrap(), parts, "layer {layer} {role:?}");
                if role_is_bf16_in(set, layer, role) {
                    let geometry: Vec<_> = parts.iter().map(|&(n, k)| (n, k, n * k * 2)).collect();
                    assert!(bf16_parts_ok(layer, role, &geometry), "{set:?} layer {layer} {role:?} {parts:?}");
                    if set == RevertSet::Shipped {
                        assert!(bf16_pack_geometry_ok(layer, role, &geometry), "layer {layer} {role:?} {parts:?}");
                    }
                    total += bf16_bank_bytes(n, k);
                } else {
                    let geometry: Vec<_> =
                        parts.iter().map(|&(n, k)| (n, k, n * k, n.div_ceil(128) * (k / 128) * 4)).collect();
                    assert!(pack_geometry_ok(split, &geometry), "layer {layer} {parts:?}");
                    total += packed_bytes(n, k);
                }
            }
        }
        assert_eq!(bank_budget(set), total, "{set:?}");
        // Every role an FP8 pack (the former bank without the dense SwiGLU input rows, 301,989,888 B,
        // now a view of the MoE workspace); the BF16 banks add their difference.
        assert_eq!(bank_bytes_in(set, false), 23_482_460_160 - 301_989_888);
        assert_eq!(bank_budget(set), bank_bytes_in(set, false) + bf16_bank_extra_bytes_in(set));
        assert_eq!(bank_budget(set), bank_bytes_in(set, true));
        // linear_gate's 78 projections are what took the bank past the former fixed 20 GiB.
        let gate = c::LAYERS as usize * packed_bytes(16384, 6144);
        assert!(bank_bytes_in(set, false) - gate < 20 << 30 && bank_budget(set) > 20 << 30);
    }

    /// The table as shipped: the shared experts' GateUp and Down on layers 1 to 77 are the BF16
    /// banks, 5,813,305,344 B of weights where their FP8 packs took 2,929,360,896 B; every other
    /// role, layer 0's included, stays an FP8 pack.
    #[test]
    fn the_shipped_table_holds_the_shared_experts_as_bf16_banks() {
        let mut want = Vec::new();
        for layer in 1..crate::hy4_contract::LAYERS as u16 {
            want.push((layer, Role::Down));
            want.push((layer, Role::GateUp));
        }
        assert_eq!(bf16_banks(), want);
        for layer in 0..crate::hy4_contract::LAYERS as u16 {
            for role in [Role::QkvA, Role::QueryB, Role::AttentionOut, Role::AttentionGate, Role::IndexQuery] {
                assert!(!role_is_bf16(layer, role), "layer {layer} {role:?} stays FP8");
            }
        }
        for role in [Role::Down, Role::DenseGate, Role::DenseUp] {
            assert!(!role_is_bf16(0, role), "the dense layer's {role:?} stays FP8");
        }
        let shipped = RevertSet::Shipped;
        assert_eq!((bf16_bank_total_bytes_in(shipped), bf16_bank_extra_bytes_in(shipped)), (5_813_305_344, 2_883_944_448));
        assert_eq!(bf16_bank_total_bytes_in(shipped) - bf16_bank_extra_bytes_in(shipped), 2_929_360_896);
        // Each shared expert's 37,453,824 B.
        assert_eq!(2_883_944_448usize, 77 * 37_453_824);
        assert_eq!(bank_budget(shipped), 26_064_414_720);
    }

    /// `[scheduler] bf16_attention_inputs = true`: every packed role of layer 0 (q_a with kv_a, q_b,
    /// o_proj, linear_gate, the dense gate, up and down, the index query) and QkvA, QueryB and the
    /// shared experts' GateUp and Down on layers 1 to 77 are BF16 banks: 14,661,713,920 B of weights
    /// where their FP8 packs took 7,388,129,280 B, 7,273,584,640 B more (4,389,640,192 B more than the
    /// shipped table); o_proj and linear_gate of layers 1 to 77 stay FP8 packs (the checkpoint's FP8).
    #[test]
    fn the_attention_inputs_table_holds_layer_0_and_the_attention_inputs_as_bf16_banks() {
        let set = RevertSet::AttentionInputs;
        let mut want = vec![
            (0, Role::QkvA),
            (0, Role::QueryB),
            (0, Role::AttentionOut),
            (0, Role::AttentionGate),
            (0, Role::Down),
            (0, Role::DenseGate),
            (0, Role::DenseUp),
            (0, Role::IndexQuery),
        ];
        for layer in 1..crate::hy4_contract::LAYERS as u16 {
            want.extend([(layer, Role::QkvA), (layer, Role::QueryB), (layer, Role::Down), (layer, Role::GateUp)]);
        }
        assert_eq!(bf16_banks_in(set), want);
        for layer in 1..crate::hy4_contract::LAYERS as u16 {
            for role in [Role::AttentionOut, Role::AttentionGate, Role::IndexQuery] {
                assert!(!role_is_bf16_in(set, layer, role), "layer {layer} {role:?} stays FP8");
            }
        }
        assert_eq!((bf16_bank_total_bytes_in(set), bf16_bank_extra_bytes_in(set)), (14_661_713_920, 7_273_584_640));
        assert_eq!(bf16_bank_total_bytes_in(set) - bf16_bank_extra_bytes_in(set), 7_388_129_280);
        assert_eq!(bf16_bank_extra_bytes_in(set) - bf16_bank_extra_bytes_in(RevertSet::Shipped), 4_389_640_192);
        assert_eq!(bank_budget(set), 30_454_054_912);
        // The DFly2 keys stay FP8 packs under either table.
        for key in 78..84 {
            assert!(PACKED_ROLES.iter().all(|&role| !role_is_bf16_in(set, key, role)), "key {key}");
        }
    }

    /// Every packed role of every layer has a BF16-out shape the GEMM takes, so any revert table
    /// finds its kernels; the BF16 pack takes exactly the checkpoint's BF16 parts.
    #[test]
    fn every_role_is_a_bf16_out_shape_and_the_bf16_pack_takes_exactly_its_parts() {
        for layer in 0..crate::hy4_contract::LAYERS as u16 {
            for role in PACKED_ROLES {
                if let Some((n, k)) = bank_shape(layer, role) {
                    assert!(crate::forward_device::r5_native_bf16::bf16_out_shape_known(n, k), "layer {layer} {role:?}");
                }
            }
        }
        let ok = |layer, role, parts: &[(usize, usize)]| {
            bf16_parts_ok(layer, role, &parts.iter().map(|&(n, k)| (n, k, n * k * 2)).collect::<Vec<_>>())
        };
        assert!(ok(0, Role::QkvA, &[(2048, 6144), (576, 6144)]));
        assert!(!ok(0, Role::QkvA, &[(576, 6144), (2048, 6144)]), "q_a first");
        assert!(!ok(0, Role::QkvA, &[(2624, 6144)]), "two parts");
        assert!(ok(0, Role::Down, &[(6144, 18432)]));
        assert!(!ok(0, Role::Down, &[(18432, 6144)]), "the down's axes");
        assert!(ok(0, Role::DenseGate, &[(18432, 6144)]) && ok(0, Role::DenseUp, &[(18432, 6144)]));
        assert!(ok(0, Role::IndexQuery, &[(4096, 2048)]) && ok(0, Role::AttentionOut, &[(6144, 16384)]));
        assert!(!ok(0, Role::GateUp, &[(2048, 6144), (2048, 6144)]) && !ok(0, Role::KvB, &[(32768, 512)]));
        assert!(ok(1, Role::GateUp, &[(2048, 6144), (2048, 6144)]) && ok(1, Role::Down, &[(6144, 2048)]));
        // FP8 bytes (half) or a scale-sized remainder are refused.
        assert!(!bf16_parts_ok(0, Role::QueryB, &[(16384, 2048, 16384 * 2048)]));
        assert!(!bf16_parts_ok(0, Role::QueryB, &[(16384, 2048, 16384 * 2048 * 2 + 4)]));
        // The pack takes them only where the revert table holds the role as a BF16 bank.
        for (layer, role, parts) in [
            (0, Role::QkvA, vec![(2048, 6144, 2048 * 6144 * 2), (576, 6144, 576 * 6144 * 2)]),
            (0, Role::Down, vec![(6144, 18432, 6144 * 18432 * 2)]),
            (1, Role::QkvA, vec![(2048, 6144, 2048 * 6144 * 2), (576, 6144, 576 * 6144 * 2)]),
            (1, Role::GateUp, vec![(2048, 6144, 2048 * 6144 * 2), (2048, 6144, 2048 * 6144 * 2)]),
            (77, Role::Down, vec![(6144, 2048, 6144 * 2048 * 2)]),
        ] {
            assert!(bf16_parts_ok(layer, role, &parts), "layer {layer} {role:?}");
            assert_eq!(bf16_pack_geometry_ok(layer, role, &parts), role_is_bf16(layer, role), "layer {layer} {role:?}");
        }
    }
}

#[cfg(test)]
mod pack_geometry_tests {
    use super::{pack_geometry_ok, PackPart, MAX_K, MAX_N};

    /// One well-formed part: FP8 weight [n, k] and F32 scales [ceil(n / 128), k / 128].
    fn part(n: usize, k: usize) -> PackPart {
        (n, k, n * k, n.div_ceil(128) * (k / 128) * 4)
    }

    #[test]
    fn the_k_bound_is_the_hy4_dense_down_width_and_fits_the_wrapper() {
        assert_eq!(MAX_K, 18432);
        // native/r5_deepgemm/dense.c: 512 <= k <= 32768, k a multiple of 512.
        let (lo, hi) = (512usize, 32768usize);
        assert!((lo..=hi).contains(&MAX_K) && MAX_K.is_multiple_of(512));
    }

    #[test]
    fn hy4_dense_down_is_accepted_and_one_step_past_the_bound_is_refused() {
        // Hy4 dense down: N 6144 (hidden), K 18432 (intermediate).
        assert!(pack_geometry_ok(false, &[part(6144, 18432)]));
        assert!(!pack_geometry_ok(false, &[part(6144, MAX_K + 512)]));
        // The widths the bound accepted before are still accepted (GLM-5.3 o_proj 6144:16384).
        assert!(pack_geometry_ok(false, &[part(6144, 16384)]));
        assert!(pack_geometry_ok(false, &[part(6144, 512)]));
        assert!(!pack_geometry_ok(false, &[part(6144, 0)]));
    }

    #[test]
    fn k_must_be_a_multiple_of_512_and_equal_across_parts() {
        assert!(!pack_geometry_ok(false, &[part(6144, 18432 - 128)]));
        assert!(!pack_geometry_ok(true, &[part(2048, 6144), part(2048, 4096)]));
        assert!(pack_geometry_ok(true, &[part(2048, 6144), part(2048, 6144)]));
    }

    #[test]
    fn n_bounds_and_the_split_alignment_hold() {
        assert!(pack_geometry_ok(false, &[part(MAX_N, 6144)]));
        assert!(!pack_geometry_ok(false, &[part(MAX_N + 64, 6144)]));
        assert!(!pack_geometry_ok(false, &[part(0, 6144)]));
        assert!(!pack_geometry_ok(false, &[part(6144 + 32, 6144)]));
        // A split role's left part must be a multiple of 128 rows.
        assert!(!pack_geometry_ok(true, &[part(64, 6144), part(128, 6144)]));
        // The Hy4 dense gate and up together (2 x 18432) exceed MAX_N: they stay refused as
        // one split role (splitting them into two GEMMs is a later change).
        assert!(!pack_geometry_ok(true, &[part(18432, 6144), part(18432, 6144)]));
        // Packed apart (Role::DenseGate / Role::DenseUp), each fits.
        assert!(pack_geometry_ok(false, &[part(18432, 6144)]));
        assert!(!pack_geometry_ok(false, &[]));
    }

    #[test]
    fn weight_and_scale_extents_must_match_the_shape() {
        let (n, k) = (6144, 18432);
        let (pn, pk, weight, scales) = part(n, k);
        assert!(!pack_geometry_ok(false, &[(pn, pk, weight - 1, scales)]));
        assert!(!pack_geometry_ok(false, &[(pn, pk, weight, scales + 4)]));
    }
}

/// Host references of layer 0's BF16 GEMMs against FP64 (no GPU): every role's shape, the full
/// reduction depth, a sample of output columns.
#[cfg(test)]
mod bf16_reference_tests {
    use super::{bank_shape, Role, PACKED_ROLES};

    /// Round to the nearest BF16, ties to even (finite values only here).
    fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
    }

    fn bf16_value(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    /// Deterministic BF16 values of either sign over about four binades, times `scale`.
    fn operand(len: usize, seed: u64, scale: f64) -> Vec<u16> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f64 / (1u64 << 24) as f64) * 2.0 - 1.0;
                bf16_bits((unit * scale) as f32)
            })
            .collect()
    }

    /// The host twin of DeepGEMM's BF16 GEMM for one output: the products accumulated in F32 along
    /// k, rounded once to BF16 (an F32 accumulator, no split-K under the deterministic switch).
    fn twin(row: &[u16], column: &[u16]) -> u16 {
        bf16_bits(row.iter().zip(column).fold(0.0f32, |acc, (&x, &w)| acc + bf16_value(x) * bf16_value(w)))
    }

    /// The exact product in FP64 and the sum of the products' magnitudes.
    fn exact(row: &[u16], column: &[u16]) -> (f64, f64) {
        row.iter().zip(column).fold((0.0, 0.0), |(sum, magnitude), (&x, &w)| {
            let p = f64::from(bf16_value(x)) * f64::from(bf16_value(w));
            (sum + p, magnitude + p.abs())
        })
    }

    /// Half a BF16 ulp of `value` (8 significant bits).
    fn half_ulp(value: f64) -> f64 {
        if value == 0.0 { 0.0 } else { 2f64.powi(value.abs().log2().floor() as i32 - 8) }
    }

    /// The bound of a BF16-out GEMM against FP64: half a BF16 ulp of the result plus the F32
    /// accumulation bound k * 2^-24 * sum |x w| (1 % slack for the bound's own rounding).
    fn bound(exact: f64, got: f64, k: usize, magnitude: f64) -> f64 {
        half_ulp(exact.abs().max(got.abs())) + k as f64 * 2f64.powi(-24) * magnitude * 1.01
    }

    /// E4M3 rounding of `value / scale` (3 mantissa bits, subnormal step 2^-9, saturating at 448),
    /// times `scale`: the FP8 path's operands.
    fn e4m3(value: f32, scale: f64) -> f64 {
        let x = f64::from(value) / scale;
        if x == 0.0 {
            return 0.0;
        }
        let step = if x.abs() < 2f64.powi(-6) { 2f64.powi(-9) } else { 2f64.powi(x.abs().log2().floor() as i32 - 3) };
        ((x / step).round_ties_even() * step).clamp(-448.0, 448.0) * scale
    }

    /// A UE8M0 scale: the power of two at or above `amax / 448`.
    fn ue8m0(amax: f32) -> f64 {
        if amax == 0.0 { 1.0 } else { 2f64.powi((f64::from(amax) / 448.0).log2().ceil() as i32) }
    }

    /// The FP8 path for one output: the activation quantized per 1 x 128, the weight per 128 x 128
    /// block (here: per 128 columns of the one row, the block's other rows share its scale only
    /// through their amax, which the sample does not hold), products summed exactly.
    fn fp8_path(row: &[u16], column: &[u16]) -> f64 {
        row.chunks(128)
            .zip(column.chunks(128))
            .map(|(x, w)| {
                let sx = ue8m0(x.iter().map(|&v| bf16_value(v).abs()).fold(0.0, f32::max));
                let sw = ue8m0(w.iter().map(|&v| bf16_value(v).abs()).fold(0.0, f32::max));
                x.iter().zip(w).map(|(&a, &b)| e4m3(bf16_value(a), sx) * e4m3(bf16_value(b), sw)).sum::<f64>()
            })
            .sum()
    }

    /// Output columns sampled from `n`: the first and last two, the middle, and 27 spread between.
    fn columns(n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = vec![0, 1, n / 2, n - 2, n - 1];
        out.extend((1..28).map(|i| i * n / 28 + i % 7));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Every BF16 GEMM a revert table can ask for (q_a with kv_a, q_b, o_proj, linear_gate, the dense
    /// gate, up and down, the index query, a shared expert's gate/up and down: the roles of layers 0
    /// and 1) at its own (n, k), over the full reduction depth: the host twin
    /// is within its bound of FP64 on every sampled output of three rows, the bound is exercised, and
    /// the FP8 path (both operands rounded to E4M3 with UE8M0 scales) lies far further from
    /// FP64 than the BF16 GEMM.
    #[test]
    fn every_layer_0_bf16_gemm_reference_is_within_its_bound_of_fp64() {
        let mut shapes: Vec<(Role, usize, usize)> = Vec::new();
        for layer in [0u16, 1] {
            for role in PACKED_ROLES {
                if let Some((n, k)) = bank_shape(layer, role) {
                    if !shapes.iter().any(|&(_, sn, sk)| (sn, sk) == (n, k)) {
                        shapes.push((role, n, k));
                    }
                }
            }
        }
        assert_eq!(shapes.len(), 9, "the BF16-out shapes but the indexer projection's");
        for (index, (role, n, k)) in shapes.into_iter().enumerate() {
            assert!(crate::forward_device::r5_native_bf16::bf16_out_shape_known(n, k), "{role:?}");
            let rows = 3;
            let a = operand(rows * k, 7 + index as u64, 1.0);
            let (mut worst, mut bf16_error, mut fp8_error) = (0.0f64, 0.0f64, 0.0f64);
            for column in columns(n) {
                let w = operand(k, 1_000 * (index as u64 + 1) + column as u64, 0.05);
                for row in 0..rows {
                    let x = &a[row * k..(row + 1) * k];
                    let got = f64::from(bf16_value(twin(x, &w)));
                    let (exact, magnitude) = exact(x, &w);
                    let limit = bound(exact, got, k, magnitude);
                    assert!((got - exact).abs() <= limit, "{role:?} ({row}, {column}): {got} vs {exact}, bound {limit}");
                    worst = worst.max((got - exact).abs() / limit);
                    bf16_error += (got - exact).abs();
                    fp8_error += (fp8_path(x, &w) - exact).abs();
                }
            }
            assert!(worst > 0.0, "{role:?}: the bound is exercised");
            assert!(fp8_error > 8.0 * bf16_error, "{role:?}: FP8 {fp8_error} against BF16 {bf16_error}");
        }
    }

    /// The dense down (6144 x 18432): the competitor shards its reduction 8 ways under TP8 (k 2304
    /// per rank, each partial rounded to BF16, then summed), so the two cannot be bitwise equal. Both
    /// stay within their own bounds of FP64, and therefore within the sum of the two bounds of each
    /// other; that, with M-invariance, is the dense down's proof.
    #[test]
    fn the_dense_down_and_its_8_way_sharded_twin_meet_within_their_fp64_bounds() {
        let (n, k) = bank_shape(0, Role::Down).unwrap();
        assert_eq!((n, k), (6144, 18432));
        let shard = k / 8;
        let x = operand(k, 41, 1.0);
        let mut differ = 0;
        for column in columns(n) {
            let w = operand(k, 77 + column as u64, 0.05);
            let ours = f64::from(bf16_value(twin(&x, &w)));
            let (exact, magnitude) = exact(&x, &w);
            let ours_bound = bound(exact, ours, k, magnitude);
            // Each rank's partial in BF16, then the sum of the eight partials rounded once.
            let partials: Vec<f32> = (0..8)
                .map(|s| bf16_value(twin(&x[s * shard..(s + 1) * shard], &w[s * shard..(s + 1) * shard])))
                .collect();
            let sharded = f64::from(bf16_value(bf16_bits(partials.iter().sum::<f32>())));
            let sharded_bound = half_ulp(exact.abs().max(sharded.abs()))
                + partials.iter().map(|&p| half_ulp(f64::from(p))).sum::<f64>()
                + (shard + 8) as f64 * 2f64.powi(-24) * magnitude * 1.01;
            assert!((ours - exact).abs() <= ours_bound, "column {column}");
            assert!((sharded - exact).abs() <= sharded_bound, "column {column}");
            assert!((ours - sharded).abs() <= ours_bound + sharded_bound, "column {column}");
            differ += usize::from(ours != sharded);
        }
        assert!(differ > 0, "the sharded reduction differs from ours somewhere: no bitwise comparison");
    }

    /// A shared expert's MLP on the BF16 path (the revert table's SharedExperts row: GateUp and Down
    /// as BF16 banks, the SwiGLU as today), against FP64: the fused gate/up GEMM (4096 x 6144, BF16
    /// out), SwiGLU in F32 rounded to BF16, the down GEMM (6144 x 2048, BF16 out). Every sampled output
    /// is within its bound of the exact chain (the BF16 roundings of the gate/up outputs and of the
    /// activation, each half an ulp, carried through the down projection, plus the down's own rounding
    /// and accumulation), and the FP8 path (input, weights and activation rounded to E4M3) lies far
    /// further from it.
    #[test]
    fn a_shared_experts_bf16_mlp_is_within_its_bound_of_fp64() {
        let (hidden, inter) = (6144usize, 2048usize);
        assert_eq!(super::bank_shape(1, Role::GateUp), Some((2 * inter, hidden)));
        assert_eq!(super::bank_shape(1, Role::Down), Some((hidden, inter)));
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let rows = 2;
        let x = operand(rows * hidden, 91, 1.0);
        let gate_up: Vec<Vec<u16>> = (0..2 * inter).map(|c| operand(hidden, 5_000 + c as u64, 0.02)).collect();
        let down_cols = columns(hidden);
        let down: Vec<Vec<u16>> = down_cols.iter().map(|&c| operand(inter, 9_000 + c as u64, 0.03)).collect();
        let (mut bf16_error, mut fp8_error, mut worst) = (0.0f64, 0.0f64, 0.0f64);
        for row in 0..rows {
            let xr = &x[row * hidden..(row + 1) * hidden];
            // The BF16 path and the exact chain, column by column of the intermediate.
            let mut act = Vec::with_capacity(inter);
            let mut act64 = Vec::with_capacity(inter);
            let mut act_fp8 = Vec::with_capacity(inter);
            let mut slack = Vec::with_capacity(inter);
            for j in 0..inter {
                let (g, u) = (bf16_value(twin(xr, &gate_up[j])), bf16_value(twin(xr, &gate_up[inter + j])));
                let (g64, gm) = exact(xr, &gate_up[j]);
                let (u64_, um) = exact(xr, &gate_up[inter + j]);
                act.push(bf16_bits((f64::from(g) / (1.0 + (-f64::from(g)).exp()) * f64::from(u)) as f32));
                act64.push(silu(g64) * u64_);
                act_fp8.push((silu(fp8_path(xr, &gate_up[j])) * fp8_path(xr, &gate_up[inter + j])) as f32);
                // How far the BF16 activation may sit from the exact one: the gate/up outputs' own
                // bounds (half an ulp plus the F32 accumulation), through silu (slope below 1.1) and
                // the product, plus the activation's own half ulp.
                let (eg, eu) = (bound(g64, f64::from(g), hidden, gm), bound(u64_, f64::from(u), hidden, um));
                let a = silu(g64) * u64_;
                slack.push(half_ulp(a) + 1.1 * eg * (u64_.abs() + eu) + silu(g64).abs() * eu);
            }
            for (column, w) in down.iter().enumerate() {
                let got = f64::from(bf16_value(twin(&act, w)));
                let exact64: f64 = act64.iter().zip(w).map(|(&a, &wv)| a * f64::from(bf16_value(wv))).sum();
                let carried: f64 = slack.iter().zip(w).map(|(&s, &wv)| s * f64::from(bf16_value(wv)).abs()).sum();
                let magnitude: f64 = act.iter().zip(w).map(|(&a, &wv)| (f64::from(bf16_value(a)) * f64::from(bf16_value(wv))).abs()).sum();
                let limit = half_ulp(exact64.abs().max(got.abs())) + carried * 1.01 + inter as f64 * 2f64.powi(-24) * magnitude * 1.01;
                assert!((got - exact64).abs() <= limit, "row {row} column {}: {got} vs {exact64}, bound {limit}", down_cols[column]);
                worst = worst.max((got - exact64).abs() / limit);
                bf16_error += (got - exact64).abs();
                // The FP8 path: the activation quantized 1 x 128 before the down projection.
                let fp8: f64 = act_fp8
                    .chunks(128)
                    .zip(w.chunks(128))
                    .map(|(a, wv)| {
                        let sa = ue8m0(a.iter().map(|v| v.abs()).fold(0.0, f32::max));
                        let sw = ue8m0(wv.iter().map(|&v| bf16_value(v).abs()).fold(0.0, f32::max));
                        a.iter().zip(wv).map(|(&av, &b)| e4m3(av, sa) * e4m3(bf16_value(b), sw)).sum::<f64>()
                    })
                    .sum();
                fp8_error += (fp8 - exact64).abs();
            }
        }
        assert!(worst > 0.0, "the bound is exercised");
        assert!(fp8_error > 4.0 * bf16_error, "FP8 {fp8_error} against BF16 {bf16_error}");
    }
}

#[cfg(test)]
mod dfly_bank_tests {
    use super::{
        correction_geometry_ok, dfly_bank_bytes, dfly_bank_shape, generic_extent_ok, is_dfly_key, packed_bytes,
        pack_geometry_ok, role_is_bf16, Role, DFLY_BANK_BUDGET, DFLY_LAYER_ROLES, DFLY_SHARED_ROLES, PACKED_ROLES,
    };

    /// DFly2's banks: the draft layers at 78 to 82 take the target's attention shapes and a dense MLP
    /// of the dense intermediate, the shared key 83 its fusion and correction projections; every one
    /// passes the FP8 pack's own geometry check, none is a BF16 bank, and nothing else is a DFly2 bank.
    #[test]
    fn the_dfly_banks_are_fp8_packs_of_their_checkpoint_shapes() {
        let mut total = 0;
        for key in 78..=83u16 {
            assert!(is_dfly_key(key));
            for role in PACKED_ROLES.into_iter().chain(DFLY_SHARED_ROLES) {
                assert!(!role_is_bf16(key, role), "key {key} {role:?} is an FP8 pack");
                let Some((n, k)) = dfly_bank_shape(key, role) else { continue };
                let split = role == Role::QkvA;
                let parts: Vec<(usize, usize)> = if split { vec![(2048, k), (576, k)] } else { vec![(n, k)] };
                let geometry: Vec<_> = parts.iter().map(|&(n, k)| (n, k, n * k, n.div_ceil(128) * (k / 128) * 4)).collect();
                assert!(pack_geometry_ok(split, &geometry), "key {key} {role:?} [{n}, {k}]");
                total += packed_bytes(n, k);
            }
        }
        assert_eq!(total, dfly_bank_bytes());
        assert_eq!(DFLY_BANK_BUDGET, 3_243_088_896);
        let shapes = |key| DFLY_LAYER_ROLES.map(|role| dfly_bank_shape(key, role));
        for key in 78..83 {
            assert_eq!(
                shapes(key),
                [
                    Some((2624, 6144)),
                    Some((16384, 2048)),
                    Some((16384, 6144)),
                    Some((6144, 16384)),
                    Some((18432, 6144)),
                    Some((18432, 6144)),
                    Some((6144, 18432)),
                ]
            );
            assert!(DFLY_SHARED_ROLES.iter().all(|&role| dfly_bank_shape(key, role).is_none()));
            assert_eq!(dfly_bank_shape(key, Role::GateUp), None);
            assert_eq!(dfly_bank_shape(key, Role::IndexQuery), None);
        }
        assert_eq!(
            DFLY_SHARED_ROLES.map(|role| dfly_bank_shape(83, role)),
            [Some((6144, 12288)), Some((6144, 12288)), Some((6144, 12288)), Some((6144, 6144))]
        );
        assert!(DFLY_LAYER_ROLES.iter().all(|&role| dfly_bank_shape(83, role).is_none()));
        for key in [0, 1, 61, 77, 84] {
            assert!(!is_dfly_key(key));
            assert!(PACKED_ROLES.into_iter().chain(DFLY_SHARED_ROLES).all(|role| dfly_bank_shape(key, role).is_none()));
        }
        // The target's own budget does not count the DFly2-only roles anywhere.
        for layer in 0..78 {
            for role in DFLY_SHARED_ROLES {
                assert_eq!(super::bank_shape(layer, role), None);
            }
        }
    }

    /// The correction MLP's banks: gate and up [6144, 12288] alone, down [6144, 6144].
    #[test]
    fn the_correction_geometry_and_the_generic_extents_are_checked() {
        let (gate, down) = ((6144, 0, 12288), (6144, 0, 6144));
        assert!(correction_geometry_ok(gate, gate, down));
        assert!(!correction_geometry_ok(gate, (6144, 0, 6144), down), "up takes the same input");
        assert!(!correction_geometry_ok((18432, 0, 6144), (18432, 0, 6144), (6144, 0, 18432)), "a layer's MLP");
        assert!(!correction_geometry_ok(gate, gate, (6144, 0, 12288)));
        assert!(!correction_geometry_ok((3072, 3072, 12288), (3072, 3072, 12288), down), "no split");
        // Generic projection: at least `rows` rows in and out, 1 to max_rows rows.
        assert!(generic_extent_ok(160, 4096, 12288, 6144, 160 * 12288 * 2, 160 * 6144 * 2));
        assert!(generic_extent_ok(1, 4096, 12288, 6144, 4096 * 12288 * 2, 4096 * 6144 * 2));
        assert!(!generic_extent_ok(160, 4096, 12288, 6144, 160 * 12288 * 2 - 1, 160 * 6144 * 2));
        assert!(!generic_extent_ok(160, 4096, 12288, 6144, 160 * 12288 * 2, 160 * 6144 * 2 - 2));
        assert!(!generic_extent_ok(0, 4096, 12288, 6144, 0, 0));
        assert!(!generic_extent_ok(4097, 4096, 1, 1, usize::MAX, usize::MAX));
    }
}
