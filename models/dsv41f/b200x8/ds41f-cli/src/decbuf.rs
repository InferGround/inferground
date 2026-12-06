//! The decode run's per-step buffer cache.
//!
//! Why this module exists
//! ----------------------
//! One decode step of the forty-layer walk allocated ~6,300 device buffers
//! (measured before this module existed), and the nsys replay of one step
//! attributed **4,874 `cudaMemset` nodes / 6.60 ms** to that traffic, 4,714 of
//! them under 1 MB (round-6 decode replay). Two
//! primitives issue those memsets:
//!
//! * [`crate::allocpool`]'s position table clears a block every time it hands it
//!   out again (`clear_block` in `alloc_slot`), so that a reused slot never shows
//!   its previous layer's bytes in padding a consumer addresses by stride;
//! * [`crate::layer0::Buffer::zeros`] issues its own memset after the allocation,
//!   because a constructor named `zeros` must be zero in both modes.
//!
//! A `Buffer::zeros` request therefore costs **two** memsets per hand-out (the
//! slot's clear and the constructor's), and a `Buffer::from_bytes` one (the slot's
//! clear; the upload that follows writes every byte).
//!
//! The reference does not do this: DeepInfer pre-allocates through torch's caching
//! allocator and returns uninitialised memory (`torch.empty`), because every kernel
//! it hands a buffer to writes the whole buffer before anyone reads it
//! (the mechanism `allocpool`'s header ports). Zeroing is needed only where a **site writes less than the buffer**.
//!
//! What this cache does
//! --------------------
//! One capacity-sized block per role for the whole decode run, keyed by
//! `(role, dtype)`. A role names the step and the operand (`"i1.index_k_rows"`,
//! `"s11.attention_indices"`, …): that is the step-level identity each cached
//! buffer needs. The block is allocated on first use and re-allocated only when a later
//! step asks for a **larger** shape than it holds; earlier blocks are retired, not
//! freed, so a lease handed out earlier can never dangle. A hand-out is a
//! [`crate::layer0::Buffer::lease`] over the block's leading bytes: it allocates
//! nothing, copies nothing and frees nothing, and it is writable because its
//! writer is the step itself.
//!
//! The fate is part of the contract, per cached buffer, and the two cases are
//! treated differently:
//!
//! * [`Fate::Overwritten`] -- the site's writer (a kernel, an upload, or a host
//!   loop) covers **every byte** of the descriptor before any reader sees it. The
//!   cache hands the block out **without clearing it**, and the previous step's
//!   bytes cannot be observed: the descriptor handed to the reader is this step's
//!   lease, whose writer rewrites the same span. Every call site in
//!   `decode40.rs` / `layer0.rs` that uses this fate carries a comment naming its
//!   writer.
//! * [`Fate::Zeroed`] -- the site writes only part of the span, or reads it before
//!   writing. The cache clears the whole block on every hand-out (`Buffer::clear`,
//!   one memset), which is what the slot's clear plus `Buffer::zeros` did, so this
//!   case buys the allocation but not the memset. The packed scale-factor tables
//!   use it (`layer0::packed_sf_table_fate`): `d41f_pack_sf_ue8m0` writes the
//!   logical rows only, while the descriptor's TMA-aligned stride leaves pad rows
//!   inside the span the GEMM addresses.
//!
//! The switch
//! ----------
//! `DS41F_DECODE_BUFFER_REUSE` -- unset, empty or `0` is the delivered path (every
//! call site builds its buffer exactly as before this item: `Buffer::zeros`,
//! `Buffer::from_bytes`, `Buffer::strided`, the position table's slot and its
//! clear). `1` enables the run-lifetime blocks and the fate-based skip. The
//! default is **0** because the reuse arm is not GPU-verified yet: the item's
//! acceptance is a bit-exact decode digest (S class) with the switch on against
//! the same binary with it off, and until that run exists the feature is opt-in.
//!
//! The prefill forward opts in one role at a time: `DS41F_PREFILL_BUFFER_ROLES`
//! is a comma-separated list of exact role names (empty by default, which is the
//! delivered path), and a named role takes the cache there while every other
//! role keeps its plain allocation. `PREFILL-BUFCACHE` reports that arm's
//! counters.
//!
//! A prefill role whose shape follows the compression ratio cannot be a bare
//! name: the row count is 256 on a ratio-2 source and 512 on the ratio-1 one over
//! a 512-token prompt, so the block would grow when the walk crosses ratios - and
//! a block that grows inside a capture panics. Those sites state the run's upper
//! bound and take [`prefill_buffer_capacity`], which creates the block at that
//! size on its first hand-out; a site that states no bound keeps
//! [`buffer`]'s behaviour (an allocation per hand-out until the switch names it).
//!
//! One family of roles is selected by that list **only**: the fused prefill
//! call's three context outputs ([`overwritten`], [`strided_overwritten_span`])
//! and the packed attention index table (`model40`'s
//! `packed_attention_inputs_device`, the one site that asks
//! [`prefill_selected`] itself). Those are requested by the prefill forward and
//! by nothing else, and a decode run's prompt forward is still a prefill
//! forward, so [`enabled_for`] would hand them to the cache in every decode run
//! whose decode switch is on - a different arm from the one a decode A/B
//! compares. The decode switch is therefore not consulted for them: empty list,
//! no change anywhere.
//!
//! No arithmetic changes in either arm. The switch selects where a buffer's bytes
//! come from and whether they are cleared first; the values written and read are
//! the ones the same entries produced before.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::layer0::{element_size, Buffer};

/// The reuse switch. See the module header for the two arms.
pub const ENV: &str = "DS41F_DECODE_BUFFER_REUSE";

/// The prefill opt-in: exact role names, comma separated. Empty (the default)
/// keeps every prefill buffer on the plain allocation path.
pub const PREFILL_ENV: &str = "DS41F_PREFILL_BUFFER_ROLES";

const UNSET: u8 = 0xff;
static ENABLED: AtomicU8 = AtomicU8::new(UNSET);

/// The switch's own parse, so the truth table is a pure function of the value.
pub fn reuse_from_value(value: Option<&str>) -> bool {
    // On by default after the position-table fix (measured: all
    // four reuse x packed arms produce the expected token list, reuse alone
    // 57.55 -> 42.78 ms). `0`/`off` restores the per-step allocation path.
    match value {
        None => true,
        Some(v) => matches!(v, "1" | "true" | "on"),
    }
}

/// Role prefixes excluded from the cache (`DS41F_DECODE_BUFFER_ROLES_OFF`).
///
/// A bisect tool: a comma-separated list of role prefixes whose hand-outs take
/// the plain allocation path while every other role keeps the cache. Empty or
/// unset excludes nothing.
fn role_off(role: &str) -> bool {
    use std::sync::OnceLock;
    static ROLES: OnceLock<Vec<String>> = OnceLock::new();
    let roles = ROLES.get_or_init(|| {
        std::env::var("DS41F_DECODE_BUFFER_ROLES_OFF")
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    roles.iter().any(|prefix| role.starts_with(prefix.as_str()))
}

/// True when the decode run's per-step buffers come from the run-lifetime cache
/// instead of being rebuilt every step.
/// Whether the running driver is the decode one.
///
/// The cache serves the decode step's per-token buffers; the prefill forward
/// rebuilds a 512-row activation per layer and gained nothing from it (its host
/// time rose from ~96 to ~263 ms with the cache on), so the switch is scoped to
/// the decode path and the prefill keeps the plain allocation path unless a role
/// is named in `DS41F_PREFILL_BUFFER_ROLES` ([`enabled_for`]).
static DECODE_PATH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static DECODE_REUSE_SUSPENDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the current process as running the decode driver.
pub fn set_decode_path() {
    DECODE_PATH.store(true, Ordering::Relaxed);
}

/// Keeps a prompt producer on its pre-decode allocation path, including when
/// the driver has already entered decode. Explicitly selected prefill roles
/// still use the prefill role cache.
pub(crate) fn without_decode_reuse<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECODE_REUSE_SUSPENDED.with(|scope| scope.set(self.0));
        }
    }
    let _restore = Restore(DECODE_REUSE_SUSPENDED.with(|scope| scope.replace(true)));
    run()
}

pub fn enabled() -> bool {
    if !DECODE_PATH.load(Ordering::Relaxed) || DECODE_REUSE_SUSPENDED.with(|scope| scope.get()) {
        return false;
    }
    match ENABLED.load(Ordering::Relaxed) {
        UNSET => {
            let on = reuse_from_value(std::env::var(ENV).ok().as_deref());
            // A lost race stores the same answer: the parse is a pure function of
            // an environment that does not change after the process starts.
            ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
        value => value != 0,
    }
}

/// True when the cache may serve this exact role.
///
/// The decode path keeps the cache it already had; the prefill forward serves
/// only the roles named in `DS41F_PREFILL_BUFFER_ROLES`, one role at a time, so
/// a move onto the cache can be measured per operand. Unset is exactly
/// `enabled()`.
fn enabled_for(role: &'static str) -> bool {
    #[cfg(test)]
    if !DECODE_REUSE_SUSPENDED.with(|scope| scope.get()) {
        if let Some(on) = TEST_CACHE.with(|cell| cell.get()) {
            return on;
        }
    }
    enabled() || listed(prefill_roles(), role)
}

/// True when the prefill opt-in names this exact role, and only then.
///
/// [`enabled_for`] also serves every role when the decode switch is on, which is
/// right for the decode step's own buffers and wrong for the roles only the
/// prefill forward asks for: a decode run walks a prefill forward too, so the
/// fused prefill call's three context outputs would join the decode arm's
/// census, and keep their 512-row blocks for the run, from a switch that is not
/// about the prefill forward at all.
fn prefill_named(role: &'static str) -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CACHE.with(|cell| cell.get()) {
        return on;
    }
    listed(prefill_roles(), role)
}

/// Whether the prefill opt-in names this role, for a site that chooses between
/// the role's block and its own constructor.
///
/// [`overwritten`] and [`strided_overwritten_span`] ask the same question
/// again when they are called. A site asks first because its delivered arm has
/// to call the constructor **at its own line**: the pool keys a slot on the
/// requesting line, so a site that always entered the cache would file two
/// outputs under one line of this module and hand out different addresses than
/// the arm that selects no role.
pub fn prefill_selected(role: &'static str) -> bool {
    prefill_named(role) && !role_off(role)
}

/// True when the prefill opt-in names at least one role.
///
/// The per-layer roles cannot be constants: the role type is `&'static str`, and
/// the name depends on the source layer, so their tables are built (and leaked)
/// on first use. A process that named no prefill role must not build one of
/// those tables at all, which is what keeps the decode path exactly as delivered:
/// both switches are process-wide and the table would otherwise be a side effect
/// of a decode run that only touched the decode switch. The prefill list alone
/// decides this, the same way [`prefill_selected`] does for a constant name.
pub fn prefill_any_named() -> bool {
    !prefill_roles().is_empty()
}

#[cfg(test)]
thread_local! {
    /// Test seam: whether the cache serves every role on the calling thread.
    ///
    /// Both production switches are process-wide (`DECODE_PATH` and the prefill
    /// list, parsed once), so a test cannot reach the cached path through them
    /// without changing every other test of this binary. Thread-scoped like the
    /// pool's `set_test_pool`.
    static TEST_CACHE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pins the cache on or off for the calling thread (tests only).
#[cfg(test)]
pub fn set_test_cache(on: Option<bool>) {
    TEST_CACHE.with(|cell| cell.set(on));
}

/// The prefill switch's list, parsed once. The entries are leaked once so the
/// hand-out path compares `&'static str` and allocates nothing per call.
fn prefill_roles() -> &'static [&'static str] {
    use std::sync::OnceLock;
    static ROLES: OnceLock<Vec<&'static str>> = OnceLock::new();
    ROLES
        .get_or_init(|| prefill_roles_from_value(std::env::var(PREFILL_ENV).ok().as_deref()))
        .as_slice()
}

/// The list's own parse, so the truth table is a pure function of the value.
fn prefill_roles_from_value(value: Option<&str>) -> Vec<&'static str> {
    value
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|role| !role.is_empty())
                .map(|role| -> &'static str { Box::leak(role.to_string().into_boxed_str()) })
                .collect()
        })
        .unwrap_or_default()
}

/// True when `role` is one of `roles`, by exact name: role names share
/// prefixes, so a prefix test would serve a sibling role.
fn listed(roles: &[&'static str], role: &str) -> bool {
    roles.iter().any(|selected| *selected == role)
}

/// The prefill opt-in's answer for one role, from a list a test states itself.
///
/// [`prefill_roles`] parses the process environment once, and no test of this
/// binary may set it: either switch is process-wide, so a test that wrote one
/// would change every other test's arm. This asks the same parse and the same
/// exact-name match the hand-out path uses ([`prefill_roles_from_value`] and
/// [`listed`]) about the two lists a role's contract is stated in - the empty
/// default and the one that names it - without touching a switch.
#[cfg(test)]
pub(crate) fn prefill_named_in(value: Option<&str>, role: &str) -> bool {
    listed(&prefill_roles_from_value(value), role)
}

/// What the site does to the block's span before its first read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fate {
    /// Every byte of the descriptor is written by the site's writer (kernel,
    /// upload, or host loop) before any reader sees it: no zeroing needed.
    Overwritten,
    /// The site writes part of the span, or reads it before writing: the block is
    /// cleared on every hand-out, exactly as `Buffer::zeros` would have been.
    Zeroed,
}

/// One run-lifetime block for one role: a flat 1-D element count. Every hand-out
/// is a lease over its first `needed` bytes, so the block's `bytes_len()` is the
/// capacity bound.
struct Block {
    buffer: Buffer,
}

#[derive(Default, Clone, Copy)]
struct Counters {
    hits: u64,
    misses: u64,
    growths: u64,
    clears: u64,
    bytes: u64,
}

thread_local! {
    /// The run's blocks. One cache per thread, like the pool's position table and
    /// `Buffer::persistent_buffer`: the walk is one thread, and a hypothetical
    /// second thread must not hand out an address a first one is writing.
    static BLOCKS: RefCell<BTreeMap<(&'static str, i32, bool), Block>> =
        const { RefCell::new(BTreeMap::new()) };
    /// Blocks a growth replaced. Kept, not freed: a lease handed out before the
    /// growth holds a raw pointer into its block, and a shape that grows must not
    /// invalidate a descriptor a later step may still read.
    static RETIRED: RefCell<Vec<Buffer>> = const { RefCell::new(Vec::new()) };
    static COUNTERS: RefCell<Counters> = const { RefCell::new(Counters {
        hits: 0,
        misses: 0,
        growths: 0,
        clears: 0,
        bytes: 0,
    }) };
    /// The widest upload each role's block has received, in bytes.
    ///
    /// A capture page whose bytes a previous page-mode step wrote may be handed
    /// over without uploading them again, and inside a capture that skip is what
    /// keeps the copy out of the graph: a recorded copy node replays its frozen
    /// byte count on every step. This ledger is the proof the skip needs - "an
    /// upload covered every byte this call would copy" - and it is written only
    /// by the upload helpers below, which are the block's writers.
    static WRITTEN: RefCell<BTreeMap<(&'static str, i32, bool), usize>> =
        const { RefCell::new(BTreeMap::new()) };
}

type RoleKey=(&'static str,i32,bool);

thread_local! {
    static RESIDENT_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PREFILL_BLOCKS: RefCell<BTreeMap<RoleKey,Block>> = const { RefCell::new(BTreeMap::new()) };
    static PREFILL_WRITTEN: RefCell<BTreeMap<RoleKey,usize>> = const { RefCell::new(BTreeMap::new()) };
}

/// Keeps prefill hand-outs and written extents away from an already bound graph.
pub(crate) fn in_resident_prefill<T>(run: impl FnOnce()->T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { RESIDENT_PREFILL.with(|scope|scope.set(self.0)); }
    }
    let _restore=Restore(RESIDENT_PREFILL.with(|scope|scope.replace(true)));
    run()
}

pub(crate) fn resident_prefill_active() -> bool {
    RESIDENT_PREFILL.with(|scope| scope.get())
}

#[derive(Default)]
struct GraphRoles {
    blocks: RefCell<BTreeMap<RoleKey, Block>>,
    written: RefCell<BTreeMap<RoleKey, usize>>,
}

thread_local! {
    static GRAPH_ROLES: RefCell<BTreeMap<u64, std::rc::Rc<GraphRoles>>> = const { RefCell::new(BTreeMap::new()) };
}

fn graph_roles(id: u64) -> std::rc::Rc<GraphRoles> {
    GRAPH_ROLES.with(|owners| owners.borrow_mut().entry(id).or_default().clone())
}

fn role_blocks<T>(read: impl FnOnce(&RefCell<BTreeMap<RoleKey, Block>>) -> T) -> T {
    let id = crate::allocpool::graph_workspace();
    if resident_prefill_active() {
        PREFILL_BLOCKS.with(read)
    } else if id != 0 {
        read(&graph_roles(id).blocks)
    } else {
        BLOCKS.with(read)
    }
}

fn role_written<T>(read: impl FnOnce(&RefCell<BTreeMap<RoleKey, usize>>) -> T) -> T {
    let id = crate::allocpool::graph_workspace();
    if resident_prefill_active() {
        PREFILL_WRITTEN.with(read)
    } else if id != 0 {
        read(&graph_roles(id).written)
    } else {
        WRITTEN.with(read)
    }
}

/// Addresses and capacities used by the current decode workspace. The prefill
/// scope can inspect these addresses without reading its own role table.
pub(crate) fn graph_role_identity() -> String {
    let id = crate::allocpool::graph_workspace();
    if id == 0 {
        BLOCKS.with(role_identity)
    } else {
        role_identity(&graph_roles(id).blocks)
    }
}

fn role_identity(blocks: &RefCell<BTreeMap<RoleKey, Block>>) -> String {
    let mut data = Vec::new();
    for (&(role, dtype, host), block) in blocks.borrow().iter() {
        data.extend_from_slice(&role.len().to_le_bytes());
        data.extend_from_slice(role.as_bytes());
        data.extend_from_slice(&dtype.to_le_bytes());
        data.push(u8::from(host));
        data.extend_from_slice(&block.buffer.address().to_le_bytes());
        data.extend_from_slice(&block.buffer.bytes_len().to_le_bytes());
    }
    crate::tapio::sha256_hex(&data)
}

/// Records that an upload covered `bytes` of this role's block.
fn note_written(role: &'static str, dtype: i32, host: bool, bytes: usize) {
    role_written(|written| {
        let mut written = written.borrow_mut();
        let entry = written.entry((role, dtype, host)).or_insert(0);
        *entry = (*entry).max(bytes);
    });
}

/// Forgets a role's extent, because `buffer_layout` just replaced its block.
///
/// A new block starts zeroed, so an extent the previous block reached says
/// nothing about it; keeping it would let a page-mode hand-out read bytes the
/// new block never received.
fn reset_written(role: &'static str, dtype: i32, host: bool) {
    role_written(|written| {
        written.borrow_mut().remove(&(role, dtype, host));
    });
}

/// The widest byte span an upload has written into this role's block.
///
/// `0` means no upload covered any of it: the block does not exist yet, or it was
/// replaced after the last write. A page-mode step whose table is a function of
/// its row index only reads `written(role, ..) >= bytes` as "the page already
/// holds these bytes", and hands the block over instead of uploading again.
pub fn written(role: &'static str, dtype: i32, host: bool) -> usize {
    role_written(|written| written.borrow().get(&(role, dtype, host)).copied().unwrap_or(0))
}

/// Bytes a lease of `shape`/`strides` describes, computed the way
/// `Buffer::strided` computes its length.
fn lease_bytes(shape: &[usize], strides: &[i64], dtype: i32) -> usize {
    let span: i64 = shape
        .iter()
        .zip(strides.iter())
        .map(|(extent, stride)| (*extent as i64 - 1).max(0) * *stride)
        .sum();
    ((span + 1) as usize) * element_size(dtype)
}

/// Contiguous row-major strides for `shape`.
fn contiguous_strides(shape: &[usize]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    let mut elements = 1usize;
    for index in (0..shape.len()).rev() {
        strides[index] = elements as i64;
        elements = elements.saturating_mul(shape[index]);
    }
    strides
}

/// A capacity-sized block for `role`, handed out as a writable lease of `shape`.
///
/// * `Fate::Overwritten` -- no clear; the caller's writer must cover every byte of
///   the descriptor before the next read (the site's comment says what it is).
/// * `Fate::Zeroed` -- the block is cleared over its whole capacity first.
///
/// With the switch off this is exactly `Buffer::zeros(shape, dtype)`.
///
/// `#[track_caller]` is what lets the stream audit name the caller: the cache's
/// block creation and its clear are filed under the line that asked for the
/// buffer, not under a line of this module that every role shares. See
/// [`buffer_layout`] for where the captured line goes.
#[track_caller]
pub fn buffer(role: &'static str, shape: &[usize], dtype: i32, fate: Fate) -> Buffer {
    let at = core::panic::Location::caller();
    if !enabled_for(role) || role_off(role) {
        if fate == Fate::Overwritten {
            if let Some(buffer) = crate::layer0::overwritten_fate_fallback(shape, dtype) {
                return buffer;
            }
        }
        return Buffer::zeros(shape, dtype);
    }
    buffer_layout(role, shape, &contiguous_strides(shape), None, dtype, fate, false, at)
}

/// Whether [`buffer`] hands out a lease over the role's run-lifetime block
/// rather than a fresh allocation.
///
/// The decode chain's alias depends on it: one step's candidate source and its
/// four consumers all take the role `i2.chain_restored`, and only a cached role
/// makes two hand-outs of that role the same bytes (the source's mode-0 write is
/// then still there for the consumers). With the switch off, or the role
/// excluded, every hand-out is its own `Buffer::zeros`.
pub fn block_cached(role: &'static str) -> bool {
    enabled_for(role) && !role_off(role)
}

/// [`buffer`] whose block is sized for `capacity` from the first use, and whose
/// hand-out is a lease of `shape` (a prefix of the capacity).
///
/// A role whose shape grows over a run -- the indexer's k rows grow by one row per
/// completed compressor window, and its cos/sin tables by one position per token
/// -- must not move its address when the shape grows: a captured graph binds the
/// block, and a growth would move it. The capacity is the run's own bound
/// (`DecodeCaches::cos_rows_capacity`, the page's row capacity), so the block is
/// allocated once at the size the run can reach and every later step takes a
/// prefix. With the switch off this is `Buffer::zeros(shape, dtype)`.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn buffer_capacity(
    role: &'static str,
    capacity: &[usize],
    shape: &[usize],
    dtype: i32,
    fate: Fate,
) -> Buffer {
    let at = core::panic::Location::caller();
    if !enabled_for(role) || role_off(role) {
        return Buffer::zeros(shape, dtype);
    }
    buffer_layout(
        role,
        shape,
        &contiguous_strides(shape),
        Some(capacity),
        dtype,
        fate,
        false,
        at,
    )
}

/// [`buffer_capacity`] for a role the **prefill** opt-in selects.
///
/// A prefill role whose row count follows the compression ratio (`s_kv` is 256
/// rows on a ratio-2 source and 512 on the ratio-1 one over a 512-token prompt)
/// cannot be a bare role: the cache would grow its block when the walk crosses
/// ratios, and a block that grows inside a capture panics ([`buffer_layout`]).
/// The site knows the run's upper bound and states it here, so the one
/// allocation is the size the run can reach and every later hand-out is a lease
/// of that block.
///
/// Selection is the prefill list alone ([`prefill_selected`]), like
/// [`overwritten`]: a decode run's prompt forward is a prefill forward too, so
/// the decode switch must not pull a prefill role into that arm's census. With
/// the list empty each site takes its own `Buffer::zeros` at its own line, which
/// is why the sites ask [`prefill_selected`] first; the fallback below is the
/// same constructor for a caller that does not.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn prefill_buffer_capacity(
    role: &'static str,
    capacity: &[usize],
    shape: &[usize],
    dtype: i32,
    fate: Fate,
) -> Buffer {
    let at = core::panic::Location::caller();
    if !prefill_selected(role) {
        return Buffer::zeros(shape, dtype);
    }
    buffer_layout(role, shape, &contiguous_strides(shape), Some(capacity), dtype, fate, false, at)
}

/// [`buffer`] with explicit strides (the padded index row, the packed scale-factor
/// view): the lease reports the same span `Buffer::strided` would, so a consumer's
/// `bytes_len()` gate sees the same number.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn strided(
    role: &'static str,
    shape: &[usize],
    strides: &[i64],
    dtype: i32,
    fate: Fate,
) -> Buffer {
    let at = core::panic::Location::caller();
    if !enabled_for(role) || role_off(role) {
        return Buffer::strided(shape, strides, dtype);
    }
    buffer_layout(role, shape, strides, None, dtype, fate, false, at)
}

/// [`buffer`] whose block is handed out only when the **prefill** opt-in names
/// the role, and whose off-arm is [`Buffer::overwritten`].
///
/// The fused prefill call's three context outputs (`MlaShared::for_call`) are
/// written in full by the entry's epilogue (`core_attn/kernel.cuh:672`, `:792`,
/// `:793-798`), so they take `Fate::Overwritten`; their delivered constructor is
/// [`Buffer::overwritten`], which issues no clear. [`buffer`] falls back to
/// `Buffer::zeros` when a role is not served, which would put three memsets per
/// call back into the delivered path, so the off-arm here is the site's own
/// constructor.
///
/// Selection is the list alone ([`prefill_selected`]): see [`prefill_named`] for
/// why the decode switch is not consulted.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn overwritten(role: &'static str, shape: &[usize], dtype: i32) -> Buffer {
    let at = core::panic::Location::caller();
    if !prefill_selected(role) {
        return Buffer::overwritten(shape, dtype);
    }
    buffer_layout(role, shape, &contiguous_strides(shape), None, dtype, Fate::Overwritten, false, at)
}

/// [`overwritten`] with explicit strides: the off-arm is
/// [`Buffer::strided_overwritten_span`], the constructor the packed ue8m0 view
/// (`out_sf`) takes, whose whole span - the padding words included - the entry's
/// epilogue writes.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn strided_overwritten_span(
    role: &'static str,
    shape: &[usize],
    strides: &[i64],
    dtype: i32,
) -> Buffer {
    let at = core::panic::Location::caller();
    if !prefill_selected(role) {
        return Buffer::strided_overwritten_span(shape, strides, dtype);
    }
    buffer_layout(role, shape, strides, None, dtype, Fate::Overwritten, false, at)
}

/// [`buffer`] followed by a full upload: the site's writer is the copy itself, so
/// the whole span is overwritten before it is read. With the switch off this is
/// `Buffer::from_bytes`.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn uploaded(role: &'static str, shape: &[usize], dtype: i32, bytes: impl AsRef<[u8]>) -> Buffer {
    let at = core::panic::Location::caller();
    let bytes = bytes.as_ref();
    if !enabled_for(role) || role_off(role) {
        return Buffer::from_bytes(shape, dtype, bytes);
    }
    let mut lease = buffer_layout(role, shape, &contiguous_strides(shape), None, dtype, Fate::Overwritten, false, at);
    lease.upload(bytes).unwrap_or_else(|err| panic!("decbuf {role}: upload {shape:?}: {err}"));
    note_written(role, dtype, false, bytes.len());
    lease
}

/// [`uploaded`] into a capacity-sized block: the hand-out is a lease of `shape`,
/// the block is `capacity` from the first use. With the switch off this is
/// `Buffer::from_bytes(shape, dtype, bytes)`.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn uploaded_capacity(
    role: &'static str,
    capacity: &[usize],
    shape: &[usize],
    dtype: i32,
    bytes: impl AsRef<[u8]>,
) -> Buffer {
    let at = core::panic::Location::caller();
    let bytes = bytes.as_ref();
    if !enabled_for(role) || role_off(role) {
        return Buffer::from_bytes(shape, dtype, bytes);
    }
    let mut lease = buffer_layout(
        role,
        shape,
        &contiguous_strides(shape),
        Some(capacity),
        dtype,
        Fate::Overwritten,
        false,
        at,
    );
    lease.upload(bytes).unwrap_or_else(|err| panic!("decbuf {role}: upload {shape:?}: {err}"));
    note_written(role, dtype, false, bytes.len());
    lease
}

/// [`uploaded`] into a **host** block, whatever the process mode is.
///
/// The engram rows are the one place the port places a per-step buffer on the
/// host on purpose (`decode40::decode_engram_hash`): their only reader is the
/// host (`engram_step`'s e2). A cache block that followed the device mode would
/// hand that reader a device pointer, so the placement is part of the role.
/// With the switch off this is `Buffer::host` + `upload`.
///
/// `#[track_caller]`: see [`buffer`].
#[track_caller]
pub fn host_uploaded(role: &'static str, shape: &[usize], dtype: i32, bytes: impl AsRef<[u8]>) -> Buffer {
    let at = core::panic::Location::caller();
    let bytes = bytes.as_ref();
    if !enabled_for(role) {
        let mut host = Buffer::host(shape, dtype);
        host.upload(bytes).unwrap_or_else(|err| panic!("decbuf {role}: upload {shape:?}: {err}"));
        return host;
    }
    let mut lease = buffer_layout(role, shape, &contiguous_strides(shape), None, dtype, Fate::Overwritten, true, at);
    lease.upload(bytes).unwrap_or_else(|err| panic!("decbuf {role}: upload {shape:?}: {err}"));
    note_written(role, dtype, true, bytes.len());
    lease
}

/// The block's storage: the process mode for every ordinary role, host memory for
/// the roles whose only reader is the host.
///
/// `at` is the line that asked for the buffer, captured by the entry point's
/// `#[track_caller]`. It becomes the block's allocation site - the pool files
/// its hand-out and its clear under it - and the constructor's own clear records
/// it too, so a block created for one role names the prefill line that asked for
/// it instead of this function. `outside_slots` takes a closure, and a caller
/// location does not cross one, which is why the line is passed in rather than
/// read here.
fn allocate(
    elements: usize,
    dtype: i32,
    host: bool,
    at: &'static core::panic::Location<'static>,
) -> Buffer {
    if host {
        Buffer::host(&[elements], dtype)
    } else {
        // A cache block outlives the layer that first asked for it, which is
        // exactly the case the position table's contract excludes: the table
        // hands a position's block to the next layer's request at the same call
        // site and clears it, which would alias a live cache entry (the role
        // bisect traced the decode token flip to this). The size-class pool
        // gives the block an address that cannot be re-handed while it lives.
        crate::allocpool::outside_slots(|| Buffer::zeros_at(&[elements], dtype, at))
    }
}

/// The body the public entry points share: everything a hand-out does once the
/// role has been resolved.
///
/// `at` is the requesting line, captured by the entry point's `#[track_caller]`
/// and threaded through the way the pool threads the line it already holds into
/// `cudamem::memset_at`. Both clears this path can issue - the new block's
/// constructor clear in [`allocate`] and the reused block's [`Buffer::clear_at`]
/// - are filed under it, so the stream audit can tell the roles of one prefill
/// forward apart. Filed from inside this function instead, every role's clear
/// names one line of this module - the gap the pool's own clears used to have,
/// closed there by passing the caller's line on. The line is not a second notion
/// of site: it is the same caller position the pool's slot keys use.
fn buffer_layout(
    role: &'static str,
    shape: &[usize],
    strides: &[i64],
    capacity: Option<&[usize]>,
    dtype: i32,
    fate: Fate,
    host: bool,
    at: &'static core::panic::Location<'static>,
) -> Buffer {
    let needed = lease_bytes(shape, strides, dtype);
    // The block is created at the capacity when the caller states one: the first
    // use is the only allocation a role gets for the whole run.
    let desired = match capacity {
        Some(capacity) => lease_bytes(capacity, &contiguous_strides(capacity), dtype),
        None => needed,
    }
    .max(needed);
    role_blocks(|blocks| {
        let mut blocks = blocks.borrow_mut();
        let key = (role, dtype, host);
        match blocks.get(&key) {
            Some(block) if needed <= block.buffer.bytes_len() => {
                // A hit hands out a lease over an existing block: it issues no
                // allocation, so the allocation audit must not record one. The
                // requesting line is still used for the clear below when the fate
                // is `Zeroed`; a `Zeroed` hit is therefore in the memset table and
                // not in the allocation table, which is the honest split.
                COUNTERS.with(|counters| counters.borrow_mut().hits += 1);
                if fate == Fate::Zeroed {
                    let mut owner = Buffer::lease(&block.buffer, &[block.buffer.bytes_len() / element_size(dtype)]);
                    owner.clear_at(at).unwrap_or_else(|err| panic!("decbuf {role}: clear: {err}"));
                    // The clear rewrote every byte, so no earlier upload's extent
                    // describes the block any more.
                    reset_written(role, dtype, host);
                    COUNTERS.with(|counters| counters.borrow_mut().clears += 1);
                }
                Buffer::lease_layout(&block.buffer, shape, strides)
            }
            Some(_) => {
                // A larger shape than any earlier step asked for: the capacity is
                // re-allocated once at the new size. This is the only path that
                // still enters the driver after the first use, and it is bounded
                // by the run's own shape surface (the compressed row count grows
                // by one row per completed window, then stops). The previous block
                // is retired rather than freed: a lease handed out before the
                // growth still points into it.
                COUNTERS.with(|counters| counters.borrow_mut().growths += 1);
                let elements = desired.div_ceil(element_size(dtype)).max(1);
                // A capture cannot allocate (CUDA error 900), and this growth
                // branch is the only one that allocates after a role's first use.
                // Name the role here, or the driver's generic cudaMalloc failure
                // surfaces from layer0 without saying which buffer grew.
                if crate::cudamem::capture_active() {
                    panic!(
                        "decbuf role {role:?} grew to {elements} elements inside a capture; \
                         its capacity must cover the step before the graph is captured"
                    );
                }
                let previous = blocks.insert(key, Block { buffer: allocate(elements, dtype, host, at) });
                if let Some(previous) = previous {
                    RETIRED.with(|retired| retired.borrow_mut().push(previous.buffer));
                }
                reset_written(role, dtype, host);
                COUNTERS.with(|counters| counters.borrow_mut().bytes += desired as u64);
                let block = blocks.get(&key).expect("just inserted");
                if fate == Fate::Zeroed {
                    let mut owner = Buffer::lease(&block.buffer, &[block.buffer.bytes_len() / element_size(dtype)]);
                    owner.clear_at(at).unwrap_or_else(|err| panic!("decbuf {role}: clear: {err}"));
                    // The clear rewrote every byte, so no earlier upload's extent
                    // describes the block any more.
                    reset_written(role, dtype, host);
                    COUNTERS.with(|counters| counters.borrow_mut().clears += 1);
                }
                Buffer::lease_layout(&block.buffer, shape, strides)
            }
            None => {
                let elements = desired.div_ceil(element_size(dtype)).max(1);
                let block = Block { buffer: allocate(elements, dtype, host, at) };
                // The constructor zeroes the block (`Buffer::zeros`'s memset, or
                // the host allocation's zeroed `Vec`), so a `Zeroed` site's first
                // hand-out needs no second clear.
                let lease = Buffer::lease_layout(&block.buffer, shape, strides);
                blocks.insert(key, block);
                reset_written(role, dtype, host);
                COUNTERS.with(|counters| {
                    let mut counters = counters.borrow_mut();
                    counters.misses += 1;
                    counters.bytes += desired as u64;
                });
                lease
            }
        }
    })
}

/// The cache's counters, for the run's report line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub growths: u64,
    pub clears: u64,
    /// Bytes of the blocks created on first use or growth (the run's footprint).
    pub bytes: u64,
}

pub fn stats() -> Stats {
    COUNTERS.with(|counters| {
        let counters = *counters.borrow();
        Stats {
            hits: counters.hits,
            misses: counters.misses,
            growths: counters.growths,
            clears: counters.clears,
            bytes: counters.bytes,
        }
    })
}

/// One line for the run log: what the cache did, or that the switch is off.
pub fn summary_line() -> String {
    if !enabled() {
        return format!("DECODE40-BUFCACHE reuse=0 ({ENV} unset or 0; per-step construction)");
    }
    let stats = stats();
    format!(
        "DECODE40-BUFCACHE reuse=1 hits={} blocks={} growths={} clears={} block_bytes={}",
        stats.hits, stats.misses, stats.growths, stats.clears, stats.bytes
    )
}

/// One line for the prefill run's log: the same counters the decode runner
/// prints, plus how many roles the prefill opt-in selected.
pub fn prefill_summary_line() -> String {
    if !enabled() && prefill_roles().is_empty() {
        return format!("PREFILL-BUFCACHE reuse=0 ({PREFILL_ENV} unset; per-step construction)");
    }
    let stats = stats();
    format!(
        "PREFILL-BUFCACHE reuse=1 roles={} hits={} blocks={} growths={} clears={} block_bytes={}",
        prefill_roles().len(), stats.hits, stats.misses, stats.growths, stats.clears, stats.bytes
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_role_storage_and_upload_coverage_are_independent() {
        const ROLE: &str = "test.graph-isolated";
        set_test_cache(Some(true));
        let address = |id, bytes: &[u8]| crate::allocpool::in_graph_workspace(id, || {
            let buffer = host_uploaded(ROLE, &[bytes.len()], dtype::U8, bytes);
            assert_eq!(written(ROLE, dtype::U8, true), bytes.len());
            buffer.address()
        });
        let one = address(1, &[1]);
        let identity = crate::allocpool::in_graph_workspace(1, graph_role_identity);
        let two = address(2, &[2; 8]);
        assert_ne!(one, two);
        crate::allocpool::in_graph_workspace(1, || {
            assert_eq!(graph_role_identity(), identity);
            assert_eq!(written(ROLE, dtype::U8, true), 1);
            assert_eq!(host_uploaded(ROLE, &[1], dtype::U8, [3]).address(), one);
        });
        crate::allocpool::in_graph_workspace(2, || {
            assert_eq!(written(ROLE, dtype::U8, true), 8);
        });
        assert_eq!(written(ROLE, dtype::U8, true), 0);
        set_test_cache(None);
    }

    use ds41f_sys::abi::dtype;

    /// The page-mode reuse arm's proof: the ledger remembers the widest extent a
    /// role's block received, so a later narrower call reads "already covered" -
    /// which is what lets a capture hand the block over instead of recording one
    /// more per-step copy node - and a replacement block's extent does not
    /// survive the hand-out that created it.
    ///
    /// The second half is the stream audit's: two roles asked for a `Zeroed`
    /// block at four different lines must be four recorded clear sites, not one
    /// line of this module. Both clears of the cached path are covered - the
    /// block's creation on the first hand-out and `Buffer::clear_at` on the
    /// second - because those are the two places the requesting line has to
    /// survive. The assertion lives here rather than in a new test for the reason
    /// the memset audit records: adding a test perturbs libtest's thread
    /// scheduling, and a gate that changes when you add a test is not a gate.
    ///
    /// The third part is the shared view's owner: a role's lease must be able to
    /// back a `Buffer::shared_view` (the s18 MoE output's role is handed to one),
    /// and the helper's header states the proof and the test that holds it.
    #[test]
    fn the_written_ledger_remembers_the_widest_upload() {
        // A role of this test's own: the ledger is thread-local, but a name no
        // other test uses keeps the assertions independent of one another.
        let role = "test.ledger_widest";
        assert_eq!(written(role, dtype::F32, false), 0, "nothing has written this block");
        // The pin-plan warm-up's capacity-wide table.
        note_written(role, dtype::F32, false, 135_168);
        assert_eq!(written(role, dtype::F32, false), 135_168);
        // A narrower later write is already covered, so the extent does not shrink.
        note_written(role, dtype::F32, false, 2_112);
        assert_eq!(written(role, dtype::F32, false), 135_168, "the widest extent is the cover");
        // A different dtype or placement is a different block.
        assert_eq!(written(role, dtype::BF16, false), 0);
        assert_eq!(written(role, dtype::F32, true), 0);
        // A replaced block starts zeroed, so its extent must not outlive it.
        reset_written(role, dtype::F32, false);
        assert_eq!(written(role, dtype::F32, false), 0);
        // The prefill opt-in serves a role only when its exact name is listed:
        // unset names no role, a listed role is served, and a shared prefix is
        // not the role.
        let unset = prefill_roles_from_value(None);
        assert!(!listed(&unset, "s14.attn_out"), "unset selects no role");
        let named = prefill_roles_from_value(Some(" s1.expand_x , s14.attn_out "));
        assert!(listed(&named, "s14.attn_out"), "the named role is served");
        assert!(!listed(&named, "s14.attn"), "a prefix is not the role");
        assert!(!listed(&named, "s14.attn_out.extra"), "a longer name is not the role");

        // The batch after the 542-allocation run: every role it adds is served
        // by the exact name alone, and the whole batch fits on the one
        // comma-separated line the report states. The empty default must serve
        // none of them (that is what makes an arm selecting no role fall back to
        // the same constructor at the same site), and the list must serve each
        // one - a name that is spelled differently at the site and in the list
        // would silently leave a buffer uncached for a 47-minute run.
        let mut batch = vec![
            crate::layer0::S7_KV_NORM_OUT_ROLE,
            crate::layer0::S11_WINDOW_INDEX_ROLE,
            // s18 is back: the consumer's shared-view assertion admits a device
            // lease now. It still refuses a host lease, so a host-mode gate must
            // not name this role.
            crate::layer0::S18_MOE_OUT_ROLE,
            // The layer-boundary pair the next layer reads through the hand-off:
            // the writers cover the whole span and the walk is one ordered stream.
            crate::layer0::S19_TRUNK_TAIL_ROLE,
            crate::layer0::S19_TAIL_ROLE,
            crate::model40::C1_SLICE_OUT_ROLE,
            crate::model40::I2_WEIGHTS_PROJ_OUT_ROLE,
            crate::model40::C1_COMPRESSOR_WGATE_OUT_ROLE,
            crate::model40::C1_COMPRESSOR_WGATE_WIDE_ROLE,
            crate::model40::C1_COMPRESSOR_WKV_OUT_ROLE,
            crate::model40::C1_COMPRESSOR_WKV_WIDE_ROLE,
            crate::model40::CAND2_VALID_BLOCKS_ROLE,
            crate::model40::CAND2_INDICES_ROLE,
            crate::model40::CAND2_SELECTED_ROLE,
            crate::model40::CAND2_EXTRA_LEN_ROLE,
            // The capacity arm's three sites: the indexer's k output and the two
            // publish-tail row sets, whose row count follows the compression
            // ratio and whose blocks are therefore created at the run's bound
            // ([`prefill_buffer_capacity`]).
            crate::model40::I1_K_OUT_ROLE,
            crate::model40::C1_PUBLISH_DENSE_ROWS_ROLE,
            crate::layer0::C1_PUBLISH_ROPED_ROWS_ROLE,
            // The overwritten family this batch adds: the compressor block and
            // its pre-RoPE rows (both ratio-sized, so both state the bound), the
            // Engram projection and gated input, the packed-attention pivots,
            // the candidate source's five mode-0 outputs, and the two chain
            // workspaces whose width doubles at the ratio-1 source.
            crate::model40::C1_COMPRESS_BLOCK_ROLE,
            crate::model40::C1_PRE_ROPE_ROWS_ROLE,
            crate::model40::I1_Q_B_OUT_ROLE,
            crate::model40::C1B_IDENTITY_GEMM_OUT_ROLE,
            crate::model40::E3_ENGRAM_KV_ROLE,
            crate::model40::E5_GATED_INPUT_ROLE,
            crate::model40::CAND1_BLOCKS_ROLE,
            crate::model40::CAND1_CHAIN_VALID_ROLE,
            crate::model40::CAND1_INDICES_ROLE,
            crate::model40::CAND1_SELECTED_ROLE,
            crate::model40::CAND1_EXTRA_LEN_ROLE,
            crate::model40::CAND1_WORKSPACE_ROLE,
            crate::model40::CAND2_WORKSPACE_ROLE,
            crate::model40::PACKED_ATTENTION_PIVOTS_ROLE,
            // The upload family: the writer is the copy, so the fate is
            // `Overwritten` and the block needs no clear. Grouped here with the
            // rest of the batch because a run that selects these takes the same
            // single device run and the same one comma-separated line.
            crate::layer0::S18_MOE_GATE_BIAS_ROLE,
            crate::layer0::S11_WINDOW_POSITIONS_ROLE,
            crate::layer0::C1_PUBLISH_SLOTS_ROLE,
            crate::model40::C1_COMPRESSOR_MAPPING_ROLE,
            crate::model40::C1_COMPRESSOR_CU_Q_ROLE,
            crate::model40::C1_COMPRESSOR_CU_K_ROLE,
            crate::model40::C1_COMPRESSOR_CU_C_ROLE,
            crate::model40::C1_COMPRESSOR_BLOCK_IDX_ROLE,
            crate::model40::I1_INDEXER_POSITIONS_ROLE,
            crate::model40::I1_INDEXER_CPOS_ROLE,
            crate::model40::C1_KV_NORM_WEIGHT_ROLE,
            crate::model40::C1_KV_NORM_POSITIONS_ROLE,
            crate::model40::C1_KV_NORM_COS_ROLE,
            crate::model40::CAND1_LENS_ROLE,
            crate::model40::CAND2_LENS_ROLE,
            crate::model40::E5_IMAGE_MASK_ROLE,
            crate::model40::INDEXER_BOUNDS_START_ROLE,
            crate::model40::INDEXER_BOUNDS_END_ROLE,
            crate::engram_resident::ENGRAM_PREFETCH_INDICES_ROLE,
            // The last batch: the five zero-fate roles and the three per-layer
            // families. The per-layer names are built at run time, so they are
            // appended after the constants; the list still has to serve each one
            // by its exact name.
            crate::model40::PACKED_ATTENTION_KV_ROLE,
            crate::layer0::S13_WV_SF_ROLE,
            crate::model40::C1_COMPRESSOR_STATE_ROLE,
            crate::layer0::C1_STORE_PAGE_ROLE,
            crate::model40::CAND_PLACEHOLDER_VALID_ROLE,
        ];
        for layer in [2usize, 8, 14, 20, 24, 28, 32, 36] {
            batch.push(crate::model40::indexer_topk_role(layer));
        }
        for layer in [1usize, 14] {
            let (weight, scale) = crate::engram_resident::engram_fetch_roles(layer);
            batch.push(weight);
            batch.push(scale);
        }
        let batch_line = batch.join(",");
        let batch_names = prefill_roles_from_value(Some(&batch_line));
        assert_eq!(batch_names.len(), batch.len(), "the batch line names every role once");
        for role in &batch {
            assert!(
                !prefill_named_in(None, role),
                "an empty role list must not serve {role}"
            );
            assert!(
                prefill_named_in(Some(&batch_line), role),
                "the batch line must serve {role}"
            );
        }
        // The per-layer tables are leaked once and indexed by layer: two calls
        // are the same `&'static str`, and different layers are different names.
        assert_eq!(crate::model40::indexer_topk_role(2), "i2.indices.2");
        assert_eq!(crate::model40::indexer_topk_role(36), "i2.indices.36");
        assert_ne!(
            crate::model40::indexer_topk_role(2),
            crate::model40::indexer_topk_role(8),
            "a shared indexer role would hand the next source layer another layer's rows"
        );
        let (engram_w, engram_sf) = crate::engram_resident::engram_fetch_roles(14);
        assert_eq!(engram_w, "engram.fetched.14");
        assert_eq!(engram_sf, "engram.fetched_sf.14");
        assert_ne!(engram_w, crate::engram_resident::engram_fetch_roles(1).0);
        assert_ne!(engram_sf, crate::engram_resident::engram_fetch_roles(1).1);
        // The list's names are exact: the decode path's nearest names are
        // different buffers at different sites, so a shared name would make a
        // prompt forward and a decode step contend for one block whose shape
        // changes between them.
        for decode_name in [
            "s11.attention_indices",
            "compress.gate_out",
            "i2.chain_restored",
            // The indexer's two selection bounds live under these names in the
            // decode step; the prefill forward's own pair is named
            // `indexer.bounds_*` above, so the two arms cannot share a block
            // whose row count differs between a stepped token and a prompt.
            "i2.index_start",
            "i2.index_end",
        ] {
            assert!(
                !batch.contains(&decode_name),
                "a prefill role must not reuse the decode name {decode_name}"
            );
        }
        // And each site asks for its role. The compressor projection chooses
        // between two roles at run time, so its scan names the local variable;
        // every other site names its constant. A scan of the production source
        // is the only way to see this in a host test (the sites are behind
        // device entries); the needles are checked against those files, not
        // against this test's own text.
        let layer0_source = include_str!("layer0.rs");
        for needle in [
            "prefill_selected(S7_KV_NORM_OUT_ROLE)",
            "prefill_selected(S11_WINDOW_INDEX_ROLE)",
            "prefill_selected(S18_MOE_OUT_ROLE)",
            // The publish tail published row set: the FP4 store dequantised
            // output, `PackedCache::store_rows_with_slots`.
            "prefill_selected(C1_PUBLISH_ROPED_ROWS_ROLE)",
            // The three upload sites of this file.
            "prefill_selected(S18_MOE_GATE_BIAS_ROLE)",
            "prefill_selected(S11_WINDOW_POSITIONS_ROLE)",
            "prefill_selected(C1_PUBLISH_SLOTS_ROLE)",
            // The last batch's two sites in this file: the conditional sfd fate
            // and the packed page's zeroed capacity arm.
            "prefill_selected(S13_WV_SF_ROLE)",
            "sfd_fate(n)",
            "prefill_selected(C1_STORE_PAGE_ROLE)",
        ] {
            assert!(layer0_source.contains(needle), "the site must ask for its role: {needle}");
        }
        let model40_source = include_str!("model40.rs");
        for needle in [
            "prefill_selected(C1_SLICE_OUT_ROLE)",
            "prefill_selected(I2_WEIGHTS_PROJ_OUT_ROLE)",
            "prefill_selected(out_role)",
            "prefill_selected(wide_role)",
            "prefill_selected(CAND2_VALID_BLOCKS_ROLE)",
            "prefill_selected(CAND2_INDICES_ROLE)",
            "prefill_selected(CAND2_SELECTED_ROLE)",
            "prefill_selected(CAND2_EXTRA_LEN_ROLE)",
            "prefill_selected(I1_K_OUT_ROLE)",
            "prefill_selected(C1_PUBLISH_DENSE_ROWS_ROLE)",
            "prefill_selected(C1_COMPRESS_BLOCK_ROLE)",
            "prefill_selected(C1_PRE_ROPE_ROWS_ROLE)",
            "prefill_selected(I1_Q_B_OUT_ROLE)",
            "prefill_selected(C1B_IDENTITY_GEMM_OUT_ROLE)",
            "prefill_selected(E3_ENGRAM_KV_ROLE)",
            "prefill_selected(E5_GATED_INPUT_ROLE)",
            "prefill_selected(CAND1_BLOCKS_ROLE)",
            "prefill_selected(CAND1_CHAIN_VALID_ROLE)",
            "prefill_selected(CAND1_INDICES_ROLE)",
            "prefill_selected(CAND1_SELECTED_ROLE)",
            "prefill_selected(CAND1_EXTRA_LEN_ROLE)",
            "prefill_selected(CAND1_WORKSPACE_ROLE)",
            "prefill_selected(CAND2_WORKSPACE_ROLE)",
            "prefill_selected(PACKED_ATTENTION_PIVOTS_ROLE)",
            // The upload family. `indexer.bounds_*` is chosen inside
            // `indexer_i32_buffer` from the role the caller passes, so its
            // needle names the parameter rather than either constant.
            "prefill_selected(C1_COMPRESSOR_MAPPING_ROLE)",
            "prefill_selected(C1_COMPRESSOR_CU_Q_ROLE)",
            "prefill_selected(C1_COMPRESSOR_CU_K_ROLE)",
            "prefill_selected(C1_COMPRESSOR_CU_C_ROLE)",
            "prefill_selected(C1_COMPRESSOR_BLOCK_IDX_ROLE)",
            "prefill_selected(I1_INDEXER_POSITIONS_ROLE)",
            "prefill_selected(I1_INDEXER_CPOS_ROLE)",
            "prefill_selected(C1_KV_NORM_WEIGHT_ROLE)",
            "prefill_selected(C1_KV_NORM_POSITIONS_ROLE)",
            "prefill_selected(C1_KV_NORM_COS_ROLE)",
            "prefill_selected(CAND1_LENS_ROLE)",
            "prefill_selected(CAND2_LENS_ROLE)",
            "prefill_selected(E5_IMAGE_MASK_ROLE)",
            "prefill_selected(prefill_role)",
            // The call sites pass the two prefill names, so the role reaches the
            // helper rather than only being declared.
            "INDEXER_BOUNDS_START_ROLE)?",
            "INDEXER_BOUNDS_END_ROLE)?",
            // The last batch's sites in this file: the zero-page KV arm, the
            // clear-fate ring and placeholder, the packed page's capacity arm,
            // and the per-layer top-k role the indexer step computes.
            "prefill_selected(PACKED_ATTENTION_KV_ROLE)",
            "prefill_selected(C1_COMPRESSOR_STATE_ROLE)",
            "prefill_selected(CAND_PLACEHOLDER_VALID_ROLE)",
            "prefill_selected(layer0::C1_STORE_PAGE_ROLE)",
            "selected_indexer_topk_role(weights.layer())",
        ] {
            assert!(model40_source.contains(needle), "the site must ask for its role: {needle}");
        }
        let engram_source = include_str!("engram_resident.rs");
        assert!(
            engram_source.contains("prefill_selected(ENGRAM_PREFETCH_INDICES_ROLE)"),
            "the engram fetch's index table must ask for its role"
        );
        assert!(
            engram_source.contains("selected_engram_fetch_roles(self.layers[position].layer)"),
            "each fetch receive region must ask for its per-layer role"
        );

        // The audit half: two roles, each asked for twice at two different lines.
        // The thread-scoped seam serves them without touching the process-wide
        // switches (both are global, and a test that set them would change every
        // other test of this binary).
        let _device = crate::cudamem::fake::enter_device();
        let _stream = ds41f_shim::stream::install(1 as *mut core::ffi::c_void).expect("stream");
        ds41f_shim::stream::audit_force_start();
        set_test_cache(Some(true));
        let before = stats();
        let first_role = "test.audit_role_first";
        let second_role = "test.audit_role_second";
        // The line below each marker is the one the record must name: `line!()` is
        // expanded where it appears.
        let first_line = line!() + 1;
        let first = buffer(first_role, &[256], dtype::BF16, Fate::Zeroed);
        let first_again_line = line!() + 1;
        let first_again = buffer(first_role, &[256], dtype::BF16, Fate::Zeroed);
        assert_eq!(first.tensor.data, first_again.tensor.data, "one role, one block");
        let second_line = line!() + 1;
        let second = buffer(second_role, &[256], dtype::BF16, Fate::Zeroed);
        let second_again_line = line!() + 1;
        let second_again = buffer(second_role, &[256], dtype::BF16, Fate::Zeroed);
        assert_eq!(second.tensor.data, second_again.tensor.data, "one role, one block");
        assert_ne!(first.tensor.data, second.tensor.data, "two roles, two blocks");
        set_test_cache(None);
        // The statistics keep their meaning: one hand-out, one clear.
        let after = stats();
        assert_eq!(
            (after.hits - before.hits, after.misses - before.misses, after.clears - before.clears),
            (2, 2, 2),
            "two roles, two creations and two reused hand-outs cleared"
        );
        let snapshot = ds41f_shim::stream::audit_snapshot();
        let memset_sites: Vec<(String, u64)> = snapshot
            .all
            .iter()
            .filter(|site| site.entry == crate::cudamem::MEMSET_ENTRY)
            .map(|site| (site.at.clone(), site.calls))
            .collect();
        assert_eq!(
            memset_sites,
            vec![
                (format!("{}:{}", file!(), first_line), 1u64),
                (format!("{}:{}", file!(), first_again_line), 1u64),
                (format!("{}:{}", file!(), second_line), 1u64),
                (format!("{}:{}", file!(), second_again_line), 1u64),
            ],
            "the audit must file each clear of a cached role under the line that asked for \
             the buffer: the block's creation and its clear both reach the memset primitive \
             from decbuf's own body, so a requesting line that is not threaded through \
             collapses every role onto one line of decbuf.rs - which is what the prefill \
             run showed"
        );
        // The allocation table is the second half. Each role's block is created on
        // the first hand-out and filed under the line that asked for it; the two
        // reused hand-outs are leases over the same blocks and issue no allocation,
        // so they must add no row. A hit recorded as an allocation would count the
        // very requests the role cache exists to remove.
        let alloc_sites: Vec<(String, u64)> = snapshot
            .allocations
            .iter()
            .map(|site| (site.at.clone(), site.calls))
            .collect();
        assert_eq!(
            alloc_sites,
            vec![
                (format!("{}:{}", file!(), first_line), 1u64),
                (format!("{}:{}", file!(), second_line), 1u64),
            ],
            "the audit must file each role's block under the line that asked for it, and a \
             cache hit - a lease over an existing block - must not be recorded as an \
             allocation"
        );
        // Give the blocks back while the device guard is still held: the cache keeps
        // them for the run's life, and this test must leave the shared fake backend
        // as it found it for the tests that follow.
        BLOCKS.with(|blocks| {
            let mut blocks = blocks.borrow_mut();
            assert!(blocks.remove(&(first_role, dtype::BF16, false)).is_some());
            assert!(blocks.remove(&(second_role, dtype::BF16, false)).is_some());
        });

        // The capacity arm: a role whose block is created at a stated upper bound
        // never grows when a later hand-out asks for less. This is the state the
        // three prefill sites rely on - the walk visits a ratio-2 source's 256
        // rows and then the ratio-1 source's 512 - and it is asserted here rather
        // than in a test of its own for the reason this test's header gives.
        set_test_cache(Some(true));
        // First ask is the width (512 rows of a 512-token prompt at ratio 1) and a
        // later ask is half of it (ratio 2): the second is a lease, not a growth.
        let wide_first_role = "test.capacity_wide_first";
        let before = stats();
        let capacity = [512usize, 128];
        let wide_first = prefill_buffer_capacity(
            wide_first_role,
            &capacity,
            &[512, 128],
            dtype::BF16,
            Fate::Overwritten,
        );
        let wide_first_at = wide_first.tensor.data;
        let narrow_after = prefill_buffer_capacity(
            wide_first_role,
            &capacity,
            &[256, 128],
            dtype::BF16,
            Fate::Overwritten,
        );
        let after = stats();
        assert_eq!(
            narrow_after.tensor.data, wide_first_at,
            "a smaller shape is a lease over the block the capacity created"
        );
        assert_eq!(
            (after.misses - before.misses, after.growths - before.growths, after.bytes - before.bytes),
            (1, 0, 512 * 128 * 2),
            "one block of the capacity's bytes and no growth"
        );
        // The order the walk actually takes: the first ask is the smaller ratio-2
        // shape, the later ask the ratio-1 one. The block is already the capacity,
        // so the wider ask is a hit and the address does not move - a growth here
        // is what would panic the first capture attempt.
        let narrow_first_role = "test.capacity_narrow_first";
        let before = stats();
        let narrow_first = prefill_buffer_capacity(
            narrow_first_role,
            &capacity,
            &[256, 128],
            dtype::BF16,
            Fate::Overwritten,
        );
        let narrow_first_at = narrow_first.tensor.data;
        let wide_after = prefill_buffer_capacity(
            narrow_first_role,
            &capacity,
            &[512, 128],
            dtype::BF16,
            Fate::Overwritten,
        );
        let after = stats();
        assert_eq!(wide_after.tensor.data, narrow_first_at, "the address cannot move later");
        assert_eq!(
            (after.hits - before.hits, after.misses - before.misses, after.growths - before.growths),
            (1, 1, 0),
            "the first hand-out creates the capacity block and the wider one is a hit"
        );
        // The upload family's capacity role, on its shipped name: the publish
        // tail's cos/sin table is created at the live-rows bound (512 rows at a
        // 512-token prompt) and asked for 511 rows by a ratio-2 source and 512 by
        // the ratio-1 one. The address must not move and no growth may be
        // recorded; the upload must still land, which the written ledger shows
        // with the wider of the two spans. `C1_KV_NORM_COS_ROLE` is one of the
        // sites this batch adds, so this also asserts that a name in the batch
        // line is a name the upload helper can serve.
        let upload_capacity_role = crate::model40::C1_KV_NORM_COS_ROLE;
        let rope_dim = 64usize;
        let upload_capacity = [512usize, rope_dim];
        let before = stats();
        let narrow = uploaded_capacity(
            upload_capacity_role,
            &upload_capacity,
            &[511, rope_dim],
            dtype::F32,
            vec![1u8; 511 * rope_dim * 4],
        );
        let narrow_at = narrow.tensor.data;
        assert_eq!(narrow.bytes_len(), 511 * rope_dim * 4, "the lease is the asked-for rows");
        let wide = uploaded_capacity(
            upload_capacity_role,
            &upload_capacity,
            &[512, rope_dim],
            dtype::F32,
            vec![2u8; 512 * rope_dim * 4],
        );
        let after = stats();
        assert_eq!(wide.tensor.data, narrow_at, "a later wider ask is a lease, not a growth");
        assert_eq!(
            (after.misses - before.misses, after.growths - before.growths, after.hits - before.hits),
            (1, 0, 1),
            "one block at the bound, then a hit"
        );
        assert_eq!(
            written(upload_capacity_role, dtype::F32, false),
            512 * rope_dim * 4,
            "the upload covered the wider span, so the ledger records it"
        );

        // The three small roles whose shapes the walk crosses: each is asked for
        // a smaller shape first (one row, or the ratio-2 source's 256 compressed
        // columns) and for the run's bound later. With the site stating the
        // bound, the first hand-out creates the block at the capacity and the
        // wider ask is a lease of it, which is what keeps a capture from meeting
        // an allocation.
        //
        // The bounds are the sites' own: `Weights::rows_capacity(n)` - the forward
        // row count the weight set declares, never below this call's `n` - for the
        // two `[n, X]` uploads, and `kv_rows_capacity(geo, n)` for the scores
        // matrix's columns. The cases use the shipped names
        // (`S1_EXPAND_X_ROLE`, `S2D_MIX_ONEHOT_ROLE`, `I2_INDEX_SCORES_ROLE`), so
        // a renamed role fails here instead of in a device run.
        let h = 64usize;
        let rows = 512usize;
        let mhc_mult = crate::layer0::MHC_MULT;
        // The two `[n, X]` uploads: one row first, the run's bound second. A
        // capture of either forward binds the block, so the second call must not
        // move the address.
        for (role, wide_columns, role_dtype, element) in [
            (crate::layer0::S1_EXPAND_X_ROLE, h, dtype::BF16, 2usize),
            (crate::layer0::S2D_MIX_ONEHOT_ROLE, mhc_mult, dtype::F32, 4usize),
        ] {
            let capacity = [rows, wide_columns];
            let narrow = [1usize, wide_columns];
            let wide = [rows, wide_columns];
            let bytes = |shape: &[usize]| shape.iter().product::<usize>() * element;
            let before = stats();
            let first = uploaded_capacity(
                role,
                &capacity,
                &narrow,
                role_dtype,
                vec![1u8; bytes(&narrow)],
            );
            let address = first.tensor.data;
            assert_eq!(
                first.bytes_len(),
                bytes(&narrow),
                "{role}: the hand-out is the asked-for rows, not the capacity"
            );
            let second =
                uploaded_capacity(role, &capacity, &wide, role_dtype, vec![2u8; bytes(&wide)]);
            let after = stats();
            assert_eq!(
                second.tensor.data, address,
                "{role}: the wider hand-out must be a lease of the block the narrow one created"
            );
            assert_eq!(
                (
                    after.misses - before.misses,
                    after.growths - before.growths,
                    after.hits - before.hits
                ),
                (1, 0, 1),
                "{role}: one block at the bound and one lease, no growth"
            );
            assert_eq!(
                written(role, role_dtype, false),
                bytes(&wide),
                "{role}: the wider upload covered the wider span"
            );
        }
        // The scores matrix: the walk visits a ratio-2 source's 256 compressed
        // rows before the ratio-1 source's 512, and both are the same role.
        {
            let role = crate::model40::I2_INDEX_SCORES_ROLE;
            let element = crate::layer0::element_size(dtype::BF16);
            let capacity = [rows, rows];
            let narrow = [rows, rows / 2];
            let wide = [rows, rows];
            let bytes = |shape: &[usize]| shape.iter().product::<usize>() * element;
            let before = stats();
            let first = buffer_capacity(role, &capacity, &narrow, dtype::BF16, Fate::Overwritten);
            let address = first.tensor.data;
            assert_eq!(first.bytes_len(), bytes(&narrow), "the lease is the ratio-2 rows");
            let second = buffer_capacity(role, &capacity, &wide, dtype::BF16, Fate::Overwritten);
            let after = stats();
            assert_eq!(
                second.tensor.data, address,
                "the ratio-1 hand-out is a lease of the block the ratio-2 one created"
            );
            assert_eq!(
                (
                    after.misses - before.misses,
                    after.growths - before.growths,
                    after.hits - before.hits
                ),
                (1, 0, 1),
                "one block at the compressed-row bound, then a hit"
            );
            assert_eq!(second.bytes_len(), bytes(&wide), "the wider lease is its own rows");
        }
        // And each site asks for the bound: a bare constructor at the same line
        // would leave the block sized by the first call. A scan of the production
        // source is the only way to see this in a host test.
        let layer0_source = include_str!("layer0.rs");
        for needle in ["S1_EXPAND_X_ROLE,", "S2D_MIX_ONEHOT_ROLE,"] {
            assert!(layer0_source.contains(needle), "the site must pass its role: {needle}");
        }
        let model40_source = include_str!("model40.rs");
        assert!(
            model40_source.contains("I2_INDEX_SCORES_ROLE,"),
            "the scores site must pass its role to the capacity helper"
        );
        assert!(
            model40_source.contains("block_cached(I2_INDEX_SCORES_ROLE)"),
            "the scores site must ask whether the role is cached before taking the bound"
        );

        // The conditional sfd fate, both directions. When the row length is a
        // multiple of four the stride equals the row length and the descriptor's
        // span is exactly the words the entry writes, so a clear would be dead
        // work; the first case asserts no clear is issued. When it is not, the
        // column padding sits inside the span, so a reused block must be cleared;
        // the second case writes a sentinel over the span, hands the block out
        // again, and reads the padding back as zeros. Forcing either fate the
        // other way fails its case: `Zeroed` adds a clear to the first, and
        // `Overwritten` leaves the sentinel in the second.
        let sfd_four_role = "test.sfd_rows_multiple_of_four";
        assert_eq!(crate::layer0::sfd_fate(8), Fate::Overwritten);
        assert_eq!(crate::layer0::sfd_fate(7), Fate::Zeroed);
        let before = stats();
        let _sfd_four = strided(
            sfd_four_role,
            &[8, 4],
            &[1, 8],
            dtype::I32,
            crate::layer0::sfd_fate(8),
        );
        let _sfd_four_again = strided(
            sfd_four_role,
            &[8, 4],
            &[1, 8],
            dtype::I32,
            crate::layer0::sfd_fate(8),
        );
        let after = stats();
        assert_eq!(
            after.clears - before.clears,
            0,
            "an unpadded sfd row states `Overwritten`; a clear here would mean the fate was forced"
        );
        let sfd_pad_role = "test.sfd_rows_padded";
        let mut sfd_pad = strided(
            sfd_pad_role,
            &[6, 4],
            &[1, 8],
            dtype::I32,
            crate::layer0::sfd_fate(6),
        );
        sfd_pad
            .upload(&vec![0xabu8; sfd_pad.bytes_len()])
            .expect("sentinel upload into the strided span");
        let sfd_pad_again = strided(
            sfd_pad_role,
            &[6, 4],
            &[1, 8],
            dtype::I32,
            crate::layer0::sfd_fate(6),
        );
        let span = sfd_pad_again.read().expect("stride span");
        for column in 0..3usize {
            for row in 6..8usize {
                let at = (column * 8 + row) * 4;
                let pad = i32::from_le_bytes([
                    span[at],
                    span[at + 1],
                    span[at + 2],
                    span[at + 3],
                ]);
                assert_eq!(
                    pad, 0,
                    "the column pad at ({column}, {row}) must be cleared; a sentinel means the fate \
                     was forced to `Overwritten`"
                );
            }
        }
        // Release the leases before dropping the blocks: a lease holds the block
        // alive, and the device-fake accounting tests that run beside this one see
        // any allocation that is still live.
        drop(_sfd_four);
        drop(_sfd_four_again);
        drop(sfd_pad);
        drop(sfd_pad_again);
        set_test_cache(None);
        BLOCKS.with(|blocks| {
            let mut blocks = blocks.borrow_mut();
            assert!(blocks.remove(&(wide_first_role, dtype::BF16, false)).is_some());
            assert!(blocks.remove(&(narrow_first_role, dtype::BF16, false)).is_some());
            assert!(blocks.remove(&(upload_capacity_role, dtype::F32, false)).is_some());
            // The three bound cases of this batch: their blocks are the roles'
            // own, so they must come back out before the device guard is released.
            assert!(blocks
                .remove(&(crate::layer0::S1_EXPAND_X_ROLE, dtype::BF16, false))
                .is_some());
            assert!(blocks
                .remove(&(crate::layer0::S2D_MIX_ONEHOT_ROLE, dtype::F32, false))
                .is_some());
            assert!(blocks
                .remove(&(crate::model40::I2_INDEX_SCORES_ROLE, dtype::BF16, false))
                .is_some());
            // The conditional-fate cases of the last batch.
            assert!(blocks.remove(&(sfd_four_role, dtype::I32, false)).is_some());
            assert!(blocks.remove(&(sfd_pad_role, dtype::I32, false)).is_some());
        });

        // The shared-view part: a role's lease as a shared view's owner, which is
        // the consumer that panicked on device before this fix. The helper's
        // header states the lifetime proof and the assertion that held it.
        shared_view_over_a_lease_holds_the_lease_and_its_block();
    }

    /// A shared view over a **device lease** keeps the lease alive and reads its
    /// bytes after every release the cache has.
    ///
    /// `Buffer::shared_view`'s assertion admitted only `Device`, `Shared` and
    /// `Host` when it was written (with the page-locked copies); `Storage::Leased`
    /// arrived afterwards (with the decode lease cache), which is why the `s18.moe_out` role
    /// panicked there on the twenty-second of 881 steps. A device lease is the
    /// one non-owning class whose source is the process's, so it belongs in the
    /// set:
    ///
    /// * the view holds the lease handle's `Rc` ([`Buffer::shared_view`] clones
    ///   it into `Storage::Shared`), so the caller's handle is not the lease's
    ///   last owner: "the view read after the lease was released" is not
    ///   constructible through this view, because the view is what keeps the
    ///   lease alive;
    /// * the bytes behind the lease are the role's block, which this cache never
    ///   frees - a wider ask moves the old block to `RETIRED` ("Kept, not freed:
    ///   a lease handed out before the growth holds a raw pointer into its
    ///   block") - so the view cannot outlive them either.
    ///
    /// The old assertion panics at the `shared_view` line below. The reads that
    /// follow are taken after the caller's handle is gone **and** after the
    /// role's block is replaced, so a regression of either guarantee fails here
    /// instead of reading freed bytes on a device run. The **host** lease is
    /// still refused, because `Storage::Shared` is device-classified and has no
    /// host view: admitting it would lose the lease's `device` flag.
    ///
    /// Runs from `the_written_ledger_remembers_the_widest_upload`, under that
    /// test's device guard and stream: a second `#[test]` would move the gate's
    /// pass count, which the memset audit records as the reason this module's
    /// assertions share one test.
    fn shared_view_over_a_lease_holds_the_lease_and_its_block() {
        set_test_cache(Some(true));
        let role = "test.shared_view_lease";
        // The site's two shapes: the role hands out `[rows, hidden]` and the step
        // needs the `[n, hidden]` prefix of it.
        let rows = 16usize;
        let hidden = 16usize;
        let strides = [hidden as i64, 1];
        let lease_shape = [rows, hidden];
        let view_shape = [rows / 2, hidden];
        let element = crate::layer0::element_size(dtype::BF16);
        let block_bytes = rows * hidden * element;
        let view_bytes = view_shape[0] * hidden * element;
        let pattern: Vec<u8> = (0..block_bytes).map(|index| (index % 251) as u8).collect();

        let mut lease = strided(role, &lease_shape, &strides, dtype::BF16, Fate::Overwritten);
        assert!(lease.is_device(), "a device-mode role hands out a device lease");
        assert_eq!(
            lease.bytes_len(),
            block_bytes,
            "the hand-out is a lease of the asked-for rows"
        );
        lease.upload(&pattern).expect("write the lease");
        let base = lease.tensor.data;
        let lease = std::rc::Rc::new(lease);
        let weak = std::rc::Rc::downgrade(&lease);

        let mut view = crate::layer0::Buffer::shared_view(&lease, &view_shape, &strides);
        assert_eq!(
            std::rc::Rc::strong_count(&lease),
            2,
            "the view holds the lease: the lease cannot be released while the view lives"
        );
        assert_eq!(view.tensor.data, base, "the view points at the block's bytes");
        assert_eq!(
            view.bytes_len(),
            view_bytes,
            "the view reports its own span, not the block's"
        );
        assert!(
            view.upload(&pattern[..view_bytes]).is_err(),
            "a shared handle is read-only; the step writes through the raw descriptor"
        );

        // Release the caller's handle. The view still holds the lease, so this is
        // not the lease's release - which is what the assertion buys.
        drop(lease);
        assert!(weak.upgrade().is_some(), "the view kept the lease alive");
        assert_eq!(
            view.read().expect("read after the caller's handle is gone"),
            pattern[..view_bytes].to_vec(),
            "the view reads the prefix of the block it was given"
        );

        // The only event that replaces the block: a wider ask grows the role's
        // block. The old block is retired, not freed, so the view still reads it.
        let before = stats();
        let mut grown = strided(
            role,
            &[rows * 2, hidden],
            &strides,
            dtype::BF16,
            Fate::Overwritten,
        );
        let after = stats();
        assert_eq!(
            (after.growths - before.growths, after.hits - before.hits),
            (1, 0),
            "a wider ask is the one growth the cache documents"
        );
        assert_ne!(grown.tensor.data, base, "the block moved to a new allocation");
        assert_eq!(
            view.read().expect("read after the block moved"),
            pattern[..view_bytes].to_vec(),
            "the view's block is retired, not freed"
        );
        // The new block is its own bytes: writing it leaves the view's alone.
        let other: Vec<u8> =
            (0..grown.bytes_len()).map(|index| ((index * 7) % 251) as u8).collect();
        grown.upload(&other).expect("write the grown block");
        assert_eq!(
            view.read().expect("read after the new block was written"),
            pattern[..view_bytes].to_vec(),
            "the view aliases the retired block, not the grown one"
        );

        // The assertion still refuses the class it was written for: a borrowed
        // handle's source is documented as one entry call, and the handle keeps
        // no reference to it, so a shared view over one could outlive its bytes.
        let borrowed = std::rc::Rc::new(crate::layer0::Buffer::borrowed(&grown));
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::layer0::Buffer::shared_view(&borrowed, &view_shape, &strides)
        }));
        assert!(refused.is_err(), "a borrowed handle is still not a shared-view source");

        drop(view);
        assert!(
            weak.upgrade().is_none(),
            "the view is the lease handle's last owner: dropping it releases the lease, and a \
             lease frees nothing because the cache owns the block"
        );
        // Give the blocks back while the device guard is held: the cache keeps
        // them for the run's life, and this test must leave the shared fake
        // backend as it found it for the tests that follow.
        drop(grown);
        BLOCKS.with(|blocks| {
            assert!(
                blocks.borrow_mut().remove(&(role, dtype::BF16, false)).is_some(),
                "the grown block is the role's current one"
            );
        });
        RETIRED.with(|retired| {
            let mut retired = retired.borrow_mut();
            let at = retired
                .iter()
                .position(|block| block.tensor.data == base)
                .expect("the replaced block must be retired, not dropped");
            let block = retired.remove(at);
            assert_eq!(block.tensor.data, base);
        });

        // A host lease is a different class: the view would be a device-claiming
        // `Shared` handle over host bytes, so the conversion stays refused. The
        // delivered role arm runs on device, where a role's block is device
        // memory.
        crate::cudamem::fake::leave_device_mode();
        let host_role = "test.shared_view_lease_host";
        let host_lease = strided(host_role, &lease_shape, &strides, dtype::BF16, Fate::Overwritten);
        assert!(!host_lease.is_device(), "a host-mode role hands out a host lease");
        let host_lease = std::rc::Rc::new(host_lease);
        let refused_host = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::layer0::Buffer::shared_view(&host_lease, &view_shape, &strides)
        }));
        assert!(refused_host.is_err(), "a host lease is still not a shared-view source");
        drop(host_lease);
        BLOCKS.with(|blocks| {
            assert!(
                blocks.borrow_mut().remove(&(host_role, dtype::BF16, false)).is_some(),
                "the host block is the role's current one"
            );
        });
        set_test_cache(None);
    }
}

#[cfg(test)]
mod resident_phase_tests {
    use super::*;
    use ds41f_sys::abi::dtype;

    #[test]
    fn prompt_scope_suspends_decode_reuse_and_restores_it_on_unwind() {
        const ROLE: &str = "test.historical_prompt_decode_reuse";
        set_test_cache(Some(true));
        assert!(enabled_for(ROLE));
        without_decode_reuse(|| {
            assert!(!enabled());
            assert!(!enabled_for(ROLE));
            let inner = std::panic::catch_unwind(|| without_decode_reuse(|| {
                assert!(!enabled_for(ROLE));
                panic!("exercise nested scope restoration");
            }));
            assert!(inner.is_err());
            assert!(!enabled_for(ROLE));
        });
        assert!(enabled_for(ROLE));
        set_test_cache(None);
    }

    #[test]
    fn prefill_growth_keeps_decode_role_and_written_extent_unchanged() {
        const ROLE:&str="test.resident_graph_domain";
        set_test_cache(Some(true));
        let original=host_uploaded(ROLE,&[2],dtype::I32,&[0;8]);
        let key=graph_role_identity();
        assert_eq!(written(ROLE,dtype::I32,true),8);
        in_resident_prefill(|| {
            assert_eq!(written(ROLE,dtype::I32,true),0);
            let first=host_uploaded(ROLE,&[4],dtype::I32,&[0;16]);
            assert_ne!(first.address(),original.address());
            let larger=host_uploaded(ROLE,&[16],dtype::I32,&[0;64]);
            assert_ne!(first.address(),larger.address());
            assert_eq!(written(ROLE,dtype::I32,true),64);
            assert_eq!(graph_role_identity(),key);
        });
        assert_eq!(written(ROLE,dtype::I32,true),8);
        assert_eq!(graph_role_identity(),key);
        let _different=host_uploaded(ROLE,&[16],dtype::I32,&[0;64]);
        assert_ne!(graph_role_identity(),key,"A decode role move must change the graph identity");
        set_test_cache(None);
    }
}
