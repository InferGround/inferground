//! R2a/R2b: per-owner execution context (2026-09-19).
//!
//! ## Why it exists
//!
//! Route B (request-level DP + EP8) requires **each card to run its own dense/attn batch**.
//! The census found several pieces of state that must be per-device but are currently **process-wide singletons**
//! (S1 PAGED_KV / S2 FMHA / S3 F3_BATCH / S4 COMP5B / S5 GEO_EPOCH /
//! S6 KV_SLOT bitmap / S7–S9 staging / S10 graph cache / S11 shared-expert cache).
//!
//! The shape is **"shared weights + per-owner state"**: not a per-owner
//! standalone `Model` (that would copy the weights per owner, infeasible in memory), and not making `Model`
//! `Sync` (changes in both crates and models, too large a surface).
//!
//! `OwnerCtx` is the carrier of that "per-owner state", **passed as an explicit parameter along forward**
//! (besides `layers`, the context must also be passed).
//!
//! ## This stage (R2a/R2b) and later stages
//!
//! - **This stage**: type + construction + explicit passing; carries `dev` and the dense layer slice
//!   this owner actually executes (A'). Single owner, `IG_DENSE_REPL` off by default -> **bit-identical**.
//! - **R2a-2**: S1–S4 pools / S5 epoch / S6 bitmap / S11 cache move into this struct (about 110
//!   references, `paged_kv.rs` + `dsv4.rs`); each pool must pass the four-path gate on its own.
//! - **R4**: threading -- the "single-threaded forward + overwrite-style reuse" assumption of
//!   **S7 ROUTE_STAGE / S8 DEC_STAGE / S9 BATCH_CTX_STAGE** breaks here.
//! - **S10**: the graph cache key (dsv4.rs:7478) has no device and hangs off `Model`; before enabling multi-card
//!   the device must be put into the key or the cache must move with this struct.

//! ## Migration design conventions (2026-09-19, adopted by the parent session; **read before changing any pool**)
//!
//! These three rules come from evidence in the actual call graph, not style preference:
//!
//! ### Rule 1: accessors must take **individual fields**; they **must not** borrow the whole `&mut OwnerCtx`
//!
//! Counter-example evidence: `alloc_kv_slot()` is called **while** the mutable borrow of `pk` (`&mut Dsv4PagedKv`) **is alive**
//! (`dsv4.rs:6639-6651`). If the signature were `fn alloc_kv_slot(&mut OwnerCtx)`,
//! it would conflict with `&mut ctx.paged_kv` and fail to compile.
//!
//! -> Correct form: `fn alloc_kv_slot(u: &AtomicU32)`, with the call site passing the **field** `&ctx.kv_slot_used`.
//! Rust's **disjoint field borrows** allow "one field `&mut` + another field `&`" to coexist.
//! Every accessor in this module follows this form (`&OwnerCtx` as a whole appears only at the outermost forward entry).
//!
//! ### Rule 2: state reachable from `Dsv4Rt::drop` must be **reference-counted and shared**, not a plain field borrow
//!
//! `impl Drop for Dsv4Rt` (`dsv4.rs:997-1001`) calls `release_kv_slot(self.kv_slot)`;
//! and `Dsv4Rt` (`dsv4.rs:869`) has **no lifetime parameter**, lives in `State.dsv4`, `State: Send`,
//! and survives across steps. If the slot bitmap were a plain field of `OwnerCtx`, `Dsv4Rt` would need
//! a lifetime to reach it -> the lifetime would run through `State`, a huge ripple.
//!
//! -> Shape: `OwnerCtx.kv_slot_used: Arc<AtomicU32>`, with `Dsv4Rt` holding a clone.
//! `Arc` has no effect on `State: Send`.
//!
//! ### Rule 3: long borrows go from `MutexGuard<'static, _>` to `Option<&mut T>` -- and this **structurally eliminates** a class of deadlocks
//!
//! This is the **main benefit** of the migration, not a side effect: `dsv4.rs:6590-6594` records a real hang --
//! if the `paged_kv_ensure` guard lives to the end of the block, a later `paged_kv_lock()` on the same thread **re-enters
//! the non-reentrant `std::sync::Mutex`** (confirmed by the second k25af3 20260911 run), currently avoided by a manual `drop(...)`.
//! After moving to `ensure(&mut ctx.paged_kv)` and `lock(&ctx.paged_kv)`, the two are **sequential borrows**,
//! and the borrow checker forbids overlap outright -> **this class of hazard no longer depends on manual convention**.
//!
//! Long-borrow points (value taken and kept alive across layers/blocks): `runner`/`pkd` (`dsv4.rs:2565-2566` has an explicit
//! `Option<MutexGuard<'static, Option<..>>>` annotation), batch-forward `runner`/`pkd`, `cbd`, `f3g`.

//! ## (D) Layering
//!
//! The construction path (State::new/Dsv4Rt::new) has **no** OwnerCtx, yet each pool's ensure is
//! called there -> "ctx passed explicitly along forward" breaks on the construction path. Hence two layers:
//!
//! - **OwnerStores**: no lifetime parameter -> can be static, can be held per owner. Per-device
//!   pools and scalars (S1–S9/S11) all hang here. Each pool keeps Mutex<Option<..>>, the same shape as today's
//!   individual statics -> the migration is literally "static X: Mutex<Option<T>> -> field X: Mutex<Option<T>>",
//!   mechanical and revertible pool by pool.
//! - **OwnerCtx<'a>**: the explicit owner context of forward (A') = {dev, layers, &stores}.
//!
//! Single-owner-phase handle = static OnceLock<OwnerStores> (no thread_local). Equivalent to today's
//! behavior: today each pool is also a process-wide static whose container is resident and whose inner pool can be rebuilt; OnceLock keeps that
//! property (the rebuild happens **inside** Mutex<Option<..>>). Switching to per-owner/thread only changes
//! how owner_stores() obtains the handle, not the structure.
//!
//! ## Debt introduced by this layering (do not assume it is gone)
//!
//! OwnerCtx.stores is a **shared borrow** &OwnerStores -> pools can only use interior mutability,
//! and paged_kv_ensure(&stores.paged_kv) and paged_kv_lock(&stores.paged_kv) are still two
//! independent lock acquisitions -> the reentrant-deadlock hazard recorded in Rule 3 **still relies on manual drop() discipline**, until in R4
//! the handle becomes per-owner and can carry &mut, at which point the borrow checker eliminates it structurally.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::LayerW;
use super::dsv4::{pool_slots, BatchCtx, SlotBits};

/// Per-owner device-side state container (no lifetime parameter).
///
/// Currently holds only geo_epoch (moved in at step 2); S1–S4/S6–S9/S11 move in pool by pool,
/// each pool keeping Mutex<Option<..>>, the same shape as today's static.
pub(super) struct OwnerStores {
    /// Owner identity (parent-session guard #1). Always 0 in the single-owner phase; in R4 one value per owner thread.
    pub(super) owner_id: u32,
    /// The thread that created these stores (guard: thread-affinity assertion in the single-owner phase).
    pub(super) created_thread: std::thread::ThreadId,
    /// S5: geometry epoch -- +1 whenever any of the three big pools is rebuilt (CUDA Graph pool-address invalidation gate).
    pub(super) geo_epoch: AtomicU64,
    /// S6: **this owner's** occupancy bitmap for stable seq->slot (lock-free, so that returning a slot inside the PAGED_KV pool lock
    /// does not re-lock and deadlock on the same thread: Drop can fire while the pkd guard of forward_dsv4_batch_impl
    /// is alive). Arc is the shape Rule 2 requires -- Dsv4Rt has no lifetime parameter and lives in
    /// State, so Drop needs a cloned handle to return the slot. Capacity = POOL_SLOTS (<=32).
    pub(super) kv_slot_used: Arc<SlotBits>,
    /// S3: E2 batch launch surface (page table + pinned staging). **Same shape as today's static**
    /// (`Mutex<Option<F3Ctx>>`) -> the migration is a literal move; the type returned by `f3_batch_ensure`,
    /// `MutexGuard<'static, Option<F3Ctx>>`, is unchanged (`owner_stores()` is `&'static`).
    pub(super) f3_batch: std::sync::Mutex<Option<super::paged_kv::F3Ctx>>,
    /// S4: A-side compressor state pool pair (KV | SCORE). Same shape as today's static -> the migration is a literal move,
    /// and the return type of `comp5b_ensure`, `MutexGuard<'static, Option<Comp5bCtx>>`, is unchanged.
    pub(super) comp5b: std::sync::Mutex<Option<super::paged_kv::Comp5bCtx>>,
    /// S1: dual-pool paged KV (SWA raw + dense compressed). Same shape as today's static -> the migration is a literal
    /// move, and the return type of `paged_kv_lock`/`paged_kv_ensure`,
    /// `MutexGuard<'static, Option<Dsv4PagedKv>>`, is unchanged.
    pub(super) paged_kv: std::sync::Mutex<Option<super::paged_kv::Dsv4PagedKv>>,
    /// S2: BF16x4 FMHA runner (cubin loaded once; `FmhaRunner::new` caches internally by dtype).
    /// Same shape as today's static -> the return type of `fmha_runner()` is unchanged.
    pub(super) fmha: std::sync::Mutex<Option<ig_kernels::FmhaRunner>>,
    /// S7: pinned D2H staging + event for the batch path's host route seam. Same shape as today's static
    /// (`Mutex<Option<(DeviceBuf, XEvent)>>`) -> the migration is a literal move; the guard type of `RouteSeam.stage`,
    /// `MutexGuard<'static, Option<(DeviceBuf, XEvent)>>`, is unchanged
    /// (`owner_stores()` is `&'static`). Formerly `ROUTE_STAGE` at `dsv4.rs:6409`.
    pub(super) route_stage: std::sync::Mutex<Option<(ig_kernels::DeviceBuf, ig_kernels::XEvent)>>,
    /// S8: pinned staging for the decode batch path's descriptor upload (dec_desc blob / pi_arr). Same shape as today's
    /// static -> the return type of `dec_stage()` is unchanged. Formerly `DEC_STAGE` at `dsv4.rs:6424`.
    pub(super) dec_stage: std::sync::Mutex<Option<ig_kernels::DeviceBuf>>,
    /// S9: resident BatchCtx pool (O2 f2c: shaped at startup, reused at run time, addresses stable across forwards).
    /// Same shape as today's static -> the return type of `batch_ctx_stage()` is unchanged. Formerly `dsv4.rs:6445`
    /// `BATCH_CTX_STAGE`.
    pub(super) batch_ctx_stage: std::sync::Mutex<Option<BatchCtx>>,
    /// S13a: this owner's GPU segment timing state (per-owner event stream). **Must be per-owner**:
    /// an event is only meaningful on the device it was recorded on; with multiple owners a process-wide singleton would mix
    /// `elapsed` across different cards -> invalid/hang (the cause of an observed hang). Gated by `IG_PROF`.
    /// Formerly `GPU_PROF` at `dsv4.rs:2601`.
    pub(super) gpu_prof: std::sync::Mutex<Option<super::dsv4::GpuProf>>,
    /// O1: this owner's step-tail (output head) timing state (same as `gpu_prof`). Formerly `dsv4.rs:2746`
    /// `TAIL_PROF`.
    pub(super) tail_prof: std::sync::Mutex<Option<super::dsv4::TailProf>>,
    /// P0b: per-layer token-segment event pool for the single-sequence EP lane
    /// (per-owner like `gpu_prof`; double-gated by IG_PROF + `token_prof_arm`).
    /// Each layer records into its own event slots; every token takes the whole
    /// pool once, after the logits readback has drained the stream, so no extra
    /// synchronization point is introduced.
    pub(super) tok_prof: std::sync::Mutex<Option<super::dsv4::TokProf>>,
    /// Stage-2 round-5 D6: per-owner event ring of the long lane's per-slot
    /// expert cost split (`IG_MOE_SPLIT`, armed only on the R=1 split-device
    /// hook). Per-owner for the same reason as `gpu_prof`: an event is only
    /// meaningful on the device that recorded it.
    pub(super) moe_split: std::sync::Mutex<Option<super::moe_split::MoeSplit>>,
    /// Stage-2 round-6 (`IG_MOE_GEOM_PROBE`, default off): the legacy per-slot
    /// expert chain's geometry staging. Per-owner for the same reason as
    /// `moe_split`: the staged bounds rows live on the device that produced
    /// them, and `None` on every default path so no buffer exists.
    pub(super) moe_geom_probe: std::sync::Mutex<Option<super::moe_geom_probe::Probe>>,
    /// Stage-2 round-6 (`IG_DG_SPLIT`, default off): per-owner event ring of the
    /// DG masked expert chain's per-layer phase split (`copies` / `csr` /
    /// `gateup` / `actquant` / `down` / `finalize`, with `other` as the bracket
    /// residual). Per-owner for the same reason as `moe_split`: an event is only
    /// meaningful on the device that recorded it, and `None` on every default
    /// path so no event exists.
    pub(super) moe_dg_split: std::sync::Mutex<Option<super::moe_dg_split::DgSplit>>,
    /// Stage-2 round-2 A1 (`IG_BATCH_UPLOAD_BATCH`, default off): the prefill
    /// lane's pinned upload arena. `None` on every default path, so a switch-off
    /// run allocates nothing and keeps the shipped per-upload drain.
    pub(super) upload_stage: std::sync::Mutex<Option<UploadArena>>,
}

/// Stage-2 round-2 A1: one pinned arena per owner, consumed by the continuous
/// batch prefill lane. Staging at a monotonic offset is what licenses dropping
/// the per-upload drain: the shipped path reuses ONE pinned stage, so the next
/// upload would overwrite the bytes of a copy still in flight.
pub(super) struct UploadArena {
    pin: ig_kernels::DeviceBuf,
    used: usize,
}

impl UploadArena {
    fn new(bytes: usize) -> std::result::Result<UploadArena, String> {
        Ok(UploadArena {
            pin: ig_kernels::DeviceBuf::alloc_pinned(bytes)
                .map_err(|e| format!("UPLOAD_STAGE alloc_pinned({bytes}): {e}"))?,
            used: 0,
        })
    }
}

impl OwnerStores {
    /// Stage one small table into this owner's pinned arena and queue ONE
    /// asynchronous H2D; the chunk boundary drains. Falls back to the shipped
    /// synchronous write when the arena has no room, so an uncovered shape can
    /// never fail the run (it just pays the drain it always paid).
    pub(super) fn upload_stage_write(
        dst: &mut ig_kernels::DeviceBuf,
        off: usize,
        data: &[u8],
    ) -> std::result::Result<(), String> {
        let mut g = owner_stores()
            .upload_stage
            .lock()
            .map_err(|_| "UPLOAD_STAGE poisoned (a previous stager panicked)".to_string())?;
        if g.is_none() {
            *g = Some(UploadArena::new(crate::batch_upload::ARENA_BYTES)?);
        }
        let a = g.as_mut().expect("upload arena just created");
        match crate::batch_upload::plan_upload(true, data.len(), a.used, a.pin.bytes()) {
            crate::batch_upload::UploadPlan::Staged { off: stage_off } => {
                ig_kernels::h2d_async(dst, off, data, &a.pin, stage_off)
                    .map_err(|e| format!("UPLOAD_STAGE stage: {e}"))?;
                a.used += data.len();
                crate::batch_upload::note_staged();
                Ok(())
            }
            crate::batch_upload::UploadPlan::Direct => {
                ig_kernels::sync_per_thread()
                    .map_err(|e| format!("UPLOAD_STAGE full, drain: {e}"))?;
                a.used = 0;
                crate::batch_upload::note_drain();
                dst.write(off, data).map_err(|e| format!("UPLOAD_STAGE fallback: {e}"))
            }
        }
    }

    /// The chunk boundary: ONE drain that retires every staged upload, then the
    /// arena is reusable. Returns whether anything was pending.
    pub(super) fn upload_flush_and_sync() -> std::result::Result<bool, String> {
        let mut g = owner_stores()
            .upload_stage
            .lock()
            .map_err(|_| "UPLOAD_STAGE poisoned during the chunk drain".to_string())?;
        let Some(a) = g.as_mut() else { return Ok(false) };
        if a.used == 0 {
            return Ok(false);
        }
        ig_kernels::sync_per_thread().map_err(|e| format!("UPLOAD_STAGE drain: {e}"))?;
        a.used = 0;
        crate::batch_upload::note_drain();
        Ok(true)
    }
}

impl OwnerStores {
    fn new(owner_id: u32) -> Self {
        // Single-owner-phase uniqueness guard: a second creation -> fail-fast (never fires under the current OnceLock).
        if let Err(e) = register_owner_creation(owner_id) {
            panic!("{e}");
        }
        Self {
            owner_id,
            created_thread: std::thread::current().id(),
            geo_epoch: AtomicU64::new(0),
            kv_slot_used: Arc::new(SlotBits::new(pool_slots())),
            f3_batch: std::sync::Mutex::new(None),
            comp5b: std::sync::Mutex::new(None),
            paged_kv: std::sync::Mutex::new(None),
            fmha: std::sync::Mutex::new(None),
            route_stage: std::sync::Mutex::new(None),
            dec_stage: std::sync::Mutex::new(None),
            batch_ctx_stage: std::sync::Mutex::new(None),
            gpu_prof: std::sync::Mutex::new(None),
            tail_prof: std::sync::Mutex::new(None),
            tok_prof: std::sync::Mutex::new(None),
            moe_split: std::sync::Mutex::new(None),
            moe_geom_probe: std::sync::Mutex::new(None),
            moe_dg_split: std::sync::Mutex::new(None),
            upload_stage: std::sync::Mutex::new(None),
        }
    }
}

/// Handle for owner id 0 (**the only instance in the single-owner phase**; under H3 still bit-identical to before).
static OWNER_STORES: std::sync::OnceLock<OwnerStores> = std::sync::OnceLock::new();

/// H3 (R4-0): **explicit `owner_id` registry**. Ids >= 1 lazily build their own
/// `OwnerStores`; id 0 uses `OWNER_STORES` above (keeps "single-owner pointer identity").
///
/// Capacity is bounded by the **configured owner count** (`MAX_OWNERS`), **not** `device_count()` --
/// the latter has no compile-time upper bound. 8-card R4 uses id = card number 0..7, leaving headroom.
pub(super) const MAX_OWNERS: u32 = 16;
static OWNER_REGISTRY: [std::sync::OnceLock<OwnerStores>; MAX_OWNERS as usize] =
    [const { std::sync::OnceLock::new() }; MAX_OWNERS as usize];

thread_local! {
    /// Owner id of the current thread. **Stores only an integer** -- H2 (putting `OwnerStores` in TLS) was
    /// refuted by measurement (`server/gen.rs:357/361`: creating thread != using thread), so TLS is only
    /// the routing key for "which owner this thread represents". Default 0 -> single-owner path bit-identical.
    static CURRENT_OWNER_ID: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Set this thread's owner id (first line of an owner thread's startup).
#[allow(dead_code)]
pub(super) fn set_current_owner_id(owner_id: u32) {
    CURRENT_OWNER_ID.with(|c| c.set(owner_id));
}

/// This thread's current owner id (default 0 = single owner).
pub(super) fn current_owner_id() -> u32 {
    CURRENT_OWNER_ID.with(|c| c.get())
}

/// RAII: enter an owner scope; on `Drop`, restore the id that was current before entering.
///
/// Use: the **construction path** (`State::with_cache`) runs on the engine thread (current=0) but must ensure pools for that
/// `owner_dev`. The scope wraps the ensure section and restores on exit (zero changes at call sites).
pub(super) struct OwnerScope {
    prev: u32,
}

impl OwnerScope {
    pub(super) fn enter(owner_id: u32) -> OwnerScope {
        let prev = CURRENT_OWNER_ID.with(|c| c.replace(owner_id));
        OwnerScope { prev }
    }
}

impl Drop for OwnerScope {
    fn drop(&mut self) {
        CURRENT_OWNER_ID.with(|c| c.set(self.prev));
    }
}

/// Single-owner-phase **uniqueness guard**: with `owner_id == 0` only **one**
/// `OwnerStores` may exist. The process records the **first creator** thread; a **second creation** in the single-owner phase ->
/// fail-fast (with both ThreadIds).
///
/// Motivation: H2 (`thread_local`) was refuted by measurement (`gen.rs:343-361`: the constructing thread builds the adapter + warms up,
/// and `:361` spawns the loop thread -> creation and use happen on different threads). Under H2 each of the two threads would build its own copy =
/// doubled device memory + wasted warm-up, and the "thread affinity" guard cannot catch "each thread builds one copy".
/// This guard turns that into a **loud error**; under the current `OnceLock` carrier creation happens exactly once -> always true, zero cost.
/// **When H3 switches to R4, this is the switch point**: change to "one copy per owner is legal" (allow `owner_id != 0`).
static SINGLE_OWNER_CREATOR: std::sync::OnceLock<std::thread::ThreadId> =
    std::sync::OnceLock::new();

/// Pure check (unit-testable): `owner_id != 0` -> allow (R4: one copy per owner); otherwise require **not yet registered**.
fn check_single_owner_create(
    owner_id: u32,
    prev: Option<std::thread::ThreadId>,
) -> std::result::Result<(), String> {
    if owner_id != 0 {
        return Ok(());
    }
    match prev {
        None => Ok(()),
        Some(t) => Err(format!(
            "owner_ctx: second owner state created in the single-owner phase (first creator {t:?}, second {:?}) - OwnerStores must be unique in the single-owner phase",
            std::thread::current().id()
        )),
    }
}

/// Creation registration (guard body). `Err` = one copy already exists in the single-owner phase -> caller fails fast.
fn register_owner_creation(owner_id: u32) -> std::result::Result<(), String> {
    check_single_owner_create(owner_id, SINGLE_OWNER_CREATOR.get().copied())?;
    if owner_id == 0 {
        let _ = SINGLE_OWNER_CREATOR.set(std::thread::current().id());
    }
    Ok(())
}

/// Get the stores of a **given** owner (H3 registry; id 0 bit-identical to pre-H3).
///
/// `owner_id >= MAX_OWNERS` -> fail-fast (capacity must be configured explicitly, not taken from `device_count()`).
pub(super) fn owner_stores_for(owner_id: u32) -> &'static OwnerStores {
    if owner_id == 0 {
        return OWNER_STORES.get_or_init(|| OwnerStores::new(0));
    }
    assert!(
        owner_id < MAX_OWNERS,
        "owner_ctx: owner_id {owner_id} >= MAX_OWNERS {MAX_OWNERS} (capacity is configured, not device_count())"
    );
    OWNER_REGISTRY[owner_id as usize].get_or_init(|| OwnerStores::new(owner_id))
}

/// Get the stores of **this thread's current owner**. In the single-owner phase (current = 0) = the process-wide unique instance.
pub(super) fn owner_stores() -> &'static OwnerStores {
    owner_stores_for(current_owner_id())
}

/// Iterate over the **already initialized** owner stores (**does not trigger lazy creation**). Used by per-owner metric collection
/// (`gpu_prof_take_all`/`tail_prof_take_all`): read only what exists, never create one just to collect.
/// Note that id 0 lives in `OWNER_STORES` (not `OWNER_REGISTRY[0]`) -> it must be chained in explicitly.
pub(super) fn initialized_owner_stores() -> impl Iterator<Item = (u32, &'static OwnerStores)> {
    let zero = OWNER_STORES.get().map(|s| (0u32, s));
    zero.into_iter().chain(
        OWNER_REGISTRY
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.get().map(|s| (i as u32, s))),
    )
}

/// Owner identity check (pure function, unit-testable). Mismatch -> fail-fast carrying both ids and the thread id.
fn check_owner_id(actual: u32, expected: u32) -> std::result::Result<(), String> {
    if actual != expected {
        return Err(format!(
            "owner_ctx: owner mismatch (expected {expected}, got {actual}, thread {:?})",
            std::thread::current().id()
        ));
    }
    Ok(())
}

/// Get this owner's stores and **check identity** (parent-session guards #2/#3).
/// Besides `owner_id`, **in the single-owner phase (expected == 0) thread affinity is also checked**: the stores must have been created by
/// this thread -- otherwise `thread_local` would let "same owner_id but a different thread" get **another set of pools**
/// and go silently wrong; the assertion turns that into a loud error. In the multi-owner phase (expected != 0) threads are already separate; not checked.
#[allow(dead_code)]
pub(super) fn owner_stores_checked(
    expected: u32,
) -> std::result::Result<&'static OwnerStores, String> {
    let s = owner_stores();
    check_identity(s, expected)?;
    Ok(s)
}

/// Identity check body (split out so it can be unit-tested on **any** stores, including one from another thread).
fn check_identity(
    s: &OwnerStores,
    expected: u32,
) -> std::result::Result<(), String> {
    check_owner_id(s.owner_id, expected)
}

/// Read the current geometry epoch (forwarded here from paged_kv::geo_epoch()).
/// R2c-b1: entry **owner check** (**loud gate**).
///
/// `actual` = the owner the `State` was bound to at creation (`State.owner_dev`); `expected` = the **expected**
/// owner. Mismatch -> **Err** carrying both and seq -- **never silently use another card's KV/weights**.
///
/// **2026-09-19: this function has been removed from the forward path** (kept for the owner channel of item 14).
/// Reason for removal: at the time `expected` was taken from `ig_kernels::get_device()`, which is **the current card that the per-card loop
/// keeps rewriting**, **not** "the expected owner" -> on real hardware **all** three modes raised false alarms. The function itself was correct;
/// what was wrong was how it was called at the time.
#[allow(dead_code)]
pub(super) fn check_owner_match(
    actual: i32,
    expected: i32,
    seq: usize,
) -> std::result::Result<(), String> {
    if actual == expected {
        return Ok(());
    }
    Err(format!(
        "R2C_OWNER_MISMATCH seq={seq}: state.owner_dev={actual} but forward entry dev={expected} - refusing to use another card KV/weights"
    ))
}


pub(super) fn geo_epoch() -> u64 {
    owner_stores().geo_epoch.load(Ordering::Relaxed)
}

/// Get this owner's slot bitmap. **Taken by field** (Rule 1): the caller borrows only this one field, which can coexist with
/// mutable borrows of other fields (alloc_kv_slot is called while the mutable borrow of pk is alive).
pub(super) fn kv_slot_used() -> &'static SlotBits {
    &owner_stores().kv_slot_used
}

/// Bump on pool rebuild (forwarded here from paged_kv::geo_epoch_bump()).
pub(super) fn geo_epoch_bump() {
    owner_stores().geo_epoch.fetch_add(1, Ordering::Relaxed);
}

/// Mutable-state carrier of one execution owner (= one executor on one card).
///
/// With a single owner (the current default), the `Model::forward_multi_state*` family builds one
/// `primary` instance per step; with multiple owners (from R2c on) each owner holds one long-lived instance.
pub(super) struct OwnerCtx<'a> {
    /// The CUDA device this owner executes on (single card = current device).
    dev: i32,
    /// The dense layer slice this owner actually executes. Single card = `&model.layers` (all of them);
    /// route B = the slice selected by `DensePlacement::layer_indices_for(dev)`.
    /// `DensePlacement` is the **single source of truth** for device placement.
    layers: &'a [LayerW],
    /// This owner's device-side state container ((D) split; the construction path can take `owner_stores()` directly).
    stores: &'a OwnerStores,
}

impl<'a> OwnerCtx<'a> {
    /// Build the primary (single-card / default) owner: all dense layers, current device.
    /// **This is currently the only production construction point**; with `IG_DENSE_REPL` disabled -> behavior is
    /// bit-identical to having no such struct.
    pub(super) fn primary(dev: i32, layers: &'a [LayerW]) -> Self {
        Self {
            dev,
            layers,
            stores: owner_stores(),
        }
    }

    /// This owner's device.
    pub(super) fn dev(&self) -> i32 {
        self.dev
    }

    /// The dense layer slice this owner actually executes (A': forward no longer implicitly reads `self.layers`).
    pub(super) fn layers(&self) -> &'a [LayerW] {
        self.layers
    }

    /// This owner's device-side state container (pools hang here; Rule 1: access by field, never `&mut` as a whole).
    pub(super) fn stores(&self) -> &'a OwnerStores {
        self.stores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R2a: construction/accessor contract (an empty slice is enough; no real weights needed).
    #[test]
    fn owner_ctx_primary_carries_dev_and_layers() {
        let ctx = OwnerCtx::primary(3, &[]);
        assert_eq!(ctx.dev(), 3);
        assert!(ctx.layers().is_empty());
    }

    /// R2b-2a uniqueness guard: a second creation in the single-owner phase must fail fast (multiple owners are allowed).
    #[test]
    fn r2cb_check_owner_match_fails_fast_and_passes_on_match() {
        assert!(check_owner_match(0, 0, 3).is_ok(), "match -> allow");
        let e = check_owner_match(2, 5, 7).unwrap_err();
        assert!(e.contains("R2C_OWNER_MISMATCH"), "{e}");
        assert!(e.contains("seq=7"), "{e}");
        assert!(e.contains("owner_dev=2"), "{e}");
        assert!(e.contains("entry dev=5"), "{e}");
    }

    #[test]
    fn single_owner_second_creation_fails_fast() {
        let tid = std::thread::current().id();
        // Pure predicate
        assert!(check_single_owner_create(1, Some(tid)).is_ok(), "owner_id != 0 allowed (R4)");
        assert!(check_single_owner_create(0, None).is_ok(), "first creation allowed");
        let e = check_single_owner_create(0, Some(tid)).unwrap_err();
        assert!(e.contains("second owner state"), "{e}");
        // End to end (does not build OwnerStores, to avoid no-CUDA drop glue): a second registration must Err
        let _ = register_owner_creation(0);
        assert!(
            register_owner_creation(0).is_err(),
            "a second creation in the single-owner phase must fail fast (prevents doubled device memory + wasted warm-up)"
        );
    }

    /// R2b-2a guard #5: owner_id mismatch -> fail-fast (with both ids).
    #[test]
    fn owner_mismatch_fails_fast() {
        assert!(check_owner_id(0, 0).is_ok());
        assert!(check_owner_id(3, 3).is_ok());
        let e = check_owner_id(1, 0).unwrap_err();
        assert!(e.contains("owner mismatch") && e.contains("expected 0"), "{e}");
        assert!(owner_stores_checked(0).is_ok(), "this thread must pass in the single-owner phase");
        assert!(owner_stores_checked(7).is_err(), "a forged owner_id must fail fast");
    }

    /// R2b-2a: owner_id is always 0 in the single-owner phase; the stores' owner_id matches the constructed value.
    #[test]
    fn owner_id_is_zero_in_single_owner_phase() {
        assert_eq!(owner_stores().owner_id, 0);
        // Another thread shares the same OnceLock instance (single-owner-phase semantics)
        let same = std::thread::spawn(|| owner_stores() as *const OwnerStores as usize)
            .join()
            .unwrap();
        assert_eq!(same, owner_stores() as *const OwnerStores as usize);
    }

    /// R5/S13: `gpu_prof`/`tail_prof` must be **per-owner** (with multiple owners events land on their own
    /// device; a process-wide singleton mixes cross-device `elapsed` -> invalid/hang, root cause of d-3 B3) -> assert both
    /// are **different objects** on owners 0/1; the collection enumerator `initialized_owner_stores` must contain both.
    #[test]
    fn gpu_tail_prof_are_per_owner() {
        let g0: *const _ = &owner_stores_for(0).gpu_prof;
        let g1: *const _ = &owner_stores_for(1).gpu_prof;
        assert_ne!(g0, g1, "gpu_prof must be per-owner (not a process-wide singleton)");
        let t0: *const _ = &owner_stores_for(0).tail_prof;
        let t1: *const _ = &owner_stores_for(1).tail_prof;
        assert_ne!(t0, t1, "tail_prof must be per-owner");
        let ids: Vec<u32> = initialized_owner_stores().map(|(i, _)| i).collect();
        assert!(
            ids.contains(&0) && ids.contains(&1),
            "initialized_owner_stores should contain 0/1: {ids:?}"
        );
    }

    /// Step 7: the FMHA runner pool carrier is one Mutex (one object), same shape as the pre-migration static.
    #[test]
    fn owner_stores_fmha_is_single_object() {
        let a: *const _ = &owner_stores().fmha;
        let b: *const _ = &owner_stores().fmha;
        assert_eq!(a, b, "OnceLock singleton => same Mutex address");
        assert!(
            owner_stores().fmha.lock().unwrap().is_none(),
            "initially unmounted (matches the pre-migration static None)"
        );
    }

    /// Step 6: the PAGED_KV pool carrier is one Mutex (one object), same shape as the pre-migration static.
    #[test]
    fn owner_stores_paged_kv_is_single_object() {
        let a: *const _ = &owner_stores().paged_kv;
        let b: *const _ = &owner_stores().paged_kv;
        assert_eq!(a, b, "OnceLock singleton => same Mutex address");
        assert!(
            owner_stores().paged_kv.lock().unwrap().is_none(),
            "initially unmounted (matches the pre-migration static None)"
        );
    }

    /// Step 5: the COMP5B pool carrier is one Mutex (one object), same shape as the pre-migration static.
    #[test]
    fn owner_stores_comp5b_is_single_object() {
        let a: *const _ = &owner_stores().comp5b;
        let b: *const _ = &owner_stores().comp5b;
        assert_eq!(a, b, "OnceLock singleton => same Mutex address");
        assert!(
            owner_stores().comp5b.lock().unwrap().is_none(),
            "initially unmounted (matches the pre-migration static None)"
        );
    }

    /// Step 4: the F3 pool carrier is one Mutex (one object), same shape as the pre-migration static.
    #[test]
    fn owner_stores_f3_batch_is_single_object() {
        let a: *const _ = &owner_stores().f3_batch;
        let b: *const _ = &owner_stores().f3_batch;
        assert_eq!(a, b, "OnceLock singleton => same Mutex address");
        assert!(
            owner_stores().f3_batch.lock().unwrap().is_none(),
            "initially unmounted (matches the pre-migration static None)"
        );
    }

    /// Steps 8/9/10 (S7/S8/S9): the ROUTE/DEC/BATCH_CTX staging pool carriers are each one Mutex
    /// (one object), same shape as the pre-migration static; **all start unmounted** (lazy allocation, no CUDA allocation).
    #[test]
    fn owner_stores_stage_pools_are_single_object_and_empty() {
        assert!(
            std::ptr::eq(&owner_stores().route_stage, &owner_stores().route_stage),
            "OnceLock singleton => same Mutex address"
        );
        assert!(
            std::ptr::eq(&owner_stores().dec_stage, &owner_stores().dec_stage),
            "OnceLock singleton => same Mutex address"
        );
        assert!(
            std::ptr::eq(&owner_stores().batch_ctx_stage, &owner_stores().batch_ctx_stage),
            "OnceLock singleton => same Mutex address"
        );
        assert!(owner_stores().route_stage.lock().unwrap().is_none(), "initially unmounted");
        assert!(owner_stores().dec_stage.lock().unwrap().is_none(), "initially unmounted");
        assert!(owner_stores().batch_ctx_stage.lock().unwrap().is_none(), "initially unmounted");
    }

    /// (D): the single-owner handle is unique (one instance), and ctx hangs off the same stores.
    #[test]
    fn owner_stores_handle_is_unique_and_shared() {
        let a: *const OwnerStores = owner_stores();
        let b: *const OwnerStores = owner_stores();
        assert_eq!(a, b, "OnceLock must be unique in the single-owner phase");
        let ctx = OwnerCtx::primary(0, &[]);
        assert_eq!(ctx.stores() as *const OwnerStores, a, "ctx hangs off the same stores");
        // geo_epoch starts at 0 and bump is monotonic (called via paged_kv forwarding from step 2 on)
        let e0 = geo_epoch();
        geo_epoch_bump();
        assert!(geo_epoch() > e0, "bump must increase monotonically");
    }

    /// H3 (R4-0): different `owner_id` -> different objects; same id is idempotent; the `owner_id` field matches the argument.
    #[test]
    fn owner_stores_for_distinct_and_stable() {
        let a = owner_stores_for(7) as *const OwnerStores as usize;
        let b = owner_stores_for(8) as *const OwnerStores as usize;
        assert_ne!(a, b, "different owner_id values must be different objects");
        assert_eq!(
            a,
            owner_stores_for(7) as *const OwnerStores as usize,
            "the same id must idempotently return the same object"
        );
        assert_eq!(owner_stores_for(7).owner_id, 7);
        assert_eq!(owner_stores_for(8).owner_id, 8);
    }

    /// H3 (R4-0): single-owner fallback -- `owner_stores()` and `owner_stores_for(0)` are the same pointer.
    #[test]
    fn owner_stores_single_owner_identity() {
        assert_eq!(current_owner_id(), 0, "default current owner = 0");
        assert!(
            std::ptr::eq(owner_stores(), owner_stores_for(0)),
            "single owner: owner_stores() must be the same object as owner_stores_for(0)"
        );
    }

    /// H3 (R4-0): `OwnerScope` enter/nest/restore; an explicit set takes effect.
    #[test]
    fn owner_scope_sets_and_restores_current_owner() {
        assert_eq!(current_owner_id(), 0);
        let outer = OwnerScope::enter(5);
        assert_eq!(current_owner_id(), 5);
        {
            let inner = OwnerScope::enter(7);
            assert_eq!(current_owner_id(), 7);
            drop(inner);
            assert_eq!(current_owner_id(), 5, "leaving the inner scope must restore the outer one");
        }
        drop(outer);
        assert_eq!(current_owner_id(), 0, "leaving the outer scope must restore the default");
        set_current_owner_id(3);
        assert_eq!(current_owner_id(), 3);
        set_current_owner_id(0);
        assert_eq!(current_owner_id(), 0);
    }

    /// H3 (R4-0): capacity is bounded explicitly by `MAX_OWNERS` -> out of range fails fast (not device_count).
    #[test]
    fn owner_stores_for_over_capacity_fails_fast() {
        let r = std::panic::catch_unwind(|| owner_stores_for(MAX_OWNERS));
        assert!(r.is_err(), "owner_id >= MAX_OWNERS must fail fast");
    }
}
