//! The libtorch caching allocator once the weights are packed: its cache goes back to the driver,
//! less a reserve for the tensors DeepEP allocates in every round (`native/capacity/torch_cache.h`).
//! The weight packs run ATen operators; without this their freed temporaries stay in the
//! allocator's cache for the life of the process, out of the KV pool's reach. SGLang empties the
//! same cache after its weights are loaded and packed.
use crate::r4_qualified_library::{Identity, Module};
use crate::serving_dsa::Library;
use crate::{Error, Result};
use glm53_kernels::host::{Stream, current_device_index, device_memory_info};
use std::ffi::c_void;

type Raw = *mut c_void;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("torch-cache: {value}"))
}

/// The libtorch allocator's segment size for large requests (c10 `kRoundLarge`).
const SEGMENT: i64 = 2 << 20;
/// DeepEP's tensors of one round per received row (DeepEP `csrc/elastic/buffer.hpp`): recv_x 6,144 B
/// (FP8), recv_sf 48 B, recv_topk_idx 64 B, recv_topk_weights 32 B and the source metadata 40 B.
const RECEIVE_BYTES_PER_ROW: i64 = 6_144 + 48 + 64 + 32 + 40;
/// One prefill chunk's rows on a rank, and the combine output of one of them (BF16).
const CHUNK: i64 = crate::serving_batch::MAX_STEP_ROWS as i64;
const COMBINE_BYTES_PER_ROW: i64 = 6_144 * 2;
/// The reserve's small-pool part. Tensors of 1 MiB or less come only from the allocator's 2 MiB
/// small segments: a round's take two, and an asynchronous combine keeps the round before it.
const SMALL: i64 = 4 * SEGMENT;
/// Full chunks on all eight ranks with every row routed to one of them. A round's received tensors
/// live until the next round has allocated its own, so two rounds of 32,768 rows and 4,096 combined
/// ones are live at once, in the allocator's segments, with a quarter for fragmentation.
/// Captured decode graphs do not draw on it: libtorch gives a capture a private pool, which all the
/// rank's graphs share (`glm53_verify_graph_begin`). The first capture takes 430 MiB from the driver
/// for it, two rounds of 34,816 expanded rows; more graphs add nothing. That and whatever else a
/// rank allocates after start-up comes out of the headroom in `cache_upper_bound`.
const LARGE: i64 = {
    let live = 2 * 8 * CHUNK * RECEIVE_BYTES_PER_ROW + CHUNK * COMBINE_BYTES_PER_ROW;
    (live + live / 4 + SEGMENT - 1) / SEGMENT * SEGMENT
};
const _: () = assert!(LARGE == 556 << 20 && SMALL == 8 << 20);

type Return = unsafe extern "C" fn(i32, Raw, i64, i64, *mut i64) -> i32;
type Stats = unsafe extern "C" fn(i32, *mut i64) -> i32;

pub(super) struct TorchCache {
    stats: Stats,
    rank: u8,
    _module: Module,
}
impl TorchCache {
    /// Returns the cache and takes the reserve on `stream`, which every earlier use of the cached
    /// blocks must have been waited for on.
    pub(super) fn open(leaf: &Library, stream: &Stream, rank: u8) -> Result<Self> {
        let module = Module::open(
            &leaf.directory,
            Identity { file: "libtorch_cache.so", bytes: leaf.bytes, fnv1a64: leaf.fnv1a64 },
        )?;
        let call = unsafe { std::mem::transmute::<Raw, Return>(module.symbol(b"glm53_torch_cache_return\0")?) };
        let stats = unsafe { std::mem::transmute::<Raw, Stats>(module.symbol(b"glm53_torch_cache_stats\0")?) };
        let free = || device_memory_info().map(|(free, _)| free).map_err(error);
        let before = free()?;
        let mut reserved = [0i64; 3];
        let status = unsafe { call(current_device_index(), stream.as_raw(), LARGE, SMALL, reserved.as_mut_ptr()) };
        if status != 0 {
            return Err(error(format!("returning the weight packs' cached memory failed with status {status}")));
        }
        eprintln!(
            "GLM53_TORCH_CACHE rank={rank} reserved_before={} reserved_empty={} reserve={} device_gain={}",
            reserved[0],
            reserved[1],
            reserved[2],
            free()? as i64 - before as i64
        );
        Ok(Self { stats, rank, _module: module })
    }
}
impl Drop for TorchCache {
    /// With the debug step profile on: what serving took of the reserve, or beyond it.
    fn drop(&mut self) {
        let mut held = [0i64; 4];
        if super::capacity::step_profile()
            && unsafe { (self.stats)(current_device_index(), held.as_mut_ptr()) } == 0
        {
            eprintln!(
                "GLM53_TORCH_CACHE_PEAK rank={} reserved={} allocated={}",
                self.rank, held[1], held[3]
            );
        }
    }
}
