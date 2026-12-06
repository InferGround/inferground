//! The model-facing contract: a model describes its cache pools and
//! geometry; the framework owns the tree, the tiers and the transfers.
//!
//! The data model follows SGLang v0.5.22 `mem_cache/pool_host/host_pool_decl.py`
//! (`HostPoolDecl`, `HostPoolStorageInfo`) and `hicache_storage.py`
//! (`SidecarPoolSpec`, `PoolHitPolicy`): a model declares one primary pool per
//! tree component plus any number of sidecar pools that reuse an anchor pool's
//! page ids. Models never implement tree logic; the tree components (`Full`,
//! `Swa`) are framework code ported from `sglang-radix-tree`.

use crate::radix::components::ComponentType;
pub use crate::radix::unified_tree_core::{PoolHitPolicy, PoolName};

/// A tree component the model enables. Each one owns a primary pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeComponent {
    /// Full-attention KV: one entry per cached token, matched and evicted by
    /// the radix tree. Every model has exactly one.
    Full,
    /// Sliding-window KV. A match only counts when the whole window ending at
    /// the match boundary is resident (upstream `SwaComponent` validator);
    /// evicting inside the window leaves a tombstone.
    Swa {
        window_tokens: u32,
        /// The window lives in a per-request ring instead of tree-managed
        /// pages (upstream `swa_req_ring`): the validator accepts every node and
        /// the backend re-prefills `reprefill_tail_tokens` to rebuild the ring.
        request_ring: bool,
    },
    /// One state snapshot per tree node, stored at the node's end (the
    /// framework's single-slot state component, ported from upstream's
    /// `MambaComponent`). A match stops at the deepest node that holds a
    /// snapshot; a split leaves the snapshot at the end of the original
    /// node; the L3 key is the node's last page hash (`TrailingPages`).
    /// For state that is far larger than one page of KV, where a per-page
    /// sidecar would store a copy every page.
    State {
        /// Bytes of one snapshot across all layers.
        slot_bytes: u64,
    },
}

impl TreeComponent {
    /// The ported tree core's component that implements this one.
    // Consumed by the cache orchestration layer when it builds the tree.
    #[allow(dead_code)]
    pub(crate) fn radix_component(&self) -> ComponentType {
        match self {
            TreeComponent::Full => ComponentType::Full,
            TreeComponent::Swa { .. } => ComponentType::Swa,
            TreeComponent::State { .. } => ComponentType::Mamba,
        }
    }
}

/// Which primary pool a sidecar follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Anchor {
    Full,
    Swa,
}

/// Physical layout of one pool on one rank. All sizes are per layer.
///
/// `rows_per_page` is the number of physical rows one tree page maps to; it
/// differs from `page_tokens` for compressed pools (for example one row per
/// four tokens). Transfers move whole rows. For a `State` primary, the layout
/// describes one snapshot slot (`rows_per_page = 1`).
///
/// `layers = 0` declares a logical anchor (upstream `LogicalHostPool`): the
/// pool owns the page-id space that sidecars ride but holds no bytes; the
/// framework moves and stores nothing for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolLayout {
    /// Layers on this rank that own a buffer for this pool.
    pub layers: u32,
    /// Physical rows per tree page.
    pub rows_per_page: u32,
    /// Bytes of one row in one layer (K and V together when `split_kv`).
    pub row_bytes: u32,
    /// K and V live in two buffers per layer (MHA); false for MLA-style
    /// single buffers and for non-attention state.
    pub split_kv: bool,
}

impl PoolLayout {
    /// Bytes one tree page occupies across all layers of this pool.
    pub fn bytes_per_page(&self) -> u64 {
        u64::from(self.layers) * u64::from(self.rows_per_page) * u64::from(self.row_bytes)
    }
}

/// Role of a pool in the tree (`HostPoolDecl.indices_from_pool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolRole {
    /// The pool that backs a tree component; its page ids are the tree's values.
    Primary(TreeComponent),
    /// Not on the tree: it borrows `anchor`'s page ids, is transferred and
    /// freed together with it, and gates storage hits by `hit`.
    Sidecar(SidecarSpec),
}

/// `SidecarSpec` (SGLang `SidecarPoolSpec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SidecarSpec {
    pub anchor: Anchor,
    /// `AllPages`: every page of the hit must exist (KV-like pools).
    /// `TrailingPages`: only the pages under the trailing window must exist
    /// (window or recurrent state pools).
    pub hit: PoolHitPolicy,
}

/// One pool the model asks the cache to keep (SGLang `HostPoolDecl`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolDecl {
    /// Stable identifier; sidecars use `PoolName::Sidecar(id)`.
    pub name: PoolName,
    /// Short label for metrics, logs and L3 file names (`[a-z0-9_]+`).
    pub label: &'static str,
    pub role: PoolRole,
    pub layout: PoolLayout,
}

/// Device addresses of one pool on one rank, consumed by the transfer kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePoolView {
    pub name: PoolName,
    /// Per owned layer: the K (or single) buffer base and, for `split_kv`
    /// pools, the V buffer base. Device virtual addresses.
    pub layer_bases: Vec<(u64, Option<u64>)>,
    /// Distance in bytes between consecutive rows of one layer buffer.
    pub row_stride_bytes: u64,
    /// Rows the device buffer holds per layer.
    pub num_rows: u64,
}

/// How tree keys are formed from token ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyKind {
    /// One atom per token.
    Token,
    /// One atom per (token, next token) pair, used when speculative decoding
    /// is on (upstream `is_eagle` bigram keys); hashes cover both ids.
    Bigram,
}

/// Implemented once per model; describes geometry and state only.
pub trait ModelCacheSpec: Send + Sync + 'static {
    /// Tokens per tree page (the radix page size).
    fn page_tokens(&self) -> u32;

    /// Every pool the cache keeps, primaries first. Exactly one
    /// `Primary(Full)`; at most one `Primary(Swa { .. })` and at most one
    /// `Primary(State { .. })`.
    fn pools(&self) -> Vec<PoolDecl>;

    /// Tree key form (bigram when speculative decoding is enabled).
    fn key_kind(&self) -> KeyKind;

    /// Tokens before a hit's end the backend recomputes after loading the hit
    /// (per-request ring rebuild). 0 when nothing is recomputed.
    fn reprefill_tail_tokens(&self) -> u32;

    /// Device addresses of every pool on `rank`, in `pools()` order.
    fn device_pools(&self, rank: u16) -> Vec<DevicePoolView>;

    /// Written into every L3 file name; must change whenever the model, the KV
    /// dtype or the on-device layout changes, so stale files never match.
    /// Form: `<model>-<kv dtype>-<layout version>`, `[a-z0-9._-]+`.
    fn storage_format_tag(&self) -> &str;

    /// Host-tier pages for each primary pool, given the host byte budget and
    /// the device page count of each primary (`device_pages`). Sidecars use
    /// their anchor's pages. The default is `default_host_pages`.
    fn host_pages(&self, host_bytes: u64, device_pages: &[(PoolName, usize)]) -> Vec<(PoolName, usize)> {
        default_host_pages(&self.pools(), host_bytes, device_pages)
    }

    /// Tree components derived from `pools()`.
    fn tree_components(&self) -> Vec<TreeComponent> {
        self.pools()
            .iter()
            .filter_map(|p| match p.role {
                PoolRole::Primary(c) => Some(c),
                PoolRole::Sidecar(_) => None,
            })
            .collect()
    }

    /// Sidecars derived from `pools()`.
    fn sidecars(&self) -> Vec<(PoolName, SidecarSpec)> {
        self.pools()
            .iter()
            .filter_map(|p| match p.role {
                PoolRole::Sidecar(s) => Some((p.name, s)),
                PoolRole::Primary(_) => None,
            })
            .collect()
    }
}

/// Upstream's DeepSeek-V4 sizing generalized (`_deepseek_v4_num_host_pages`):
/// every primary keeps the same host-to-device page ratio `r`, here derived
/// from the byte budget instead of `--hicache-ratio`:
///
/// ```text
/// r = host_bytes / sum_p(device_pages[p] * page_bytes(p))
/// host_pages[p] = floor(device_pages[p] * r)
/// ```
///
/// where `page_bytes(p)` counts primary `p` and every sidecar anchored on it.
/// Primaries missing from `device_pages`, and a zero-cost layout, get 0 pages.
pub fn default_host_pages(
    pools: &[PoolDecl],
    host_bytes: u64,
    device_pages: &[(PoolName, usize)],
) -> Vec<(PoolName, usize)> {
    let anchor_of = |c: TreeComponent| match c {
        TreeComponent::Full => Some(Anchor::Full),
        TreeComponent::Swa { .. } => Some(Anchor::Swa),
        TreeComponent::State { .. } => None,
    };
    let primaries: Vec<(PoolName, u64, usize)> = pools
        .iter()
        .filter_map(|p| match p.role {
            PoolRole::Primary(c) => {
                let riders: u64 = pools
                    .iter()
                    .filter(|q| matches!(q.role, PoolRole::Sidecar(s) if Some(s.anchor) == anchor_of(c)))
                    .map(|q| q.layout.bytes_per_page())
                    .sum();
                let device = device_pages
                    .iter()
                    .find(|(n, _)| *n == p.name)
                    .map_or(0, |(_, d)| *d);
                Some((p.name, p.layout.bytes_per_page() + riders, device))
            }
            PoolRole::Sidecar(_) => None,
        })
        .collect();
    let device_bytes: u128 = primaries
        .iter()
        .map(|&(_, bytes, device)| u128::from(bytes) * device as u128)
        .sum();
    primaries
        .into_iter()
        .map(|(name, _, device)| {
            let pages = (device as u128 * u128::from(host_bytes))
                .checked_div(device_bytes)
                .map_or(0, |p| p as usize);
            (name, pages)
        })
        .collect()
}

/// Opaque handle to the lock a match holds on its tree path. Released through
/// the cache when the request finishes or aborts; never dereferenced outside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LockId(pub u64);

/// Admission result. Lengths are in tokens, page-aligned, cumulative
/// by tier (`device_len <= device_len + host_len <= total_len()`), and capped
/// at `input_len - 1` so the last prompt token is always recomputed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixHit {
    /// Prefix already resident in device pages.
    pub device_len: u32,
    /// Further prefix resident in host memory; loaded back before extend.
    pub host_len: u32,
    /// Further prefix found in storage (L3); prefetched into host, then loaded
    /// back. May shrink if the prefetch times out.
    pub storage_len: u32,
    /// Lock on the matched path; `None` when nothing matched.
    pub lock: Option<LockId>,
}

impl PrefixHit {
    /// No cache hit (also the value before the cache is wired).
    pub const NONE: PrefixHit = PrefixHit {
        device_len: 0,
        host_len: 0,
        storage_len: 0,
        lock: None,
    };

    /// Tokens the backend does not recompute (before `reprefill_tail_tokens`).
    pub fn total_len(&self) -> u32 {
        self.device_len + self.host_len + self.storage_len
    }
}

impl Default for PrefixHit {
    fn default() -> Self {
        PrefixHit::NONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_map_onto_the_tree_core() {
        assert_eq!(TreeComponent::Full.radix_component(), ComponentType::Full);
        let swa = TreeComponent::Swa {
            window_tokens: 128,
            request_ring: false,
        };
        assert_eq!(swa.radix_component(), ComponentType::Swa);
        let state = TreeComponent::State {
            slot_bytes: 1_415_040,
        };
        assert_eq!(state.radix_component(), ComponentType::Mamba);
    }

    fn layout(layers: u32, row_bytes: u32) -> PoolLayout {
        PoolLayout {
            layers,
            rows_per_page: 1,
            row_bytes,
            split_kv: false,
        }
    }

    fn decl(name: PoolName, role: PoolRole, layout: PoolLayout) -> PoolDecl {
        PoolDecl {
            name,
            label: "x",
            role,
            layout,
        }
    }

    #[test]
    fn default_host_pages_keeps_one_ratio_and_counts_riders() {
        let swa = TreeComponent::Swa {
            window_tokens: 128,
            request_ring: false,
        };
        let rides = |anchor| {
            PoolRole::Sidecar(SidecarSpec {
                anchor,
                hit: PoolHitPolicy::AllPages,
            })
        };
        let pools = vec![
            // Logical Full anchor: its bytes live in the sidecars.
            decl(PoolName::Kv, PoolRole::Primary(TreeComponent::Full), layout(0, 0)),
            decl(PoolName::Swa, PoolRole::Primary(swa), layout(1, 100)),
            decl(PoolName::Sidecar(0), rides(Anchor::Full), layout(1, 300)),
            decl(PoolName::Sidecar(1), rides(Anchor::Full), layout(1, 100)),
            decl(PoolName::Sidecar(2), rides(Anchor::Swa), layout(1, 100)),
        ];
        // Device bytes: Full 10 pages * 400 + Swa 5 pages * 200 = 5000.
        let device = [(PoolName::Kv, 10), (PoolName::Swa, 5)];
        let got = default_host_pages(&pools, 10_000, &device);
        assert_eq!(got, vec![(PoolName::Kv, 20), (PoolName::Swa, 10)]);
        // The budget is respected.
        let used: u64 = got
            .iter()
            .map(|(n, p)| *p as u64 * if *n == PoolName::Kv { 400 } else { 200 })
            .sum();
        assert!(used <= 10_000);
        // No device pages, or nothing that costs bytes: zero host pages.
        assert_eq!(
            default_host_pages(&pools, 10_000, &[]),
            vec![(PoolName::Kv, 0), (PoolName::Swa, 0)]
        );
    }

    #[test]
    fn logical_anchor_costs_no_bytes() {
        let anchor = PoolLayout {
            layers: 0,
            rows_per_page: 256,
            row_bytes: 0,
            split_kv: false,
        };
        assert_eq!(anchor.bytes_per_page(), 0);
    }
}
