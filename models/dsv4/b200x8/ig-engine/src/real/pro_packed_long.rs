//! Long-geometry instances of the eager attention pieces, beside the unchanged short ones.
//!
//! An owner with a long request resident (prompt plus `max_tokens` past
//! [`SHORT_MAX_CONTEXT`](crate::pro_geometry::SHORT_MAX_CONTEXT), up to 1,048,576 positions)
//! runs its eager steps on the long instance: the long FlashMLA bridge (decode, sparse prefill
//! and gather built with the long bounds of `pro_flashmla_v4_long.h`), the C128 index width of a
//! full-length request, the whole compressed arena (short region, then the long region) and
//! rotary tables that cover every long position. Owners without one keep the short instance:
//! the release bridge, today's widths and the short region of each arena, exactly as before.
//!
//! The eager decode path builds its SWA / C128 metadata on the host (`make_plan_with_mode`),
//! not with the resident metadata kernel (`pro_decode_metadata.cu`, the B32 graphs only), so
//! the long instance needs no metadata kernel: only the wider index rows and the larger arena.

use super::*;
use crate::pro_geometry::{LONG_C128_ENTRIES, LONG_MAX_CONTEXT};

/// Which instance of the attention pieces an owner's step binds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttentionGeometry {
    /// The official geometry: release bridge, short widths, the short region of each arena.
    #[default]
    Short,
    /// Requests past the short context, to 1,048,576 positions.
    Long,
}

/// Rows of one sparse prefill index row are padded to this (SGLang
/// `SPARSE_PREFILL_TOPK_ALIGNMENT`, `combined_topk_width`).
pub(super) const PREFILL_INDEX_ALIGNMENT: usize = 128;

/// C4 / C128 arena pages the long bridge accepts: the short region and the long region.
pub(crate) const LONG_EXTRA_PAGE_CAP: usize = 65_536;

/// The long C128 decode index width: every C128 row of a full-length request (8,192).
pub(crate) const LONG_C128_DECODE_WIDTH: usize = LONG_C128_ENTRIES.div_ceil(INDEX_ALIGNMENT) * INDEX_ALIGNMENT;

/// The widest long sparse prefill index row: C128 rows of a full-length request plus the SWA
/// window, padded (8,320).
pub(crate) const LONG_PREFILL_INDEX_WIDTH: usize = prefill_index_width(LONG_C128_ENTRIES);

/// Gathered BF16 rows of one long sparse prefill step the long bridge accepts: every row the
/// arena's C4 pages hold, 32 slots' SWA history rows and an 8,192-row query block.
pub(crate) const LONG_WORKSPACE_ROWS: usize =
    LONG_EXTRA_PAGE_CAP * (crate::pro_geometry::FULL_PAGE_TOKENS / 4) + MAX_PLANNER_SLOTS_PER_OWNER * (SWA_WINDOW - 1) + 8192;

// The long arena holds the short region and one full-length request; gathered rows stay inside
// the bridges' 32-bit row and index fields.
const _: () = assert!(crate::pro_geometry::SHORT_BOOK_PAGES + crate::pro_geometry::LONG_TABLE_PAGES <= LONG_EXTRA_PAGE_CAP);
const _: () = assert!(LONG_WORKSPACE_ROWS < i32::MAX as usize);

/// The switch of the long geometry's lighter sparse prefill: long BF16 prefill plans without the
/// paged decode metadata, one FlashMLA launch per layer over the whole varlen block, and the
/// operator's own output without its statistics. On unless `0`; `0` runs every long step as
/// before.
pub(crate) const LONG_ATTN_S2_SWITCH: &str = "IG_PRO_LONG_ATTN_S2";

/// Whether [`LONG_ATTN_S2_SWITCH`] is on: yes unless it is `0` (installed serving table first,
/// then the environment).
pub(crate) fn long_attn_s2() -> bool {
    long_attn_s2_from(crate::pro_host::settings::var(LONG_ATTN_S2_SWITCH).as_deref())
}

fn long_attn_s2_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Query rows one long sparse prefill launch may cover with [`long_attn_s2`]: a whole varlen block
/// of the long instance's workspace, up to the long prefill blocks' 8192 rows
/// (`kPrefillBlockRows` of the long bridge, compared at load; the 2048-row blocks of a deployment
/// without them stay within it).
pub(crate) const LONG_PREFILL_BLOCK_ROWS: usize = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;

/// The sparse prefill index width of a layer whose rows select `topk` compressed rows plus the
/// SWA window (C4: 1,024; C128: the step's longest C128 history; C0: none).
pub(super) const fn prefill_index_width(topk: usize) -> usize {
    (topk + SWA_WINDOW).div_ceil(PREFILL_INDEX_ALIGNMENT) * PREFILL_INDEX_ALIGNMENT
}

impl AttentionGeometry {
    /// FlashMLA's C128 decode index width (`DecodeLayout::extra_width`) for a page book of
    /// `max_context`: short, the book's C128 rows rounded to 64 (128 at 9,472, unchanged);
    /// long, every C128 row of a full-length request.
    pub fn c128_decode_width(self, max_context: usize) -> usize {
        match self {
            Self::Short => (max_context / 128).div_ceil(INDEX_ALIGNMENT) * INDEX_ALIGNMENT,
            Self::Long => LONG_C128_DECODE_WIDTH,
        }
    }

    /// The widest sparse prefill index row the instance's bridge accepts (short: C4 top-1024
    /// plus SWA; a short C128 row is at most 256).
    pub fn max_prefill_index_width(self) -> usize {
        match self {
            Self::Short => prefill_index_width(C4_WIDTH),
            Self::Long => LONG_PREFILL_INDEX_WIDTH.max(prefill_index_width(C4_WIDTH)),
        }
    }

    /// Positions the instance's rotary tables cover, for a short page book of `max_context`.
    pub fn rope_rows(self, max_context: usize) -> usize {
        match self {
            Self::Short => max_context,
            Self::Long => LONG_MAX_CONTEXT,
        }
    }
}

/// The compressed arena a layer allocates for `pool`: the page book's whole arena (the short
/// region, then the long region of `IG_PRO_LONG_POOL_PAGES`); the short instances keep
/// `pages.layout(pool)`. Without a long region the two are equal.
pub(super) fn arena_layout(pages: &PagedKv, pool: CachePool) -> PoolLayout {
    pages.arena_layout(pool)
}

/// The arena an instance binds: the short instance the short region (`short`), the long
/// instance the whole arena. Both share strides and base, and the short region is a prefix.
pub(super) fn region_layout(short: PoolLayout, arena: PoolLayout, geometry: AttentionGeometry) -> Result<PoolLayout> {
    if (PoolLayout { pages: arena.pages, ..short }) != arena || arena.pages < short.pages {
        return Err("Pro packed arena does not extend its short region".into());
    }
    if geometry == AttentionGeometry::Long && arena.pages as usize > LONG_EXTRA_PAGE_CAP {
        return Err("Pro packed long arena exceeds the long FlashMLA bridge".into());
    }
    Ok(match geometry {
        AttentionGeometry::Short => short,
        AttentionGeometry::Long => arena,
    })
}

/// The long instance of one rank: the long FlashMLA bridge and rotary tables that cover every
/// long position (the long frequency cache's prefix of [`LONG_MAX_CONTEXT`] rows).
pub(super) struct LongInstance {
    flash: FlashMlaV4Bridge,
    flash_path: std::path::PathBuf,
    /// The long bridge's approved digest, for the long BF16 prefill workspace (`long_flash_artifact`).
    flash_sha256: String,
    main_rope: DeviceBuf,
    compressed_rope: Rc<DeviceBuf>,
}

/// The long bridge's own bounds (`ds_pro_flashmla_v4_long_limits`), compared with ours at load.
/// The short (release) bridge has no such symbol, so it cannot load as the long one.
fn check_long_limits(path: &Path) -> Result<()> {
    type Limits = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32, *mut u32) -> c_int;
    let library = Library::open(path)?;
    let symbol = library.symbol(c"ds_pro_flashmla_v4_long_limits")
        .map_err(|_| "The long FlashMLA bridge does not export its long limits")?;
    let limits = unsafe { std::mem::transmute::<*mut c_void, Limits>(symbol.as_ptr()) };
    let mut found = [0u32; 4];
    let [pages, c128, prefill, rows] = &mut found;
    let status = unsafe { limits(pages, c128, prefill, rows) };
    if status != 0 || found.map(|value| value as usize) != expected_long_limits() {
        return Err(format!("Long FlashMLA bridge limits {found:?} differ from {:?}", expected_long_limits()).into());
    }
    Ok(())
}

/// The long bridge's bounds in `ds_pro_flashmla_v4_long_limits` order.
pub(super) const fn expected_long_limits() -> [usize; 4] {
    [LONG_EXTRA_PAGE_CAP, LONG_C128_DECODE_WIDTH, LONG_PREFILL_INDEX_WIDTH, LONG_WORKSPACE_ROWS]
}

impl ProPackedAttentionRank {
    /// Load this rank's long instance after the short one: the long FlashMLA bridge (it adopts
    /// the legacy operator the short bridge registered, so it must open second) and rotary
    /// tables of `rotary`, a frequency cache covering [`LONG_MAX_CONTEXT`] positions.
    pub fn load_long_geometry(&mut self, flash_bridge: ProPackedArtifact<'_>, rotary: &ProRotaryCache) -> Result<()> {
        self.owner.check()?;
        if self.long.is_some() {
            return Err("Pro packed long instance is already loaded".into());
        }
        flash_bridge.verify()?;
        let flash_path = flash_bridge.path.canonicalize()?;
        if flash_path == self.flash_path {
            return Err("Pro packed long instance needs the long FlashMLA bridge, not the short one".into());
        }
        check_long_limits(flash_bridge.path)?;
        let flash = FlashMlaV4Bridge::load(flash_bridge.path, &self.legacy_path)?;
        let rows = AttentionGeometry::Long.rope_rows(self.max_context);
        let main_rope = upload(&self.owner, rotary.prefix_bytes(0, rows)?)?;
        let compressed_rope = Rc::new(upload(&self.owner, rotary.prefix_bytes(4, rows)?)?);
        let flash_sha256 = flash_bridge.sha256.to_string();
        self.long = Some(LongInstance { flash, flash_path, flash_sha256, main_rope, compressed_rope });
        Ok(())
    }

    /// Load the long paged C4 index runtime (the `DS_PRO_C4_LONG` libraries) after the short one.
    pub fn load_long_c4_index(&mut self, artifacts: ProPackedC4IndexArtifacts<'_>) -> Result<()> {
        self.owner.check()?;
        if self.c4_index_long.is_some() || self.c4_index.is_none() {
            return Err("Pro packed long C4 index needs the short one first, once".into());
        }
        self.c4_index_long = Some(IndexRuntime::load_long(artifacts)?);
        Ok(())
    }

    /// The long paged C4 index runtime, when loaded.
    pub(super) fn c4_index_long(&self) -> Option<&IndexRuntime> {
        self.c4_index_long.as_ref()
    }

    /// Open the long nonpaged C4 indexer (`IG_PRO_LONG_NONPAGED_INDEXER`, on unless `0`) after the long
    /// paged C4 index runtime: long varlen prefill blocks then score through it on the device
    /// path; the paged long instance keeps every other score.
    pub fn load_long_c4_nonpaged(&mut self, artifacts: crate::ProC4NonpagedLongArtifacts<'_>) -> Result<()> {
        self.owner.check()?;
        if self.c4_nonpaged_long.is_some() || self.c4_index_long.is_none() {
            return Err("Pro long nonpaged C4 indexer needs the long C4 index runtime first, once".into());
        }
        self.c4_nonpaged_long = Some(crate::real::pro_c4_nonpaged_long::ProC4NonpagedLong::open(&self.owner, artifacts)?);
        Ok(())
    }

    /// The long nonpaged C4 indexer, when loaded.
    pub(super) fn c4_nonpaged_long(&self) -> Option<&crate::real::pro_c4_nonpaged_long::ProC4NonpagedLong> {
        self.c4_nonpaged_long.as_ref()
    }

    /// The loaded long FlashMLA bridge as an artifact (a long BF16 prefill workspace binds it).
    pub(in crate::real) fn long_flash_artifact(&self) -> Option<ProPackedArtifact<'_>> {
        self.long.as_ref().map(|long| ProPackedArtifact { path: &long.flash_path, sha256: &long.flash_sha256 })
    }

    /// Whether the long instance is loaded.
    pub fn long_geometry_loaded(&self) -> bool {
        self.long.is_some()
    }

    /// Select the instance this owner's next step binds (every layer of the step).
    pub fn set_step_geometry(&self, geometry: AttentionGeometry) -> Result<()> {
        if geometry == AttentionGeometry::Long && self.long.is_none() {
            return Err("Pro packed long step needs the loaded long instance".into());
        }
        self.geometry.set(geometry);
        Ok(())
    }

    pub fn step_geometry(&self) -> AttentionGeometry {
        self.geometry.get()
    }

    fn long_instance(&self) -> Result<&LongInstance> {
        self.long.as_ref().ok_or_else(|| "Pro packed long instance is not loaded".into())
    }

    /// The FlashMLA decode bridge of an instance.
    pub(in crate::real) fn flash_for(&self, geometry: AttentionGeometry) -> Result<&FlashMlaV4Bridge> {
        match geometry {
            AttentionGeometry::Short => Ok(&self.flash),
            AttentionGeometry::Long => Ok(&self.long_instance()?.flash),
        }
    }

    /// The rotary table a layer of `compression` writes its SWA rows with, and its rows.
    pub(in crate::real) fn rope_for(&self, compression: Compression, geometry: AttentionGeometry) -> Result<(&DeviceBuf, usize)> {
        let rows = geometry.rope_rows(self.max_context);
        Ok(match (geometry, compression) {
            (AttentionGeometry::Short, Compression::None) => (&self.main_rope, rows),
            (AttentionGeometry::Short, _) => (self.compressed_rope.as_ref(), rows),
            (AttentionGeometry::Long, Compression::None) => (&self.long_instance()?.main_rope, rows),
            (AttentionGeometry::Long, _) => (self.long_instance()?.compressed_rope.as_ref(), rows),
        })
    }

    /// The compressed rotary table of an instance (the C4 index writers of long owners).
    pub(in crate::real) fn compressed_rope_for(&self, geometry: AttentionGeometry) -> Result<&Rc<DeviceBuf>> {
        match geometry {
            AttentionGeometry::Short => Ok(&self.compressed_rope),
            AttentionGeometry::Long => Ok(&self.long_instance()?.compressed_rope),
        }
    }

    /// The geometry of a BF16 sparse prefill workspace bound to `bridge`: the short bridge
    /// serves short workspaces, the loaded long bridge long ones.
    pub(super) fn bridge_geometry(&self, bridge: &Path) -> Result<AttentionGeometry> {
        let bridge = bridge.canonicalize()?;
        if bridge == self.flash_path {
            Ok(AttentionGeometry::Short)
        } else if self.long.as_ref().is_some_and(|long| long.flash_path == bridge) {
            Ok(AttentionGeometry::Long)
        } else {
            Err("Pro BF16 prefill and paged decode must use the same bridge DSO".into())
        }
    }
}

impl DevicePool {
    /// The layout an instance binds and the bytes behind it.
    pub(super) fn region(&self, geometry: AttentionGeometry) -> Result<(PoolLayout, &DeviceBuf)> {
        let layout = region_layout(self.layout, self.arena, geometry)?;
        Ok((layout, if layout == self.layout { &self.bytes } else { &self.allocation }))
    }

    pub(super) fn region_mut(&mut self, geometry: AttentionGeometry) -> Result<(PoolLayout, &mut DeviceBuf)> {
        let layout = region_layout(self.layout, self.arena, geometry)?;
        Ok((layout, if layout == self.layout { &mut self.bytes } else { &mut self.allocation }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The long attention switch is on unless it is `0`.
    #[test]
    fn the_long_attention_switch_is_on_unless_zero() {
        assert!(long_attn_s2_from(None) && long_attn_s2_from(Some("1")));
        assert!(!long_attn_s2_from(Some("0")));
    }

    #[test]
    fn short_widths_are_todays_and_long_widths_cover_a_full_request() {
        let short = AttentionGeometry::Short;
        // Today's C128 decode widths: 64 at 8,192, 128 at 9,472 and 16,384.
        for (context, width) in [(128, 64), (8192, 64), (9472, 128), (16384, 128)] {
            assert_eq!(short.c128_decode_width(context), width);
            assert_eq!(short.c128_decode_width(context), (context / 128).div_ceil(64) * 64);
        }
        assert_eq!(short.max_prefill_index_width(), 1152);
        assert_eq!(short.rope_rows(9472), 9472);
        let long = AttentionGeometry::Long;
        assert_eq!(long.c128_decode_width(9472), 8192);
        assert_eq!(long.max_prefill_index_width(), 8320);
        assert_eq!(long.rope_rows(9472), 1 << 20);
        assert_eq!(AttentionGeometry::default(), short);
    }

    #[test]
    fn prefill_widths_match_today_and_grow_with_the_c128_history() {
        // Today's three widths: SWA only, C128 + SWA (any short context), C4 top-1024 + SWA.
        assert_eq!(prefill_index_width(0), 128);
        for context in [128, 8192, 9472, 16384] {
            assert_eq!(prefill_index_width((context / 128).max(1)), 256);
        }
        assert_eq!(prefill_index_width(C4_WIDTH), 1152);
        // Long C128 rows at 32K, 128K and 1M positions.
        assert_eq!(prefill_index_width(32768 / 128), 384);
        assert_eq!(prefill_index_width(131_072 / 128), 1152);
        assert_eq!(prefill_index_width((1 << 20) / 128), 8320);
        assert_eq!(LONG_PREFILL_INDEX_WIDTH, 8320);
        for positions in [9473, 32768, 131_072, (1 << 20) - 17, 1 << 20] {
            let width = prefill_index_width(positions / 128);
            assert!(width.is_multiple_of(128) && (128..=LONG_PREFILL_INDEX_WIDTH).contains(&width));
        }
    }

    #[test]
    fn long_limits_match_the_native_header() {
        let header = include_str!("../../../ig-kernels/cuda/pro_r1/pro_flashmla_v4_long.h");
        let value = |name: &str| -> usize {
            let line = header.lines().find(|line| line.contains(&format!("uint32_t {name} ="))).unwrap();
            let expression = line.split('=').nth(1).unwrap().trim().trim_end_matches(';');
            expression.split('+').map(|term| {
                term.split('*').map(|factor| match factor.trim() {
                    "kExtraPageCap" => LONG_EXTRA_PAGE_CAP,
                    literal => literal.parse::<usize>().unwrap(),
                }).product::<usize>()
            }).sum()
        };
        assert_eq!(
            [value("kExtraPageCap"), value("kC128Width"), value("kPrefillWidth"), value("kWorkspaceRows")],
            expected_long_limits()
        );
        assert_eq!(expected_long_limits(), [65_536, 8192, 8320, 4_206_560]);
        assert_eq!(value("kPrefillBlockRows"), LONG_PREFILL_BLOCK_ROWS);
        assert_eq!(LONG_PREFILL_BLOCK_ROWS, 8192);
        // The long workspace's gathered rows hold an 8192-row query block, so a whole long block
        // fits the bridge's KV row bound whatever its history.
        const _: () = assert!(LONG_WORKSPACE_ROWS >= LONG_EXTRA_PAGE_CAP * 64 + 32 * 127 + LONG_PREFILL_BLOCK_ROWS);
    }

    #[test]
    fn instances_bind_the_short_region_or_the_whole_arena() {
        let short = PoolLayout::new(1184, 2);
        assert_eq!(region_layout(short, short, AttentionGeometry::Short).unwrap(), short);
        assert_eq!(region_layout(short, short, AttentionGeometry::Long).unwrap(), short);
        let arena = PoolLayout::new(1184 + 4096, 2);
        assert_eq!(region_layout(short, arena, AttentionGeometry::Short).unwrap(), short);
        assert_eq!(region_layout(short, arena, AttentionGeometry::Long).unwrap(), arena);
        assert_eq!(short.allocation_bytes(), 1184 * 1728);
        assert_eq!(arena.offsets(1184 * 2).unwrap().data, short.allocation_bytes());
        // Another page geometry or a smaller arena is not an extension.
        assert!(region_layout(short, PoolLayout::new(1184 + 4096, 64), AttentionGeometry::Long).is_err());
        assert!(region_layout(short, PoolLayout::new(1000, 2), AttentionGeometry::Short).is_err());
        assert!(region_layout(short, PoolLayout::new(LONG_EXTRA_PAGE_CAP + 1, 2), AttentionGeometry::Long).is_err());
        assert!(region_layout(short, PoolLayout::new(LONG_EXTRA_PAGE_CAP, 2), AttentionGeometry::Long).is_ok());
    }
}
