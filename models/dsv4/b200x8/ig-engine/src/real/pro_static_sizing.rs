//! Static device allocations of the native Pro engine and the context they are sized for.
//!
//! Four load-time or per-slot allocations grow with the context: the compressor template state,
//! the template slot's legacy SWA / dense caches, the per-slot BF16 C4 index keys and the BF16
//! sparse prefill workspaces. They are sized for the short geometry: an engine configured for a
//! longer context (up to the long geometry's 1,048,576 positions) allocates exactly what an
//! engine configured for [`SHORT_MAX_CONTEXT`] allocates, byte for byte. Long requests never
//! use them: their compressor state is the paged raw layout (context independent), their C4
//! keys are the paged FP8 index cache, and the BF16 gather workspace of a long prefill step is
//! sized from that step's history (`ProPackedBf16Prefill::reserve_long_gather`).

use crate::pro_geometry::SHORT_MAX_CONTEXT;

/// The context the static allocations of an engine configured for `max_context` positions are
/// sized for: the configured context, up to the short geometry's.
pub const fn static_context(max_context: usize) -> usize {
    if max_context < SHORT_MAX_CONTEXT { max_context } else { SHORT_MAX_CONTEXT }
}

/// Rows of a compressor's direct (position-indexed) eager state for a compressor whose
/// positions reach `capacity`: the template's load-time state and a legacy slot's state.
pub(crate) const fn compressor_direct_rows(capacity: usize) -> usize {
    static_context(capacity)
}

/// Rows of the template slot's legacy caches on a block of compression `ratio`: the SWA cache
/// (one row per position) and the dense compressed cache.
pub(crate) const fn legacy_cache_rows(max_context: usize, ratio: usize) -> (usize, usize) {
    let rows = static_context(max_context);
    let dense = if ratio == 0 {
        1
    } else if rows / ratio == 0 {
        1
    } else {
        rows / ratio
    };
    (rows, dense)
}

/// Rows of a slot's BF16 C4 index keys (one per C4 window, padded to 128 rows).
pub(crate) const fn index_key_rows(max_context: usize) -> usize {
    let windows = static_context(max_context) / 4;
    let tiles = windows.div_ceil(128);
    (if tiles == 0 { 1 } else { tiles }) * 128
}

/// Bytes per row of the legacy SWA / dense caches (512 BF16 values).
const LEGACY_ROW_BYTES: usize = 512 * 2;
/// Bytes per row of the BF16 C4 index keys (128 BF16 values).
const INDEX_KEY_ROW_BYTES: usize = 128 * 2;

/// Device bytes of the context-proportional static allocations of one rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticAllocationBytes {
    /// Compressor template state (KV and score, F32) and block tables of every compressor:
    /// allocated at load, freed when the paged compressor state takes over.
    pub compressor_template: usize,
    /// The template slot's legacy SWA and dense caches on every block (never freed).
    pub template_legacy_caches: usize,
    /// The BF16 C4 index keys of every slot (template included) on every C4 layer.
    pub c4_index_keys: usize,
    /// The resident BF16 sparse prefill workspaces (M8192 full prefill and variable rows).
    pub bf16_prefill_workspaces: usize,
}

impl StaticAllocationBytes {
    /// The allocations of an engine configured for `max_context` positions with blocks of
    /// `compress_ratios` (the checkpoint's 62 ratios: 61 main layers and NextN), `slots` slots
    /// per owner and BF16 prefill workspaces of `prefill_rows` query rows each (the M8192 full
    /// prefill's 8192 and the variable prefill's rows).
    pub fn for_config(
        max_context: usize, compress_ratios: &[usize], slots: usize, prefill_rows: &[usize],
    ) -> super::Result<Self> {
        let compressors = compress_ratios.iter().flat_map(|&ratio| match ratio {
            0 => Vec::new(),
            4 => vec![(512, 4), (128, 4)],
            ratio => vec![(512, ratio)],
        });
        let mut compressor_template = 0;
        for (dim, ratio) in compressors {
            compressor_template += super::ProCompressor::template_state_bytes(dim, ratio, max_context)?;
        }
        let template_legacy_caches = compress_ratios.iter().map(|&ratio| {
            let (swa, dense) = legacy_cache_rows(max_context, ratio);
            (swa + dense) * LEGACY_ROW_BYTES
        }).sum();
        let c4_layers = compress_ratios.iter().filter(|&&ratio| ratio == 4).count();
        let c4_index_keys = slots * c4_layers * index_key_rows(max_context) * INDEX_KEY_ROW_BYTES;
        let mut bf16_prefill_workspaces = 0;
        for &rows in prefill_rows {
            bf16_prefill_workspaces += super::ProPackedBf16Prefill::static_workspace_bytes(slots, max_context, rows)?;
        }
        Ok(Self { compressor_template, template_legacy_caches, c4_index_keys, bf16_prefill_workspaces })
    }

    pub fn total(&self) -> usize {
        self.compressor_template + self.template_legacy_caches + self.c4_index_keys + self.bf16_prefill_workspaces
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_geometry::LONG_MAX_CONTEXT;

    /// The checkpoint's compression ratios: 61 main layers (C128 at 0, 1, 3, ...; C4 at 2, 4,
    /// ..., 60) and the NextN block (0).
    fn pro_ratios() -> Vec<usize> {
        let mut ratios: Vec<usize> = (0..61).map(|layer| if layer >= 2 && layer % 2 == 0 { 4 } else { 128 }).collect();
        ratios.push(0);
        ratios
    }

    #[test]
    fn static_context_caps_at_the_short_geometry() {
        assert_eq!(static_context(128), 128);
        assert_eq!(static_context(8192), 8192);
        assert_eq!(static_context(SHORT_MAX_CONTEXT), SHORT_MAX_CONTEXT);
        assert_eq!(static_context(16384), SHORT_MAX_CONTEXT);
        assert_eq!(static_context(LONG_MAX_CONTEXT), SHORT_MAX_CONTEXT);
        assert_eq!(compressor_direct_rows(LONG_MAX_CONTEXT), 9472);
        assert_eq!(legacy_cache_rows(LONG_MAX_CONTEXT, 4), (9472, 2368));
        assert_eq!(legacy_cache_rows(LONG_MAX_CONTEXT, 128), (9472, 74));
        assert_eq!(legacy_cache_rows(LONG_MAX_CONTEXT, 0), (9472, 1));
        assert_eq!(legacy_cache_rows(256, 128), (256, 2));
        assert_eq!(index_key_rows(LONG_MAX_CONTEXT), 2432);
        assert_eq!(index_key_rows(128), 128);
        assert_eq!(index_key_rows(8192), 2048);
    }

    /// Today's 9472-context allocations (the official configuration), and the same bytes for an
    /// engine configured for the long geometry's 1,048,576 positions.
    #[test]
    fn a_long_configuration_allocates_the_short_bytes() {
        let ratios = pro_ratios();
        assert_eq!((ratios.len(), ratios.iter().filter(|&&r| r == 4).count(), ratios.iter().filter(|&&r| r == 128).count()),
                   (62, 30, 31));
        // The release workers' two workspaces: the M8192 full prefill and the 2048-row varlen block.
        let workspaces = [crate::pro_schedule::FULL_PREFILL_PROMPT, crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS];
        assert_eq!(workspaces, [8192, 2048]);
        let short = StaticAllocationBytes::for_config(SHORT_MAX_CONTEXT, &ratios, 32, &workspaces).unwrap();
        // Compressor state: 30 C4 layers x (2 x 1024 + 2 x 256 F32 columns) + 31 C128 layers x 2 x 512
        // columns = 434,176 B per position, plus each compressor's 74-entry block table.
        assert_eq!(short.compressor_template, 434_176 * 9472 + 91 * 74 * 4);
        // Legacy caches: 62 SWA rows of 1 KiB per position, C4 / C128 dense rows (71,416 B per
        // position) and the NextN block's one dense row.
        assert_eq!(short.template_legacy_caches, 71_416 * 9472 + 1024);
        // BF16 index keys: 32 slots x 30 C4 layers x 2432 rows x 256 B.
        assert_eq!(short.c4_index_keys, 32 * 30 * 2432 * 256);
        // Two workspaces: KV staging ((SWA + 32 x 2368 C4 rows) x 1 KiB), ids, indices, lengths, output, status.
        let m8192 = (8319 + 75_776) * 1024 + (8319 + 75_776) * 4 + 8192 * 1152 * 4 + 8192 * 4 + 8192 * 128 * 1024 + 4;
        let rows2048 = (32 * 127 + 2048 + 75_776) * 1024 + (32 * 127 + 2048 + 75_776) * 4 + 2048 * 1152 * 4 + 2048 * 4
            + 2048 * 128 * 1024 + 4;
        assert_eq!(short.bf16_prefill_workspaces, m8192 + rows2048);
        assert_eq!(short.total(), 4_112_542_008 + 676_453_376 + 597_688_320 + m8192 + rows2048);
        for context in [16384, 131_072, LONG_MAX_CONTEXT] {
            assert_eq!(StaticAllocationBytes::for_config(context, &ratios, 32, &workspaces).unwrap(), short, "{context}");
        }
        // Below the short context the allocations still follow the configured context.
        let small = StaticAllocationBytes::for_config(8192, &ratios, 32, &workspaces).unwrap();
        assert_eq!(small.compressor_template, 434_176 * 8192 + 91 * 64 * 4);
        assert_eq!(small.c4_index_keys, 32 * 30 * 2048 * 256);
    }

    /// Long prefill blocks: the long instance's workspace takes 8192 query rows of varlen blocks
    /// (sized as the 2048-row one is: SWA rows of the active slots plus the query rows, the
    /// short context's C4 rows, indices, lengths and output per query row) instead of 2048, for
    /// any configured context; the short instance's workspace and the M8192 one are unchanged.
    #[test]
    fn the_long_block_workspace_grows_by_its_query_rows_only() {
        let rows2048 = super::super::ProPackedBf16Prefill::static_workspace_bytes(32, SHORT_MAX_CONTEXT, 2048).unwrap();
        let long = super::super::ProPackedBf16Prefill::static_long_block_workspace_bytes(32, SHORT_MAX_CONTEXT).unwrap();
        let expected = |query: usize| (32 * 127 + query + 75_776) * 1024 + (32 * 127 + query + 75_776) * 4
            + query * 1152 * 4 + query * 4 + query * 128 * 1024 + 4;
        assert_eq!(rows2048, expected(2048));
        assert_eq!(long, expected(8192));
        // About 0.78 GiB more, nearly all of it the 6144 more output rows (128 KiB each).
        assert_eq!(long - rows2048, 839_958_528);
        assert_eq!(6144 * 128 * 1024, 805_306_368);
        for context in [131_072, LONG_MAX_CONTEXT] {
            assert_eq!(super::super::ProPackedBf16Prefill::static_long_block_workspace_bytes(32, context).unwrap(), long);
        }
    }
}
