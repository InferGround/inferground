//! Shared DSpark / DSV4 chunk-width constants and knobs.
//!
//! These three symbols used to live in the deleted qwen35 carrier
//! (`real/qwen35.rs`, task #17a). DSV4 is the only model left, so they
//! moved here: `RING_CAP` and `dspark_conf_threshold` are read by the
//! DSV4 DSpark capture/step path (`real/dsv4.rs`), and `chunk_max` sizes
//! the generic `State` scratch plus the prefill chunk in `lib.rs`.
//!
//! Keep the values and the `IG_*` env semantics byte-for-byte identical
//! to the old definitions — the default (no `IG_PREFILL_CHUNK` /
//! `IG_DSPARK_CONF`) path must not move.

/// Prefill chunk width (IG_PREFILL_CHUNK, default 512, clamped to
/// [T_MAX, 2048]). Bigger chunks amortize the per-chunk fixed costs -
/// TP hop latency, kernel launches, bank barriers - over more tokens.
/// Measured on the 7.4k TP prefill: 128/256/512/1024 = 12.04/11.66/
/// 11.41/11.21s; the flattening curve says the remaining hop cost is
/// BYTES, not launches - overlap is the next lever, not more width.
/// 512 keeps the scratch ~400MB smaller than 1024 for 0.2s, which the
/// 262k-ctx KV auto-sizer appreciates. Every chunk-shaped scratch set
/// (state, banks, TP) sizes to this; the spec-verify contract stays
/// T_MAX.
pub(super) fn chunk_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("IG_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512)
            .clamp(T_MAX, 2048)
    })
}

/// Verify/prefill chunk width (DFlash block size; also the register
/// budget the batched GDN kernel was written for).
/// Prefill chunk width. The forward keeps only its LAST chunk of rows
/// in st.cur, so any caller that needs every row of a batch back (the
/// MTP prefill fill does) must not hand in more than this at once.
pub(super) const T_MAX: usize = 128;

/// DFlash feature-ring capacity = the draft context window (lucebox
/// defaults to 2048; v1 keeps the fc cost down with 256).
pub(super) const RING_CAP: usize = 256;

/// Confidence cut threshold in logit space. IG_DSPARK_CONF is the
/// sigmoid probability (default 0.5: cut only slots the head thinks are
/// more likely rejected than accepted); "off" disables the cut.
pub(super) fn dspark_conf_threshold() -> f32 {
    match std::env::var("IG_DSPARK_CONF").ok().as_deref() {
        Some("off") => f32::NEG_INFINITY,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|p| *p > 0.0 && *p < 1.0)
            .map(|p| (p / (1.0 - p)).ln())
            .unwrap_or(0.0),
        None => 0.0,
    }
}
