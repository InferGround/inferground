//! In-place weight layout switches between the Pro decode and full-prefill layouts (the R3
//! hybrid's routed gate/up and the R3 9.25 attention WQ_B / WoA): which kernels move the data,
//! and the GPU time each switch takes.
//!
//! By default the faster kernels of `ig_kernels::pro_layout_switch` move the data, and a step
//! entry or decode replay that switches both layouts drains the device once before and once
//! after both (`pro_megamoe_runtime::switch_layouts`). `IG_PRO_LAYOUT_SWITCH_LEGACY=1` restores
//! the previous kernels (the bridge's conversion, the scratch-copy WQ_B permutation) and the
//! separate drains per layout. Both produce the same bytes.

use super::Result;
use ig_kernels::XTimeEvent;
use std::{cell::Cell, sync::OnceLock};

/// `IG_PRO_LAYOUT_SWITCH_LEGACY`: unset or `0` for the faster switch, `1` for the previous one.
pub(in crate::real) fn fast() -> Result<bool> {
    static MODE: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| parse(std::env::var("IG_PRO_LAYOUT_SWITCH_LEGACY").ok().as_deref()))
        .clone()
        .map_err(Into::into)
}

/// `IG_PRO_LAYOUT_SWITCH_VERIFY=1` (diagnostic, slow startup): at load, run the legacy and the
/// faster switch over every layer and both directions and require the same digest of all bytes
/// (and the original bytes back after each round trip).
pub(in crate::real) fn verify() -> Result<bool> {
    match std::env::var("IG_PRO_LAYOUT_SWITCH_VERIFY").ok().as_deref() {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err("IG_PRO_LAYOUT_SWITCH_VERIFY must be 0 or 1".into()),
    }
}

/// Order-sensitive 64-bit digest of byte spans (the layout-switch check; not cryptographic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) struct Digest(u64);

impl Digest {
    pub(in crate::real) fn new() -> Self {
        Digest(0x9e37_79b9_7f4a_7c15)
    }

    pub(in crate::real) fn add(mut self, bytes: &[u8]) -> Self {
        const K: u64 = 0xff51_afd7_ed55_8ccd;
        let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(K).rotate_left(29);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.0 = mix(self.0, u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
        for &b in chunks.remainder() {
            self.0 = mix(self.0, u64::from(b));
        }
        self.0 = mix(self.0, bytes.len() as u64);
        self
    }

    pub(in crate::real) fn value(self) -> u64 {
        self.0
    }
}

/// The check's four states: original, legacy switched, faster switched, and the original again
/// after each round trip.
pub(in crate::real) fn require_same(what: &str, original: Digest, legacy: Digest, legacy_back: Digest, fast: Digest, fast_back: Digest) -> Result<()> {
    if legacy != fast {
        return Err(format!("{what}: faster layout switch differs from the legacy one ({:016x} vs {:016x})", fast.value(), legacy.value()).into());
    }
    if legacy_back != original || fast_back != original {
        return Err(format!("{what}: layout switch round trip did not restore the original bytes").into());
    }
    if legacy == original {
        return Err(format!("{what}: layout switch left the bytes unchanged").into());
    }
    Ok(())
}

fn parse(value: Option<&str>) -> std::result::Result<bool, String> {
    match value {
        None | Some("0") => Ok(true),
        Some("1") => Ok(false),
        Some(_) => Err("IG_PRO_LAYOUT_SWITCH_LEGACY must be 0 or 1".into()),
    }
}

/// GPU time of one layout's switches: a pair of events around each switch's launches, read
/// after the drain that follows them.
pub(in crate::real) struct SwitchClock {
    start: XTimeEvent,
    end: XTimeEvent,
    pending: Cell<bool>,
    gpu_us: Cell<f64>,
}

impl SwitchClock {
    pub(in crate::real) fn new() -> Result<Self> {
        Ok(Self { start: XTimeEvent::new()?, end: XTimeEvent::new()?, pending: Cell::new(false), gpu_us: Cell::new(0.0) })
    }

    pub(in crate::real) fn begin(&self) -> Result<()> {
        self.start.record()?;
        Ok(())
    }

    pub(in crate::real) fn finish(&self) -> Result<()> {
        self.end.record()?;
        self.pending.set(true);
        Ok(())
    }

    /// After the device drained: add the last switch's GPU time.
    pub(in crate::real) fn account(&self) -> Result<()> {
        if self.pending.replace(false) {
            self.gpu_us.set(self.gpu_us.get() + self.end.elapsed(&self.start)?);
        }
        Ok(())
    }

    /// Put back the accumulated time from before the startup check's switches.
    pub(in crate::real) fn restore(&self, gpu_ms: f64) {
        self.pending.set(false);
        self.gpu_us.set(gpu_ms * 1e3);
    }

    pub(in crate::real) fn gpu_ms(&self) -> f64 {
        self.gpu_us.get() / 1e3
    }
}

#[cfg(test)]
mod tests {
    use super::{parse, require_same, Digest};

    #[test]
    fn digest_sees_one_changed_or_moved_byte() {
        let bytes: Vec<u8> = (0..4099u32).map(|i| (i * 7 % 251) as u8).collect();
        let base = Digest::new().add(&bytes);
        let mut changed = bytes.clone();
        changed[4000] ^= 1;
        assert_ne!(Digest::new().add(&changed), base);
        let mut swapped = bytes.clone();
        swapped.swap(8, 16);
        assert_ne!(Digest::new().add(&swapped), base);
        assert_eq!(Digest::new().add(&bytes[..100]).add(&bytes[100..]), Digest::new().add(&bytes[..100]).add(&bytes[100..]));
    }

    #[test]
    fn require_same_needs_equal_switches_and_restored_bytes() {
        let (a, b, c) = (Digest::new().add(b"a"), Digest::new().add(b"b"), Digest::new().add(b"c"));
        assert!(require_same("x", a, b, a, b, a).is_ok());
        assert!(require_same("x", a, b, a, c, a).is_err());
        assert!(require_same("x", a, b, c, b, a).is_err());
        assert!(require_same("x", a, a, a, a, a).is_err());
    }

    #[test]
    fn legacy_switch_is_off_unless_set_to_one() {
        assert_eq!(parse(None), Ok(true));
        assert_eq!(parse(Some("0")), Ok(true));
        assert_eq!(parse(Some("1")), Ok(false));
        assert!(parse(Some("yes")).is_err());
    }
}
