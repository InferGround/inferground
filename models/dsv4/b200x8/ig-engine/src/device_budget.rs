//! Device workspace budget (seam S-Q4-001, the device-budget contract).
//!
//! Single derivation source for the concurrency/batch axes of the per-forward
//! device scratch. It mirrors the vLLM v1 `WorkspaceManager` discipline: declare
//! the budget at startup, freeze it with [`DeviceBudget::lock`], and reject
//! anything larger at the FFI boundary with an explicit error instead of letting
//! a device out-of-bounds surface as a sticky `cudaError` (the Q4-715 class).
//!
//! Axes (rows unless noted):
//! - `n_seq_max`: live sequences = `min(conc_max(), pool_slots())`
//! - `n_tok_max`: block rows = `batch_max()`
//! - `recv_max`: routed rows = `n_tok_max * k`
//! - `home_max`: owner-local rows = `n_tok_max`
//! - `kv_slots`: KV slot space = `max(n_seq_max, pool_slots())`
//!
//! Default-inert: the budget only validates; it never allocates or moves data.

/// Concurrency/batch budget for the per-forward device scratch.
///
/// Constructed once from the model axis values via [`DeviceBudget::derive`], then
/// frozen with [`DeviceBudget::lock`] after warmup. The `check_*` methods are the
/// FFI-boundary gates; each returns an explicit error naming the axis, the need
/// and the limit instead of allowing a device out-of-bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceBudget {
    /// Max live sequences (`min(conc_max, pool_slots)`).
    pub n_seq_max: usize,
    /// Max block rows (`batch_max()`).
    pub n_tok_max: usize,
    /// Routed experts per token (top-k).
    pub k: usize,
    /// Hidden width.
    pub n_embd: usize,
    /// Expert intermediate width.
    pub mid_dim: usize,
    /// KV slot space (`max(n_seq_max, pool_slots)`).
    pub kv_slots: usize,
    locked: bool,
}

impl DeviceBudget {
    /// Derive the budget from the model axis values. Zero axes are clamped to 1
    /// so the derived limits stay well-defined.
    pub fn derive(
        n_seq_max: usize,
        n_tok_max: usize,
        k: usize,
        n_embd: usize,
        mid_dim: usize,
        pool_slots: usize,
    ) -> DeviceBudget {
        let n_seq_max = n_seq_max.max(1);
        let n_tok_max = n_tok_max.max(1);
        DeviceBudget {
            n_seq_max,
            n_tok_max,
            k: k.max(1),
            n_embd: n_embd.max(1),
            mid_dim: mid_dim.max(1),
            kv_slots: n_seq_max.max(pool_slots),
            locked: false,
        }
    }

    /// Routed rows upper bound (`n_tok_max * k`).
    pub fn recv_max(&self) -> usize {
        self.n_tok_max * self.k
    }

    /// Owner-local rows upper bound (`n_tok_max`).
    pub fn home_max(&self) -> usize {
        self.n_tok_max
    }

    /// Freeze the budget. Called after warmup; lazy growth must not change the
    /// device addresses a captured graph was baked with.
    pub fn lock(&mut self) {
        self.locked = true;
    }

    /// Whether the budget has been frozen.
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    fn over(&self, axis: &str, need: usize, limit: usize, env: &str) -> String {
        format!(
            "device workspace budget exceeded: {axis}={need} > {limit} (raise {env} / lower concurrency; see S-Q4-001)"
        )
    }

    /// Validate a live-sequence count against `n_seq_max`.
    pub fn check_n_seq(&self, need: usize) -> Result<(), String> {
        if need > self.n_seq_max {
            return Err(self.over("n_seq", need, self.n_seq_max, "IG_CONC_MAX/IG_POOL_SLOTS"));
        }
        Ok(())
    }

    /// Validate a block-row count against `n_tok_max`.
    pub fn check_tok(&self, need: usize) -> Result<(), String> {
        if need > self.n_tok_max {
            return Err(self.over("n_tok", need, self.n_tok_max, "IG_BATCH_MAX"));
        }
        Ok(())
    }

    /// Validate a routed-row count against `recv_max`.
    pub fn check_recv(&self, need: usize) -> Result<(), String> {
        let limit = self.recv_max();
        if need > limit {
            return Err(self.over("recv", need, limit, "IG_BATCH_MAX/IG_POOL_SLOTS"));
        }
        Ok(())
    }

    /// Validate an owner-local row count against `home_max`.
    pub fn check_home(&self, need: usize) -> Result<(), String> {
        let limit = self.home_max();
        if need > limit {
            return Err(self.over("home", need, limit, "IG_BATCH_MAX"));
        }
        Ok(())
    }

    /// Validate a KV slot index against `kv_slots`. `u32::MAX` (unassigned) passes.
    pub fn check_slot(&self, slot: u32) -> Result<(), String> {
        if slot == u32::MAX {
            return Ok(());
        }
        if slot as usize >= self.kv_slots {
            return Err(self.over("slot", slot as usize, self.kv_slots, "IG_POOL_SLOTS"));
        }
        Ok(())
    }

    /// One-line startup banner (axes + lock state) for the lane log.
    pub fn banner(&self) -> String {
        format!(
            "ds: device-budget n_seq_max={} n_tok_max={} k={} recv_max={} home_max={} kv_slots={} locked={}",
            self.n_seq_max,
            self.n_tok_max,
            self.k,
            self.recv_max(),
            self.home_max(),
            self.kv_slots,
            self.locked
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_axes() {
        let b = DeviceBudget::derive(64, 64, 6, 4096, 2048, 16);
        assert_eq!(b.n_seq_max, 64);
        assert_eq!(b.n_tok_max, 64);
        assert_eq!(b.k, 6);
        assert_eq!(b.recv_max(), 384);
        assert_eq!(b.home_max(), 64);
        assert_eq!(b.kv_slots, 64);
    }

    #[test]
    fn derive_covers_larger_pool_slots() {
        // The KV slot space wins when IG_POOL_SLOTS exceeds n_seq_max.
        let b = DeviceBudget::derive(128, 64, 6, 4096, 2048, 128);
        assert_eq!(b.kv_slots, 128);
    }

    #[test]
    fn zero_axes_are_clamped() {
        let b = DeviceBudget::derive(0, 0, 0, 0, 0, 0);
        assert_eq!(b.n_seq_max, 1);
        assert_eq!(b.n_tok_max, 1);
        assert_eq!(b.recv_max(), 1);
        assert_eq!(b.kv_slots, 1);
    }

    #[test]
    fn check_boundaries_pass_at_max_and_fail_at_max_plus_one() {
        let b = DeviceBudget::derive(64, 64, 6, 4096, 2048, 128);
        for need in [0usize, 1, 64] {
            assert!(b.check_n_seq(need).is_ok(), "n_seq {need}");
            assert!(b.check_tok(need).is_ok(), "tok {need}");
        }
        assert!(b.check_n_seq(65).is_err());
        assert!(b.check_tok(65).is_err());
        for need in [0usize, 1, b.recv_max()] {
            assert!(b.check_recv(need).is_ok(), "recv {need}");
        }
        for need in [0usize, 1, b.home_max()] {
            assert!(b.check_home(need).is_ok(), "home {need}");
        }
        assert!(b.check_recv(b.recv_max() + 1).is_err());
        assert!(b.check_home(b.home_max() + 1).is_err());
    }

    #[test]
    fn check_slot_boundaries() {
        let b = DeviceBudget::derive(64, 64, 6, 4096, 2048, 128);
        assert!(b.check_slot(0).is_ok());
        assert!(b.check_slot(127).is_ok());
        assert!(b.check_slot(128).is_err());
        assert!(b.check_slot(u32::MAX).is_ok(), "unassigned slot passes");
    }

    #[test]
    fn error_string_names_axis_need_and_limit() {
        let b = DeviceBudget::derive(64, 64, 6, 4096, 2048, 128);
        let e = b.check_n_seq(65).unwrap_err();
        assert!(e.contains("n_seq=65 > 64"), "{e}");
        assert!(e.contains("IG_CONC_MAX/IG_POOL_SLOTS"), "{e}");
        assert!(e.contains("S-Q4-001"), "{e}");
    }

    #[test]
    fn lock_is_sticky() {
        let mut b = DeviceBudget::derive(64, 64, 6, 4096, 2048, 128);
        assert!(!b.is_locked());
        b.lock();
        assert!(b.is_locked());
        assert!(b.check_n_seq(65).is_err(), "checks stay active after lock");
    }

    #[test]
    fn banner_reports_axes() {
        let b = DeviceBudget::derive(128, 64, 6, 4096, 2048, 128);
        let s = b.banner();
        assert!(s.contains("n_seq_max=128"));
        assert!(s.contains("n_tok_max=64"));
        assert!(s.contains("recv_max=384"));
        assert!(s.contains("kv_slots=128"));
        assert!(s.contains("locked=false"));
    }
}
