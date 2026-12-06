//! Fixed-owner request generations; failed sessions can never be revived.
use crate::{Error, Result};

#[derive(Default)]
pub struct RequestLedger {
    epoch: u64,
    next: u32,
    active: bool,
    poisoned: bool,
}

impl RequestLedger {
    pub fn begin(&mut self) -> Result<u64> {
        if self.active || self.poisoned {
            return Err(Error::new("request is active or poisoned"));
        }
        self.epoch = self.epoch.checked_add(1)
            .ok_or_else(|| Error::new("request generation overflow"))?;
        self.next = 0;
        self.active = true;
        Ok(self.epoch)
    }

    pub fn stage(&mut self, position: u32) -> Result<()> {
        if !self.active || self.poisoned || position != self.next || position >= 128 {
            self.poisoned = true;
            return Err(Error::new("request position must be a fresh contiguous causal prefix"));
        }
        self.next += 1;
        Ok(())
    }

    /// Bind new token frames to the healthy request generation, not the forward ID.
    pub fn active_generation(&self) -> Result<u64> {
        if !self.active || self.poisoned {
            return Err(Error::new("token frames require a healthy active request generation"));
        }
        Ok(self.epoch)
    }

    /// Read the healthy contiguous prefix without staging or consuming it.
    pub fn next_position(&self) -> Result<u32> {
        self.active_generation()?;
        Ok(self.next)
    }

    /// Admit one contiguous extension atomically, following ForwardBatch lengths.
    /// A refusal poisons the request without consuming a partial prefix.
    pub fn stage_range(&mut self, start: u32, count: u32) -> Result<()> {
        let end = start.checked_add(count);
        if !self.active
            || self.poisoned
            || start != self.next
            || count == 0
            || count > 64
            || end.is_none_or(|end| end > 128)
        {
            self.poisoned = true;
            return Err(Error::new(
                "batch positions must be a fresh contiguous prefix of one through 64 rows",
            ));
        }
        self.next = end.expect("the contiguous prefix end passed validation");
        Ok(())
    }


    pub fn finish(&mut self) -> Result<()> {
        if !self.active || self.poisoned || self.next == 0 {
            return Err(Error::new("unfinished or poisoned request cannot finish"));
        }
        self.active = false;
        Ok(())
    }

    pub fn poison(&mut self) { self.poisoned = true; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_reject_overlap_and_restart_the_causal_prefix() {
        let mut ledger = RequestLedger::default();
        assert_eq!(ledger.begin().unwrap(), 1);
        assert!(ledger.begin().is_err());
        ledger.stage(0).unwrap();
        ledger.stage(1).unwrap();
        ledger.finish().unwrap();
        assert_eq!(ledger.begin().unwrap(), 2);
        ledger.stage(0).unwrap();
        ledger.finish().unwrap();
    }

    #[test]
    fn skipped_prefix_and_failed_sessions_cannot_be_reused() {
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        assert!(ledger.stage(1).is_err());
        assert!(ledger.finish().is_err());
        assert!(ledger.begin().is_err());
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        ledger.stage(0).unwrap();
        ledger.poison();
        assert!(ledger.finish().is_err());
        assert!(ledger.begin().is_err());
    }
    #[test]
    fn batch_prefix_hands_the_exact_next_position_to_legacy_decode() {
        let mut ledger = RequestLedger::default();
        assert!(ledger.active_generation().is_err());
        assert_eq!(ledger.begin().unwrap(), 1);
        ledger.stage_range(0, 3).unwrap();
        assert_eq!(ledger.next, 3);
        assert_eq!(ledger.active_generation().unwrap(), 1);
        ledger.stage(3).unwrap();
        ledger.stage_range(4, 64).unwrap();
        assert_eq!(ledger.next, 68);
        ledger.finish().unwrap();
        assert!(ledger.active_generation().is_err());
        assert_eq!(ledger.begin().unwrap(), 2);
        ledger.stage_range(0, 64).unwrap();
        ledger.stage_range(64, 64).unwrap();
        assert_eq!(ledger.next, 128);
        ledger.finish().unwrap();
    }

    #[test]
    fn refused_batch_ranges_never_consume_a_partial_prefix() {
        for (start, count) in [(2, 0), (2, 65), (2, u32::MAX), (3, 3), (1, 3), (u32::MAX, 2)] {
            let mut ledger = RequestLedger::default();
            ledger.begin().unwrap();
            ledger.stage(0).unwrap();
            ledger.stage(1).unwrap();
            let before = ledger.next;
            assert!(ledger.stage_range(start, count).is_err());
            assert_eq!(ledger.next, before);
            assert!(ledger.poisoned);
            assert!(ledger.active_generation().is_err());
            assert!(ledger.stage(2).is_err());
            assert!(ledger.finish().is_err());
            assert!(ledger.begin().is_err());
        }
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        ledger.stage_range(0, 64).unwrap();
        ledger.stage_range(64, 63).unwrap();
        assert!(ledger.stage_range(127, 2).is_err());
        assert_eq!(ledger.next, 127);
        assert!(ledger.poisoned);
        let mut inactive = RequestLedger::default();
        assert!(inactive.stage_range(0, 3).is_err());
        assert_eq!(inactive.next, 0);
        assert!(inactive.begin().is_err());
    }

    #[test]
    fn batch_and_decode_reuse_distinct_request_generations() {
        let mut ledger = RequestLedger::default();
        for generation in 1..=3 {
            assert_eq!(ledger.begin().unwrap(), generation);
            ledger.stage_range(0, 3).unwrap();
            for position in 3..18 {
                ledger.stage(position).unwrap();
            }
            assert_eq!(ledger.active_generation().unwrap(), generation);
            assert_eq!(ledger.next, 18);
            ledger.finish().unwrap();
        }
    }


}
