//! A single expert-weight partition shared by worker accounting and ResidentPlan.
pub(crate) const ROUTER_RESERVE: usize = 320 << 20;
const QUALIFIED_TOTAL: usize = 98304 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    total: usize,
    original_reserved: usize,
    router_reserved: usize,
    weights: usize,
}
impl Partition {
    /// `original_weights` comes from the existing, unchanged reservation gate.
    /// This constructor verifies its identity before deducting the router once.
    pub(crate) fn new(total: usize, original_reserved: usize, original_weights: usize, router: bool) -> Result<Self, &'static str> {
        if original_weights.checked_add(original_reserved) != Some(total) {
            return Err("original expert partition does not recover the original total");
        }
        if router && (total != QUALIFIED_TOTAL || ![36 << 20, 660 << 20].contains(&original_reserved)) {
            return Err("router requires the fixed original total and qualified graph/frame reservation");
        }
        let router_reserved = if router { ROUTER_RESERVE } else { 0 };
        let weights = original_weights.checked_sub(router_reserved)
            .ok_or("original expert weight partition cannot contain the router reserve")?;
        if router && weights == 0 {
            return Err("router partition leaves no positive expert weight budget");
        }
        Ok(Self { total, original_reserved, router_reserved, weights })
    }
    pub(crate) fn total(self) -> usize { self.total }
    pub(crate) fn original_reserved(self) -> usize { self.original_reserved }
    pub(crate) fn router_reserved(self) -> usize { self.router_reserved }
    pub(crate) fn weights(self) -> usize { self.weights }
    pub(crate) fn validate(self, original_total: usize, router: bool) -> Result<(), &'static str> {
        if self.total != original_total || (self.router_reserved != 0) != router {
            return Err("actual expert factory disagrees with the original router partition");
        }
        let old_weights = self.weights.checked_add(self.router_reserved)
            .ok_or("router partition reconstruction overflow")?;
        if Self::new(original_total, self.original_reserved, old_weights, router)? != self {
            return Err("expert partition was changed after its original admission");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn enabled_partition_has_one_reserve_and_identical_eight_card_copies() {
        for reserve in [36 << 20, 660 << 20] {
            let p=Partition::new(QUALIFIED_TOTAL,reserve,QUALIFIED_TOTAL-reserve,true).unwrap();
            for actual in [p;8] {
                actual.validate(QUALIFIED_TOTAL,true).unwrap();
                assert_eq!(actual.total(),actual.weights()+actual.original_reserved()+actual.router_reserved());
                assert_eq!(actual.router_reserved(),320 << 20);
                assert_eq!(actual.weights(),QUALIFIED_TOTAL-reserve-ROUTER_RESERVE);
            }
        }
    }
    #[test]
    fn off_preserves_original_partition_without_an_extra_deduction() {
        for (total,reserve) in [(0,0),(4096,0),(98304 << 20,0),(98304 << 20,20 << 20),(98304 << 20,660 << 20)] {
            let p=Partition::new(total,reserve,total-reserve,false).unwrap();
            p.validate(total,false).unwrap();assert_eq!(p.weights(),total-reserve);assert_eq!(p.router_reserved(),0);
        }
    }
    #[test]
    fn double_deduction_and_combined_reserve_are_not_original_partitions() {
        let reserve=36 << 20;
        assert!(Partition::new(QUALIFIED_TOTAL,reserve,QUALIFIED_TOTAL-reserve-ROUTER_RESERVE,true).is_err());
        assert!(Partition::new(QUALIFIED_TOTAL,reserve+ROUTER_RESERVE,QUALIFIED_TOTAL-reserve-ROUTER_RESERVE,true).is_err());
    }
    #[test]
    fn incorrect_totals_unqualified_reserves_and_overflow_are_refused() {
        for total in [0,ROUTER_RESERVE,QUALIFIED_TOTAL-1,QUALIFIED_TOTAL+1,usize::MAX] {
            assert!(Partition::new(total,0,total,true).is_err());
        }
        for reserve in [0,8 << 20,16 << 20,20 << 20,32 << 20,640 << 20,656 << 20,usize::MAX] {
            let old=QUALIFIED_TOTAL.saturating_sub(reserve);
            assert!(Partition::new(QUALIFIED_TOTAL,reserve,old,true).is_err());
        }
        assert!(Partition::new(1,usize::MAX,1,false).is_err());
        assert!(Partition::new(0,1,usize::MAX,false).is_err());
    }
    #[test]
    fn actual_factory_cannot_bypass_or_switch_the_partition() {
        let p=Partition::new(QUALIFIED_TOTAL,36 << 20,QUALIFIED_TOTAL-(36 << 20),true).unwrap();
        assert!(p.validate(QUALIFIED_TOTAL,false).is_err());
        assert!(p.validate(QUALIFIED_TOTAL+ROUTER_RESERVE,true).is_err());
        let old=Partition::new(QUALIFIED_TOTAL,36 << 20,QUALIFIED_TOTAL-(36 << 20),false).unwrap();
        assert!(old.validate(QUALIFIED_TOTAL,true).is_err());
    }
    #[test]
    fn a_corrupted_internal_partition_is_rejected_before_actual_admission() {
        let p=Partition::new(QUALIFIED_TOTAL,36 << 20,QUALIFIED_TOTAL-(36 << 20),true).unwrap();
        for bad in [Partition{weights:p.weights+1,..p},Partition{router_reserved:0,..p},
                    Partition{router_reserved:ROUTER_RESERVE+1,..p},Partition{original_reserved:0,..p},
                    Partition{total:usize::MAX,..p}] {
            assert!(bad.validate(QUALIFIED_TOTAL,true).is_err());
        }
    }
}
