//! CPU admission ledger for SGLang-style construct-time local expert storage.
use crate::{Error, Result};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ResidentSpec {
    pub layers: Vec<u32>,
    pub experts: u32,
}

#[derive(Clone, Debug)]
pub struct TensorSlot {
    pub expert: u32,
    pub tensor: u8,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct LayerArena {
    pub layer: u32,
    pub bytes: usize,
    pub slots: Vec<TensorSlot>,
}

#[derive(Clone, Debug)]
pub struct ResidentPlan {
    pub card: u8,
    pub total_bytes: usize,
    pub layers: Vec<LayerArena>,
}

pub fn enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R3_EXPERT_RESIDENT must be 0 or 1")),
    }
}

pub fn flags(resident: Option<&str>, legacy: Option<&str>) -> Result<(bool, bool)> {
    let resident = enabled(resident)?;
    let legacy = match legacy {
        None | Some("0") => false,
        Some("1") => true,
        _ => return Err(Error::new("IG_MIMO26F_R3_LEGACY_PRELOAD must be 0 or 1")),
    };
    if resident && legacy {
        return Err(Error::new(
            "expert arena and legacy preload modes are mutually exclusive",
        ));
    }
    Ok((resident, legacy))
}

fn align(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(255)
        .map(|n| n / 256 * 256)
        .ok_or_else(|| Error::new("expert arena alignment overflow"))
}

impl ResidentPlan {
    pub fn build(
        cards: u32,
        card: u8,
        hidden: u32,
        inter: u32,
        spec: &ResidentSpec,
        budget: usize,
    ) -> Result<Self> {
        if cards == 0
            || cards > 8
            || u32::from(card) >= cards
            || hidden == 0
            || inter == 0
            || spec.experts < cards
            || spec.experts > 256
            || spec.layers.is_empty()
            || budget == 0
        {
            return Err(Error::new("invalid expert arena geometry or budget"));
        }
        let unique: BTreeSet<_> = spec.layers.iter().copied().collect();
        if unique.len() != spec.layers.len()
            || spec.layers.iter().any(|&layer| !(3..78).contains(&layer))
            || spec.layers.windows(2).any(|v| v[0] >= v[1])
        {
            return Err(Error::new(
                "expert arena requires unique ordered sparse trunk layers; MTP is forbidden",
            ));
        }
        let weight = (hidden as usize)
            .checked_mul(inter as usize)
            .ok_or_else(|| Error::new("expert weight size overflow"))?;
        let scale = (hidden.div_ceil(128) as usize)
            .checked_mul(inter.div_ceil(128) as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::new("expert scale size overflow"))?;
        let mut layers = Vec::new();
        let mut total_bytes = 0usize;
        for &layer in &spec.layers {
            let mut slots = Vec::new();
            let mut offset = 0usize;
            for expert in (u32::from(card)..spec.experts).step_by(cards as usize) {
                for tensor in 0..6 {
                    offset = align(offset)?;
                    let bytes = if tensor % 2 == 0 { weight } else { scale };
                    slots.push(TensorSlot {
                        expert,
                        tensor,
                        offset,
                        bytes,
                    });
                    offset = offset
                        .checked_add(bytes)
                        .ok_or_else(|| Error::new("expert slot extent overflow"))?;
                }
            }
            let bytes = align(offset)?;
            total_bytes = total_bytes
                .checked_add(bytes)
                .ok_or_else(|| Error::new("resident byte total overflow"))?;
            if total_bytes > budget {
                return Err(Error::new(format!(
                    "resident: card {card} expert arena needs {total_bytes} bytes; budget {budget}"
                )));
            }
            layers.push(LayerArena {
                layer,
                bytes,
                slots,
            });
        }
        Ok(Self {
            card,
            total_bytes,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_plan_matches_header_audit_and_covers_each_expert_once() {
        let spec = ResidentSpec {
            layers: (3..78).collect(),
            experts: 256,
        };
        let mut experts = BTreeSet::new();
        for card in 0..8 {
            let plan = ResidentPlan::build(8, card, 6144, 2048, &spec, 96usize << 30).unwrap();
            assert_eq!(plan.total_bytes, 90_619_084_800);
            assert_eq!(plan.layers.len(), 75);
            for slot in &plan.layers[0].slots {
                assert_eq!(slot.expert % 8, u32::from(card));
                if slot.tensor == 0 {
                    assert!(experts.insert(slot.expert));
                }
                assert_eq!(slot.offset % 256, 0);
            }
            for layer in &plan.layers {
                for pair in layer.slots.windows(2) {
                    assert!(pair[0].offset + pair[0].bytes <= pair[1].offset);
                }
                assert!(
                    layer.slots.last().unwrap().offset + layer.slots.last().unwrap().bytes
                        <= layer.bytes
                );
            }
        }
        assert_eq!(experts.len(), 256);
    }

    #[test]
    fn small_scale_padding_is_counted_in_the_physical_budget() {
        let spec = ResidentSpec {
            layers: vec![3],
            experts: 2,
        };
        let plan = ResidentPlan::build(2, 0, 512, 512, &spec, 1 << 20).unwrap();
        assert_eq!(plan.total_bytes, 787200);
        assert_eq!(
            plan.layers[0]
                .slots
                .iter()
                .map(|slot| slot.bytes)
                .sum::<usize>(),
            786624
        );
        assert!(ResidentPlan::build(2, 0, 512, 512, &spec, 786624).is_err());
    }

    #[test]
    fn budgets_wrong_owner_dense_mtp_duplicates_and_overflow_refuse() {
        assert!(!enabled(None).unwrap());
        assert!(enabled(Some("1")).unwrap());
        assert!(enabled(Some("true")).is_err());
        assert_eq!(flags(None, Some("1")).unwrap(), (false, true));
        assert!(flags(Some("1"), Some("1")).is_err());
        assert!(flags(None, Some("true")).is_err());
        let valid = ResidentSpec {
            layers: vec![3],
            experts: 8,
        };
        assert!(ResidentPlan::build(8, 8, 6144, 2048, &valid, usize::MAX).is_err());
        assert!(ResidentPlan::build(8, 0, 6144, 2048, &valid, 1).is_err());
        for layers in [vec![2], vec![78], vec![3, 3], vec![4, 3]] {
            assert!(ResidentPlan::build(
                8,
                0,
                6144,
                2048,
                &ResidentSpec { layers, experts: 8 },
                usize::MAX
            )
            .is_err());
        }
        assert!(ResidentPlan::build(8, 0, u32::MAX, u32::MAX, &valid, usize::MAX).is_err());
        assert!(align(usize::MAX).is_err());
    }
}
