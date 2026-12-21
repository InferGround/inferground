//! Explicit requested-output selection following the pinned logits-processor contract.
use crate::{Error, Result};
use std::ops::Range;

pub(super) fn requested(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_PREFILL_LAST_HEAD must be 0 or 1")),
    }
}

pub(super) fn from_env() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_PREFILL_LAST_HEAD") {
        Ok(value) => requested(Some(&value)),
        Err(std::env::VarError::NotPresent) => requested(None),
        Err(_) => Err(Error::new("IG_MIMO26F_R4_PREFILL_LAST_HEAD is not Unicode")),
    }
}

pub(super) fn select(enabled: bool, rows: usize, complete: bool) -> Result<Range<usize>> {
    if !matches!(rows, 3 | 32 | 64) {
        return Err(Error::new(
            "prefill head selection requires a qualified prefix size",
        ));
    }
    Ok(if enabled && !complete {
        rows - 1..rows
    } else {
        0..rows
    })
}

pub(super) fn validate(
    rows: usize,
    positions: &[u32],
    outputs: usize,
    complete: bool,
) -> Result<()> {
    select(false, rows, true)?;
    if positions.len() != outputs
        || positions.is_empty()
        || positions.last().copied() != Some((rows - 1) as u32)
        || positions.windows(2).any(|pair| pair[0] >= pair[1])
        || !(positions.len() == rows || positions == [(rows - 1) as u32])
        || (complete && positions.len() != rows)
        || (positions.len() == rows && positions.iter().copied().ne(0..rows as u32))
    {
        return Err(Error::new(
            "prefill head output positions do not match the explicit request",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_and_invalid_modes_are_explicit() {
        for value in [None, Some("0")] {
            assert!(!requested(value).unwrap());
        }
        assert!(requested(Some("1")).unwrap());
        for value in ["", "2", "true", "01", " 1", "1 "] {
            assert!(requested(Some(value)).is_err());
        }
    }
    #[test]
    fn complete_observation_always_overrides_last_only() {
        for rows in [3, 32, 64] {
            for enabled in [false, true] {
                assert_eq!(select(enabled, rows, true).unwrap(), 0..rows);
                assert_eq!(
                    select(enabled, rows, false).unwrap(),
                    if enabled { rows - 1..rows } else { 0..rows }
                );
            }
        }
        for rows in [0, 1, 2, 4, 31, 33, 63, 65, usize::MAX] {
            for enabled in [false, true] {
                assert!(select(enabled, rows, false).is_err());
            }
        }
    }
    #[test]
    fn actual_output_position_validation_rejects_partial_or_stale_witnesses() {
        for rows in [3, 32, 64] {
            let all: Vec<u32> = (0..rows as u32).collect();
            let last = [(rows - 1) as u32];
            for complete in [false, true] {
                validate(rows, &all, rows, complete).unwrap();
            }
            validate(rows, &last, 1, false).unwrap();
            assert!(validate(rows, &last, 1, true).is_err());
            for positions in [
                vec![],
                vec![0],
                vec![rows as u32],
                vec![0, (rows - 1) as u32],
                vec![(rows - 1) as u32, (rows - 1) as u32],
                vec![(rows - 1) as u32, 0],
            ] {
                assert!(validate(rows, &positions, positions.len(), false).is_err());
            }
            assert!(validate(rows, &all, rows - 1, false).is_err());
            let mut wrong = all.clone();
            wrong[0] = 1;
            assert!(validate(rows, &wrong, rows, false).is_err());
        }
        assert!(validate(0, &[], 0, false).is_err());
    }
}
