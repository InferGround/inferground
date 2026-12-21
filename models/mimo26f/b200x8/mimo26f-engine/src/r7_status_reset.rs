//! Cold switches for integer status initialization on native rank streams.
use crate::{Error, Result};

#[derive(Clone, Copy)]
pub(crate) enum Owner {
    Mla,
    Moe,
}

fn parse(name: &str, value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new(format!("{name} must be 0 or 1"))),
    }
}

pub(crate) fn requested(owner: Owner) -> Result<bool> {
    let name = match owner {
        Owner::Mla => "IG_MIMO26F_R7_MLA_SM_STATUS_RESET",
        Owner::Moe => "IG_MIMO26F_R7_MOE_SM_STATUS_RESET",
    };
    match std::env::var(name) {
        Ok(value) => parse(name, Some(&value)),
        Err(std::env::VarError::NotPresent) => parse(name, None),
        Err(_) => Err(Error::new(format!("{name} must be 0 or 1"))),
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn cold_switch_keeps_default_and_rejects_ambiguous_values() {
        assert!(!parse("fixture", None).unwrap());
        assert!(!parse("fixture", Some("0")).unwrap());
        assert!(parse("fixture", Some("1")).unwrap());
        for value in ["", "true", "false", "01", " 1", "1 ", "-1", "2"] {
            assert!(parse("fixture", Some(value)).is_err(), "{value:?}");
        }
    }
}
