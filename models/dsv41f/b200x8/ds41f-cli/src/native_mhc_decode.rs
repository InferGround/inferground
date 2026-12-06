//! Explicit default-off admission for the pinned eager N1 mHC walk.

use super::layer0;

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err("DS41F_MHC_NATIVE_DECODE must be 0 or 1".into()),
    }
}

fn check(enabled: bool, graph: bool, device: bool, reference: bool, ffn: bool, attention: bool) -> Result<bool, String> {
    if !enabled { return Ok(false); }
    if graph { return Err("Native decode mHC requires graph off; capture and replay are not admitted".into()); }
    if !device || !reference || !ffn || !attention {
        return Err("Native decode mHC requires device reference arithmetic and both existing mega mHC controls".into());
    }
    Ok(true)
}

pub(super) fn admit(graph: bool) -> Result<bool, String> {
    let enabled=parse(std::env::var("DS41F_MHC_NATIVE_DECODE").ok().as_deref())?;
    if !enabled { return Ok(false); }
    check(enabled,graph,crate::cudamem::device_mode(),layer0::ref_arith(),
        layer0::mega_mhc_ffn_enabled(),layer0::mega_mhc_attn_enabled())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_native_mode_and_all_eager_admission_preconditions() {
        for value in [None,Some(""),Some("0")] { assert_eq!(parse(value),Ok(false)); }
        assert_eq!(parse(Some("1")),Ok(true));
        for value in ["true","2","-1","01"," 1"] { assert!(parse(Some(value)).is_err()); }
        assert_eq!(check(true,false,true,true,true,true),Ok(true));
        for mask in 0..32 {
            let graph=mask&1!=0;let device=mask&2!=0;let reference=mask&4!=0;let ffn=mask&8!=0;let attention=mask&16!=0;
            assert_eq!(check(false,graph,device,reference,ffn,attention),Ok(false));
            assert_eq!(check(true,graph,device,reference,ffn,attention).is_ok(),!graph&&device&&reference&&ffn&&attention);
        }
    }
}
