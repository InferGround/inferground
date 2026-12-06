//! Default-off reuse of the selected resident table for prefill SWA seed.

use super::*;

const ENV: &str = "DS41F_SWA_SEED_ROPE_NATIVE";

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("" | "0" | "off" | "false") => Ok(false),
        Some("1" | "on" | "true") => Ok(true),
        Some(_) => Err(format!("{ENV} must be 0 or 1")),
    }
}

fn require_producer(requested: bool, native: bool) -> Result<bool, String> {
    if requested && !native {
        return Err(format!("{ENV} requires the selected native Base or YaRN producer"));
    }
    Ok(requested)
}

pub(crate) fn selected(variant: RopeVariant) -> Result<bool, String> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let requested=VALUE.get_or_init(|| parse(std::env::var(ENV).ok().as_deref())).clone()?;
    if !requested { return Ok(false); }
    let native=rope_base_native::selected(variant)? || rope_yarn_native::selected(variant)?;
    require_producer(requested,native)
}

fn validate_descriptor(table: &Tensor, bytes: usize, rows: usize) -> Result<(), String> {
    if !(1..=crate::layer0::model_context_limit()).contains(&rows) || table.data.is_null() || table.data as usize % 4 != 0
        || table.dtype != dtype::F32 || table.ndim != 2
        || table.shape[..2] != [rows as i64,KV_ROPE_DIM as i64]
        || table.stride[..2] != [KV_ROPE_DIM as i64,1] || bytes != rows*KV_ROPE_DIM*4 {
        return Err(format!("{ENV}: expected a live contiguous F32 [rows,64] logical prefix"));
    }
    Ok(())
}

pub(crate) fn validate_table(table: &Buffer, rows: usize) -> Result<(), String> {
    validate_descriptor(&table.tensor,table.bytes_len(),rows)
}

/// Select one existing descriptor; never construct another borrowed handle.
pub(crate) fn call_table<'a>(native: Option<&'a Buffer>, legacy: Option<&'a Buffer>) -> Result<&'a Buffer, String> {
    match (native,legacy) {
        (Some(table),None) | (None,Some(table)) => Ok(table),
        _ => Err("prefill seed requires exactly one table descriptor".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_prefix_passes_directly_and_old_reborrow_still_panics() {
        let owner=Buffer::zeros(&[513,KV_ROPE_DIM],dtype::F32);
        let prefix=Buffer::prefix(&owner,&[512,KV_ROPE_DIM]);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Buffer::borrowed(&prefix))).is_err());
        let selected=call_table(Some(&prefix),None).expect("the original borrowed prefix is valid");
        assert!(std::ptr::eq(selected,&prefix));
        assert_eq!(selected.tensor.data,owner.tensor.data);
        assert_eq!(selected.bytes_len(),512*KV_ROPE_DIM*4);
        assert_eq!(selected.tensor.shape[0],512);
        assert!(validate_table(selected,512).is_ok());
        assert!(std::ptr::eq(call_table(None,Some(&owner)).unwrap(),&owner));
        assert!(call_table(None,None).is_err());
        assert!(call_table(Some(&prefix),Some(&owner)).is_err());
    }

    #[test]
    fn strict_switch_and_missing_native_producer_are_rejected() {
        for value in [None,Some(""),Some("0"),Some("off"),Some("false")] { assert_eq!(parse(value),Ok(false)); }
        for value in [Some("1"),Some("on"),Some("true")] { assert_eq!(parse(value),Ok(true)); }
        for value in [Some("2"),Some("yes"),Some("TRUE"),Some(" 1")] { assert!(parse(value).is_err()); }
        assert_eq!(require_producer(false,false),Ok(false));
        assert_eq!(require_producer(false,true),Ok(false));
        assert_eq!(require_producer(true,true),Ok(true));
        assert!(require_producer(true,false).is_err());
    }

    #[test]
    fn only_an_exact_live_logical_table_can_be_borrowed() {
        let good=Tensor {data:0x1000usize as *mut c_void,shape:[512,64,0,0],stride:[64,1,0,0],ndim:2,dtype:dtype::F32};
        assert!(validate_descriptor(&good,512*64*4,512).is_ok());
        for rows in [0,1,511,513,16385,usize::MAX] { assert!(validate_descriptor(&good,512*64*4,rows).is_err()); }
        for bytes in [0,512*64*4-1,512*64*4+4] { assert!(validate_descriptor(&good,bytes,512).is_err()); }
        for field in 0..7 {
            let mut bad=good;
            match field {
                0=>bad.data=std::ptr::null_mut(),1=>bad.data=0x1001usize as *mut c_void,
                2=>bad.dtype=dtype::BF16,3=>bad.ndim=3,4=>bad.shape[1]=32,
                5=>bad.stride[0]=65,_=>bad.stride[1]=2,
            }
            assert!(validate_descriptor(&bad,512*64*4,512).is_err());
        }
    }
}
