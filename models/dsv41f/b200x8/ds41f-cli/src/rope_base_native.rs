//! Default-off resident plain RoPE production through the qualified CUDA ABI.

use super::*;
use crate::ref_layer0::RopeSchedule;

extern "C" {
    fn d41f_rope_cache_base(output: *mut Tensor, base: f64, stream: *mut c_void) -> i32;
}

const ENV: &str = "DS41F_ROPE_BASE_NATIVE";

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("0") | Some("off") | Some("false") => Ok(false),
        Some("1") | Some("on") | Some("true") => Ok(true),
        Some(other) => Err(format!("{ENV} must be 0 or 1, got {other:?}")),
    }
}

pub(super) fn requested() -> Result<bool, String> {
    static VALUE: OnceLock<Result<bool,String>> = OnceLock::new();
    VALUE.get_or_init(|| parse(std::env::var(ENV).ok().as_deref())).clone()
}

fn select(requested: bool, variant: RopeVariant) -> Result<bool, String> {
    if !requested || !matches!(variant.schedule,RopeSchedule::Base) {return Ok(false);}
    if variant.base.to_bits()!=10000.0f32.to_bits() {
        return Err(format!("{ENV}: the independently qualified Base is 10000, got {}",variant.base));
    }
    Ok(true)
}

fn require_resident(device: bool, kv: bool, prefill: bool, decode: bool, forced_cos: bool) -> Result<(), String> {
    if !device || !kv || !prefill || !decode || forced_cos {
        return Err(format!("{ENV} requires device buffers, KV/prefill/decode RoPE resident enabled and no forced per-call cos"));
    }
    Ok(())
}

pub(super) fn selected(variant: RopeVariant) -> Result<bool, String> {
    if !select(requested()?,variant)? {return Ok(false);}
    require_resident(cudamem::device_mode(),kv_norm_resident_enabled(),
        crate::model40::rope_resident_enabled(),crate::decode40::s11_rope_resident_enabled(),kv_norm_forced("cos"))?;
    Ok(true)
}

pub(super) fn build(variant: RopeVariant, rows: usize) -> Result<Buffer, String> {
    // 2^21 rows cover the 1M tier's DSpark table (context + 8 past 2^20).
    if !select(true,variant)? || !(1..=1<<21).contains(&rows) {
        return Err("native Base RoPE: unsupported schedule or row bound".into());
    }
    // Refuse before allocating or replacing any cache owner.
    if cudamem::capture_active() {return Err("native Base RoPE cache miss cannot allocate during capture".into());}
    let stream=ds41f_shim::stream::entry_or_refuse("d41f_rope_cache_base");
    if cudamem::stream_is_capturing(stream)? {
        return Err("native Base RoPE cache miss requires eager initialization".into());
    }
    let output=resident_zeros(&[rows,KV_ROPE_DIM],dtype::F32);
    // SAFETY: a live full caller-owned F32 table on the registered entry stream.
    let code=unsafe {d41f_rope_cache_base(output.out_ptr(),f64::from(variant.base),stream)};
    if code!=status::OK {return Err(format!("native Base RoPE: {code}: {}",last_error()));}
    if prefill_diag_enabled() {eprintln!("ROPE-BASE-NATIVE rows={rows} base={} producer=cuda-polar owner=resident",variant.base);}
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_valid_switch_selects_the_qualified_base() {
        for value in [None,Some(""),Some("0"),Some("off"),Some("false")] {assert_eq!(parse(value),Ok(false));}
        for value in [Some("1"),Some("on"),Some("true")] {assert_eq!(parse(value),Ok(true));}
        assert!(parse(Some("unknown")).is_err());
        let plain=RopeVariant::plain(10000.0);
        assert_eq!(select(false,plain),Ok(false));assert_eq!(select(true,plain),Ok(true));
        for base in [0.0,100000.0,f32::NAN,f32::INFINITY] {assert!(select(true,RopeVariant::plain(base)).is_err());}
        let mut yarn=plain;yarn.schedule=RopeSchedule::Yarn(crate::ref_layer0::YarnParams {
            factor:16.0,beta_fast:32.0,beta_slow:1.0,orig_max:65536.0});
        assert_eq!(select(true,yarn),Ok(false));
    }

    #[test]
    fn incompatible_controls_cannot_mix_cpu_and_native_consumers() {
        assert!(require_resident(true,true,true,true,false).is_ok());
        for state in [(false,true,true,true,false),(true,false,true,true,false),
            (true,true,false,true,false),(true,true,true,false,false),(true,true,true,true,true)] {
            assert!(require_resident(state.0,state.1,state.2,state.3,state.4).is_err());
        }
    }
}
