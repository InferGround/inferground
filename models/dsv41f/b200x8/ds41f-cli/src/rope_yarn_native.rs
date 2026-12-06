//! Default-off resident YaRN RoPE production through the qualified CUDA ABI.

use super::*;
use crate::ref_layer0::RopeSchedule;

extern "C" {
    fn d41f_rope_cache_yarn(output: *mut Tensor, base: f64, factor: f64, beta_fast: f64, beta_slow: f64, original_max: f64, stream: *mut c_void) -> i32;
}

const ENV: &str = "DS41F_ROPE_YARN_NATIVE";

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
    if !requested {return Ok(false);}
    let RopeSchedule::Yarn(params)=variant.schedule else {return Ok(false);};
    let actual=[variant.base,params.factor,params.beta_fast,params.beta_slow,params.orig_max];
    let qualified=[160000.0f32,16.0,32.0,1.0,65536.0];
    if actual.iter().zip(qualified).any(|(a,b)|a.to_bits()!=b.to_bits()) {
        return Err(format!("{ENV}: only the independently qualified YaRN checkpoint parameters are supported, got {actual:?}"));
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
    if !select(true,variant)? || !(1..=crate::layer0::model_context_limit()).contains(&rows) {
        return Err("native YaRN RoPE: unsupported schedule or row bound".into());
    }
    // Refuse before allocating or replacing any cache owner.
    if cudamem::capture_active() {return Err("native YaRN RoPE cache miss cannot allocate during capture".into());}
    let stream=ds41f_shim::stream::entry_or_refuse("d41f_rope_cache_yarn");
    if cudamem::stream_is_capturing(stream)? {
        return Err("native YaRN RoPE cache miss requires eager initialization".into());
    }
    let output=resident_zeros(&[rows,KV_ROPE_DIM],dtype::F32);
    // SAFETY: a live full caller-owned F32 table on the registered entry stream.
    let code=unsafe {d41f_rope_cache_yarn(output.out_ptr(),f64::from(variant.base),16.0,32.0,1.0,65536.0,stream)};
    if code!=status::OK {return Err(format!("native YaRN RoPE: {code}: {}",last_error()));}
    if prefill_diag_enabled() {eprintln!("ROPE-YARN-NATIVE rows={rows} base={} producer=cuda-polar owner=resident",variant.base);}
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_switch_and_exact_checkpoint_parameters_select_yarn() {
        for value in [None,Some(""),Some("0"),Some("off"),Some("false")] {assert_eq!(parse(value),Ok(false));}
        for value in [Some("1"),Some("on"),Some("true")] {assert_eq!(parse(value),Ok(true));}
        assert!(parse(Some("unknown")).is_err());
        let yarn=RopeVariant::yarned(160000.0,YarnParams {factor:16.0,beta_fast:32.0,beta_slow:1.0,orig_max:65536.0});
        assert_eq!(select(false,yarn),Ok(false));assert_eq!(select(true,yarn),Ok(true));
        assert_eq!(select(true,RopeVariant::plain(10000.0)),Ok(false));
        let expected=[160000.0f32,16.0,32.0,1.0,65536.0];
        for index in 0..5 {
            for bad in [0.0,-1.0,f32::NAN,f32::INFINITY,expected[index]+1.0] {
                let mut p=expected;p[index]=bad;
                let wrong=RopeVariant::yarned(p[0],YarnParams {factor:p[1],beta_fast:p[2],beta_slow:p[3],orig_max:p[4]});
                assert!(select(true,wrong).is_err());assert_eq!(select(false,wrong),Ok(false));
            }
        }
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
