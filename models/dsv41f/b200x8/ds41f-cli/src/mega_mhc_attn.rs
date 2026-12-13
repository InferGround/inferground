//! Pinned native shifted Mega mHC from a previous FFN into current attention.

use super::*;

extern "C" {
    fn d41f_mega_mhc_bridge(inputs: *const *const Tensor, num_inputs: i32,
        outputs: *const *mut Tensor, num_outputs: i32,
        hc_norm_eps: f32, rmsnorm_eps: f32, block_m: i32, stream: *mut c_void) -> i32;
    fn d41f_mega_mhc_bridge_fixed_splits(inputs: *const *const Tensor, num_inputs: i32,
        outputs: *const *mut Tensor, num_outputs: i32,
        hc_norm_eps: f32, rmsnorm_eps: f32, block_m: i32, num_splits: i32, stream: *mut c_void) -> i32;
}

/// Fixes the split-K count of the Mega mHC hidden reduction (default 40; `off` keeps DeepGEMM's choice).
pub(crate) const FIXED_SPLITS_ENV: &str = "DS41F_MEGA_MHC_FIXED_SPLITS";

/// The default count: what DeepGEMM picks itself for calls of up to 192 rows (decode and small
/// prefill packs), so those run exactly as with its choice and larger packs get the same
/// per-row arithmetic as a request served alone.
pub(crate) const DEFAULT_FIXED_SPLITS: u32 = 40;

/// The only hidden size the Mega mHC boundary accepts (`execute_inner`, d41f_mega_ffn_validation.h).
const MEGA_MHC_HIDDEN: usize = 5120;

/// DeepGEMM's Mega mHC splits the hidden reduction by a count it picks per call from the
/// row count (40 up to 192 rows, then 27, 20 and 16), so one row's mixes depend on how many
/// rows share the call. Every call, prefill and decode, both boundaries, uses a fixed count
/// instead: [`DEFAULT_FIXED_SPLITS`] unless `DS41F_MEGA_MHC_FIXED_SPLITS=<n>` gives another;
/// `DS41F_MEGA_MHC_FIXED_SPLITS=off` keeps DeepGEMM's choice (`None`). Read once; the serving
/// start checks it, so a bad value stops the start.
pub(crate) fn fixed_splits() -> Result<Option<u32>, String> {
    static VALUE: OnceLock<Result<Option<u32>, String>> = OnceLock::new();
    VALUE.get_or_init(|| match std::env::var(FIXED_SPLITS_ENV) {
        Ok(text) => parse_fixed_splits(Some(&text), MEGA_MHC_HIDDEN),
        Err(std::env::VarError::NotPresent) => parse_fixed_splits(None, MEGA_MHC_HIDDEN),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!("{FIXED_SPLITS_ENV} is not valid UTF-8")),
    }).clone()
}

/// The split count a setting gives: [`DEFAULT_FIXED_SPLITS`] when unset, `None` (DeepGEMM's
/// per-call choice) for `off`. A count must leave every split at least one 64-wide K block
/// (n <= hidden/64) and fit DeepGEMM's split table (n <= 64); the shim checks the same bounds
/// (`d41f_mega_mhc_splits_validate`).
pub(crate) fn parse_fixed_splits(value: Option<&str>, hidden: usize) -> Result<Option<u32>, String> {
    const BLOCK_K: usize = 64;
    const MAX_SPLITS: usize = 64;
    let limit = (hidden / BLOCK_K).min(MAX_SPLITS);
    let text = match value {
        None if DEFAULT_FIXED_SPLITS as usize <= limit => return Ok(Some(DEFAULT_FIXED_SPLITS)),
        None => return Err(format!("{FIXED_SPLITS_ENV}: the default {DEFAULT_FIXED_SPLITS} splits exceed \
            {limit} for a hidden size of {hidden}; set a count or off")),
        Some("off") => return Ok(None),
        Some(text) => text,
    };
    match text.parse::<usize>() {
        Ok(splits) if (1..=limit).contains(&splits) => Ok(Some(splits as u32)),
        _ => Err(format!("{FIXED_SPLITS_ENV}={text:?}: expected off or an integer from 1 to {limit} \
            (at most {MAX_SPLITS} splits, and at most hidden/{BLOCK_K} = {} K blocks); \
            unset gives {DEFAULT_FIXED_SPLITS}, off keeps DeepGEMM's per-call choice", hidden / BLOCK_K)),
    }
}

/// The startup line for a resolved setting: the count and whether it is the default.
pub(crate) fn fixed_splits_line(rank: u16, splits: Option<u32>, set: bool) -> String {
    let source = if set { "env" } else { "default" };
    match splits {
        Some(n) => format!("DS41F-MEGA-MHC-SPLITS rank={rank} splits={n} source={source}"),
        None => format!("DS41F-MEGA-MHC-SPLITS rank={rank} splits=deepgemm source={source}"),
    }
}

/// [`d41f_mega_mhc_bridge_fixed_splits`] on the forward's stream (7 or 8 outputs).
///
/// # Safety
/// The bridge contract: `inputs` holds 9 and `outputs` `num_outputs` live descriptors of
/// caller-owned memory, outputs distinct and kept alive for the stream's work.
#[track_caller]
pub(super) unsafe fn bridge_fixed_splits(inputs: *const *const Tensor, outputs: *const *mut Tensor,
    num_outputs: i32, eps: f32, block_m: i32, splits: u32) -> i32 {
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_mega_mhc_bridge_fixed_splits");
    // SAFETY: forwarded caller contract; `splits` is re-validated by the shim.
    unsafe { d41f_mega_mhc_bridge_fixed_splits(inputs,9,outputs,num_outputs,eps,eps,block_m,splits as i32,stream) }
}

/// The attention-boundary call: today's entry with DeepGEMM's split choice, or the fixed count.
///
/// # Safety
/// As [`bridge_fixed_splits`] with 7 outputs.
#[track_caller]
unsafe fn launch(inputs: &[*const Tensor; 9], outputs: &[*mut Tensor; 7], eps: f32, splits: Option<u32>) -> i32 {
    match splits {
        // SAFETY: forwarded caller contract.
        None => unsafe { d41f_mega_mhc_bridge(inputs.as_ptr(),9,outputs.as_ptr(),7,eps,eps,0,
            ds41f_shim::stream::entry_or_refuse("d41f_mega_mhc_bridge")) },
        // SAFETY: forwarded caller contract.
        Some(splits) => unsafe { bridge_fixed_splits(inputs.as_ptr(),outputs.as_ptr(),7,eps,0,splits) },
    }
}

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| diag_mode(std::env::var("DS41F_MHC_MEGA_ATTN").ok().as_deref()))
}

/// The shifted kernel writes the full contiguous residual, coefficients, and
/// normalized rows before consumers run. FFN's routed SF words are dense too.
#[track_caller]
pub(super) fn output_buffer(role: &'static str, shape: &[usize], dtype: i32) -> Buffer {
    static SKIP_CLEARS: OnceLock<bool> = OnceLock::new();
    let enabled = *SKIP_CLEARS.get_or_init(|| {
        std::env::var("DS41F_R10_SKIP_PROVEN_MEGA_MHC_CLEARS").as_deref() == Ok("1")
    });
    proven_graph_output_with(role, shape, dtype, enabled)
}

pub(super) fn skip_redundant_sf_clear() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DS41F_R10_SKIP_REDUNDANT_MHC_SF_CLEAR").as_deref() == Ok("1")
    })
}

fn gemm_sf_fate(rows: usize, skip_clear: bool) -> crate::decbuf::Fate {
    if skip_clear && rows.is_multiple_of(4) {
        crate::decbuf::Fate::Overwritten
    } else {
        crate::decbuf::Fate::Zeroed
    }
}

#[track_caller]
pub(super) fn sf_buffer(
    role: &'static str, shape: &[usize], fate: crate::decbuf::Fate,
) -> Buffer {
    // The packed walk may not enable decbuf. Its generic fallback always zeros
    // even an overwritten role; use the existing slot-aware constructor here.
    if fate == crate::decbuf::Fate::Overwritten && !crate::decbuf::block_cached(role) {
        Buffer::overwritten(shape, dtype::I32)
    } else {
        crate::decbuf::buffer(role, shape, dtype::I32, fate)
    }
}

fn parameter(weights: &mut Weights, name: &str, shape: &[usize], kind: i32) -> Result<Buffer, String> {
    if let Some(buffer) = weights.resident_tensor(name, shape, kind)? { return Ok(buffer); }
    let weight = weights.get(name)?;
    let expected = if kind == dtype::F32 { DType::F32 } else { DType::Bf16 };
    if weight.shape.as_slice() != shape || weight.dtype != expected {
        return Err(format!("mega mHC attention: invalid parameter {name}: {:?} {:?}", weight.shape, weight.dtype));
    }
    Ok(Buffer::from_bytes(shape, kind, weight.bytes))
}

pub(super) fn execute(geo: &Geo, n: usize, weights: &mut Weights,
    scratch: &mut Scratch, write_input_tap: bool) -> Result<(), String> {
    if n <= 1 { return Err("mega mHC attention prefill requires multiple tokens".into()); }
    execute_inner(geo,n,weights,scratch,write_input_tap)
}

pub(super) fn execute_decode(geo: &Geo, weights: &mut Weights,
    scratch: &mut Scratch, write_input_tap: bool) -> Result<(), String> {
    execute_inner(geo,1,weights,scratch,write_input_tap)
}

fn execute_inner(geo: &Geo, n: usize, weights: &mut Weights,
    scratch: &mut Scratch, write_input_tap: bool) -> Result<(), String> {
    if !cudamem::device_mode() || !ref_arith() || geo.hidden != 5120 || weights.layer() == 0 {
        return Err("mega mHC attention: requires device reference arithmetic at a deferred boundary".into());
    }
    let h = geo.hidden;
    let pitch = n.div_ceil(4) * 4;
    let x = scratch_get(scratch, "moe_out")?;
    let residual = scratch_get(scratch, "trunk_ffn")?;
    let pre = scratch_get(scratch, "ffn_pre")?;
    let post = scratch_get(scratch, "ffn_post")?;
    let comb = scratch_get(scratch, "ffn_comb")?;
    let fn_weight = parameter(weights, "layers.0.hc_attn_fn", &[24, 4*h], dtype::F32)?;
    let scale = parameter(weights, "layers.0.hc_attn_scale", &[3], dtype::F32)?;
    let base = parameter(weights, "layers.0.hc_attn_base", &[24], dtype::F32)?;
    let gamma = parameter(weights, "layers.0.attn_norm.weight", &[h], dtype::BF16)?;
    let residual_out = output_buffer("boundary.mega.residual", &[n, 4, h], dtype::BF16);
    let pre_out = output_buffer("boundary.mega.pre", &[n, 4], dtype::F32);
    let post_out = output_buffer("boundary.mega.post", &[n, 4], dtype::F32);
    let comb_out = output_buffer("boundary.mega.comb", &[n, 4, 4], dtype::F32);
    let bf16 = output_buffer("boundary.mega.norm_bf16", &[n, h], dtype::BF16);
    let fp8 = output_buffer("boundary.mega.norm_fp8", &[n, h], dtype::FP8_E4M3);
    // The original writes each token/word. Preserve zeroed padding when pitch exceeds n.
    let mut sf = sf_buffer(
        "boundary.mega.gemm_sf",
        &[h / 128, pitch],
        gemm_sf_fate(n, skip_redundant_sf_clear()),
    );
    let input_desc = [x.tensor, residual.view(&[n,4,h], &[(4*h) as i64,h as i64,1]),
        pre.view(&[n,4,1], &[4,1,1]), post.view(&[n,4,1], &[4,1,1]),
        comb.view(&[n,4,4], &[16,4,1]), fn_weight.tensor, scale.tensor, base.tensor, gamma.tensor];
    let mut output_desc = [residual_out.tensor, pre_out.view(&[n,4,1], &[4,1,1]),
        post_out.view(&[n,4,1], &[4,1,1]), comb_out.tensor, bf16.tensor, fp8.tensor,
        sf.view(&[pitch,h/128], &[1,pitch as i64])];
    let inputs = input_desc.each_ref().map(|t| t as *const Tensor);
    let outputs = output_desc.each_mut().map(|t| t as *mut Tensor);
    let splits = fixed_splits()?;
    // SAFETY: distinct live output roles and validated full SF storage on one stream.
    let code = unsafe { launch(&inputs,&outputs,geo.eps,splits) };
    if code != status::OK { return Err(format!("d41f_mega_mhc_bridge(attention): {code}: {}", last_error())); }
    if write_input_tap {
        let raw = crate::decbuf::buffer("boundary.mega.input_reevaluated", &[n,h], dtype::BF16, crate::decbuf::Fate::Overwritten);
        // Evidence only: previous pre, not the newly emitted attention pre.
        let trunk = residual_out.view(&[n,4,h], &[(4*h) as i64,h as i64,1]);
        let code = unsafe { ffi::d41f_mhc_pre_apply_mix(&trunk,pre.ptr(),raw.out_ptr(),
            ds41f_shim::stream::entry_or_refuse("d41f_mhc_pre_apply_mix")) };
        if code != status::OK { return Err(format!("mega mHC attention input re-evaluation: {code}: {}",last_error())); }
        scratch.insert("layer_input_attn", raw);
    }
    // Change the owned descriptor's logical shape; retain its storage and full byte length.
    sf.tensor = sf.view(&[n,h/128], &[1,pitch as i64]);
    sf.shape = vec![n,h/128];
    scratch.insert("trunk_attn",residual_out);
    scratch.insert("attn_pre",pre_out); scratch.insert("attn_post",post_out); scratch.insert("attn_comb",comb_out);
    scratch.insert("mega_attn_norm_bf16",bf16); scratch.insert("mega_attn_norm_fp8",fp8); scratch.insert("mega_attn_norm_sf",sf);
    if prefill_diag_enabled() {
        eprintln!("MEGA-MHC-ATTN layer={} previous={} tokens={n} sf_pitch={pitch} eager=true",weights.layer(),weights.layer()-1);
    }
    Ok(())
}

pub(super) fn coeff_taps(n: usize, scratch: &Scratch, write_taps: bool) -> Result<Taps, String> {
    let mut out = Taps::new();
    for (name,key,shape) in [("t02_mix_pre_attn","attn_pre",vec![n,4]),
        ("t02_mix_post_attn","attn_post",vec![n,4]),("t02_mix_comb_attn","attn_comb",vec![n,16])] {
        if tap_needed(write_taps,name) { out.push(f32_tap(name,&shape,&scratch_get(scratch,key)?.f32()?)); }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_clear_retains_attention_padding_and_control() {
        use crate::decbuf::Fate;
        for rows in [1, 2, 3, 5, 17] {
            assert_eq!(gemm_sf_fate(rows, true), Fate::Zeroed);
        }
        for rows in [4, 8, 16, 32, 1024] {
            assert_eq!(gemm_sf_fate(rows, false), Fate::Zeroed);
            assert_eq!(gemm_sf_fate(rows, true), Fate::Overwritten);
        }
    }

    #[test]
    fn scratch_clear_disabled_cache_still_honors_overwrite() {
        use crate::decbuf::Fate;
        let _guard = cudamem::fake::enter_device();
        crate::decbuf::set_test_cache(Some(false));
        cudamem::fake::poison_allocations(true);

        let shape = [40, 4];
        let skip = sf_buffer("test.mega.sf.skip", &shape, Fate::Overwritten);
        let clear = sf_buffer("test.mega.sf.clear", &shape, Fate::Zeroed);
        let skip_bytes = skip.read().unwrap();
        let clear_bytes = clear.read().unwrap();

        drop((skip, clear));
        cudamem::fake::poison_allocations(false);
        crate::decbuf::set_test_cache(None);
        cudamem::fake::leave_device_mode();

        assert_eq!(skip_bytes, vec![0xA5; 640]);
        assert_eq!(clear_bytes, vec![0; 640]);
    }

    #[test]
    fn owned_logical_sf_preserves_padding_strides_and_borrowable_owner() {
        let n = 17; let pitch = 20; let words = 40;
        let mut sf = Buffer::host(&[words,pitch],dtype::I32);
        let full_len = sf.bytes_len();
        sf.tensor = sf.view(&[n,words],&[1,pitch as i64]);
        sf.shape = vec![n,words];
        let borrowed = Buffer::borrowed(&sf);
        assert_eq!(full_len, pitch*words*4);
        assert_eq!(borrowed.bytes_len(), full_len);
        assert_eq!(borrowed.tensor.stride[..2], [1,pitch as i64]);
        assert_eq!(borrowed.shape, [n,words]);
        assert_eq!(borrowed.tensor.data, sf.tensor.data);
    }
}
