//! Controlled DeepInfer/DeepGEMM shifted Mega mHC at the FFN boundary.
//! Other boundaries and decode keep their existing producers.

use super::mega_mhc_attn::output_buffer;
use super::*;

extern "C" {
    fn d41f_mega_mhc_ffn(
        inputs: *const *const Tensor, num_inputs: i32,
        outputs: *const *mut Tensor, num_outputs: i32,
        hc_norm_eps: f32, rmsnorm_eps: f32, block_m: i32, stream: *mut c_void,
    ) -> i32;
    #[cfg(test)]
    fn d41f_mega_mhc_ffn_validate(
        inputs: *const *const Tensor, num_inputs: i32,
        outputs: *const *mut Tensor, num_outputs: i32,
        hc_norm_eps: f32, rmsnorm_eps: f32, block_m: i32,
    ) -> i32;
}

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| diag_mode(std::env::var("DS41F_MHC_MEGA_FFN").ok().as_deref()))
}

/// The FFN-boundary call: today's entry with DeepGEMM's split choice, or the fixed count
/// (`super::mega_mhc_attn::fixed_splits`).
///
/// # Safety
/// The bridge contract with 8 outputs: live descriptors of caller-owned memory, outputs
/// distinct and kept alive for the stream's work.
#[track_caller]
unsafe fn launch(inputs: &[*const Tensor; 9], outputs: &[*mut Tensor; 8], eps: f32, block_m: i32,
    splits: Option<u32>) -> i32 {
    match splits {
        // SAFETY: forwarded caller contract.
        None => unsafe { d41f_mega_mhc_ffn(inputs.as_ptr(),9,outputs.as_ptr(),8,eps,eps,block_m,
            ds41f_shim::stream::entry_or_refuse("d41f_mega_mhc_ffn")) },
        // SAFETY: forwarded caller contract.
        Some(splits) => unsafe {
            super::mega_mhc_attn::bridge_fixed_splits(inputs.as_ptr(),outputs.as_ptr(),8,eps,block_m,splits)
        },
    }
}

fn parameter(weights: &mut Weights, name: &str, shape: &[usize], kind: i32) -> Result<Buffer,String> {
    if let Some(buffer) = weights.resident_tensor(name,shape,kind)? { return Ok(buffer); }
    let weight = weights.get(name)?;
    let expected = if kind == dtype::F32 { DType::F32 } else { DType::Bf16 };
    if weight.shape.as_slice() != shape || weight.dtype != expected {
        return Err(format!("mega mhc ffn: {name} has {:?} {:?}, expected {expected:?} {shape:?}",weight.dtype,weight.shape));
    }
    Ok(Buffer::from_bytes(shape,kind,weight.bytes))
}

pub(super) fn execute(geo: &Geo, n: usize, weights: &mut Weights, scratch: &mut Scratch,
                     write_taps: bool) -> Result<Taps,String> {
    execute_with_inputs(geo, n, weights, scratch, write_taps, None)
}

pub(super) fn execute_with_inputs(
    geo: &Geo, n: usize, weights: &mut Weights, scratch: &mut Scratch,
    write_taps: bool, direct_moe: Option<&DirectMoeInputs>,
) -> Result<Taps, String> {
    if !cudamem::device_mode() || !ref_arith() || geo.hidden != 5120 {
        return Err("mega mhc ffn: requires device reference arithmetic and hidden=5120".into());
    }
    let world = weights.ep().map_or(1,|rank| rank.world);
    let block_args = MoeBlockMArgs {
        num_ranks: world as i32, num_experts: geo.n_routed as i32,
        num_max_tokens_per_rank: weights.forward_capacity().max(n) as i32,
        // MoE tile skew: the same row count the MoE launch asks with, so both use one BLOCK_M.
        num_topk: geo.topk as i32, num_tokens: weights.moe_tile_rows(n) as i32, with_sf: 1,
    };
    let mut block_m = 0;
    // SAFETY: the existing native heuristic reads this local POD and writes one i32.
    let code = unsafe { ffi::d41f_moe_block_m(&block_args,&mut block_m,
        ds41f_shim::stream::entry_or_refuse("d41f_moe_block_m")) };
    if code != status::OK { return Err(format!("mega mhc ffn block_m: {code}: {}",last_error())); }
    if block_m <= 0 { return Err("mega mhc ffn: invalid native block_m".into()); }
    let bm = block_m as usize;
    let shared_rows = n.div_ceil(bm) * bm.div_ceil(128) * 128;
    let h = geo.hidden;
    let x = scratch_get(scratch,"attn_out")?;
    let residual = scratch_get(scratch,"trunk_attn")?;
    let pre = scratch_get(scratch,"attn_pre")?;
    let post = scratch_get(scratch,"attn_post")?;
    let comb = scratch_get(scratch,"attn_comb")?;
    let fn_weight = parameter(weights,"layers.0.hc_ffn_fn",&[24,4*h],dtype::F32)?;
    let scale = parameter(weights,"layers.0.hc_ffn_scale",&[3],dtype::F32)?;
    let base = parameter(weights,"layers.0.hc_ffn_base",&[24],dtype::F32)?;
    let norm_weight = parameter(weights,"layers.0.ffn_norm.weight",&[h],dtype::BF16)?;
    let residual_out = output_buffer("s15.mega.residual", &[n, 4, h], dtype::BF16);
    let pre_out = output_buffer("s15.mega.pre", &[n, 4], dtype::F32);
    let post_out = output_buffer("s15.mega.post", &[n, 4], dtype::F32);
    let comb_out = output_buffer("s15.mega.comb", &[n, 4, 4], dtype::F32);
    let bf16 = output_buffer("s15.mega.norm_bf16", &[n, h], dtype::BF16);
    let (fp8, sf) = if let Some(inputs) = direct_moe {
        (
            Buffer::lease(&inputs.x, &[n, h]),
            Buffer::lease(&inputs.sf, &[n, h / 32]),
        )
    } else {
        (
            output_buffer("s15.mega.norm_fp8", &[n, h], dtype::FP8_E4M3),
            output_buffer("s15.mega.norm_sf", &[n, h / 32], dtype::U8),
        )
    };
    let original_shared = direct_moe.and_then(|inputs| inputs.shared_sf.as_ref());
    let shared = if let Some(shared) = original_shared {
        if shared.shape[0] < shared_rows {
            return Err("Original mHC shared SF backing cannot cover live BLOCK_M pages".into());
        }
        Buffer::borrowed(shared)
    } else {
        // The legacy handoff rebuilds shared SF separately in the MoE wrapper.
        let fate = if super::mega_mhc_attn::skip_redundant_sf_clear() {
            crate::decbuf::Fate::Overwritten
        } else {
            crate::decbuf::Fate::Zeroed
        };
        super::mega_mhc_attn::sf_buffer("s15.mega.shared_sf", &[h / 128, shared_rows], fate)
    };
    let input_desc = [x.tensor,residual.view(&[n,4,h],&[(4*h) as i64,h as i64,1]),
        pre.view(&[n,4,1],&[4,1,1]),post.view(&[n,4,1],&[4,1,1]),
        comb.view(&[n,4,4],&[16,4,1]),fn_weight.tensor,scale.tensor,base.tensor,norm_weight.tensor];
    let mut sf_desc = sf.view(&[n,h/128],&[(h/128) as i64,1]);
    sf_desc.dtype = dtype::I32;
    let mut output_desc = [residual_out.tensor,pre_out.view(&[n,4,1],&[4,1,1]),
        post_out.view(&[n,4,1],&[4,1,1]),comb_out.tensor,bf16.tensor,fp8.tensor,sf_desc,
        if original_shared.is_some() { shared.tensor }
        else { shared.view(&[shared_rows,h/128],&[1,shared_rows as i64]) }];
    let inputs = input_desc.each_ref().map(|t| t as *const Tensor);
    let outputs = output_desc.each_mut().map(|t| t as *mut Tensor);
    let splits = super::mega_mhc_attn::fixed_splits()?;
    // SAFETY: validated descriptors name distinct caller-owned live output roles.
    // Scratch retains every kernel output; the native wrapper pins this stream.
    let code = unsafe { launch(&inputs,&outputs,geo.eps,block_m,splits) };
    if code != status::OK { return Err(format!("d41f_mega_mhc_ffn: {code}: {}",last_error())); }
    if prefill_diag_enabled() {
        eprintln!("MEGA-MHC-FFN layer={} tokens={n} hidden={h} block_m={block_m} eager=true",weights.layer());
    }
    let mut taps = Taps::new();
    if tap_needed(write_taps,"t15_ffn_norm_in") {
        let raw = crate::decbuf::buffer("s15.mega.norm_input_reevaluated",&[n,h],dtype::BF16,crate::decbuf::Fate::Overwritten);
        // Diagnostic re-evaluation, as in DeepInfer; not a captured native operand.
        let trunk = residual_out.view(&[n,4,h],&[(4*h) as i64,h as i64,1]);
        let code = unsafe { ffi::d41f_mhc_pre_apply_mix(&trunk,pre.ptr(),raw.out_ptr(),
            ds41f_shim::stream::entry_or_refuse("d41f_mhc_pre_apply_mix")) };
        if code != status::OK { return Err(format!("mega mhc ffn input re-evaluation: {code}: {}",last_error())); }
        taps.push(bf16_as_f32_tap("t15_ffn_norm_in",&[n,h],&raw.read_dense()?));
    }
    for (name,buffer,shape) in [("t02_mix_pre_ffn",&pre_out,vec![n,4]),
        ("t02_mix_post_ffn",&post_out,vec![n,4]),("t02_mix_comb_ffn",&comb_out,vec![n,16])] {
        if tap_needed(write_taps,name) { taps.push(f32_tap(name,&shape,&buffer.f32()?)); }
    }
    scratch.insert("trunk_ffn",residual_out);
    scratch.insert("ffn_pre",pre_out);scratch.insert("ffn_post",post_out);scratch.insert("ffn_comb",comb_out);
    scratch.insert("mega_ffn_norm_bf16",bf16);scratch.insert("mega_ffn_norm_fp8",fp8);scratch.insert("mega_ffn_norm_sf",sf);
    scratch.insert("mega_ffn_shared_sf",shared);
    Ok(taps)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Vec<Buffer>,[Tensor;9],[Tensor;8]) {
        let n = 17;let h = 5120;
        let specs = vec![(vec![n,h],dtype::BF16),(vec![n,4,h],dtype::BF16),
            (vec![n,4,1],dtype::F32),(vec![n,4,1],dtype::F32),(vec![n,4,4],dtype::F32),
            (vec![24,4*h],dtype::F32),(vec![3],dtype::F32),(vec![24],dtype::F32),(vec![h],dtype::BF16),
            (vec![n,4,h],dtype::BF16),(vec![n,4,1],dtype::F32),(vec![n,4,1],dtype::F32),
            (vec![n,4,4],dtype::F32),(vec![n,h],dtype::BF16),(vec![n,h],dtype::FP8_E4M3),
            (vec![n,h/128],dtype::I32),(vec![h/128,256],dtype::I32)];
        let buffers:Vec<_> = specs.iter().map(|(shape,kind)| Buffer::host(shape,*kind)).collect();
        let inputs = std::array::from_fn(|i| buffers[i].tensor);
        let mut outputs = std::array::from_fn(|i| buffers[9+i].tensor);
        outputs[7] = buffers[16].view(&[256,h/128],&[1,256]);
        (buffers,inputs,outputs)
    }
    fn check(inputs: &[Tensor;9],outputs: &[Tensor;8],eps: f32,bm: i32) -> i32 {
        let ins = inputs.each_ref().map(|t| t as *const Tensor);
        let outs = outputs.each_ref().map(|t| t as *const Tensor as *mut Tensor);
        // SAFETY: validation only reads descriptors and compares their address spans.
        unsafe { d41f_mega_mhc_ffn_validate(ins.as_ptr(),9,outs.as_ptr(),8,eps,1e-20,bm) }
    }
    #[test]
    fn native_boundary_rejects_wrong_layout_and_aliases() {
        let (_owners,inputs,outputs) = fixture();
        assert_eq!(check(&inputs,&outputs,1e-20,16),status::OK);
        let mut bad = inputs;bad[2].dtype = dtype::BF16;
        assert_ne!(check(&bad,&outputs,1e-20,16),status::OK);
        bad = inputs;bad[0].stride[0] += 1;
        assert_ne!(check(&bad,&outputs,1e-20,16),status::OK);
        let mut wrong = outputs;wrong[7].shape[0] = 17;
        assert_ne!(check(&inputs,&wrong,1e-20,16),status::OK);
        wrong = outputs;wrong[0].data = inputs[1].data;
        assert_ne!(check(&inputs,&wrong,1e-20,16),status::OK);
        wrong = outputs;wrong[1].data = outputs[2].data;
        assert_ne!(check(&inputs,&wrong,1e-20,16),status::OK);
        wrong = outputs;wrong[4].data = std::ptr::null_mut();
        assert_ne!(check(&inputs,&wrong,1e-20,16),status::OK);
        assert_ne!(check(&inputs,&outputs,f32::NAN,16),status::OK);
        assert_ne!(check(&inputs,&outputs,1e-20,0),status::OK);
    }
    #[test]
    fn native_boundary_accepts_full_symmetric_shared_sf_storage() {
        let (_owners, inputs, mut outputs) = fixture();
        let pitch = ds41f_weights::moe_layout::num_max_shared_sf_tokens(ENGINE_MAX_TOKENS);
        let shared = Buffer::host(&[40, pitch], dtype::I32);
        outputs[7] = shared.view(&[pitch, 40], &[1, pitch as i64]);
        assert_eq!(check(&inputs, &outputs, 1e-20, 16), status::OK);
        outputs[7].stride[1] -= 1;
        assert_eq!(check(&inputs, &outputs, 1e-20, 16), status::ERR_SHAPE);
        outputs[7].stride[1] += 1;
        outputs[7].data = outputs[6].data;
        assert_eq!(check(&inputs, &outputs, 1e-20, 16), status::ERR_INVALID);
    }
    #[test]
    fn fixed_split_setting_parses_and_refuses_out_of_range_values() {
        use super::super::mega_mhc_attn::{parse_fixed_splits, DEFAULT_FIXED_SPLITS};
        // Unset: the default count, the one DeepGEMM itself picks for calls of up to 192 rows.
        assert_eq!(DEFAULT_FIXED_SPLITS, 40);
        assert_eq!(parse_fixed_splits(None, 5120), Ok(Some(40)));
        // off: DeepGEMM's per-call choice.
        assert_eq!(parse_fixed_splits(Some("off"), 5120), Ok(None));
        for (text, splits) in [("1", 1), ("16", 16), ("40", 40), ("64", 64)] {
            assert_eq!(parse_fixed_splits(Some(text), 5120), Ok(Some(splits)));
        }
        for text in ["0", "65", "80", "81", "-1", "40.0", " 40", "", "forty", "OFF", "none"] {
            let error = parse_fixed_splits(Some(text), 5120).unwrap_err();
            assert!(error.contains("DS41F_MEGA_MHC_FIXED_SPLITS") && error.contains("off or an integer from 1 to 64"),
                "{error}");
        }
        // hidden/64 binds below 64: a 2048-wide reduction has 32 K blocks, below the default.
        assert_eq!(parse_fixed_splits(Some("32"), 2048), Ok(Some(32)));
        assert!(parse_fixed_splits(Some("33"), 2048).unwrap_err().contains("1 to 32"));
        assert!(parse_fixed_splits(None, 2048).unwrap_err().contains("set a count or off"));
        assert_eq!(parse_fixed_splits(Some("off"), 2048), Ok(None));
    }
    #[test]
    fn fixed_split_startup_line_names_the_count_and_its_source() {
        use super::super::mega_mhc_attn::fixed_splits_line;
        assert_eq!(fixed_splits_line(0, Some(40), false), "DS41F-MEGA-MHC-SPLITS rank=0 splits=40 source=default");
        assert_eq!(fixed_splits_line(7, Some(16), true), "DS41F-MEGA-MHC-SPLITS rank=7 splits=16 source=env");
        assert_eq!(fixed_splits_line(3, None, true), "DS41F-MEGA-MHC-SPLITS rank=3 splits=deepgemm source=env");
    }
    #[test]
    fn fixed_split_setting_reaches_the_split_count_and_off_keeps_the_heuristic() {
        use super::super::mega_mhc_attn::parse_fixed_splits;
        let (_owners,inputs,outputs) = fixture();
        let ins = inputs.each_ref().map(|t| t as *const Tensor);
        let outs = outputs.each_ref().map(|t| t as *const Tensor as *mut Tensor);
        if crate::layer0::backend_name() == "vendor" { return; }
        // The mock shim validates the call and names the entry and count it would run.
        // SAFETY: host descriptors; the mock backend validates and refuses without touching data.
        let run = |splits| unsafe { launch(&ins,&outs,1e-20,16,splits) };
        assert_eq!(run(parse_fixed_splits(Some("off"), 5120).unwrap()), status::ERR_BACKEND);
        assert_eq!(last_error(), "mega mhc ffn requires the vendor backend");
        // Unset: the default count reaches the fixed entry.
        assert_eq!(run(parse_fixed_splits(None, 5120).unwrap()), status::ERR_BACKEND);
        assert_eq!(last_error(), "mega mhc bridge with 40 fixed splits requires the vendor backend");
        for splits in [1, 16, 40, 64] {
            let setting = splits.to_string();
            assert_eq!(run(parse_fixed_splits(Some(&setting), 5120).unwrap()), status::ERR_BACKEND);
            assert_eq!(last_error(), format!("mega mhc bridge with {splits} fixed splits requires the vendor backend"));
        }
        // The shim refuses a count the parser would have refused, with the bounds in the message.
        for splits in [0, 65, 81] {
            assert_eq!(run(Some(splits)), status::ERR_INVALID);
            assert!(last_error().contains("outside 1..64"), "{}", last_error());
        }
    }
    #[test]
    fn native_boundary_refuses_missing_pointer_tables() {
        // SAFETY: null tables must be rejected before any dereference.
        assert_eq!(unsafe { d41f_mega_mhc_ffn_validate(std::ptr::null(),9,std::ptr::null(),8,
            1e-20,1e-20,16) },status::ERR_INVALID);
    }
}
