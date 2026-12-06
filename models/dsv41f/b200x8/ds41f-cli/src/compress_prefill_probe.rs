//! Captured C2 prefill inputs through the original and native compiler-contract ABIs.
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use ds41f_sys::abi::{dtype, status, Tensor};
use crate::layer0::Buffer;
use serde_json::{json, Value};

extern "C" {
    fn d41f_compress_and_update_state_prefill_native(
        score: *const Tensor, latent: *const Tensor, state_cache: *mut Tensor,
        state_block_idx: *const Tensor, mapping: *const Tensor,
        cu_q: *const Tensor, cu_k: *const Tensor, cu_c: *const Tensor,
        mirror: *const Tensor, out: *mut Tensor, ratio: i32, has_index: i32,
        stream: *mut c_void,
    ) -> i32;
}

fn checked_file(spec: &Value) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(spec["path"].as_str().ok_or("Missing captured path")?)
        .map_err(|e| e.to_string())?;
    if spec["bytes"].as_u64().is_some_and(|n| n != raw.len() as u64)
        || crate::tapio::sha256_hex(&raw) != spec["sha256"].as_str().ok_or("Missing captured digest")? {
        return Err("Captured file length or digest mismatch".into());
    }
    Ok(raw)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::OpenOptions::new().create_new(true).write(true).open(path)
        .and_then(|mut f| f.write_all(bytes)).map_err(|e| e.to_string())
}

fn compare_bf16(actual: &[u8], expected: &[u8]) -> Result<(usize, Option<usize>), String> {
    if actual.is_empty() || actual.len() != expected.len() || actual.len() % 2 != 0 {
        return Err("Incomplete BF16 evidence".into());
    }
    let mut different = 0;
    let mut first = None;
    for (index, (a, b)) in actual.chunks_exact(2).zip(expected.chunks_exact(2)).enumerate() {
        for word in [a, b] {
            if u16::from_le_bytes(word.try_into().unwrap()) & 0x7f80 == 0x7f80 {
                return Err("Nonfinite BF16 evidence".into());
            }
        }
        if a != b { different += 1; first.get_or_insert(index); }
    }
    Ok((different, first))
}

fn probe_arguments(args: &[String]) -> Result<(bool, &[String]), String> {
    let boundaries = args.last().is_some_and(|value| value == "--boundaries");
    let ordinary = &args[..args.len() - usize::from(boundaries)];
    if ordinary.len() != 4 {
        return Err("usage: compress-prefill-probe --case FILE --out NEW_DIR [--boundaries]".into());
    }
    Ok((boundaries, ordinary))
}

fn probe_cases(boundaries: bool) -> Vec<(usize, bool, bool)> {
    let mut cases = vec![(1024,true,true),(1024,false,false),(1023,true,true),(16,true,true)];
    if boundaries {
        cases.extend([1,2,3,127,128,129,511,512,513,1025].into_iter().map(|n| (n,true,true)));
    }
    cases
}

fn captured_source_row(row: usize) -> usize { row % 1024 }

pub fn run(args: &[String]) -> ExitCode {
    let run = || -> Result<(), String> {
        let mut case_path = None;
        let mut output = None;
        let (boundaries, args) = probe_arguments(args)?;
        for pair in args.chunks_exact(2) {
            match pair[0].as_str() {
                "--case" if case_path.is_none() => case_path = Some(PathBuf::from(&pair[1])),
                "--out" if output.is_none() => output = Some(PathBuf::from(&pair[1])),
                _ => return Err("Unknown or duplicate compress-prefill-probe argument".into()),
            }
        }
        let configured_native_math = crate::model40::compress_prefill_native_fast_math()?;
        if !crate::cudamem::device_mode() || !ds41f_shim::kv_norm_rope_device_linked() {
            return Err("C2 prefill probe requires compiled CUDA and device buffers".into());
        }
        let case: Value = serde_json::from_slice(&std::fs::read(case_path.ok_or("Missing case")?)
            .map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let manifest: Value = serde_json::from_slice(&checked_file(&case["producer_manifest"])?)
            .map_err(|e| e.to_string())?;
        let points = manifest["points"].as_array().ok_or("Missing captured producer points")?;
        let spec = |name: &str| -> Result<&Value, String> {
            points.iter().find(|p| p["name"] == name).ok_or_else(|| format!("Missing {name}"))
        };
        if spec("projected")?["shape"] != json!([1024,1024])
            || spec("projected")?["dtype"] != "torch.float32"
            || spec("pooled")?["shape"] != json!([512,512])
            || spec("pooled")?["dtype"] != "torch.bfloat16" {
            return Err("Expected the actual1024-token C2 capture".into());
        }
        let input = checked_file(spec("projected")?)?;
        let golden = checked_file(spec("pooled")?)?;
        if input.len() != 1024*1024*4 || golden.len() != 512*512*2 {
            return Err("Incomplete captured projection or golden".into());
        }
        for word in input.chunks_exact(4) {
            if !f32::from_le_bytes(word.try_into().unwrap()).is_finite() {
                return Err("Nonfinite projected input".into());
            }
        }
        compare_bf16(&golden, &golden)?;
        crate::layer0::init_backend()?;
        let output = output.ok_or("Missing output")?;
        std::fs::create_dir(&output).map_err(|e| e.to_string())?;
        let mut reports = Vec::new();
        let mut full_legacy = None;
        let mut native_bad = false;
        for (n, handoff, block_2d) in probe_cases(boundaries) {
            let total_c = n.div_ceil(2);
            let mut score_bytes = Vec::with_capacity(n*512*4);
            let mut latent_bytes = Vec::with_capacity(n*512*4);
            for row in 0..n {
                let source_row = captured_source_row(row);
                score_bytes.extend_from_slice(&input[source_row*1024*4..(source_row*1024+512)*4]);
                latent_bytes.extend_from_slice(&input[(source_row*1024+512)*4..(source_row+1)*1024*4]);
            }
            let score = Buffer::from_bytes(&[n,512],dtype::F32,score_bytes);
            let latent = Buffer::from_bytes(&[n,512],dtype::F32,latent_bytes);
            let mut expected = vec![0u8;total_c*512*2];
            expected[..(n/2)*512*2].copy_from_slice(&golden[..(n/2)*512*2]);
            let mut expected_state=vec![0u8;4*(n+2)*2*128*4];
            for slice in 0..4 {
                for row in 0..n {
                    let dest=(slice*(n+2)+row)*2*128*4;
                    let source_row=captured_source_row(row);
                    let score_start=(source_row*1024+slice*128)*4;
                    let latent_start=(source_row*1024+512+slice*128)*4;
                    expected_state[dest..dest+128*4].copy_from_slice(&input[score_start..score_start+128*4]);
                    expected_state[dest+128*4..dest+2*128*4].copy_from_slice(&input[latent_start..latent_start+128*4]);
                }
            }
            let mut legacy_state = None;
            for native in [false,true] {
                let (pool,state) = crate::model40::compressor_prefill_call_with_state_mode(
                    &score,&latent,n,total_c,2,false,handoff,block_2d,None,native)?;
                let actual = pool.read_dense()?;
                let state_bytes = state.read_dense()?;
                if state_bytes!=expected_state {
                    return Err("FP32 ring write-back differs from exact source row placement and zero padding".into());
                }
                if native {
                    if legacy_state.as_ref() != Some(&state_bytes) {
                        return Err("Native compiler contract changed FP32 state write-back".into());
                    }
                } else { legacy_state = Some(state_bytes.clone()); }
                let (different,first) = compare_bf16(&actual,&expected)?;
                if n%2!=0 && actual[(total_c-1)*512*2..].iter().any(|b|*b!=0) {
                    return Err("Padded incomplete compression window was not zero-filled".into());
                }
                if native { native_bad |= different != 0; }
                if n == 1024 {
                    if !native {
                        if let Some(old) = &full_legacy {
                            if old != &actual {return Err("Strided and contiguous legacy outputs differ".into());}
                        } else {full_legacy=Some(actual.clone());}
                    }
                    write_new(&output.join(format!("n{n}-handoff{handoff}-native{native}.bf16")),&actual)?;
                }
                reports.push(json!({"n":n,"handoff":handoff,"block_2d":block_2d,"native":native,
                    "pooled_bytes":actual.len(),"pooled_sha256":crate::tapio::sha256_hex(&actual),
                    "different_native_elements":different,"first_difference":first,
                    "state_shape":state.shape,"state_bytes":state_bytes.len(),"state_sha256":crate::tapio::sha256_hex(&state_bytes),
                    "state_source_placement_and_padding_exact":true,"state_legacy_native_equal":native.then_some(true),"last_padded_row_zero":if n%2!=0 {Some(actual[(total_c-1)*512*2..].iter().all(|b|*b==0))} else {None}}));
            }
        }
        // Invalid descriptors and unsupported tuples must leave both writable spans unchanged.
        let score = Buffer::zeros(&[4,128],dtype::F32);
        let latent = Buffer::zeros(&[4,128],dtype::F32);
        let state = Buffer::from_bytes(&[1,6,2,128],dtype::F32,vec![0x5a;6*2*128*4]);
        let out = Buffer::from_bytes(&[2,128],dtype::BF16,vec![0x5a;2*128*2]);
        let idx = Buffer::from_bytes(&[1],dtype::I32,0i32.to_le_bytes().to_vec());
        let mapping = Buffer::zeros(&[2],dtype::I32);
        let cq = Buffer::from_bytes(&[2],dtype::I32,[0i32,4].into_iter().flat_map(i32::to_le_bytes).collect::<Vec<u8>>());
        let cc = Buffer::from_bytes(&[2],dtype::I32,[0i32,2].into_iter().flat_map(i32::to_le_bytes).collect::<Vec<u8>>());
        let before_state = state.read_dense()?;let before_out = out.read_dense()?;
        let mut refusals = Vec::new();
        for bad in ["width","dtype","mirror","output_stride"] {
            let mut x=score.tensor;let mut v=latent.tensor;let mut y=out.tensor;let mut st=state.tensor;
            let mut has_index=0;
            match bad {
                "width"=>x.shape[1]=127,
                "dtype"=>v.dtype=dtype::BF16,
                "mirror"=>has_index=1,
                "output_stride"=>y.stride[0]=129,
                _=>unreachable!(),
            }
            // SAFETY: every owner remains live; each defect must reject before device access.
            let code=unsafe {d41f_compress_and_update_state_prefill_native(
                &x,&v,&mut st,idx.ptr(),mapping.ptr(),cq.ptr(),cq.ptr(),cc.ptr(),
                std::ptr::null(),&mut y,2,has_index,
                ds41f_shim::stream::entry_or_refuse("compress-prefill-probe"))};
            if code==status::OK || state.read_dense()?!=before_state || out.read_dense()?!=before_out {
                return Err(format!("Native prefill invalid{bad} launched or changed output"));
            }
            if bad=="mirror" && code!=status::ERR_UNSUPPORTED {
                return Err("Unsupported native tuple did not reject explicitly".into());
            }
            refusals.push(json!({"case":bad,"status":code,"no_state_or_output_write":true}));
        }
        let point_count=reports.len();
        let report=json!({"state":"NATIVE_C2_PREFILL_ABI_PROBE_COMPLETE","boundary_mode":boundaries,"rank":case["rank"],"points":reports,
            "configured_native_math":configured_native_math,"invalid_cases":refusals,
            "all_native_pooled_golden_exact":!native_bad,"state_writeback_legacy_native_exact":true,
            "input_sha256":crate::tapio::sha256_hex(&input),"checkpoint_files_read":false,
            "model_qualification":false,"performance_qualification":false});
        write_new(&output.join("probe.json"),&serde_json::to_vec_pretty(&report).map_err(|e|e.to_string())?)?;
        println!("COMPRESS-PREFILL-PROBE {}",json!({"all_native_pooled_golden_exact":!native_bad,"points":point_count,"invalid_cases":4}));
        if native_bad {return Err("Native prefill output differs from actual golden; inspect retained probe".into());}
        Ok(())
    };
    match run() {Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("compress-prefill-probe: {e}");ExitCode::FAILURE}}
}

#[cfg(test)]
mod tests {
    #[test]
    fn complete_comparison_refuses_nonfinite_and_tail_corruption() {
        let truth:Vec<u8>=(0..512).flat_map(|_|0x3f80u16.to_le_bytes()).collect();
        assert_eq!(super::compare_bf16(&truth,&truth).unwrap(),(0,None));
        let mut changed=truth.clone();changed[1022..].copy_from_slice(&0x4000u16.to_le_bytes());
        assert_eq!(super::compare_bf16(&changed,&truth).unwrap(),(1,Some(511)));
        changed[1022..].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(super::compare_bf16(&changed,&truth).is_err());
        assert!(super::compare_bf16(&truth[..1022],&truth).is_err());
    }
}


#[cfg(test)]
mod boundary_tests {
    use super::{probe_arguments,probe_cases,captured_source_row};

#[test]
fn old_geometry_is_preserved_and_all_registered_boundaries_are_unique() {
    assert_eq!(probe_cases(false),[(1024,true,true),(1024,false,false),(1023,true,true),(16,true,true)]);
    let cases=probe_cases(true);assert_eq!(cases.len(),14);
    let mut ns:Vec<_>=cases.iter().map(|p|p.0).collect();ns.sort();ns.dedup();
    assert_eq!(ns,[1,2,3,16,127,128,129,511,512,513,1023,1024,1025]);
    let mut unique=cases.clone();unique.sort();unique.dedup();assert_eq!(unique.len(),14);
}
#[test]
fn optional_boundaries_preserves_legacy_arguments_and_refuses_wrong_placement() {
    let base:Vec<String>=["--case","FILE","--out","DIR"].into_iter().map(str::to_owned).collect();
    assert_eq!(probe_arguments(&base).unwrap(),(false,base.as_slice()));
    let mut boundary=base.clone();boundary.push("--boundaries".into());
    assert_eq!(probe_arguments(&boundary).unwrap(),(true,base.as_slice()));
    boundary.push("--boundaries".into());assert!(probe_arguments(&boundary).is_err());
    let mut wrong=vec!["--boundaries".into()];wrong.extend(base);assert!(probe_arguments(&wrong).is_err());
    assert!(probe_arguments(&[]).is_err());
}
#[test]
fn captured_prefix_rows_are_unchanged_and_only_the_incomplete_extension_wraps() {
    for row in 0..1024 {assert_eq!(captured_source_row(row),row);}
    assert_eq!(captured_source_row(1024),0);
    for (n,_,_) in probe_cases(true) {
        assert!(n/2<=512);assert_eq!((n+1)/2-n/2,n%2);
        for row in 0..n {assert!(captured_source_row(row)<1024);}
    }
}

}
