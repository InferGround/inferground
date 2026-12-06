//! Actual captured KV operands through the original and explicit arithmetic ABI.

use std::ffi::c_void;
use std::io::Write;
use std::path::{Path,PathBuf};
use std::process::ExitCode;
use ds41f_sys::abi::{dtype,status,Tensor};
use crate::layer0::{Buffer,KvNormRopeArgs};
use serde_json::{json,Value};

extern "C" {
    fn d41f_kv_norm_rope(args:*const KvNormRopeArgs,stream:*mut c_void)->i32;
    fn d41f_kv_norm_rope_mode(args:*const KvNormRopeArgs,stream:*mut c_void,native_rsqrt:i32)->i32;
}

fn checked_file(spec:&Value)->Result<Vec<u8>,String> {
    let path=spec["path"].as_str().ok_or("Missing captured path")?;
    let raw=std::fs::read(path).map_err(|e|e.to_string())?;
    if crate::tapio::sha256_hex(&raw)!=spec["sha256"].as_str().ok_or("Missing captured digest")? {
        return Err("Captured file digest mismatch".into());
    }
    if let Some(bytes)=spec["bytes"].as_u64() {if raw.len() as u64!=bytes {return Err("Captured byte length mismatch".into());}}
    Ok(raw)
}

fn write_new(path:&Path,raw:&[u8])->Result<(),String> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path).and_then(|mut f|f.write_all(raw)).map_err(|e|e.to_string())
}

fn compare(actual:&[u8],expected:&[u8])->Result<(usize,Option<usize>),String> {
    if actual.len()!=16*512*2 || actual.len()!=expected.len() {return Err("Expected complete16x512 BF16 rows".into());}
    let mut count=0;let mut first=None;
    for (index,(a,b)) in actual.chunks_exact(2).zip(expected.chunks_exact(2)).enumerate() {
        for word in [a,b] {
            let bits=u16::from_le_bytes(word.try_into().unwrap());
            if (bits&0x7f80)==0x7f80 {return Err("Nonfinite BF16 operand/output".into());}
        }
        if a!=b {count+=1;if first.is_none(){first=Some(index);}}
    }
    Ok((count,first))
}

pub fn run(args:&[String])->ExitCode {
    let run=||->Result<(),String> {
        let mut case=None;let mut output=None;
        if args.len()!=4 {return Err("usage: kv-rsqrt-probe --case FILE --out NEW_DIR".into());}
        for pair in args.chunks_exact(2) {
            match pair[0].as_str() {
                "--case" if case.is_none()=>case=Some(PathBuf::from(&pair[1])),
                "--out" if output.is_none()=>output=Some(PathBuf::from(&pair[1])),
                _=>return Err("Unknown or duplicate kv-rsqrt-probe argument".into()),
            }
        }
        if !crate::cudamem::device_mode() || !ds41f_shim::kv_norm_rope_device_linked() {
            return Err("KV rsqrt probe requires the real CUDA entry and device buffers".into());
        }
        let case:Value=serde_json::from_slice(&std::fs::read(case.ok_or("Missing case")?).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let manifest:Value=serde_json::from_slice(&checked_file(&case["manifest"])?).map_err(|e|e.to_string())?;
        let points=manifest["points"].as_array().ok_or("Missing captured points")?;
        let spec=|name:&str|->Result<&Value,String> {points.iter().find(|p|p["name"]==name).ok_or_else(||format!("Missing {name}"))};
        let input=checked_file(spec("swa_input")?)?;
        let weight=checked_file(spec("swa_weight")?)?;
        let captured_positions=checked_file(spec("swa_positions")?)?;
        let mut positions=Vec::with_capacity(64);
        let position_dtype=spec("swa_positions")?["dtype"].as_str().ok_or("Missing position dtype")?;
        let width=match position_dtype {"torch.int32"=>4,"torch.int64"=>8,_=>return Err("Unsupported captured position dtype".into())};
        if captured_positions.len()!=16*width {return Err("Incomplete captured positions".into());}
        for (index,word) in captured_positions.chunks_exact(width).enumerate() {
            let value=if width==4 {i32::from_le_bytes(word.try_into().unwrap()) as i64} else {i64::from_le_bytes(word.try_into().unwrap())};
            if value!=index as i64 {return Err("Captured positions are not the actual0..15 prompt".into());}
            positions.extend_from_slice(&(value as i32).to_le_bytes());
        }
        let rope=checked_file(spec("swa_rope")?)?;
        let truth=checked_file(spec("swa_cast_back")?)?;
        if input.len()!=16*512*2 || weight.len()!=512*2 || positions.len()!=16*4 || rope.len()!=16*64*4 {
            return Err("Captured KV operand geometry is not the qualified fixed case".into());
        }
        if spec("swa_rope")?["dtype"]!="torch.float32" ||
           manifest["swa_parameters"]["norm_eps"].as_f64()!=Some(1e-20) {
            return Err("Captured KV scalar or dtype mismatch".into());
        }
        let port=checked_file(&case["port_swa"])?;
        if port.len()!=16*512*4 {return Err("Port output must be widened BF16".into());}
        let mut old=Vec::with_capacity(16*512*2);
        for word in port.chunks_exact(4) {
            let bits=u32::from_le_bytes(word.try_into().unwrap());
            if bits&65535!=0 {return Err("Port output is not exact BF16 widening".into());}
            old.extend_from_slice(&((bits>>16) as u16).to_le_bytes());
        }
        compare(&input,&input)?;compare(&truth,&truth)?;compare(&old,&old)?;
        crate::layer0::init_backend()?;
        let weight=Buffer::from_bytes(&[512],dtype::BF16,weight);
        let positions=Buffer::from_bytes(&[16],dtype::I32,positions);
        let rope=Buffer::from_bytes(&[16,64],dtype::F32,rope);
        let output=output.ok_or("Missing output")?;
        std::fs::create_dir(&output).map_err(|e|e.to_string())?;
        let mut reports=Vec::new();let mut failed=false;
        for stride in [512usize,1792] {
            let mut padded=vec![0u8;16*stride*2];
            for row in 0..16 {padded[row*stride*2..row*stride*2+1024].copy_from_slice(&input[row*1024..(row+1)*1024]);}
            let owner=Buffer::from_bytes(&[16,stride],dtype::BF16,padded);
            let mut kv=owner.tensor;kv.ndim=3;kv.shape=[16,1,512,0];kv.stride=[stride as i64,512,1,0];
            for (name,mode) in [("legacy",None),("mode0",Some(0)),("native1",Some(1))] {
                let out=Buffer::zeros(&[16,1,512],dtype::BF16);
                let args=KvNormRopeArgs{kv:&kv,weight:weight.ptr(),positions:positions.ptr(),cos_sin_cache:rope.ptr(),out:out.out_ptr(),
                    head_dim:512,rope_dim:64,rope_offset:448,is_neox:0,cast_back:1,num_per_channels:32,norm_eps:1e-20,
                    cache_num_blocks:0,cache_block_size:0,cache_quant:std::ptr::null_mut(),cache_sf:std::ptr::null_mut(),
                    slot_mapping:std::ptr::null(),out_row_offset:std::ptr::null()};
                let stream=ds41f_shim::stream::entry_or_refuse("kv-rsqrt-probe");
                // SAFETY: all operand owners and descriptors remain live on the entry stream.
                let code=unsafe {match mode {None=>d41f_kv_norm_rope(&args,stream),Some(m)=>d41f_kv_norm_rope_mode(&args,stream,m)}};
                if code!=status::OK {return Err(format!("KV probe {name} status {code}: {}",crate::layer0::last_error()));}
                let bytes=out.read_dense()?;let expected=if mode==Some(1) {&truth} else {&old};
                let (different,first)=compare(&bytes,expected)?;failed|=different!=0;
                let file=output.join(format!("stride{stride}-{name}.bf16"));write_new(&file,&bytes)?;
                // The explicit gate must reject without launching or touching output.
                for bad in [-1,2] {
                    let code=unsafe {d41f_kv_norm_rope_mode(&args,stream,bad)};
                    if code!=status::ERR_INVALID || out.read_dense()?!=bytes {return Err("Invalid native mode changed output or status".into());}
                }
                reports.push(json!({"stride":stride,"variant":name,"different_elements":different,"first_difference":first,
                    "path":file,"sha256":crate::tapio::sha256_hex(&bytes),"expected_sha256":crate::tapio::sha256_hex(expected)}));
            }
        }
        let report=json!({"state":"NATIVE_KV_RSQRT_ABI_PROBE_COMPLETE","rank":case["rank"],"points":reports,
            "all_checks_passed":!failed,"invalid_modes_refused_without_write":true,"checkpoint_files_read":false,
            "captured_single_norm_weight_used":true,"model_qualification":false,"performance_qualification":false});
        write_new(&output.join("probe.json"),&serde_json::to_vec_pretty(&report).map_err(|e|e.to_string())?)?;
        println!("KV-RSQRT-PROBE {report}");
        if failed {return Err("Actual KV ABI output differs; inspect the retained full point report".into());}
        Ok(())
    };
    match run() {Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("kv-rsqrt-probe: {e}");ExitCode::FAILURE}}
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_words_are_compared_and_nonfinite_or_truncated_evidence_refuses() {
        let truth:Vec<u8>=(0..8192).flat_map(|_|0x3f80u16.to_le_bytes()).collect();
        assert_eq!(super::compare(&truth,&truth).unwrap(),(0,None));
        let mut wrong=truth.clone();wrong[16382..].copy_from_slice(&0x4000u16.to_le_bytes());
        assert_eq!(super::compare(&wrong,&truth).unwrap(),(1,Some(8191)));
        wrong[16382..].copy_from_slice(&0x7fc0u16.to_le_bytes());assert!(super::compare(&wrong,&truth).is_err());
        assert!(super::compare(&truth[..16382],&truth).is_err());
    }
}
