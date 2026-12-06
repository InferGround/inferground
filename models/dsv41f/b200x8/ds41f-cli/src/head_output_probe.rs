//! The compiled BF16/F32 top2 ABI on the actual failed native logits row.
use std::{ffi::c_void,io::Write,path::PathBuf,process::ExitCode};
use ds41f_sys::abi::{dtype,Tensor};
use ds41f_shim::top2::{self,Top2Row};
use crate::layer0::Buffer;
use serde_json::{json,Value};

fn scalar_bits(raw:&[u8])->Result<Value,String> {
    let p=Top2Row::parse(raw)?;
    Ok(json!({"top1":p.top1_index,"top2":p.top2_index,
        "top1_bits":p.top1_value.to_bits(),"top2_bits":p.top2_value.to_bits(),"nonfinite":p.nonfinite}))
}

fn bf16_bytes(raw:&[u8])->Vec<u8> {
    raw.chunks_exact(4).flat_map(|w| {
        let b=u32::from_le_bytes(w.try_into().unwrap());
        let out=if b&0x7fff_ffff>0x7f80_0000 {(b>>16) as u16|0x40}
            else {(b.wrapping_add(0x7fff+((b>>16)&1))>>16) as u16};
        out.to_le_bytes()
    }).collect()
}

fn host_gold(bytes:&[u8],dt:i32,n:usize)->Result<Vec<u8>,String> {
    let words:Vec<u32>=bytes.chunks(4).map(|part| {
        let mut w=[0u8;4];w[..part.len()].copy_from_slice(part);u32::from_le_bytes(w)
    }).collect();
    let row=Tensor::contiguous_1d(words.as_ptr() as *mut c_void,n as i64,dt);
    let mut scalar_words=[0x5a5a5a5au32;5];
    // SAFETY: host input and all scalar owners remain live, with four-byte alignment.
    let mut outputs=unsafe {top2::scalar_views(scalar_words.as_mut_ptr().cast())};
    // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
    unsafe { top2::top2_row_ref(&row,&mut outputs) }?;
    Ok(scalar_words.into_iter().flat_map(u32::to_le_bytes).collect())
}

pub fn run(args:&[String])->ExitCode {
    let run=||->Result<(),String> {
        if args.len()!=4 {return Err("usage: head-output-probe --case FILE --out NEW_JSON".into());}
        let mut case_path=None;let mut output=None;
        for pair in args.chunks_exact(2) {
            match pair[0].as_str() {
                "--case" if case_path.is_none()=>case_path=Some(PathBuf::from(&pair[1])),
                "--out" if output.is_none()=>output=Some(PathBuf::from(&pair[1])),
                _=>return Err("Unknown or duplicate head-output-probe argument".into()),
            }
        }
        if !crate::cudamem::device_mode() || top2::dispatch_kind()!=top2::Dispatch::CompiledKernel {
            return Err("Head output probe requires the compiled CUDA top2 body and device buffers".into());
        }
        if !crate::layer0::head_f32_enabled()? {return Err("Head output probe requires DS41F_HEAD_F32=1".into());}
        let case:Value=serde_json::from_slice(&std::fs::read(case_path.ok_or("Missing case")?)
            .map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let rank=case["rank"].as_u64().filter(|n|*n<8).ok_or("Invalid probe rank")?;
        let spec=&case["row"];let native=std::fs::read(spec["path"].as_str().ok_or("Missing row path")?)
            .map_err(|e|e.to_string())?;
        if native.len()!=129280*4 || spec["bytes"].as_u64()!=Some(native.len() as u64) ||
            spec["sha256"].as_str()!=Some(crate::tapio::sha256_hex(&native).as_str()) {
            return Err("Incomplete or changed actual native logits row".into());
        }
        if native.chunks_exact(4).any(|w|!f32::from_le_bytes(w.try_into().unwrap()).is_finite()) {
            return Err("Actual native logits row is nonfinite".into());
        }
        let mut fixtures=vec![("actual-native",native.clone())];
        let mut late_nan=vec![0f32;256];late_nan[255]=f32::NAN;
        let mut tail=vec![-3f32;257];tail[256]=9.;
        let mut ties=vec![-3f32;1025];ties[256]=9.;ties[1024]=9.;
        for (name,values) in [
            ("one",vec![2f32]),("close",vec![19.821117,19.877035]),
            ("tail257",tail),("ties1025",ties),("nan-other-lane",late_nan),
            ("nonfinite",vec![f32::NAN,f32::NEG_INFINITY,f32::INFINITY,8.,8.]),
            ("all-nan",vec![f32::NAN;3]),("zero-subnormal",vec![-0f32,0.,f32::from_bits(1)]),
        ] {fixtures.push((name,values.into_iter().flat_map(f32::to_le_bytes).collect()));}
        let mut points=Vec::new();
        for (name,f32_data) in &fixtures {
            let n=f32_data.len()/4;
            for dt in [dtype::BF16,dtype::F32] {
                let input=if dt==dtype::F32 {f32_data.clone()} else {bf16_bytes(f32_data)};
                let gold=host_gold(&input,dt,n)?;
                let expected=Top2Row::parse(&gold)?;
                if *name=="actual-native" {
                    let pair=if dt==dtype::F32 {(5613,19734)} else {(1802,5613)};
                    if (expected.top1_index,expected.top2_index)!=pair {
                        return Err("Actual failed-row counterfactual no longer matches its frozen witness".into());
                    }
                }
                for rows in [1usize,2] {
                    let mut backing=Vec::new();
                    if rows==2 {
                        let prefix:Vec<u8>=(0..n).flat_map(|_|999f32.to_le_bytes()).collect();
                        backing.extend(if dt==dtype::F32 {prefix} else {bf16_bytes(&prefix)});
                    }
                    backing.extend_from_slice(&input);
                    let block=Buffer::from_bytes(&[rows,n],dt,backing);
                    let view=crate::layer0::last_logits_row(&block,rows,n);
                    let row=view.as_ref().unwrap_or(&block);
                    let scalars=Buffer::from_bytes(&[5],dtype::I32,vec![0x5a;20]);
                    // SAFETY: device scalar storage spans all five words and remains live.
                    let mut outputs=unsafe {top2::scalar_views(scalars.tensor.data)};
                    // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
                    unsafe { top2::top2_row(row.ptr(),&mut outputs) }?;
                    let actual=scalars.read_dense()?;
                    if actual!=gold {return Err(format!("Typed CUDA top2 differs: {name}, dtype{dt}, rows{rows}"));}
                    points.push(json!({"case":name,"elements":n,"dtype":dt,"rows":rows,
                        "oracle_exact":true,"scalar_sha256":crate::tapio::sha256_hex(&actual),
                        "scalars":scalar_bits(&actual)?}));
                }
            }
        }
        let row=Buffer::from_bytes(&[3],dtype::F32,[1f32,2.,3.].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>());
        let poison=vec![0x5a;20];let mut negative=Vec::new();
        for bad in ["integer","stride","rank","empty","output-dtype"] {
            let mut descriptor=row.tensor;
            let scalars=Buffer::from_bytes(&[5],dtype::I32,poison.clone());
            // SAFETY: output owners remain live; every defect must reject before launch.
            let mut outputs=unsafe {top2::scalar_views(scalars.tensor.data)};
            match bad {
                "integer"=>descriptor.dtype=dtype::I32,
                "stride"=>descriptor.stride[0]=2,
                "rank"=>descriptor.ndim=3,
                "empty"=>descriptor.shape[0]=0,
                "output-dtype"=>outputs[2].dtype=dtype::BF16,
                _=>unreachable!(),
            }
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            if unsafe { top2::top2_row(&descriptor,&mut outputs) }.is_ok() || scalars.read_dense()?!=poison {
                return Err(format!("Invalid typed top2 {bad} launched or changed output"));
            }
            negative.push(json!({"case":bad,"rejected_before_write":true}));
        }
        let report=json!({"state":"NATIVE_HEAD_TYPED_TOP2_PROBE_PASS","rank":rank,"points":points,
            "negative_cases":negative,"native_row_sha256":crate::tapio::sha256_hex(&native),
            "actual_F32_winner":5613,"actual_F32_runner_up":19734,"BF16_counterfactual_winner":1802,
            "both_formats_all_five_scalars_oracle_exact":true,"GEMM_exercised":false,
            "checkpoint_files_read":false,"model_qualification":false,"performance_qualification":false});
        let mut file=std::fs::OpenOptions::new().create_new(true).write(true).open(output.ok_or("Missing output")?)
            .map_err(|e|e.to_string())?;
        file.write_all(&serde_json::to_vec_pretty(&report).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        println!("HEAD-OUTPUT-PROBE {}",json!({"points":36,"negative_cases":5,"rank":rank}));
        Ok(())
    };
    match run() {Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("head-output-probe: {e}");ExitCode::FAILURE}}
}

