//! Weight-free numerical and layout probe for the two native Mega mHC SF outputs.

use std::ffi::c_void;
use std::process::ExitCode;
use ds41f_sys::abi::{dtype,status,Tensor};
use crate::layer0::Buffer;

extern "C" {
    fn d41f_mega_mhc_bridge(inputs: *const *const Tensor, ni: i32,
        outputs: *const *mut Tensor, no: i32, hc_eps: f32, norm_eps: f32,
        block_m: i32, stream: *mut c_void) -> i32;
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn logical_sf(raw: &[u8], n: usize, words: usize, pitch: usize, column: bool) -> Result<Vec<u32>,String> {
    let elements = if column {pitch*words} else {n*words};
    if raw.len()!=elements*4 || (column && pitch<n) {return Err("SF backing span mismatch".into());}
    let mut values=Vec::with_capacity(n*words);
    for t in 0..n {for w in 0..words {
        let at=if column {w*pitch+t} else {t*words+w};
        values.push(u32::from_le_bytes(raw[4*at..4*at+4].try_into().unwrap()));
    }}
    Ok(values)
}

fn output_buffers(n: usize, column: bool) -> (Vec<Buffer>,Vec<Tensor>) {
    let h=5120;let pitch=n.div_ceil(4)*4;let shared=n.div_ceil(16)*128;
    let mut buffers=vec![Buffer::zeros(&[n,4,h],dtype::BF16),
        Buffer::zeros(&[n,4,1],dtype::F32),Buffer::zeros(&[n,4,1],dtype::F32),
        Buffer::zeros(&[n,4,4],dtype::F32),Buffer::zeros(&[n,h],dtype::BF16),
        Buffer::zeros(&[n,h],dtype::FP8_E4M3)];
    if column {buffers.push(Buffer::zeros(&[h/128,pitch],dtype::I32));}
    else {
        buffers.push(Buffer::zeros(&[n,h/128],dtype::I32));
        buffers.push(Buffer::zeros(&[h/128,shared],dtype::I32));
    }
    let mut descriptors:Vec<_>=buffers.iter().map(|v| v.tensor).collect();
    if column {descriptors[6]=buffers[6].view(&[pitch,h/128],&[1,pitch as i64]);}
    else {descriptors[7]=buffers[7].view(&[shared,h/128],&[1,shared as i64]);}
    (buffers,descriptors)
}

pub fn run(args: &[String]) -> ExitCode {
    let probe=|| -> Result<serde_json::Value,String> {
        let n=match args {
            []=>16,
            [flag,value] if flag=="--m"=>value.parse::<usize>().map_err(|_|"Invalid m".to_owned())?,
            _=>return Err("usage: mhc-layout-probe --m 1|16|512|1024".into()),
        };
        if ![1,16,512,1024].contains(&n) || !crate::cudamem::device_mode() {
            return Err("mhc-layout-probe requires CUDA device buffers and a supported m".into());
        }
        crate::layer0::init_backend()?;
        let h=5120;let words=h/128;let pitch=n.div_ceil(4)*4;
        // Exact BF16 values with distinct token/group amplitudes expose a transposed SF table.
        let features:Vec<f32>=(0..n*h).map(|at| {
            let t=at/h;let k=at%h;let group=k/32;let word=k/128;
            let exponent=((3*t+2*word+group%4)%5) as i32-2;
            let sign=if (t+k)%2==0 {1.0} else {-1.0};
            sign*2.0f32.powi(exponent)*(1.0+(k%16) as f32/16.0)
        }).collect();
        let mut residual=Vec::with_capacity(n*4*h*2);
        for t in 0..n {for _ in 0..4 {for &v in &features[t*h..(t+1)*h] {
            let b=(v.to_bits()>>16) as u16;
            if crate::tapio::bf16_to_f32(b)!=v {return Err("Fixture was not exactly BF16".into());}
            residual.extend_from_slice(&b.to_le_bytes());
        }}}
        let mut comb=vec![0f32;n*16];
        for t in 0..n {for i in 0..4 {comb[t*16+i*4+i]=1.0;}}
        let norm_weight:Vec<u8>=(0..h).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let inputs=vec![Buffer::zeros(&[n,h],dtype::BF16),
            Buffer::from_bytes(&[n,4,h],dtype::BF16,residual),
            Buffer::from_bytes(&[n,4,1],dtype::F32,f32_bytes(&vec![0.25;n*4])),
            Buffer::zeros(&[n,4,1],dtype::F32),
            Buffer::from_bytes(&[n,4,4],dtype::F32,f32_bytes(&comb)),
            Buffer::zeros(&[24,4*h],dtype::F32),
            Buffer::from_bytes(&[3],dtype::F32,f32_bytes(&[1.0;3])),
            Buffer::zeros(&[24],dtype::F32),
            Buffer::from_bytes(&[h],dtype::BF16,norm_weight)];
        let input_ptrs:Vec<_>=inputs.iter().map(|v| v.ptr()).collect();
        let (row,mut row_desc)=output_buffers(n,false);
        let (column,mut column_desc)=output_buffers(n,true);
        for a in &row {for b in &column {
            let x=a.tensor.data as usize;let y=b.tensor.data as usize;
            if x<y+b.bytes_len() && y<x+a.bytes_len() {return Err("Two live output sets overlap".into());}
        }}
        let capture_requests=std::env::var("R9_CAPTURE_NATIVE_REQUESTS").ok().as_deref()==Some("1");
        let mut request_errors=Vec::new();
        for (descriptors,bm) in [(&mut row_desc,16),(&mut column_desc,0)] {
            let outputs:Vec<_>=descriptors.iter_mut().map(|v| v as *mut Tensor).collect();
            // SAFETY: all data owners and descriptor tables remain live through both calls and reads.
            let code=unsafe {d41f_mega_mhc_bridge(input_ptrs.as_ptr(),9,outputs.as_ptr(),outputs.len() as i32,
                1e-20,1e-20,bm,ds41f_shim::stream::entry_or_refuse("d41f_mega_mhc_bridge"))};
            if code!=status::OK {
                let error=format!("native mHC layout: {code}: {}",crate::layer0::last_error());
                if !capture_requests {return Err(error);}
                request_errors.push(error);
            }
        }
        if !request_errors.is_empty() {return Err(request_errors.join("; "));}
        for index in 0..6 {
            let a=row[index].read()?;let b=column[index].read()?;
            if a!=b {return Err(format!("Native common output {index} differs between SF modes"));}
            if [1,2,3].contains(&index) && a.chunks_exact(4).any(|v|!f32::from_le_bytes(v.try_into().unwrap()).is_finite()) {
                return Err("Nonfinite native coefficient".into());
            }
        }
        let sf_row=logical_sf(&row[6].read()?,n,words,n,false)?;
        let sf_column=logical_sf(&column[6].read()?,n,words,pitch,true)?;
        if sf_row!=sf_column {return Err("Native logical SF words differ".into());}
        if sf_row.iter().all(|v|*v==sf_row[0]) || (n>1 && sf_row.chunks_exact(words).all(|v|v==&sf_row[..words])) {
            return Err("Fixture did not expose token/group SF variation".into());
        }
        let normalized=row[4].read()?;let mut max_c=0f64;
        for t in 0..n {
            let expected=&features[t*h..(t+1)*h];
            let rms=(expected.iter().map(|v|(*v as f64).powi(2)).sum::<f64>()/h as f64+1e-20).sqrt();
            let mut ds=0f64;let mut rs=0f64;
            for k in 0..h {
                let at=2*(t*h+k);let bits=u16::from_le_bytes(normalized[at..at+2].try_into().unwrap());
                let actual=crate::tapio::bf16_to_f32(bits) as f64;let truth=expected[k] as f64/rms;
                if !actual.is_finite() {return Err("Nonfinite native BF16 norm".into());}
                ds+=(actual-truth).powi(2);rs+=truth*truth;
            }
            max_c=max_c.max((ds/rs).sqrt());
        }
        if max_c>3e-3 {return Err(format!("Native norm failed the independent fixture C gate: {max_c}"));}
        let fp8=row[5].read()?;
        if fp8.iter().any(|v|v&127==127) || fp8.iter().all(|v|v&127==0) {return Err("Invalid native FP8 fixture".into());}
        Ok(serde_json::json!({"m":n,"hidden":h,"device":"cuda","common_outputs_bit_identical":true,
            "logical_sf_words_equal":true,"nonconstant_sf":true,"gemm_sf_pitch":pitch,
            "compared_sf_words":n*words,"independent_norm_max_C":max_c,"all_checks_passed":true}))
    };
    match probe() {
        Ok(value)=>{println!("MHC-LAYOUT-PROBE {value}");ExitCode::SUCCESS}
        Err(error)=>{eprintln!("MHC-LAYOUT-PROBE FAILED: {error}");ExitCode::FAILURE}
    }
}

#[path = "mhc_actual_probe.rs"]
mod actual;

pub(crate) fn run_actual(args:&[String])->ExitCode {actual::run(args)}

#[cfg(test)]
mod tests {
    use super::*;
    extern "C" {
        fn d41f_mega_mhc_bridge_validate(inputs: *const *const Tensor, ni: i32,
            outputs: *const *mut Tensor, no: i32, hc_eps: f32, norm_eps: f32, bm: i32) -> i32;
        fn d41f_mega_mhc_ffn_validate(inputs: *const *const Tensor, ni: i32,
            outputs: *const *mut Tensor, no: i32, hc_eps: f32, norm_eps: f32, bm: i32) -> i32;
    }
    #[test]
    fn sf_gate_uses_logical_rows_and_rejects_wrong_pitch_or_last_word() {
        let row=[10u32,11,12,20,21,22];
        let column=[10u32,20,999,999,11,21,999,999,12,22,999,999];
        let bytes=|v:&[u32]| v.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>();
        let raw=bytes(&column);
        assert_eq!(logical_sf(&raw,2,3,4,true).unwrap(),row);
        assert!(logical_sf(&raw,2,3,2,true).is_err());
        assert!(logical_sf(&raw[..raw.len()-4],2,3,4,true).is_err());
        let mut wrong=column;wrong[9]=23;
        assert_ne!(logical_sf(&bytes(&wrong),2,3,4,true).unwrap(),row);
    }
    #[test]
    fn native_gemm_sf_contract_preserves_full_padded_storage() {
        let n=17;let h=5120;
        let specs=[(vec![n,h],dtype::BF16),(vec![n,4,h],dtype::BF16),
            (vec![n,4,1],dtype::F32),(vec![n,4,1],dtype::F32),(vec![n,4,4],dtype::F32),
            (vec![24,4*h],dtype::F32),(vec![3],dtype::F32),(vec![24],dtype::F32),(vec![h],dtype::BF16),
            (vec![n,4,h],dtype::BF16),(vec![n,4,1],dtype::F32),(vec![n,4,1],dtype::F32),
            (vec![n,4,4],dtype::F32),(vec![n,h],dtype::BF16),(vec![n,h],dtype::FP8_E4M3),
            (vec![h/128,20],dtype::I32)];
        let owners:Vec<_>=specs.iter().map(|(s,d)|Buffer::host(s,*d)).collect();
        let inputs:Vec<_>=owners[..9].iter().map(|v|v.ptr()).collect();
        let mut descriptors:Vec<_>=owners[9..].iter().map(|v|v.tensor).collect();
        descriptors[6]=owners[15].view(&[20,h/128],&[1,20]);
        let validate=|out:&mut [Tensor],bm:i32| {
            let pointers:Vec<_>=out.iter_mut().map(|v|v as *mut Tensor).collect();
            // SAFETY: this entry only validates caller-owned descriptors and spans.
            unsafe {d41f_mega_mhc_bridge_validate(inputs.as_ptr(),9,pointers.as_ptr(),7,1e-20,1e-20,bm)}
        };
        assert_eq!(validate(&mut descriptors,0),status::OK);
        assert_ne!(validate(&mut descriptors,16),status::OK);
        let mut wrong=descriptors.clone();wrong[6].shape[0]=17;
        assert_ne!(validate(&mut wrong,0),status::OK);
        wrong=descriptors.clone();wrong[6].stride[1]=17;
        assert_ne!(validate(&mut wrong,0),status::OK);
        wrong=descriptors.clone();wrong[6].data=owners[0].tensor.data;
        assert_ne!(validate(&mut wrong,0),status::OK);
        let pointers:Vec<_>=descriptors.iter_mut().map(|v|v as *mut Tensor).collect();
        // The legacy eight-output FFN entry must keep refusing seven outputs.
        assert_eq!(unsafe {d41f_mega_mhc_ffn_validate(inputs.as_ptr(),9,pointers.as_ptr(),7,1e-20,1e-20,0)},status::ERR_INVALID);
        if crate::layer0::backend_name()!="vendor" {
            assert_eq!(unsafe {d41f_mega_mhc_bridge(inputs.as_ptr(),9,pointers.as_ptr(),7,1e-20,1e-20,0,
                std::ptr::null_mut())},status::ERR_BACKEND);
        }
    }
}
