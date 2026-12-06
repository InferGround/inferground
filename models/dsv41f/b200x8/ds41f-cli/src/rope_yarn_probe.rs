//! Weight-free bitwise probe of the pinned CUDA F32 YaRN RoPE cache producer.

use std::ffi::c_void;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use ds41f_sys::abi::{dtype,status,Tensor};
use crate::layer0::Buffer;

extern "C" {
    fn d41f_rope_cache_yarn(output: *mut Tensor, base: f64, factor: f64, beta_fast: f64, beta_slow: f64, original_max: f64, stream: *mut c_void) -> i32;
    #[cfg(test)]
    fn d41f_rope_cache_yarn_validate(output: *const Tensor, base: f64, factor: f64, beta_fast: f64, beta_slow: f64, original_max: f64) -> i32;
}

fn checked_difference(actual: &[u8], expected: &[u8], rows: usize) -> Result<(usize,Option<usize>),String> {
    if rows==0 || actual.len()!=rows*64*4 || expected.len()!=actual.len() {
        return Err("RoPE comparison requires complete nonempty F32 rows".into());
    }
    let mut different=0;let mut first=None;
    for (index,(a,b)) in actual.chunks_exact(4).zip(expected.chunks_exact(4)).enumerate() {
        if !f32::from_le_bytes(a.try_into().unwrap()).is_finite() || !f32::from_le_bytes(b.try_into().unwrap()).is_finite() {
            return Err("RoPE comparison rejects nonfinite values".into());
        }
        if a!=b {different+=1;if first.is_none(){first=Some(index);}}
    }
    Ok((different,first))
}

fn resident_bytes_probe(reference: &[u8]) -> Result<(Vec<u8>,serde_json::Value),String> {
    let variant=crate::ref_layer0::RopeVariant::yarned(160000.0,crate::ref_layer0::YarnParams {factor:16.0,beta_fast:32.0,beta_slow:1.0,orig_max:65536.0});
    if !crate::layer0::rope_yarn_native_requested()? {
        return Err("Resident probe requires DS41F_ROPE_YARN_NATIVE=1".into());
    }
    let mut owner=crate::layer0::KvNormResident::default();
    let first=owner.cos_sin(variant,1,1)?;
    checked_difference(&first.read_dense()?,&reference[..64*4],1).and_then(|d|
        if d.0==0 {Ok(())} else {Err("Resident first row differs".into())})?;
    let table=owner.cos_sin(variant,16,17)?;
    if table.tensor.data==first.tensor.data {return Err("Growing owner reused its still-live predecessor".into());}
    let initial=table.read_dense()?;
    if checked_difference(&initial,&reference[..16*64*4],16)?.0!=0 {return Err("Resident YaRN table differs".into());}
    let prefix=owner.cos_sin(variant,1,17)?;
    if prefix.tensor.data!=table.tensor.data || prefix.bytes_len()!=64*4 {return Err("Resident cache hit is not the correct prefix".into());}
    let base=crate::ref_layer0::RopeVariant::plain(10000.0);
    let other=owner.cos_sin(base,16,17)?;
    if other.tensor.data==table.tensor.data {return Err("Base and YaRN owners alias".into());}
    let want=if crate::layer0::rope_base_native_requested()? {
        let direct=Buffer::zeros(&[16,64],dtype::F32);
        extern "C" {fn d41f_rope_cache_base(output:*mut Tensor,base:f64,stream:*mut c_void)->i32;}
        // SAFETY: the direct comparison owns its full F32 table on the entry stream.
        let code=unsafe {d41f_rope_cache_base(direct.out_ptr(),10000.0,
            ds41f_shim::stream::entry_or_refuse("d41f_rope_cache_base"))};
        if code!=status::OK {return Err(format!("Direct Base control failed: {code}"));}
        direct.read_dense()?
    } else {
        crate::layer0::rope_cache_rows(base,16)?.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<u8>>()
    };
    if checked_difference(&other.read_dense()?,&want,16)?.0!=0 {return Err("Base producer changed".into());}
    if table.read_dense()?!=initial {return Err("Base construction overwrote live YaRN bytes".into());}
    let last_capacity=owner.cos_sin(variant,17,17)?;
    if last_capacity.tensor.data!=table.tensor.data || checked_difference(&last_capacity.read_dense()?,&reference[..17*64*4],17)?.0!=0 {
        return Err("Resident capacity row is stale or rebuilt".into());
    }
    let grown=owner.cos_sin(variant,512,512)?;
    if grown.tensor.data==table.tensor.data || checked_difference(&grown.read_dense()?,&reference[..512*64*4],512)?.0!=0 {
        return Err("Resident growth failed to publish the complete new table".into());
    }
    // Do not dereference any retired borrowed handle after the owner grows.
    let actual=owner.cos_sin(variant,16,512)?.read_dense()?;
    if actual!=initial {return Err("Growth changed the qualified prefix".into());}
    Ok((actual,serde_json::json!({"initial_rows":1,"logical_rows":16,"first_capacity":17,"grown_capacity":512,
        "cache_hit_address_reused":true,"base_separate_and_unchanged":true,"old_borrows_not_read_after_retirement":true})))
}

pub fn run(args: &[String]) -> ExitCode {
    let probe=|| -> Result<serde_json::Value,String> {
        let mut n=None;let mut reference=None;let mut output=None;let mut producer=None;
        if args.len()%2!=0 {return Err("usage: rope-yarn-probe --m M --reference FILE --out DIR".into());}
        for pair in args.chunks_exact(2) {
            match pair[0].as_str() {
                "--m" if n.is_none()=>n=Some(pair[1].parse::<usize>().map_err(|_|"Invalid m".to_owned())?),
                "--reference" if reference.is_none()=>reference=Some(PathBuf::from(&pair[1])),
                "--out" if output.is_none()=>output=Some(PathBuf::from(&pair[1])),
                "--producer" if producer.is_none()=>producer=Some(pair[1].clone()),
                _=>return Err("Unknown or duplicate rope-yarn-probe argument".into()),
            }
        }
        let n=n.ok_or("Missing --m")?;
        if ![1,16,17,512,1024,4096,16384].contains(&n) || !crate::cudamem::device_mode() {
            return Err("rope-yarn-probe requires CUDA device buffers and a supported m".into());
        }
        let reference=std::fs::read(reference.ok_or("Missing --reference")?).map_err(|e|e.to_string())?;
        if reference.len()!=16384*64*4 || crate::tapio::sha256_hex(&reference)!="98b0675d589c87fc0367210008ced2c5b64b9d14dfb414853dd99ebdf9633d42" {
            return Err("Reference is not the frozen actual CUDA YaRN RoPE table".into());
        }
        let producer=producer.unwrap_or_else(|| "raw".into());
        if producer!="raw" && !(producer=="resident" && n==16) {return Err("Unsupported producer or resident probe m".into());}
        let expected=&reference[..n*64*4];
        crate::layer0::init_backend()?;
        let (bytes,ownership)=if producer=="resident" {resident_bytes_probe(&reference)?} else {
        let actual=Buffer::zeros(&[n,64],dtype::F32);
        // SAFETY: the caller-owned contiguous F32 output remains live through the read.
        let code=unsafe {d41f_rope_cache_yarn(actual.out_ptr(),160000.0,16.0,32.0,1.0,65536.0,
            ds41f_shim::stream::entry_or_refuse("d41f_rope_cache_yarn"))};
        if code!=status::OK {return Err(format!("native RoPE YaRN: {code}: {}",crate::layer0::last_error()));}
            (actual.read_dense()?,serde_json::Value::Null)
        };
        let output=output.ok_or("Missing --out")?;
        std::fs::create_dir_all(&output).map_err(|e|e.to_string())?;
        let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(output.join("rope_f32.bin")).map_err(|e|e.to_string())?;
        file.write_all(&bytes).map_err(|e|e.to_string())?;
        let (different,first)=checked_difference(&bytes,expected,n)?;
        let cpu_control_rejected=if n==16 {
            let cpu=crate::layer0::rope_cache_rows(crate::ref_layer0::RopeVariant::yarned(160000.0,crate::ref_layer0::YarnParams {factor:16.0,beta_fast:32.0,beta_slow:1.0,orig_max:65536.0}),n)?;
            let cpu:Vec<u8>=cpu.iter().flat_map(|v|v.to_le_bytes()).collect();
            let rejected=checked_difference(&cpu,expected,n)?.0>0;
            if !rejected {return Err("Known incorrect CPU construction was not rejected".into());}
            Some(true)
        } else {None};
        let report=serde_json::json!({"m":n,"base":160000,"columns":64,"device":"cuda","schedule":"YaRN",
            "actual_sha256":crate::tapio::sha256_hex(&bytes),"reference_prefix_sha256":crate::tapio::sha256_hex(expected),
            "different_elements":different,"first_difference":first,"all_checks_passed":different==0,
            "cpu_control_rejected":cpu_control_rejected,"no_weights":true,"model_wiring_changed":false,"producer":producer,"ownership":ownership});
        std::fs::write(output.join("probe.json"),serde_json::to_vec_pretty(&report).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        println!("ROPE-YARN-PROBE {report}");
        if different!=0 {return Err(format!("Native RoPE differs at {different} elements, first {first:?}"));}
        Ok(report)
    };
    match probe() {Ok(_)=>ExitCode::SUCCESS,Err(error)=>{eprintln!("rope-yarn-probe: {error}");ExitCode::FAILURE}}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_gate_accepts_truth_and_rejects_last_word_truncation_nonfinite_and_empty() {
        let truth:Vec<u8>=(0..128).flat_map(|i|(0.25+i as f32/32.0).to_le_bytes()).collect();
        assert_eq!(checked_difference(&truth,&truth,2).unwrap(),(0,None));
        let mut wrong=truth.clone();wrong[127*4..].copy_from_slice(&9.0f32.to_le_bytes());
        assert_eq!(checked_difference(&wrong,&truth,2).unwrap(),(1,Some(127)));
        assert!(checked_difference(&truth[..truth.len()-4],&truth,2).is_err());
        wrong[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(checked_difference(&wrong,&wrong,2).is_err());
        assert!(checked_difference(&[],&[],0).is_err());
    }

    #[test]
    fn native_descriptor_rejects_wrong_scalar_layout_dtype_and_address() {
        let owner=Buffer::host(&[17,64],dtype::F32);let valid=owner.tensor;
        // SAFETY: this entry inspects descriptors only and never dereferences data.
        let check=|tensor:&Tensor,base| unsafe {d41f_rope_cache_yarn_validate(tensor,base,16.0,32.0,1.0,65536.0)};
        assert_eq!(check(&valid,160000.0),status::OK);
        for base in [0.0,-1.0,f64::NAN,f64::INFINITY] {assert_ne!(check(&valid,base),status::OK);}
        let mut bad=valid;bad.dtype=dtype::BF16;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.ndim=3;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.stride[0]=65;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.shape[0]=0;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.shape[1]=32;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.shape[0]=(1<<21)+1;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.data=std::ptr::null_mut();assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.data=usize::MAX as *mut c_void;assert_ne!(check(&bad,160000.0),status::OK);
        bad=valid;bad.data=(usize::MAX-3) as *mut c_void;assert_ne!(check(&bad,160000.0),status::OK);
        assert_eq!(unsafe {d41f_rope_cache_yarn_validate(std::ptr::null(),160000.0,16.0,32.0,1.0,65536.0)},status::ERR_INVALID);
    }

    #[cfg(not(feature="cuda-ops"))]
    #[test]
    fn fake_backend_refuses_instead_of_fabricating_a_table() {
        let owner=Buffer::host(&[16,64],dtype::F32);
        let code=unsafe {d41f_rope_cache_yarn(owner.out_ptr(),160000.0,16.0,32.0,1.0,65536.0,std::ptr::null_mut())};
        assert_eq!(code,status::ERR_BACKEND);
    }
    #[test]
    fn checkpoint_parameters_are_independently_validated_before_backend_access() {
        let owner=Buffer::host(&[16,64],dtype::F32);
        let valid=[160000.0,16.0,32.0,1.0,65536.0];
        for index in 0..valid.len() {
            for bad in [0.0,-1.0,f64::NAN,f64::INFINITY,valid[index]+1.0] {
                let mut values=valid;values[index]=bad;
                let code=unsafe {d41f_rope_cache_yarn_validate(&owner.tensor,values[0],values[1],values[2],values[3],values[4])};
                assert_ne!(code,status::OK);
            }
        }
        // The shim bounds the table by the checkpoint's YaRN range (16 x 65536 rows).
        let mut too_long=owner.tensor;too_long.shape[0]=2_097_153;
        assert_ne!(unsafe {d41f_rope_cache_yarn_validate(&too_long,160000.0,16.0,32.0,1.0,65536.0)},status::OK);
    }

}
