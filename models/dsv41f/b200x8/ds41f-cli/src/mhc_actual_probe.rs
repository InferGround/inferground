//! Actual N1 operands through the production native FFN and attention C entries.

use std::ffi::c_void;
use std::io::Write;
use std::path::{Path,PathBuf};
use std::process::ExitCode;
use ds41f_sys::abi::{dtype,status,Tensor};
use serde_json::{json,Value};
use crate::layer0::Buffer;
use super::{d41f_mega_mhc_bridge,logical_sf,output_buffers};

#[path = "mhc_torch_graph_probe.rs"]
mod mhc_torch_graph_probe;

extern "C" {
    fn d41f_mega_mhc_ffn(inputs:*const *const Tensor,ni:i32,outputs:*const *mut Tensor,no:i32,
        hc_eps:f32,norm_eps:f32,block_m:i32,stream:*mut c_void)->i32;
}

const INPUTS:[&str;9]=["x","residual","prev_pre_mix","post_mix","comb_res_mix","fn","mix_scales","mix_bases","rmsnorm_weight"];
const COMMON:[&str;6]=["new_residual","new_prev_mix","new_post_mix","new_comb_res_mix","y_bf16","y_fp8"];

fn checked(spec:&Value)->Result<Vec<u8>,String> {
    let path=spec["path"].as_str().ok_or("Missing captured file path")?;
    let meta=std::fs::symlink_metadata(path).map_err(|e|e.to_string())?;
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len()==0 || meta.len()>4*1024*1024 {return Err("Invalid captured file span/type".into());}
    let raw=std::fs::read(path).map_err(|e|e.to_string())?;
    if spec["bytes"].as_u64().is_some_and(|n|n!=raw.len() as u64) || crate::tapio::sha256_hex(&raw)!=spec["sha256"].as_str().ok_or("Missing captured digest")? {
        return Err("Captured byte count or SHA256 mismatch".into());
    }
    Ok(raw)
}

fn write_new(path:&Path,raw:&[u8])->Result<(),String> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path).and_then(|mut f|f.write_all(raw)).map_err(|e|format!("{}: {e}",path.display()))
}

fn finite(kind:i32,raw:&[u8],elements:usize)->Result<(),String> {
    let width=match kind {dtype::BF16=>2,dtype::F32|dtype::I32=>4,dtype::FP8_E4M3=>1,_=>return Err("Unsupported captured dtype".into())};
    if raw.len()!=elements*width {return Err("Incomplete captured/output logical elements".into());}
    let bad=match kind {
        dtype::BF16=>raw.chunks_exact(2).any(|v|u16::from_le_bytes(v.try_into().unwrap())&0x7f80==0x7f80),
        dtype::F32=>raw.chunks_exact(4).any(|v|!f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
        dtype::FP8_E4M3=>raw.iter().any(|v|v&127==127),
        _=>false,
    };
    if bad {return Err("Nonfinite captured/output value".into());}
    Ok(())
}

fn shape_kind(name:&str)->Result<(Vec<usize>,i32,&'static str),String> {
    Ok(match name {
        "x"|"y_bf16"=>(vec![1,5120],dtype::BF16,"torch.bfloat16"),
        "residual"|"new_residual"=>(vec![1,4,5120],dtype::BF16,"torch.bfloat16"),
        "prev_pre_mix"|"post_mix"|"new_prev_mix"|"new_post_mix"=>(vec![1,4,1],dtype::F32,"torch.float32"),
        "comb_res_mix"|"new_comb_res_mix"=>(vec![1,4,4],dtype::F32,"torch.float32"),
        "fn"=>(vec![24,20480],dtype::F32,"torch.float32"),
        "mix_scales"=>(vec![3],dtype::F32,"torch.float32"),"mix_bases"=>(vec![24],dtype::F32,"torch.float32"),
        "rmsnorm_weight"=>(vec![5120],dtype::BF16,"torch.bfloat16"),
        "y_fp8"=>(vec![1,5120],dtype::FP8_E4M3,"torch.float8_e4m3fn"),
        "y_gemm_sf"|"y_routed_sf"|"y_shared_sf"=>(vec![1,40],dtype::I32,"torch.int32"),
        _=>return Err("Unknown native mHC tensor role".into()),
    })
}

fn scalar_check(s:&Value,column:bool)->Result<(f32,f32,i32),String> {
    for (name,value) in [("hc_mult",4.0),("hc_pre_eps",1e-6),("hc_post_scale",2.0),("sinkhorn_eps",1e-6),
        ("num_sinkhorn_iters",20.0),("rmsnorm_scale",1.0),("shared_sf_block_m",if column {0.0} else {16.0})] {
        if s[name].as_f64()!=Some(value) {return Err(format!("Captured {name} differs from the production ABI constant"));}
    }
    let eps=|name:&str|->Result<f32,String> {
        let value=s[name].as_f64().ok_or("Missing native epsilon")?;let narrowed=value as f32;
        if !value.is_finite() || !narrowed.is_finite() || narrowed<=0.0 {return Err("Invalid captured native epsilon".into());}
        Ok(narrowed)
    };
    Ok((eps("hc_norm_eps")?,eps("rmsnorm_eps")?,if column {0} else {16}))
}

fn scopes(rank:usize)->Result<Vec<String>,String> {
    let layer=match rank {0|1=>3,2=>5,3|4|6=>1,5|7=>2,_=>return Err("Rank outside fixed eight cases".into())};
    let attention=if layer==1 {2} else {layer};
    let mut out=vec!["L00_ffn".to_owned(),format!("L{layer:02}_ffn"),format!("L{attention:02}_attn")];out.sort();Ok(out)
}

pub(super) fn run(args:&[String])->ExitCode {
    let run=||->Result<(),String> {
        let torch_graph = args.len() == 5 && args[4] == "--torch-graph";
        if args.len() != 4 && !torch_graph {
            return Err("usage: mhc-actual-probe --case FILE --out NEW_DIR [--torch-graph]".into());
        }
        let args = &args[..4];
        let mut case=None;let mut output=None;
        for pair in args.chunks_exact(2) {
            match pair[0].as_str() {
                "--case" if case.is_none()=>case=Some(PathBuf::from(&pair[1])),
                "--out" if output.is_none()=>output=Some(PathBuf::from(&pair[1])),
                _=>return Err("Unknown or duplicate actual mHC probe argument".into()),
            }
        }
        if !crate::cudamem::device_mode() {return Err("Actual mHC probe requires real device buffers/backend".into());}
        let case:Value=serde_json::from_slice(&std::fs::read(case.ok_or("Missing case")?).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let rank=case["rank"].as_u64().ok_or("Missing actual rank")? as usize;let expected_scopes=scopes(rank)?;
        let manifest:Value=serde_json::from_slice(&checked(&case["manifest"])?).map_err(|e|e.to_string())?;
        if manifest["state"]!="ACTUAL_FIRST_DECODE_MHC_CALLS_EXPORTED" || manifest["norm_points"]!=80 || manifest["points"].as_array().map(Vec::len)!=Some(130) {
            return Err("Expected complete qualified A85 actual-call capture".into());
        }
        let calls=manifest["native_calls"].as_object().ok_or("Missing actual native calls")?;
        if calls.len()!=3 || expected_scopes.iter().any(|s|!calls.contains_key(s)) {return Err("Actual scopes differ from the fixed native/Engram plan".into());}
        let points=manifest["points"].as_array().ok_or("Missing actual point list")?;
        crate::layer0::init_backend()?;
        let output=output.ok_or("Missing output")?;std::fs::create_dir(&output).map_err(|e|e.to_string())?;
        let mut reports=Vec::new();let mut all_exact=true;
        let mut graph_cases = Vec::new();
        for scope in expected_scopes {
            let call=&calls[&scope];let column=scope.ends_with("_attn");let (hc_eps,norm_eps,block_m)=scalar_check(&call["scalars"],column)?;
            for (name,present) in [("y_gemm_sf",column),("y_routed_sf",!column),("y_shared_sf",!column)] {
                if call["descriptors"][name].is_null()==present {return Err("Captured native optional SF role mismatch".into());}
            }
            let point=|name:&str|->Result<&Value,String> {
                let full=format!("{scope}_{name}");let spec=points.iter().find(|p|p["name"]==full).ok_or_else(||format!("Missing actual {full}"))?;
                let (shape,_,kind)=shape_kind(name)?;let desc=&call["descriptors"][name];
                if spec["shape"]!=json!(shape) || spec["dtype"]!=kind || desc["shape"]!=spec["shape"] || desc["dtype"]!=spec["dtype"] {
                    return Err(format!("Captured {full} descriptor mismatch"));
                }
                Ok(spec)
            };
            let mut input_raw=Vec::new();let mut inputs=Vec::new();
            for name in INPUTS {
                let raw=checked(point(name)?)?;let (shape,kind,_)=shape_kind(name)?;finite(kind,&raw,shape.iter().product())?;
                inputs.push(Buffer::from_bytes(&shape,kind,raw.clone()));input_raw.push(raw);
            }
            let input_pointers:Vec<_>=inputs.iter().map(|b|b.ptr()).collect();
            let mut roles=COMMON.to_vec();roles.push(if column {"y_gemm_sf"} else {"y_routed_sf"});if !column {roles.push("y_shared_sf");}
            if torch_graph {
                let outputs = roles.iter().map(|name| checked(point(name)?)).collect::<Result<Vec<_>, String>>()?;
                graph_cases.push(mhc_torch_graph_probe::Case {
                    scope: scope.clone(), column, scalars: (hc_eps, norm_eps, block_m),
                    inputs: input_raw.clone(), outputs, roles: roles.clone(),
                });
            }
            for variant in ["production_entry","production_entry_repeat"] {
                let (owners,mut descriptors)=output_buffers(1,column);
                let output_pointers:Vec<_>=descriptors.iter_mut().map(|t|t as *mut Tensor).collect();
                let stream=ds41f_shim::stream::entry_or_refuse("mhc-actual-probe");
                // SAFETY: the existing full-output owner helper supplies distinct live buffers;
                // input owners, descriptor tables and stream stay live through all reads.
                let code=unsafe {if column {d41f_mega_mhc_bridge(input_pointers.as_ptr(),9,output_pointers.as_ptr(),7,hc_eps,norm_eps,block_m,stream)}
                    else {d41f_mega_mhc_ffn(input_pointers.as_ptr(),9,output_pointers.as_ptr(),8,hc_eps,norm_eps,block_m,stream)}};
                if code!=status::OK {return Err(format!("Native actual {scope} status {code}: {}",crate::layer0::last_error()));}
                for (index,name) in roles.iter().enumerate() {
                    let expected=checked(point(name)?)?;let raw=owners[index].read()?;
                    let actual=if index>=6 {
                        let words=logical_sf(&raw,1,40,if index==7 {128} else if column {4} else {1},index==7||column)?;
                        words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<u8>>()
                    } else {raw};
                    let (shape,kind,_)=shape_kind(name)?;let elements=shape.iter().product();finite(kind,&actual,elements)?;finite(kind,&expected,elements)?;
                    let width=actual.len()/elements;let different=actual.chunks_exact(width).zip(expected.chunks_exact(width)).filter(|(a,b)|a!=b).count();
                    all_exact&=different==0;let file=output.join(format!("{scope}-{variant}-{name}.bin"));write_new(&file,&actual)?;
                    reports.push(json!({"scope":scope,"variant":variant,"name":name,"different_elements":different,"elements":elements,
                        "path":file,"sha256":crate::tapio::sha256_hex(&actual),"expected_sha256":crate::tapio::sha256_hex(&expected)}));
                }
                for (input,expected) in inputs.iter().zip(&input_raw) {if input.read_dense()?!=*expected {return Err("Native production entry changed an input operand".into());}}
            }
        }
        if reports.len()!=46 {return Err("Incomplete production ABI output coverage".into());}
        let mut report=json!({"state":"ACTUAL_N1_MHC_PRODUCTION_ABI_PROBE_COMPLETE","rank":rank,"actual_calls":6,"output_points":46,
            "all_checks_passed":all_exact,"points":reports,"checkpoint_files_read":false,"input_bytes_unchanged":true,
            "normalized_full_SF_backing":true,"physical_padding_compared":false,"qualification":false,"performance_qualification":false});
        if torch_graph {
            if !all_exact { return Err("Native eager control differs before the graph probe".into()); }
            report["torch_graph"] = mhc_torch_graph_probe::run(rank, &graph_cases)?;
        }
        write_new(&output.join("probe.json"),&serde_json::to_vec_pretty(&report).map_err(|e|e.to_string())?)?;
        if !all_exact {return Err("Native production ABI differs from the actual A85 outputs".into());}
        println!("ACTUAL-MHC-ABI rank={rank} calls=6 output_points=46 all_exact=true");Ok(())
    };
    match run() {Ok(())=>ExitCode::SUCCESS,Err(error)=>{eprintln!("ACTUAL-MHC-ABI FAILED: {error}");ExitCode::FAILURE}}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_finite_logical_values_reject_truncation_last_nan_and_unsupported_dtype() {
        assert!(finite(dtype::F32,&[0;64],16).is_ok());assert!(finite(dtype::I32,&[255;160],40).is_ok());
        assert!(finite(dtype::F32,&[0;63],16).is_err());let mut bad=vec![0;64];bad[60..].copy_from_slice(&f32::NAN.to_le_bytes());assert!(finite(dtype::F32,&bad,16).is_err());
        assert!(finite(dtype::BF16,&[128,127],1).is_err());assert!(finite(dtype::FP8_E4M3,&[127],1).is_err());assert!(finite(-1,&[0;4],1).is_err());
    }
    #[test]
    fn actual_scalars_reject_static_abi_mismatch_and_nonpositive_eps() {
        let good=json!({"hc_mult":4,"hc_pre_eps":1e-6,"hc_post_scale":2,"sinkhorn_eps":1e-6,"num_sinkhorn_iters":20,"rmsnorm_scale":1,
            "shared_sf_block_m":16,"hc_norm_eps":1e-20,"rmsnorm_eps":1e-20});assert!(scalar_check(&good,false).is_ok());assert!(scalar_check(&good,true).is_err());
        let mut bad=good.clone();bad["hc_pre_eps"]=json!(2e-6);assert!(scalar_check(&bad,false).is_err());
        let mut bad=good;bad["rmsnorm_eps"]=json!(0);assert!(scalar_check(&bad,false).is_err());
    }
    #[test]
    fn native_scopes_skip_engram_without_dropping_ffn_and_role_geometry_is_explicit() {
        assert_eq!(scopes(4).unwrap(),["L00_ffn","L01_ffn","L02_attn"]);assert!(scopes(8).is_err());
        assert_eq!(shape_kind("fn").unwrap().0,[24,20480]);assert_eq!(shape_kind("y_shared_sf").unwrap().0,[1,40]);assert!(shape_kind("invented").is_err());
    }
}
