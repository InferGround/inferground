//! Default-off lifetime extension of mHC coefficient CPU taps already read by replay.

use super::DecodeOutcome;
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub(super) const MHC_TAPS:[&str;6]=["t02_mix_pre_attn","t02_mix_post_attn","t02_mix_comb_attn",
    "t02_mix_pre_ffn","t02_mix_post_ffn","t02_mix_comb_ffn"];

fn parse(value:Option<&str>)->Result<bool,String> {
    match value {None|Some("")|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err("DS41F_FIRST_DECODE_MHC_EXPORT must be0 or1".into())}
}
pub(super) fn requested()->Result<bool,String> {parse(std::env::var("DS41F_FIRST_DECODE_MHC_EXPORT").ok().as_deref())}

struct Point {name:String,shape:Vec<usize>,bytes:Vec<u8>}
pub(super) struct Capture {position:usize,input_token:usize,points:Vec<Point>}

fn checked_point(layer:usize,name:&str,bytes:&[u8])->Result<Point,String> {
    if !MHC_TAPS.contains(&name) {return Err("Unknown existing mHC coefficient tap".into());}
    let width=if name.contains("_comb_") {16} else {4};
    if bytes.len()!=width*4 || bytes.chunks_exact(4).any(|c|!f32::from_le_bytes(c.try_into().unwrap()).is_finite()) {
        return Err(format!("L{layer:02}_{name}: incomplete or nonfinite F32 coefficient evidence"));
    }
    Ok(Point{name:format!("L{layer:02}_{name}"),shape:vec![1,width],bytes:bytes.to_vec()})
}

pub(super) fn capture(outcome:&DecodeOutcome,position:usize,input_token:usize)->Result<Capture,String> {
    if outcome.layers.len()!=40 || position>=16384 || input_token>=129280 {return Err("mHC export requires fixed40 layers and bounded position/token".into());}
    let mut points=Vec::with_capacity(240);
    for (layer,result) in outcome.layers.iter().enumerate() {
        for name in MHC_TAPS {
            let bytes=result.taps.get(name).ok_or_else(||format!("Missing already-read CPU mHC L{layer:02}_{name}"))?;
            points.push(checked_point(layer,name,bytes)?);
        }
    }
    Ok(Capture{position,input_token,points})
}

fn write_new(path:&Path,bytes:&[u8])->Result<(),String> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path).and_then(|mut f|f.write_all(bytes)).map_err(|e|format!("{}: {e}",path.display()))
}

impl Capture {
    pub(super) fn write_to(&self,out:&Path)->Result<(),String> {
        let folder=out.join("first-decode-mhc");std::fs::create_dir(&folder).map_err(|e|format!("{}: {e}",folder.display()))?;
        let mut points=Vec::with_capacity(240);
        for p in &self.points {
            let file=folder.join(format!("{}.bin",p.name));write_new(&file,&p.bytes)?;
            points.push(json!({"name":p.name,"dtype":"f32-le","shape":p.shape,"bytes":p.bytes.len(),"path":file,"sha256":crate::tapio::sha256_hex(&p.bytes)}));
        }
        let record=json!({"state":"EXISTING_FIRST_DECODE_MHC_CPU_BYTES_EXPORTED","position":self.position,"input_token":self.input_token,
            "decode_step":0,"points":points,"new_gpu_reads":false,"new_gpu_arithmetic":false,"reevaluated_inputs":false,
            "layout":"Existing F32 pre/post[1,4] and comb[1,16]; compare native trailing singleton/4x4 shapes by flattened logical values",
            "qualification":false,"performance_qualification":false});
        write_new(&folder.join("manifest.json"),&serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::DecodedLayer;
    fn fixture()->DecodeOutcome {
        DecodeOutcome{layers:(0..40).map(|_|DecodedLayer{taps:MHC_TAPS.into_iter().map(|name| {
            let width=if name.contains("_comb_") {16} else {4};(name,(0..width).flat_map(|i|(i as f32*0.125+0.25).to_le_bytes()).collect())
        }).collect()}).collect(),steps_ok:Vec::new(),tail_norm:None,logits:None,top2:None,attention:Vec::new(),compressor_steps:Vec::new()}
    }
    #[test]
    fn strict_default0_and_explicit1_modes() {
        for value in [None,Some(""),Some("0")] {assert_eq!(parse(value),Ok(false));}
        assert_eq!(parse(Some("1")),Ok(true));for value in ["2","true","-1","01"] {assert!(parse(Some(value)).is_err());}
    }
    #[test]
    fn complete_rows_accept_and_missing_truncated_nonfinite_unknown_and_bounds_refuse() {
        assert_eq!(capture(&fixture(),16,271).unwrap().points.len(),240);
        let mut bad=fixture();bad.layers[39].taps.remove("t02_mix_comb_ffn");assert!(capture(&bad,16,271).is_err());
        let mut bad=fixture();bad.layers[39].taps.get_mut("t02_mix_comb_ffn").unwrap().pop();assert!(capture(&bad,16,271).is_err());
        let mut bad=fixture();bad.layers[39].taps.get_mut("t02_mix_comb_ffn").unwrap()[60..].copy_from_slice(&f32::NAN.to_le_bytes());assert!(capture(&bad,16,271).is_err());
        assert!(checked_point(0,"unknown",&[0;16]).is_err());assert!(capture(&fixture(),16384,271).is_err());assert!(capture(&fixture(),16,129280).is_err());
    }
    #[test]
    fn complete_export_refuses_existing_outputs_and_missing_parents() {
        let c=capture(&fixture(),16,271).unwrap();
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root=std::env::temp_dir().join(format!("dsv41f-mhc-export-{}-{stamp}",std::process::id()));
        assert!(c.write_to(&root).is_err());std::fs::create_dir(&root).unwrap();c.write_to(&root).unwrap();
        let path=root.join("first-decode-mhc/manifest.json");let saved=std::fs::read(&path).unwrap();let data:serde_json::Value=serde_json::from_slice(&saved).unwrap();
        assert_eq!(data["points"].as_array().unwrap().len(),240);assert!(c.write_to(&root).is_err());assert_eq!(std::fs::read(path).unwrap(),saved);
        std::fs::remove_dir_all(root).unwrap();
    }
}
