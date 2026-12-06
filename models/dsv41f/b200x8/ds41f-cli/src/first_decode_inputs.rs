//! Default-off lifetime extension of CPU input tap bytes already read by replay.

use super::DecodeOutcome;
use serde_json::{json,Value};
use std::io::Write;
use std::path::Path;

pub(super) const INPUT_TAPS:[&str;5]=["t15_ffn_norm","d16_ffn_cast","d16_ffn_cast_sf","t12_topk_idx","t12_topk_weights"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Selection {
    Off,
    Full,
    FfnNorm,
}

impl Selection {
    pub(super) fn taps(self) -> &'static [&'static str] {
        match self {
            Self::Off => &[],
            Self::Full => &INPUT_TAPS,
            Self::FfnNorm => &["t15_ffn_norm"],
        }
    }
}

fn parse(value: Option<&str>) -> Result<Selection, String> {
    match value {
        None | Some("") | Some("0") => Ok(Selection::Off),
        Some("1") => Ok(Selection::Full),
        Some("ffn-norm") => Ok(Selection::FfnNorm),
        _ => Err("DS41F_FIRST_DECODE_INPUTS must be 0, 1 or ffn-norm".into()),
    }
}

pub(super) fn requested() -> Result<Selection, String> {
    parse(std::env::var("DS41F_FIRST_DECODE_INPUTS").ok().as_deref())
}

struct Point {name:String,dtype:&'static str,shape:Vec<usize>,bytes:Vec<u8>}
pub(super) struct Capture {position:usize,input_token:usize,selection:Selection,points:Vec<Point>}

fn checked_point(layer:usize,name:&str,bytes:&[u8])->Result<Point,String> {
    let (dtype,shape,expected)=match name {
        "t15_ffn_norm"=>("f32-le-bf16-widened",vec![1,5120],5120*4),
        "d16_ffn_cast"=>("fp8-e4m3fn-bytes",vec![1,5120],5120),
        "d16_ffn_cast_sf"=>("ue8m0-bytes",vec![1,160],160),
        "t12_topk_idx"=>("i32-le",vec![1,6],24),
        "t12_topk_weights"=>("f32-le",vec![1,6],24),
        _=>return Err("Unknown existing decode input point".into()),
    };
    if bytes.len()!=expected {return Err(format!("L{layer:02}_{name}: expected{expected} CPU bytes, got{}",bytes.len()));}
    if name=="t15_ffn_norm" || name=="t12_topk_weights" {
        for chunk in bytes.chunks_exact(4) {
            let bits=u32::from_le_bytes(chunk.try_into().unwrap());
            if !f32::from_bits(bits).is_finite() || (name=="t15_ffn_norm" && bits&65535!=0) {
                return Err(format!("L{layer:02}_{name}: invalid finite/BF16-widened CPU evidence"));
            }
        }
    }
    if name=="t12_topk_idx" && bytes.chunks_exact(4).any(|c|!(0..384).contains(&i32::from_le_bytes(c.try_into().unwrap()))) {
        return Err("Existing CPU route index is outside the fixed384 experts".into());
    }
    if name=="d16_ffn_cast" && bytes.iter().any(|b|b&0x7f==0x7f) {return Err("Existing FP8 input contains NaN".into());}
    Ok(Point{name:format!("L{layer:02}_{name}"),dtype,shape,bytes:bytes.to_vec()})
}

pub(super) fn capture(outcome:&DecodeOutcome,position:usize,input_token:usize,selection:Selection)->Result<Capture,String> {
    if selection == Selection::Off {return Err("Decode input capture is disabled".into());}
    if outcome.layers.len()!=40 || position>=16384 || input_token>=129280 {return Err("Decode inputs require fixed40 layers and bounded position/token".into());}
    let mut points=Vec::with_capacity(40 * selection.taps().len());
    for (layer,result) in outcome.layers.iter().enumerate() {
        for &name in selection.taps() {
            let bytes=result.taps.get(name).ok_or_else(||format!("Missing already-read CPU input L{layer:02}_{name}"))?;
            points.push(checked_point(layer,name,bytes)?);
        }
    }
    Ok(Capture{position,input_token,selection,points})
}

fn write_new(path:&Path,bytes:&[u8])->Result<(),String> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path).and_then(|mut f|f.write_all(bytes)).map_err(|e|format!("{}: {e}",path.display()))
}

impl Capture {
    pub(super) fn write_to(&self,out:&Path)->Result<(),String> {
        let folder=out.join("first-decode-inputs");std::fs::create_dir(&folder).map_err(|e|format!("{}: {e}",folder.display()))?;
        let mut points=Vec::with_capacity(self.points.len());
        for p in &self.points {
            let file=folder.join(format!("{}.bin",p.name));write_new(&file,&p.bytes)?;
            points.push(json!({"name":p.name,"dtype":p.dtype,"shape":p.shape,"bytes":p.bytes.len(),"path":file,"sha256":crate::tapio::sha256_hex(&p.bytes)}));
        }
        let state = match self.selection {
            Selection::Full => "EXISTING_FIRST_DECODE_INPUT_CPU_BYTES_EXPORTED",
            Selection::FfnNorm => "EXISTING_FIRST_DECODE_FFN_NORM_CPU_BYTES_EXPORTED",
            Selection::Off => return Err("Decode input capture is disabled".into()),
        };
        let mut record=json!({"state":state,"position":self.position,"input_token":self.input_token,
            "decode_step":0,"points":points,"new_gpu_reads":false,"new_gpu_arithmetic":false,"reevaluated_inputs":false,
            "qualification":false,"performance_qualification":false});
        if self.selection == Selection::Full {
            record["route_index_source"] = json!("Preexisting CPU tap narrows nativeI64 indices toI32; compare with native indices by value");
        }
        write_new(&folder.join("manifest.json"),&serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::DecodedLayer;
    fn fixture()->DecodeOutcome {
        DecodeOutcome{layers:(0..40).map(|_|DecodedLayer{taps:[
            ("t15_ffn_norm",(0..5120).flat_map(|_|1.25f32.to_le_bytes()).collect()),
            ("d16_ffn_cast",vec![0x38;5120]),("d16_ffn_cast_sf",vec![127;160]),
            ("t12_topk_idx",(0..6i32).flat_map(i32::to_le_bytes).collect()),
            ("t12_topk_weights",(0..6).flat_map(|_|0.125f32.to_le_bytes()).collect()),
        ].into_iter().collect()}).collect(),steps_ok:Vec::new(),tail_norm:None,logits:None,top2:None,attention:Vec::new(),compressor_steps:Vec::new()}
    }
    #[test]
    fn strict_default0_and_explicit1_modes() {
        for value in [None,Some(""),Some("0")] {assert_eq!(parse(value),Ok(Selection::Off));}
        assert_eq!(parse(Some("1")),Ok(Selection::Full));
        assert_eq!(parse(Some("ffn-norm")),Ok(Selection::FfnNorm));for value in ["2","true","-1","01"] {assert!(parse(Some(value)).is_err());}
    }
    #[test]
    fn complete_rows_accept_and_missing_truncated_last_word_nonfinite_and_bad_route_refuse() {
        let good=fixture();assert_eq!(capture(&good,16,271,Selection::Full).unwrap().points.len(),200);
        for (name,bytes) in [("d16_ffn_cast_sf",vec![127;159]),("d16_ffn_cast",vec![127;5120]),
            ("t12_topk_idx",vec![255;24]),("t12_topk_weights",vec![0;20])] {
            let mut bad=fixture();bad.layers[39].taps.insert(name,bytes);assert!(capture(&bad,16,271,Selection::Full).is_err());
        }
        let mut bad=fixture();bad.layers[39].taps.remove("t15_ffn_norm");assert!(capture(&bad,16,271,Selection::Full).is_err());
        let mut bad=fixture();bad.layers[39].taps.get_mut("t15_ffn_norm").unwrap()[5119*4..].copy_from_slice(&f32::NAN.to_le_bytes());assert!(capture(&bad,16,271,Selection::Full).is_err());
        assert!(capture(&good,16384,271,Selection::Full).is_err());assert!(capture(&good,16,129280,Selection::Full).is_err());
    }
    #[test]
    fn ffn_norm_observes_all_layers_without_auxiliary_cpu_taps() {
        let mut only_norm = fixture();
        for layer in &mut only_norm.layers {
            layer.taps.retain(|name, _| *name == "t15_ffn_norm");
        }
        for position in [16, 512, 1024] {
            let c = capture(&only_norm, position, 271, Selection::FfnNorm).unwrap();
            assert_eq!(c.points.len(), 40);
            assert_eq!(c.points[39].name, "L39_t15_ffn_norm");
        }
        assert!(capture(&only_norm, 16, 271, Selection::Full).is_err());
        only_norm.layers[39].taps.remove("t15_ffn_norm");
        assert!(capture(&only_norm, 16, 271, Selection::FfnNorm).is_err());
    }
    #[test]
    fn complete_export_refuses_existing_outputs_and_missing_parents() {
        let c=capture(&fixture(),16,271,Selection::Full).unwrap();
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root=std::env::temp_dir().join(format!("dsv41f-input-export-{}-{stamp}",std::process::id()));
        assert!(c.write_to(&root).is_err());std::fs::create_dir(&root).unwrap();c.write_to(&root).unwrap();
        let path=root.join("first-decode-inputs/manifest.json");let saved=std::fs::read(&path).unwrap();let data:Value=serde_json::from_slice(&saved).unwrap();
        assert_eq!(data["points"].as_array().unwrap().len(),200);assert!(c.write_to(&root).is_err());assert_eq!(std::fs::read(path).unwrap(),saved);
        std::fs::remove_dir_all(root).unwrap();
    }
}
