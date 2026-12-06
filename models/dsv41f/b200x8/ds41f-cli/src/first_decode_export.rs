//! Default-off export of CPU tap bytes that the existing replay already owns.

use super::{DecodedLayer, DecodeOutcome, PrefillCapture};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;

const ENV: &str = "DS41F_FIRST_DECODE_EXPORT";

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{ENV} must be 0 or 1, got {other:?}")),
    }
}

pub(super) fn requested() -> Result<bool, String> {
    parse(std::env::var(ENV).ok().as_deref())
}

struct Point {
    name: String,
    floating: bool,
    bytes: Vec<u8>,
}

pub(super) struct Capture {
    position: usize,
    input_token: usize,
    points: Vec<Point>,
}

fn collect(layers: &[DecodedLayer], position: usize, input_token: usize) -> Result<Capture, String> {
    if layers.len()!=40 || position>=16384 || input_token>=129280 {
        return Err("first decode export requires the fixed40-layer checkpoint and bounded position/token".into());
    }
    let mut points=Vec::with_capacity(200);
    for (layer,result) in layers.iter().enumerate() {
        for name in PrefillCapture::LAYER_TAPS {
            let bytes=result.taps.get(name).ok_or_else(||format!("first decode export missing L{layer:02}_{name}"))?;
            let floating=name!="t09_context";
            if floating {
                if bytes.len()!=5120*4 || bytes.chunks_exact(4).any(|chunk|!f32::from_le_bytes(chunk.try_into().unwrap()).is_finite()) {
                    return Err(format!("first decode export requires complete finite F32 L{layer:02}_{name}"));
                }
            } else if bytes.is_empty() || bytes.len()>1024*1024 {
                return Err(format!("first decode export context byte bound at layer{layer}"));
            }
            points.push(Point{name:format!("L{layer:02}_{name}"),floating,bytes:bytes.clone()});
        }
    }
    Ok(Capture{position,input_token,points})
}

pub(super) fn capture(outcome: &DecodeOutcome, position: usize, input_token: usize) -> Result<Capture,String> {
    collect(&outcome.layers,position,input_token)
}

fn write_new(path:&Path,bytes:&[u8])->Result<(),String> {
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|format!("create {}: {e}",path.display()))?;
    file.write_all(bytes).map_err(|e|format!("write {}: {e}",path.display()))
}

impl Capture {
    pub(super) fn write_to(&self,out:&Path)->Result<Value,String> {
        let folder=out.join("first-decode-boundaries");
        std::fs::create_dir(&folder).map_err(|e|format!("create {}: {e}",folder.display()))?;
        let mut points=Vec::with_capacity(200);
        for point in &self.points {
            let file=folder.join(format!("{}.bin",point.name));write_new(&file,&point.bytes)?;
            points.push(json!({"name":point.name,"path":file,"bytes":point.bytes.len(),
                "dtype":if point.floating {"f32-le"} else {"opaque-bytes"},
                "shape":if point.floating {vec![1,5120]} else {vec![point.bytes.len()]},
                "sha256":crate::tapio::sha256_hex(&point.bytes)}));
        }
        let record=json!({"state":"FIRST_DECODE_EXISTING_CPU_BYTES_EXPORTED","position":self.position,
            "input_token":self.input_token,"decode_step":0,"points":points,"new_gpu_operations":false,
            "source":"Existing replay DecodeOutcome CPU tap bytes; copied at step0 and exported after the loop",
            "context_layout_inferred":false,"numerical_qualification":false,"performance_qualification":false});
        let raw=serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?;
        let path=folder.join("manifest.json");write_new(&path,&raw)?;
        Ok(json!({"path":path,"sha256":crate::tapio::sha256_hex(&raw),"points":self.points.len()}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_layers()->Vec<DecodedLayer> {
        (0..40).map(|_|DecodedLayer{taps:PrefillCapture::LAYER_TAPS.into_iter().map(|name|{
            let bytes=if name=="t09_context" {vec![9;32768]} else {(0..5120).flat_map(|_|1.25f32.to_le_bytes()).collect()};
            (name,bytes)
        }).collect()}).collect()
    }

    #[test]
    fn disabled_by_default_and_invalid_switches_refused() {
        for value in [None,Some(""),Some("0")] {assert_eq!(parse(value),Ok(false));}
        assert_eq!(parse(Some("1")),Ok(true));
        for value in ["2","yes","true","-1"] {assert!(parse(Some(value)).is_err());}
    }

    #[test]
    fn complete_cpu_rows_accept_and_missing_truncated_nonfinite_rows_refuse() {
        let mut layers=valid_layers();let good=collect(&layers,16,271).unwrap();assert_eq!(good.points.len(),200);
        assert_eq!(good.points.iter().filter(|p|p.name.ends_with("t11_attn_out") || p.name.ends_with("t12_moe_out") || p.name=="L00_t00_residual_in").count(),81);
        let saved=layers[39].taps.remove("t12_moe_out").unwrap();assert!(collect(&layers,16,271).is_err());
        layers[39].taps.insert("t12_moe_out",saved.clone());layers[39].taps.get_mut("t12_moe_out").unwrap().pop();assert!(collect(&layers,16,271).is_err());
        layers[39].taps.insert("t12_moe_out",saved.clone());layers[39].taps.get_mut("t12_moe_out").unwrap()[5119*4..].copy_from_slice(&f32::NAN.to_le_bytes());assert!(collect(&layers,16,271).is_err());
        layers[39].taps.insert("t12_moe_out",saved);layers[0].taps.get_mut("t09_context").unwrap().clear();assert!(collect(&layers,16,271).is_err());
    }

    #[test]
    fn export_is_complete_and_cannot_overwrite_prior_evidence() {
        let capture=collect(&valid_layers(),16,271).unwrap();
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root=std::env::temp_dir().join(format!("dsv41f-first-decode-export-{}-{stamp}",std::process::id()));
        std::fs::create_dir(&root).unwrap();let meta=capture.write_to(&root).unwrap();assert_eq!(meta["points"],200);
        let raw=std::fs::read(root.join("first-decode-boundaries/manifest.json")).unwrap();
        let record:Value=serde_json::from_slice(&raw).unwrap();assert_eq!(record["position"],16);assert_eq!(record["input_token"],271);
        assert_eq!(record["points"].as_array().unwrap().len(),200);assert!(capture.write_to(&root).is_err());
        assert_eq!(std::fs::read(root.join("first-decode-boundaries/manifest.json")).unwrap(),raw);
        std::fs::remove_dir_all(root).unwrap();
    }
}
