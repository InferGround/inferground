//! Observe actual first-step device bytes from a captured decode graph.

use super::{Buffer, Scratch};
use ds41f_sys::abi::dtype;
use serde_json::{json, Value};
use std::{cell::RefCell, path::Path, sync::OnceLock};

const TRACE_BYTES:usize=2*1024*1024;
const REQUIRED_SPANS:usize=43;

struct Span {layer:usize, step:&'static str, role:&'static str, offset:usize, bytes:usize, dtype:i32}
struct Trace {storage:Buffer, spans:Vec<Span>, used:usize}
thread_local! { static TRACE:RefCell<Option<Trace>>=const {RefCell::new(None)}; }

pub(super) fn enabled() -> bool {
    static ENABLED:OnceLock<bool>=OnceLock::new();
    *ENABLED.get_or_init(||std::env::var("DS41F_TORCH_FIRST_DIFF_TRACE").ok().as_deref()==Some("1"))
}

pub(super) fn install() -> Result<(),String> {
    TRACE.with(|t| {
        let mut trace=t.borrow_mut();
        if trace.is_some() {return Err("First graph trace owner already installed".into());}
        let storage=crate::allocpool::outside_slots(||Buffer::zeros(&[TRACE_BYTES],dtype::U8));
        if !storage.is_device() || storage.address()==0 {return Err("First graph trace needs real device backing".into());}
        *trace=Some(Trace {storage,spans:Vec::with_capacity(REQUIRED_SPANS),used:0});
        Ok(())
    })
}

pub(super) fn observe(layer:usize,step:&'static str,scratch:&Scratch) -> Result<(),String> {
    let role=match (layer,step) {
        (0,"s1_expand")=>"trunk_attn",
        (0,"s3_attn_norm")=>"attn_normed",
        (0,"s11_attention")=>"context_fp8",
        (_,"s18_moe")=>"moe_out",
        _=>return Ok(()),
    };
    let source=scratch.get(role).ok_or_else(||format!("First graph trace layer {layer}, step {step}: missing {role}"))?;
    let bytes=source.bytes_len();
    if !source.is_device() || source.address()==0 || bytes==0 {return Err(format!("First graph trace requires a device span for {role}"));}
    TRACE.with(|t| {
        let mut trace=t.borrow_mut();
        let t=trace.as_mut().ok_or("Missing first graph trace backing")?;
        let offset=t.used;
        let end=offset.checked_add(bytes).ok_or("Graph trace byte count overflow")?;
        if end>TRACE_BYTES || t.spans.len()>=REQUIRED_SPANS || t.spans.iter().any(|s|s.layer==layer && s.step==step) {
            return Err("First graph trace repeated a point or exceeded its backing".into());
        }
        t.storage.copy_from(source,0,offset,bytes)?;
        t.spans.push(Span {layer,step,role,offset,bytes,dtype:source.tensor.dtype});
        t.used=end;
        Ok(())
    })
}

pub(super) fn write(out:&Path, first_input:usize, position:usize) -> Result<Value,String> {
    if crate::cudamem::capture_active() {return Err("First graph trace cannot be read during capture".into());}
    TRACE.with(|t| {
        let trace=t.borrow();
        let t=trace.as_ref().ok_or("Missing first graph trace")?;
        if t.spans.len()!=REQUIRED_SPANS || t.spans.iter().filter(|s|s.step=="s18_moe").map(|s|s.layer).ne(0..40) {
            return Err(format!("First graph trace has {} of {REQUIRED_SPANS} expected device spans",t.spans.len()));
        }
        let bytes=t.storage.download_at(0,t.used)?;
        let rows=t.spans.iter().map(|s|json!({"layer":s.layer,"step":s.step,"role":s.role,"offset":s.offset,
            "bytes":s.bytes,"dtype":s.dtype,"sha256":crate::tapio::sha256_hex(&bytes[s.offset..s.offset+s.bytes])})).collect::<Vec<_>>();
        let digest=crate::tapio::sha256_hex(&bytes);
        std::fs::write(out.join("first_graph_device_boundaries.bin"),bytes).map_err(|e|e.to_string())?;
        Ok(json!({"actual_first_input_token":first_input,"absolute_position":position,"spans":rows,
            "full_sha256":digest,"bytes":t.used,"captured_d2d_only":true,"read_after_real_replay":true}))
    })
}
