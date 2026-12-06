//! P3 S1: Hy4's attention sinks reach the sparse MLA kernel on every serving launch, pinned in
//! the sources.
//!
//! The service has one path: the packed decoder hands each layer's 64 sinks to the FP8 adapter,
//! which passes them as FlashInfer's `attention_sinks` (the kernel's `ptrAttentionSinks`). A launch
//! without them must be impossible, and the legacy BF16 research decode, which takes none, must
//! refuse a Hy4 configuration at run time. The values (as stored, no scale, no sign change) are
//! unit-tested in `src/attention_sinks.rs`, against the checkpoint itself when HY4_WEIGHTS is set;
//! the adapter's argument order and refusals in `native/capacity/fp8_sparse_mla_test.c`.

const PACKED: &str = include_str!("../src/r5_native_mla/packed.rs");
const MLA: &str = include_str!("../src/r5_native_mla.rs");
const RUNTIME: &str = include_str!("../src/capacity_forward.rs");
const QUALIFICATION: &str = include_str!("../src/serving_mla/attention_qualification.rs");
const FORWARD_DEVICE: &str = include_str!("../src/forward_device.rs");
const ADAPTER: &str = include_str!("../../native/capacity/fp8_sparse_mla.c");

/// The text from the first occurrence of `start` to the first `end` after it.
fn between<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let from = source.find(start).unwrap_or_else(|| panic!("{start} not found"));
    let rest = &source[from..];
    &rest[..rest.find(end).unwrap_or_else(|| panic!("{end} not found after {start}"))]
}

#[test]
fn the_decoder_opens_without_sinks_and_every_launch_passes_its_layers() {
    assert!(PACKED.contains("            sinks: None,\n"), "a decoder opens without sinks");
    let attend = between(PACKED, "pub(crate) unsafe fn attend<", "unsafe fn launch(");
    assert!(
        attend.contains("None => return Err(error(\"the decoder has no attention sinks"),
        "attend refuses a decoder without sinks"
    );
    assert!(
        attend.contains("if self.format != MainCacheFormat::Fp8E4m3 {"),
        "only the FP8 adapter passes the sinks, so attend refuses the BF16 profile"
    );
    assert!(
        attend.contains("raw(sinks).cast::<u8>().add(layer * HEADS * 4).cast()"),
        "each launch takes its own layer's HEADS values"
    );
    assert_eq!(attend.matches("                sinks,\n").count(), 2, "both launches (output and digest check) pass them");
    assert_eq!(PACKED.matches("sinks: &sink_view,").count(), 1, "the one adapter call site passes the sink view");
    assert!(
        PACKED.contains("let sink_view = Tensor::new(sinks, self.rank, 2, 32, &sink_shape, &stride);"),
        "the sinks are DLPack float32 [HEADS]"
    );
}

#[test]
fn the_serving_runtime_sets_the_sinks_right_after_open() {
    let open = between(RUNTIME, "pub unsafe fn open(", "\n    }\n");
    let opened = open.find("Decoder::open_fp8(").expect("the runtime opens the packed decoder");
    let loaded = open.find("crate::attention_sinks::load(checkpoint)?").expect("the runtime reads the checkpoint's sinks");
    let set = open.find("decoder.set_sinks(&stream, &sinks)?;").expect("and hands them to the decoder");
    let built = open.find("Ok(Self {").expect("the runtime returns itself");
    assert!(opened < loaded && loaded < set && set < built, "set after open, before the runtime exists");
    assert!(
        QUALIFICATION.contains("decoder.set_sinks(\n        &guard,\n        &crate::attention_sinks::load("),
        "the start-up attention qualification attends with the checkpoint's sinks too"
    );
}

#[test]
fn the_research_decode_without_sinks_refuses_a_hy4_configuration() {
    let prepare = between(FORWARD_DEVICE, "fn prepare_r5_native_mla(", "crate::r5_native_mla::Runtime::new(");
    assert!(
        prepare.contains("crate::attention_sinks::refuse_sinkless_path("),
        "the legacy BF16 decode is refused for a Hy4 configuration before it is built (a runtime check, not a comment)"
    );
    assert!(MLA.contains("sinks: std::ptr::null(),"), "it is the one decode that passes no sinks");
}

#[test]
fn the_fp8_adapter_requires_the_sinks_in_flashinfers_attention_sinks_argument() {
    assert!(
        ADAPTER.contains("!is_tensor(p->sinks, dev, 1, kDLFloat, 32)")
            && ADAPTER.contains("p->sinks->shape[0] != heads"),
        "the adapter refuses a call without float32 [heads] sinks"
    );
    let args = between(ADAPTER, "const TVMFFIAny args[] = {", "};");
    let slots: Vec<&str> = args
        .trim_start_matches("const TVMFFIAny args[] = {")
        .split_terminator(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(slots.len(), 36, "FlashInfer 0.7.4's trtllm_paged_attention_decode takes 36 arguments");
    assert_eq!(slots[22], "tensor(p->sinks)", "argument 23 is attention_sinks");
    assert_eq!(slots.iter().filter(|s| s.contains("sinks")).count(), 1);
}
