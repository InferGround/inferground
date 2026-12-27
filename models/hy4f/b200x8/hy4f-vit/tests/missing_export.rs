//! `Lib::open` refuses a library that lacks one of the entries the engine resolves, naming the
//! symbol: `native.rs` resolves every entry of its table with dlsym when the library is opened
//! (`Lib::resolve`, `sym`). The stand-in is the host stub (native/p6_vit/vit_host_stub.c) built
//! with -DHY4_VIT_STUB_WITHOUT_IDENTITY, which leaves out hy4f_vit_norm_act_identity; it links no
//! CUDA library.
//!
//! Run with `--ignored` and `HY4F_VIT_STUB_NOID_LIB` set to that build (see tests/common/mod.rs).

mod common;

#[test]
#[ignore = "needs HY4F_VIT_STUB_NOID_LIB (the host stub built with -DHY4F_VIT_STUB_WITHOUT_IDENTITY)"]
fn a_library_without_one_entry_is_refused_by_name() {
    let path = common::data_file("HY4F_VIT_STUB_NOID_LIB");
    let err = match hy4f_vit::native::Lib::open(&path) {
        Ok(_) => panic!("{} was accepted without hy4f_vit_norm_act_identity", path.display()),
        Err(e) => format!("{e:#}"),
    };
    assert!(err.contains("libhy4f_vit.so has no symbol hy4f_vit_norm_act_identity"), "{err}");
}
