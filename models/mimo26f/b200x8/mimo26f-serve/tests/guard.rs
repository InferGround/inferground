//! The compiler-refusal guard built from `native/guard/no_compile.c`: it serves exactly the
//! commands of its table and refuses every other one. The test loads the library and calls
//! its `popen` directly (the process's own `popen` is untouched); it never enables the
//! seccomp filter.
use std::ffi::{c_char, c_int, c_uint, c_void, CString};

extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn fread(buf: *mut c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
    fn __errno_location() -> *mut c_int;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const EPERM: c_int = 1;

#[test]
fn the_guard_serves_its_table_and_refuses_everything_else() {
    let dir = std::env::temp_dir().join(format!("mimo26f-guard-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = dir.join("no-compile.so");
    std::fs::write(&lib, mimo26f_serve::GUARD).unwrap();
    let table = dir.join("table.tsv");
    std::fs::write(
        &table,
        "version\t/opt/cuda/bin/nvcc --version 2>&1\n\
         symbols\t/opt/cuda/bin/cuobjdump -symbols /c/kernel.cubin 2>&1\tSTT_FUNC         STB_GLOBAL STO_ENTRY      _Z1kv\n",
    )
    .unwrap();
    // Read by the library's constructor at load time.
    std::env::set_var("IG_MIMO26F_GUARD_TABLE", &table);
    let path = CString::new(lib.to_str().unwrap()).unwrap();
    let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    assert!(!handle.is_null(), "dlopen failed");
    let sym = |name: &str| {
        let n = CString::new(name).unwrap();
        let p = unsafe { dlsym(handle, n.as_ptr()) };
        assert!(!p.is_null(), "{name} missing");
        p
    };
    type Popen = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
    type Pclose = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Count = unsafe extern "C" fn() -> c_uint;
    type Rows = unsafe extern "C" fn() -> c_int;
    let popen: Popen = unsafe { std::mem::transmute(sym("popen")) };
    let pclose: Pclose = unsafe { std::mem::transmute(sym("pclose")) };
    let served: Count = unsafe { std::mem::transmute(sym("r5_nvcc_versions_served")) };
    let symbols: Count = unsafe { std::mem::transmute(sym("r5_cuobjdump_symbols_served")) };
    let denied: Count = unsafe { std::mem::transmute(sym("r5_nonversion_commands_denied")) };
    let rows: Rows = unsafe { std::mem::transmute(sym("r5_guard_table_rows")) };
    // The exported symbols the worker resolves.
    sym("r5_refuse_compiler_processes");
    sym("nvrtcCompileProgram");
    assert_eq!(unsafe { rows() }, 2);
    let read = |command: &str| -> Option<String> {
        let c = CString::new(command).unwrap();
        let mode = CString::new("r").unwrap();
        let stream = unsafe { popen(c.as_ptr(), mode.as_ptr()) };
        if stream.is_null() {
            assert_eq!(unsafe { *__errno_location() }, EPERM);
            return None;
        }
        let mut buf = vec![0u8; 4096];
        let n = unsafe { fread(buf.as_mut_ptr().cast(), 1, buf.len(), stream) };
        assert_eq!(unsafe { pclose(stream) }, 0);
        buf.truncate(n);
        Some(String::from_utf8(buf).unwrap())
    };
    let version = read("/opt/cuda/bin/nvcc --version 2>&1").unwrap();
    assert_eq!(version, mimo26f_engine::serve_launch::NVCC_VERSION);
    assert_eq!(
        read("/opt/cuda/bin/cuobjdump -symbols /c/kernel.cubin 2>&1").as_deref(),
        Some("STT_FUNC         STB_GLOBAL STO_ENTRY      _Z1kv\n")
    );
    assert_eq!(read("/opt/cuda/bin/nvcc kernel.cu -cubin -o kernel.cubin 2>&1"), None);
    assert_eq!(read("/usr/local/cuda/bin/nvcc --version 2>&1"), None);
    assert_eq!((unsafe { served() }, unsafe { symbols() }, unsafe { denied() }), (1, 1, 2));
    std::fs::remove_dir_all(&dir).unwrap();
}
