//! Builds the JPEG decoder of `inferground-image` (its `jpeg` feature) from the libjpeg-turbo
//! 3.1.1 release source (the version Pillow 11.3.0 bundles) when `INFERGROUND_LIBJPEG_TURBO_SRC` names it (build.sh sets it from the
//! model's kernels.toml artifact). The C sources only: no SIMD (the integer slow IDCT, fancy
//! upsampling and YCbCr conversion Pillow uses give the same pixels with or without it), no
//! cmake; the three generated headers are written here. Without the variable the crate
//! builds without JPEG (`decode` reports it as not linked), as CPU-only builds do.

use std::path::{Path, PathBuf};

const VERSION: &str = "3.1.1";
const VERSION_NUMBER: &str = "3001001";

/// Sources compiled once per sample precision (CMake `JPEG16_SOURCES`).
const SOURCES_16: &[&str] = &[
    "jcapistd.c", "jccolor.c", "jcdiffct.c", "jclossls.c", "jcmainct.c", "jcprepct.c", "jcsample.c", "jdapistd.c",
    "jdcolor.c", "jddiffct.c", "jdlossls.c", "jdmainct.c", "jdpostct.c", "jdsample.c", "jutils.c",
];
/// Added for 8- and 12-bit precision (CMake `JPEG12_SOURCES`).
const SOURCES_12: &[&str] = &[
    "jccoefct.c", "jcdctmgr.c", "jdcoefct.c", "jddctmgr.c", "jdmerge.c", "jfdctfst.c", "jfdctint.c", "jidctflt.c",
    "jidctfst.c", "jidctint.c", "jidctred.c", "jquant1.c", "jquant2.c",
];
/// Added for 8-bit precision only (CMake `JPEG_SOURCES`, with arithmetic coding as the
/// default build has it).
const SOURCES_8: &[&str] = &[
    "jcapimin.c", "jchuff.c", "jcicc.c", "jcinit.c", "jclhuff.c", "jcmarker.c", "jcmaster.c", "jcomapi.c",
    "jcparam.c", "jcphuff.c", "jctrans.c", "jdapimin.c", "jdatadst.c", "jdatasrc.c", "jdhuff.c", "jdicc.c",
    "jdinput.c", "jdlhuff.c", "jdmarker.c", "jdmaster.c", "jdphuff.c", "jdtrans.c", "jerror.c", "jfdctflt.c",
    "jmemmgr.c", "jmemnobs.c", "jpeg_nbits.c", "jaricom.c", "jcarith.c", "jdarith.c",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dsimg_jpeg)");
    println!("cargo:rerun-if-env-changed=INFERGROUND_LIBJPEG_TURBO_SRC");
    println!("cargo:rerun-if-changed=csrc/jpeg_shim.c");
    let Some(root) = std::env::var_os("INFERGROUND_LIBJPEG_TURBO_SRC").filter(|v| !v.is_empty()) else {
        return;
    };
    let root = PathBuf::from(root);
    let src = root.join("src");
    let release = std::fs::read_to_string(root.join("CMakeLists.txt")).unwrap_or_default();
    assert!(
        release.contains(&format!("set(VERSION {VERSION})")),
        "INFERGROUND_LIBJPEG_TURBO_SRC={} is not the libjpeg-turbo {VERSION} release source",
        root.display()
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let include = out.join("libjpeg-turbo-include");
    std::fs::create_dir_all(&include).unwrap();
    // The copyright line of jversion.h, as CMake fills it in.
    let year = release
        .lines()
        .find_map(|l| l.trim().strip_prefix("set(COPYRIGHT_YEAR \"")?.strip_suffix("\")").map(str::to_owned))
        .expect("COPYRIGHT_YEAR in CMakeLists.txt");
    write_headers(&include, &src, &year);

    let build = |name: &str, files: &[&str], bits: Option<&str>| {
        let mut b = cc::Build::new();
        b.include(&include).include(&src).warnings(false).opt_level(2);
        if let Some(bits) = bits {
            b.define("BITS_IN_JSAMPLE", bits);
        }
        for f in files {
            println!("cargo:rerun-if-changed={}", src.join(f).display());
            b.file(src.join(f));
        }
        b.compile(name);
    };
    let all_12: Vec<&str> = SOURCES_16.iter().chain(SOURCES_12).copied().collect();
    let all_8: Vec<&str> = all_12.iter().copied().chain(SOURCES_8.iter().copied()).collect();
    build("dsimg_jpeg16", SOURCES_16, Some("16"));
    build("dsimg_jpeg12", &all_12, Some("12"));
    let mut shim = cc::Build::new();
    shim.include(&include).include(&src).opt_level(2).file("csrc/jpeg_shim.c");
    for f in &all_8 {
        println!("cargo:rerun-if-changed={}", src.join(f).display());
        shim.file(src.join(f));
    }
    shim.warnings(false).compile("dsimg_jpeg");
    println!("cargo:rustc-cfg=dsimg_jpeg");
}

/// `jconfig.h`, `jconfigint.h` and `jversion.h` as the release's CMake writes them for a
/// 64-bit Linux build without SIMD and with arithmetic coding.
fn write_headers(include: &Path, src: &Path, year: &str) {
    let jconfig = format!(
        "#define JPEG_LIB_VERSION  62\n#define LIBJPEG_TURBO_VERSION  {VERSION}\n\
         #define LIBJPEG_TURBO_VERSION_NUMBER  {VERSION_NUMBER}\n#define C_ARITH_CODING_SUPPORTED 1\n\
         #define D_ARITH_CODING_SUPPORTED 1\n#define MEM_SRCDST_SUPPORTED  1\n\
         #ifndef BITS_IN_JSAMPLE\n#define BITS_IN_JSAMPLE  8\n#endif\n"
    );
    let jconfigint = format!(
        "#define BUILD  \"inferground\"\n#define HIDDEN  __attribute__((visibility(\"hidden\")))\n#undef inline\n\
         #define INLINE  __inline__ __attribute__((always_inline))\n#define THREAD_LOCAL  __thread\n\
         #define PACKAGE_NAME  \"libjpeg-turbo\"\n#define VERSION  \"{VERSION}\"\n#define SIZEOF_SIZE_T  8\n\
         #define HAVE_BUILTIN_CTZL\n\
         #if defined(__has_attribute)\n#if __has_attribute(fallthrough)\n\
         #define FALLTHROUGH  __attribute__((fallthrough));\n#else\n#define FALLTHROUGH\n#endif\n\
         #else\n#define FALLTHROUGH\n#endif\n\
         #ifndef BITS_IN_JSAMPLE\n#define BITS_IN_JSAMPLE  8\n#endif\n\
         #undef C_ARITH_CODING_SUPPORTED\n#undef D_ARITH_CODING_SUPPORTED\n#undef WITH_SIMD\n\
         #if BITS_IN_JSAMPLE == 8\n#define C_ARITH_CODING_SUPPORTED 1\n#define D_ARITH_CODING_SUPPORTED 1\n#endif\n"
    );
    let jversion = std::fs::read_to_string(src.join("jversion.h.in"))
        .expect("jversion.h.in")
        .replace("@COPYRIGHT_YEAR@", year);
    std::fs::write(include.join("jconfig.h"), jconfig).unwrap();
    std::fs::write(include.join("jconfigint.h"), jconfigint).unwrap();
    std::fs::write(include.join("jversion.h"), jversion).unwrap();
}
