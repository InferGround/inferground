//! Mature OpenSSL SHA-256 for large qualification receipts only.
use super::*;
use serde_json::{json, Value};
use std::time::Instant;
type Sha256 = unsafe extern "C" fn(*const u8, usize, *mut u8) -> *mut u8;
pub(super) struct Hasher {
    call: Sha256,
    _module: Module,
}
impl Hasher {
    pub(super) fn open(path: &Path, expected_sha: &str) -> Result<Self> {
        if path.file_name().and_then(|s| s.to_str()) != Some("libcrypto.so.3")
            || !path.is_absolute()
            || expected_sha.len() != 64
        {
            return Err(error("qualification OpenSSL identity refused"));
        }
        let bytes = std::fs::read(path).map_err(error)?;
        if bytes.len() > 16 << 20 || crate::mtp_head::sha256_hex(&bytes) != expected_sha {
            return Err(error("qualification OpenSSL library SHA changed"));
        }
        let module = Module::open(
            path.parent().unwrap(),
            Identity {
                file: "libcrypto.so.3",
                bytes: bytes.len(),
                fnv1a64: crate::forward_device::fnv1a64_bytes(&bytes),
            },
        )?;
        let call = symbol!(module, "SHA256", Sha256);
        Ok(Self {
            call,
            _module: module,
        })
    }
    pub(super) fn sha(&self, bytes: &[u8]) -> Result<String> {
        self._module.check_owner()?;
        let mut output = [0u8; 32];
        if unsafe { (self.call)(bytes.as_ptr(), bytes.len(), output.as_mut_ptr()) }
            != output.as_mut_ptr()
        {
            return Err(error("OpenSSL SHA256 did not publish the complete digest"));
        }
        use std::fmt::Write;
        let mut text = String::with_capacity(64);
        for byte in output {
            write!(&mut text, "{byte:02x}").map_err(error)?;
        }
        Ok(text)
    }
}
pub(crate) fn preflight(path: &Path, expected_sha: &str) -> Result<Value> {
    let hasher = Hasher::open(path, expected_sha)?;
    let vectors: [(&[u8], &str); 2] = [
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
    ];
    for (input, expected) in vectors {
        if hasher.sha(input)? != expected {
            return Err(error("OpenSSL known vector differs"));
        }
    }
    for size in [1, 55, 56, 63, 64, 65, 1024] {
        let input: Vec<u8> = (0..size).map(|i| (i * 13 + 17) as u8).collect();
        if hasher.sha(&input)? != crate::mtp_head::sha256_hex(&input) {
            return Err(error("complete SHA padding boundary differs"));
        }
    }
    let bytes = vec![42u8; 64 << 20];
    let start = Instant::now();
    let scalar = crate::mtp_head::sha256_hex(std::hint::black_box(&bytes));
    let scalar_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let fast = hasher.sha(std::hint::black_box(&bytes))?;
    let openssl_seconds = start.elapsed().as_secs_f64();
    if scalar != fast {
        return Err(error("complete 64 MiB SHA differs"));
    }
    let patterns = super::qualification::pattern_cpu_preflight(&hasher)?;
    Ok(
        json!({"input_patterns_bitwise_equivalent":true,"pattern_vectors":patterns,"verdict":"PASS_QUALIFICATION_SHA256_CPU_PREFLIGHT","gpu_used":false,
        "vectors":9,"complete_bytes":bytes.len(),"sha256":fast,"scalar_seconds":scalar_seconds,
        "openssl_seconds":openssl_seconds,"speedup":scalar_seconds/openssl_seconds,
        "hash_library":path,"hash_library_sha256":expected_sha,"inference_performance_sample":false}),
    )
}
