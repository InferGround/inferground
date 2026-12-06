//! Compile the attention projections' dense FP8 GEMMs at new row
//! counts through the serving DeepGEMM C ABI runtime, so the kernels it would look
//! up at those shapes land in a cache directory (GPU lease only).
//!
//! Usage: pro-dg-aot-probe RUNTIME_ROOT [M ...]   (default M: 256 512)
//!
//! Run with `DG_JIT_NVCC_COMPILER` set to the real nvcc of the runtime's toolchain
//! and a new, writable directory first on `DG_JIT_CACHE_DIR` (followed by the
//! serving search path), on one B200. Each (M, N, K) target is launched once on zero
//! inputs; a launch that fails (a refused compile, say) is reported and the probe
//! goes on to the next target. One JSON line per target, then a summary line.

#[cfg(ig_fp8_gemm)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use ig_kernels::{deepgemm_abi as dg, DeviceBuf};
    let mut args = std::env::args().skip(1);
    let root = args.next().ok_or("usage: pro-dg-aot-probe RUNTIME_ROOT [M ...]")?;
    let mut rows: Vec<usize> = args.map(|value| value.parse()).collect::<Result<_, _>>()?;
    if rows.is_empty() {
        rows = vec![256, 512];
    }
    // The six projections of m1024_dense_aot (runtime manifest), as (role, N, K).
    const SHAPES: [(&str, usize, usize); 6] = [
        ("q_a", 1536, 7168), ("wqkv_a", 2048, 7168), ("q_b", 65536, 1536),
        ("wkv", 512, 7168), ("index_q_b", 8192, 1536), ("wo_b", 7168, 16384),
    ];
    dg::set_mk_alignment(128)?;
    dg::init(&root)?;
    let mut failed = 0;
    for &m in &rows {
        for (role, n, k) in SHAPES {
            let (am, bn, pa, pb) = (m.div_ceil(4) * 4, n.div_ceil(4) * 4, (k / 128).div_ceil(4), (k / 128).div_ceil(4));
            let lengths = [m * k, am * pa * 4, n * k, bn * pb * 4, m * n * 2];
            let mut buffers = lengths.iter().map(|&bytes| DeviceBuf::alloc(bytes)).collect::<Result<Vec<_>, _>>()?;
            for (buffer, &bytes) in buffers.iter_mut().zip(&lengths) {
                ig_kernels::zero(buffer, bytes)?;
            }
            let make = |buffer: &DeviceBuf, sizes: [usize; 3], strides: [usize; 3], dtype: i32| dg::dg_tensor {
                data: buffer.ptr() as *mut std::ffi::c_void,
                sizes: sizes.map(|v| v as i64),
                strides: strides.map(|v| v as i64),
                dtype,
                ndim: 2,
            };
            let a = make(&buffers[0], [m, k, 0], [k, 1, 0], dg::DG_DTYPE_F8_E4M3);
            let sa = make(&buffers[1], [m, pa, 0], [1, am, 0], dg::DG_DTYPE_INT32);
            let b = make(&buffers[2], [n, k, 0], [k, 1, 0], dg::DG_DTYPE_F8_E4M3);
            let sb = make(&buffers[3], [n, pb, 0], [1, bn, 0], dg::DG_DTYPE_INT32);
            let d = make(&buffers[4], [m, n, 0], [n, 1, 0], dg::DG_DTYPE_BF16);
            let launched = dg::gemm_1d1d(&a, &sa, &b, &sb, &d, None, 1, m as i32, n as i32, k as i32, 0, 128, 128,
                                         2usize as *mut std::ffi::c_void);
            let drained = ig_kernels::sync_per_thread();
            let status = match (&launched, &drained) {
                (Ok(()), Ok(())) => "ok".to_string(),
                (Err(error), _) => format!("launch: {error}"),
                (_, Err(error)) => format!("drain: {error:?}"),
            };
            failed += usize::from(status != "ok");
            println!("{}", serde_json::json!({"role": role, "m": m, "n": n, "k": k, "status": status}));
        }
    }
    println!("{}", serde_json::json!({"targets": rows.len() * SHAPES.len(), "failed": failed}));
    if failed == 0 { Ok(()) } else { Err(format!("{failed} targets failed").into()) }
}

#[cfg(not(ig_fp8_gemm))]
fn main() {
    eprintln!("pro-dg-aot-probe needs a IG_FP8_GEMM=1 build");
    std::process::exit(2);
}
