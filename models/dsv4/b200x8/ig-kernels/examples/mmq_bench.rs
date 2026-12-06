//! V2 real-machine microbenchmark entry (K1 domain D):
//! legacy q8_0 matmul vs the upstream MMQ port over the S13b-0 audit
//! table production shapes. Run on the target GPU:
//!   cargo run --release --example mmq_bench [iters]   # default 100

fn main() {
    #[cfg(ig_no_cuda)]
    {
        eprintln!("mmq_bench: built without a CUDA toolchain (ig_no_cuda); rerun on the GPU host");
        std::process::exit(1);
    }
    #[cfg(not(ig_no_cuda))]
    {
        let iters: i32 = std::env::args()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(100);
        ig_kernels::mmq_bench(iters).expect("ig_mmq_bench failed");
    }
}
