//! Grammar mask cost per decode step with mimalloc as the global allocator;
//! see `examples/common/mask_bench.rs` for what is measured and the options.
//!
//!     cargo build --release -p inferground-grammar --example mask_bench_mimalloc

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[path = "common/mask_bench.rs"]
mod bench;

fn main() {
    bench::main("mimalloc");
}
