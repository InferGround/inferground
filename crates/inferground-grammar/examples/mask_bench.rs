//! Grammar mask cost per decode step with the system allocator; see
//! `examples/common/mask_bench.rs` for what is measured and the options.
//!
//!     cargo build --release -p inferground-grammar --example mask_bench
//!     IG_PARITY_GLM_DIR=... target/release/examples/mask_bench --out masks.jsonl

#[path = "common/mask_bench.rs"]
mod bench;

fn main() {
    bench::main("system");
}
