//! The model context and the kernels' context bounds meet exactly at 1,048,576.
//!
//! A request's prompt plus `max_new_tokens` is refused above `MODEL_CONTEXT` when it is parsed
//! (`serve_wire.rs`, golden cases 1,048,576 accepted and 1,048,577 refused), its reservation is
//! refused above the checkpoint context at admission (`capacity_requests.rs`), and a step whose
//! prefix plus input passes it is refused when the batch is built (`serving_batch.rs`). So no row
//! ever scores more than 1,048,576 keys: the paged decode score (`native/capacity/mqa_paged.cu`)
//! accepts a context up to exactly that and a page-table row of 1,048,576 / 64 = 16,384 pages, and
//! the main-MLA and packed-DSA leaves accept a model context up to exactly that too. This test
//! keeps the serving limits and the kernels' bounds equal: raising one without the other fails.

use hy4_engine::{lifecycle, serve_scheduler, serve_wire};

const MQA_PAGED: &str = include_str!("../../native/capacity/mqa_paged.cu");
const MAIN_MLA_MATH: &str = include_str!("../../native/capacity/main_mla_math.cu");
const PACKED_DSA_K: &str = include_str!("../../native/capacity/packed_dsa_k.cu");
const PACKED_DSA_Q: &str = include_str!("../../native/capacity/packed_dsa_q.cu");
const CONTRACT: &str = include_str!("../src/hy4_contract.rs");

const CONTEXT: u64 = 1_048_576;
const PAGE: u64 = 64;

#[test]
fn the_serving_context_is_the_checkpoints() {
    assert_eq!(serve_wire::MODEL_CONTEXT, CONTEXT);
    assert_eq!(serve_scheduler::MODEL_CONTEXT, CONTEXT);
    assert_eq!(u64::from(lifecycle::MAX_CONTEXT_TOKENS), CONTEXT);
    assert!(CONTRACT.contains("pub const MAX_POSITIONS: u32 = 1_048_576;"));
    // Reservations round up to 128 tokens; the context is a multiple, so rounding never passes it.
    assert_eq!(CONTEXT % 128, 0);
    assert_eq!(serve_scheduler::reservation(1_048_575, 1), CONTEXT);
    assert!(serve_scheduler::reservation(1_048_576, 1) > CONTEXT);
}

#[test]
fn the_paged_score_accepts_exactly_the_model_context() {
    assert!(MQA_PAGED.contains("page=64,"), "the paged score's page is 64 tokens");
    assert!(MQA_PAGED.contains("max_context_tokens=1048576,"), "the paged score's context bound");
    assert!(MQA_PAGED.contains("a->page_stride>16384"), "the paged score's page-table row bound");
    assert_eq!(CONTEXT.div_ceil(PAGE), 16_384, "a full-context row fills the page-table row exactly");
}

#[test]
fn the_attention_leaves_accept_exactly_the_model_context() {
    assert!(MAIN_MLA_MATH.contains("a->model_context > 1048576"));
    assert!(PACKED_DSA_K.contains("a->model_context > 1048576"));
    assert!(PACKED_DSA_Q.contains("a->model_context > 1048576"));
}
