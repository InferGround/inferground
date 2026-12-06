//! Device sampling for the Pro TP8 head.
//!
//! The head leaves BF16 logits of every global row in `gathered_logits`
//! (`pro_model_tp_head.rs`); each rank samples its own rows at its offset.
//! Today that is `pro_head_argmax_on` only. This module turns per-request
//! `Sampling` into the per-row parameter arrays of the shared device kernels
//! (`inferground-sampling-cuda`, re-exported as `kernels`: FlashInfer 0.7.1
//! softmax / top-k / top-p / min-p, SGLang v0.5.22 target-only speculative
//! sampling, SGLang penalties, logit bias and token bitmask) and decides, per
//! step, whether the greedy argmax path stays as it is.
//!
//! Order of operations follows SGLang `Sampler.forward` for the flashinfer
//! backend: preprocess logits (penalties, logit bias, grammar mask, stop-id
//! mask during `min_new_tokens`), softmax with per-row temperature, then
//! joint top-k/top-p sampling, or top-k renorm -> top-p renorm -> min-p
//! sampling when any row needs min-p. A greedy row inside a sampled batch
//! samples with `top_k = 1` (SGLang does the same).
use inferground_backend::Sampling;

pub use inferground_sampling_cuda as kernels;

/// Rejection-sampling thresholds that keep it unbiased (SGLang defaults).
pub const SPEC_THRESHOLD: f32 = 1.0;

pub const VOCAB: u32 = 129_280;

/// What one row of the step needs.
#[derive(Clone, Debug, PartialEq)]
pub struct RowSampling<'a> {
    pub sampling: &'a Sampling,
    /// Request seed: the caller's, or one drawn at admission.
    pub seed: u64,
    /// Absolute position of the token this row produces.
    pub position: u64,
    pub needs_stop_mask: bool,
    pub has_grammar: bool,
    pub wants_logprobs: bool,
}

impl RowSampling<'_> {
    /// Rows that keep the existing argmax-only path.
    pub fn fast_greedy(&self) -> bool {
        self.sampling.is_plain_greedy() && !self.needs_stop_mask && !self.has_grammar && !self.wants_logprobs
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// `pro_head_argmax_on`, unchanged (the official benchmark path).
    Argmax,
    TopKTopP,
    MinP,
}

/// Structure-of-arrays parameters uploaded once per sampled step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowParams {
    pub temperature: Vec<f32>,
    pub top_k: Vec<i32>,
    pub top_p: Vec<f32>,
    pub min_p: Vec<f32>,
    pub seed: Vec<u64>,
    pub offset: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepSampling {
    pub kernel: Kernel,
    pub params: RowParams,
    /// Rows whose logits need the preprocessing pass first.
    pub preprocess: bool,
}

fn needs_penalties(s: &Sampling) -> bool {
    s.presence_penalty != 0.0 || s.frequency_penalty != 0.0 || s.repetition_penalty != 1.0
}

/// FlashInfer reads `top_k <= 0` or `>= vocab` as "no top-k".
fn top_k_of(s: &Sampling) -> i32 {
    if s.temperature == 0.0 {
        1
    } else if s.top_k <= 0 || s.top_k as u32 >= VOCAB {
        VOCAB as i32
    } else {
        s.top_k
    }
}

pub fn plan_step(rows: &[RowSampling<'_>]) -> StepSampling {
    if rows.iter().all(RowSampling::fast_greedy) {
        return StepSampling { kernel: Kernel::Argmax, params: RowParams::default(), preprocess: false };
    }
    let mut params = RowParams::default();
    let mut min_p = false;
    let mut preprocess = false;
    for row in rows {
        let s = row.sampling;
        let greedy = s.temperature == 0.0;
        params.temperature.push(if greedy { 1.0 } else { s.temperature });
        params.top_k.push(top_k_of(s));
        params.top_p.push(if greedy { 1.0 } else { s.top_p.clamp(f32::MIN_POSITIVE, 1.0) });
        params.min_p.push(if greedy { 0.0 } else { s.min_p.clamp(0.0, 1.0) });
        params.seed.push(row.seed);
        params.offset.push(row.position);
        min_p |= !greedy && s.min_p > 0.0;
        preprocess |= needs_penalties(s) || !s.logit_bias.is_empty() || row.needs_stop_mask || row.has_grammar;
    }
    StepSampling { kernel: if min_p { Kernel::MinP } else { Kernel::TopKTopP }, params, preprocess }
}

/// Index arrays of SGLang's tree sampler for one NextN chain per request:
/// node 0 is the verified input, node j the j-th draft. `depth` drafts give
/// `depth + 1` nodes per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainTree {
    pub rows: u32,
    pub nodes: u32,
    pub retrive_index: Vec<i64>,
    pub retrive_next_token: Vec<i64>,
    pub retrive_next_sibling: Vec<i64>,
}

impl ChainTree {
    pub fn new(rows: u32, depth: u32) -> Self {
        let nodes = depth + 1;
        let mut tree = Self { rows, nodes, retrive_index: Vec::new(), retrive_next_token: Vec::new(), retrive_next_sibling: Vec::new() };
        for row in 0..rows as i64 {
            for node in 0..nodes as i64 {
                tree.retrive_index.push(row * nodes as i64 + node);
                tree.retrive_next_token.push(if node + 1 < nodes as i64 { node + 1 } else { -1 });
                tree.retrive_next_sibling.push(-1);
            }
        }
        tree
    }

    /// The kernel's view of this tree once its arrays are on the device
    /// (`retrive_index`, `retrive_next_token`, `retrive_next_sibling` and the
    /// `candidates` of the step, all `i64`).
    pub fn draft_tree(&self, candidates: *const i64, index: *const i64, next_token: *const i64,
                      next_sibling: *const i64) -> kernels::DraftTree {
        kernels::DraftTree {
            candidates, index, next_token, next_sibling,
            batch: self.rows, num_draft: self.nodes, num_speculative: self.nodes,
        }
    }

    /// `candidates[row] = [input, draft_1, ..]` in the kernel's layout.
    pub fn candidates(&self, inputs: &[u32], drafts: &[Vec<u32>]) -> Vec<i64> {
        let mut out = Vec::with_capacity((self.rows * self.nodes) as usize);
        for (input, draft) in inputs.iter().zip(drafts) {
            out.push(*input as i64);
            out.extend(draft.iter().map(|&t| t as i64));
        }
        out
    }
}

/// Host reading of the kernel's outputs for one row: accepted draft tokens
/// and the bonus (residual or next) token, in commit order.
pub fn accepted_tokens(predicts: &[i32], accept_index: &[i32], accept_num: i32, nodes: usize, row: usize) -> Vec<u32> {
    let base = row * nodes;
    let count = accept_num.max(0) as usize + 1;
    accept_index[base..base + count.min(nodes)].iter()
        .filter(|&&index| index >= 0)
        .map(|&index| predicts[index as usize] as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(s: &Sampling) -> RowSampling<'_> {
        RowSampling { sampling: s, seed: 7, position: 9000, needs_stop_mask: false, has_grammar: false, wants_logprobs: false }
    }

    #[test]
    fn an_all_greedy_step_keeps_argmax() {
        let greedy = Sampling::default();
        assert_eq!(plan_step(&[row(&greedy), row(&greedy)]).kernel, Kernel::Argmax);
        let mut masked = row(&greedy);
        masked.needs_stop_mask = true;
        let plan = plan_step(&[row(&greedy), masked]);
        assert_eq!(plan.kernel, Kernel::TopKTopP);
        assert!(plan.preprocess);
        assert_eq!(plan.params.top_k, vec![1, 1]);
    }

    #[test]
    fn mixed_rows_map_to_flashinfer_parameters() {
        let greedy = Sampling::default();
        let hot = Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, ..Sampling::default() };
        let min_p = Sampling { temperature: 1.0, min_p: 0.05, ..Sampling::default() };
        let plan = plan_step(&[row(&greedy), row(&hot), row(&min_p)]);
        assert_eq!(plan.kernel, Kernel::MinP);
        assert_eq!(plan.params.temperature, vec![1.0, 0.7, 1.0]);
        assert_eq!(plan.params.top_k, vec![1, 40, VOCAB as i32]);
        assert_eq!(plan.params.top_p, vec![1.0, 0.9, 1.0]);
        assert_eq!(plan.params.offset, vec![9000; 3]);
        assert!(!plan.preprocess);
    }

    #[test]
    fn chain_tree_matches_the_sglang_layout() {
        let tree = ChainTree::new(2, 1);
        assert_eq!(tree.retrive_index, vec![0, 1, 2, 3]);
        assert_eq!(tree.retrive_next_token, vec![1, -1, 1, -1]);
        assert_eq!(tree.retrive_next_sibling, vec![-1; 4]);
        assert_eq!(tree.candidates(&[5, 6], &[vec![50], vec![60]]), vec![5, 50, 6, 60]);
    }

    #[test]
    fn the_nextn_chain_has_the_shared_kernel_shape() {
        let tree = ChainTree::new(32, 1);
        let null = std::ptr::null();
        let view = tree.draft_tree(null, null, null, null);
        assert_eq!((view.batch, view.num_draft, view.num_speculative), (32, 2, 2));
    }

    #[test]
    fn accepted_tokens_follow_accept_index() {
        // Row 0 accepted its draft (node 1) then sampled a bonus at node 1's slot.
        let predicts = [50, 77, 0, 0];
        let accept_index = [0, 1, 2, -1];
        assert_eq!(accepted_tokens(&predicts, &accept_index, 1, 2, 0), vec![50, 77]);
        assert_eq!(accepted_tokens(&predicts, &accept_index, 0, 2, 1), vec![0]);
    }
}
