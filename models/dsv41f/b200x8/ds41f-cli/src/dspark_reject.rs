//! DSpark verification by DeepInfer's rejection sampling, behind `[scheduler]
//! dspark_reject_sampling` (`DS41F_DSPARK_REJECT_SAMPLING=1`, the serving default).
//!
//! DeepInfer 774ce244 samples every draft token at its request's temperature, top-p and top-k
//! (`DFlash.sample_drafts`, `models/mtp/dflash.py`), keeps each draft step's logprobs q, and
//! verifies the drafts in the reject-sampling instance of its fused sampler
//! (`fused_sample_tl(vocab, True, True)`, `layers/tilelang_ops/cuda/fused_sample.py`): a verify
//! row keeps its draft token d with probability min(1, p(d) / q(d)), a rejected row samples the
//! residual max(p - q e^-penalty, 0), and the request's last row samples p. The accepted count
//! is the run of accepted rows (`get_accept_result_ref`, `layers/tilelang_ops/sampler.py`).
//!
//! The kernel is that DeepInfer instance, harvested at vocabulary 129280
//! (`DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR`); this module is the host side: which requests
//! are verified this way, the kernel's per-row inputs, and the accepted count. A request keeps
//! the equality rule (the longest draft prefix equal to the sampled targets) when it is greedy,
//! has min-p (its rows are re-sampled after the kernel), has no drafts yet, or the logprobs of
//! its draft step were overwritten by a later draft launch. The equality rule is exact for any
//! draft distribution, because the targets are sampled independently of the drafts; it only
//! accepts less often than rejection sampling when the drafts are sampled. A verify launch in
//! which no request is verified by rejection runs exactly as with the switch off.

use super::batch_decode::DSPARK_BLOCK;
use super::decode_native_sampler::RowParams;

/// The switch's engine variable (`[scheduler] dspark_reject_sampling`).
pub(in crate::decode40) const REJECT_SAMPLING_ENV: &str = "DS41F_DSPARK_REJECT_SAMPLING";

/// Whether drafts are sampled at their requests' parameters and verified by rejection sampling.
pub(in crate::decode40) fn reject_sampling() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(REJECT_SAMPLING_ENV).as_deref() {
        Ok("1") => true,
        Ok("0") | Err(_) => false,
        Ok(other) => panic!("{REJECT_SAMPLING_ENV} must be 0 or 1, not {other}"),
    })
}

/// The parameters a request's drafts are sampled at: its own when it is sampled; the greedy row
/// (the drafts the switch-off path makes) for a greedy request, whatever top-p and top-k it
/// carries, and for one with min-p, whose rows are re-sampled after the kernel and so keep the
/// equality rule, which accepts the most with greedy drafts.
pub(in crate::decode40) fn draft_params(params: &RowParams, min_p: bool) -> RowParams {
    if min_p || params.is_greedy() { RowParams::GREEDY } else { *params }
}

/// The draft logprobs of the last draft launch: `[DSPARK_BLOCK * bucket, vocab]` FP32 rows,
/// step-major (draft step `j` of the launch's request `index` at row `j * bucket + index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct DraftPool {
    /// Device address of row 0.
    pub address: usize,
    /// The launch's request bucket.
    pub bucket: usize,
    /// The draft launch the rows belong to (every launch of the engine counts, placeholder
    /// launches too).
    pub generation: u64,
}

impl DraftPool {
    pub fn rows(&self) -> usize {
        DSPARK_BLOCK * self.bucket
    }

    fn row(&self, index: usize, step: usize) -> usize {
        step * self.bucket + index
    }
}

/// Where a request's drafts came from: the draft launch and the request's index in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct DraftSource {
    pub generation: u64,
    pub index: usize,
}

/// How one request's verify rows are accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) enum Acceptance {
    /// The longest draft prefix equal to the sampled targets.
    Equality,
    /// Rejection sampling against the draft logprobs of the request at `index` of the pool's launch.
    Reject { index: usize },
}

/// The acceptance of a request with these sampling parameters, min-p or not, drafts or not, and
/// the source of its drafts, against the pool of the last draft launch.
pub(in crate::decode40) fn acceptance(
    params: &RowParams,
    min_p: bool,
    drafted: bool,
    source: Option<DraftSource>,
    pool: Option<DraftPool>,
) -> Acceptance {
    if params.is_greedy() || min_p || !drafted {
        return Acceptance::Equality;
    }
    match (source, pool) {
        (Some(source), Some(pool)) if source.generation == pool.generation && source.index < pool.bucket => {
            Acceptance::Reject { index: source.index }
        }
        _ => Acceptance::Equality,
    }
}

/// One request of a verify launch: `drafts.len() + 1` consecutive rows.
pub(in crate::decode40) struct RequestRows<'a> {
    pub acceptance: Acceptance,
    pub drafts: &'a [usize],
    pub greedy: bool,
}

/// The reject-sampling inputs of one verify launch, one entry per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct RejectPlan {
    /// `is_verify`: 1 where the row tests its draft token.
    pub is_verify: Vec<u8>,
    /// `mtp_info_read_rows`: the pool row of the row's draft; 0 where the row tests nothing (the
    /// kernel reads it on every row, so it must stay inside the pool).
    pub read_rows: Vec<i32>,
    /// Rows that take the reject kernel's token: every row of a request verified by rejection.
    pub reject_rows: Vec<bool>,
    /// `last_next_n_token_ids`: the draft token of each pool row, -1 (a forced rejection) where
    /// no verified row reads it.
    pub draft_ids: Vec<i32>,
    pub pool: DraftPool,
    /// Some row belongs to a greedy request: the launch also runs the base kernels as with the
    /// switch off, and every row not verified by rejection takes their token.
    pub base_pass: bool,
}

impl RejectPlan {
    /// The plan of a launch of `requests` in order, or `None` when no request is verified by
    /// rejection (the launch then runs as with the switch off).
    pub fn build(requests: &[RequestRows<'_>], pool: DraftPool) -> Result<Option<Self>, String> {
        if !requests.iter().any(|r| matches!(r.acceptance, Acceptance::Reject { .. })) {
            return Ok(None);
        }
        let rows: usize = requests.iter().map(|r| r.drafts.len() + 1).sum();
        let mut plan = Self {
            is_verify: Vec::with_capacity(rows),
            read_rows: Vec::with_capacity(rows),
            reject_rows: Vec::with_capacity(rows),
            draft_ids: vec![-1; pool.rows()],
            pool,
            base_pass: requests.iter().any(|r| r.greedy),
        };
        for request in requests {
            let k = request.drafts.len();
            match request.acceptance {
                Acceptance::Equality => {
                    plan.is_verify.extend(std::iter::repeat_n(0, k + 1));
                    plan.read_rows.extend(std::iter::repeat_n(0, k + 1));
                    plan.reject_rows.extend(std::iter::repeat_n(false, k + 1));
                }
                Acceptance::Reject { index } => {
                    if index >= pool.bucket || k > DSPARK_BLOCK || request.greedy {
                        return Err("A request verified by rejection is outside its draft launch".into());
                    }
                    for (step, &draft) in request.drafts.iter().enumerate() {
                        let row = pool.row(index, step);
                        plan.is_verify.push(1);
                        plan.read_rows.push(i32::try_from(row).map_err(|_| "Draft pool row overflow")?);
                        plan.draft_ids[row] = i32::try_from(draft).map_err(|_| "Draft token overflow")?;
                    }
                    // The request's last row samples the target afresh.
                    plan.is_verify.push(0);
                    plan.read_rows.push(0);
                    plan.reject_rows.extend(std::iter::repeat_n(true, k + 1));
                }
            }
        }
        Ok(Some(plan))
    }

    pub fn rows(&self) -> usize {
        self.is_verify.len()
    }

    /// The plan of a launch padded to `n` rows: the padding rows copy row 0, as the sampler's
    /// row parameters do, so they reproduce row 0's token.
    pub fn padded(mut self, n: usize) -> Result<Self, String> {
        let real = self.rows();
        if real == 0 || real > n {
            return Err(format!("A reject plan of {real} rows does not fit a launch of {n} rows"));
        }
        let (verify, read, reject) = (self.is_verify[0], self.read_rows[0], self.reject_rows[0]);
        self.is_verify.resize(n, verify);
        self.read_rows.resize(n, read);
        self.reject_rows.resize(n, reject);
        Ok(self)
    }

    /// Each row's token: the reject kernel's on the rows verified by rejection, the base kernels'
    /// elsewhere (`base` is `None` without a base pass: every row then takes the reject kernel's).
    pub fn merge(&self, base: Option<&[usize]>, reject: &[usize]) -> Result<Vec<usize>, String> {
        if reject.len() != self.rows() || base.is_some_and(|base| base.len() != self.rows())
            || base.is_some() != self.base_pass
        {
            return Err("Reject sampler outputs do not cover the launch".into());
        }
        Ok(match base {
            None => reject.to_vec(),
            Some(base) => {
                self.reject_rows.iter().zip(base.iter().zip(reject)).map(|(&r, (&b, &j))| if r { j } else { b }).collect()
            }
        })
    }
}

/// The accepted drafts of one request: its drafts, the tokens of its `drafts.len() + 1` rows and,
/// verified by rejection, the kernel's accept results of those rows.
pub(in crate::decode40) fn accepted(
    acceptance: Acceptance,
    drafts: &[usize],
    targets: &[usize],
    accept: &[bool],
) -> Result<usize, String> {
    let k = drafts.len();
    if targets.len() != k + 1 {
        return Err("A verified request needs one token per draft plus the bonus row".into());
    }
    match acceptance {
        Acceptance::Equality => Ok((0..k).take_while(|&j| drafts[j] == targets[j]).count()),
        Acceptance::Reject { .. } => {
            if accept.len() != k + 1 {
                return Err("A request verified by rejection needs the accept result of each row".into());
            }
            let n = (0..k).take_while(|&j| accept[j]).count();
            // The kernel writes the draft token on an accepted row.
            if (0..n).any(|j| targets[j] != drafts[j]) {
                return Err("Rejection sampling accepted a row whose token is not its draft".into());
            }
            Ok(n)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POOL: DraftPool = DraftPool { address: 0x1000, bucket: 4, generation: 7 };

    fn sampled() -> RowParams {
        RowParams::new(1.0, 1.0, 0).unwrap()
    }

    #[test]
    fn only_sampled_requests_with_drafts_of_the_last_launch_are_verified_by_rejection() {
        let greedy = RowParams::new(0.0, 1.0, 0).unwrap();
        let fresh = Some(DraftSource { generation: 7, index: 2 });
        assert_eq!(acceptance(&sampled(), false, true, fresh, Some(POOL)), Acceptance::Reject { index: 2 });
        assert_eq!(acceptance(&greedy, false, true, fresh, Some(POOL)), Acceptance::Equality);
        assert_eq!(acceptance(&sampled(), true, true, fresh, Some(POOL)), Acceptance::Equality, "min-p");
        assert_eq!(acceptance(&sampled(), false, false, fresh, Some(POOL)), Acceptance::Equality, "placeholder drafts");
        assert_eq!(acceptance(&sampled(), false, true, None, Some(POOL)), Acceptance::Equality);
        assert_eq!(acceptance(&sampled(), false, true, fresh, None), Acceptance::Equality, "switch off: no pool");
        let stale = Some(DraftSource { generation: 6, index: 2 });
        assert_eq!(acceptance(&sampled(), false, true, stale, Some(POOL)), Acceptance::Equality, "overwritten");
        let outside = Some(DraftSource { generation: 7, index: 4 });
        assert_eq!(acceptance(&sampled(), false, true, outside, Some(POOL)), Acceptance::Equality);
        // Drafts at the request's parameters, greedy for min-p (and for greedy requests).
        assert_eq!(draft_params(&sampled(), false), sampled());
        assert_eq!(draft_params(&sampled(), true), RowParams::GREEDY);
        assert_eq!(draft_params(&greedy, false), RowParams::GREEDY);
        let greedy_cut = RowParams::new(0.0, 0.9, 40).unwrap();
        assert_ne!(greedy_cut, RowParams::GREEDY);
        assert_eq!(draft_params(&greedy_cut, false), RowParams::GREEDY);
        assert_eq!(acceptance(&greedy_cut, false, true, fresh, Some(POOL)), Acceptance::Equality);
    }

    #[test]
    fn plan_marks_the_draft_rows_of_rejection_requests_and_reads_their_pool_rows() {
        let (a, b, c) = ([11, 12, 13, 14, 15], [21, 22, 23], [31, 32]);
        let requests = [
            RequestRows { acceptance: Acceptance::Equality, drafts: &a, greedy: true },
            RequestRows { acceptance: Acceptance::Reject { index: 2 }, drafts: &b, greedy: false },
            RequestRows { acceptance: Acceptance::Equality, drafts: &c, greedy: false },
        ];
        let plan = RejectPlan::build(&requests, POOL).unwrap().expect("one request is verified by rejection");
        assert_eq!(plan.rows(), 6 + 4 + 3);
        assert_eq!(plan.is_verify, [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]);
        // Draft step j of request index 2 in a bucket of 4: pool row 4 j + 2.
        assert_eq!(plan.read_rows, [0, 0, 0, 0, 0, 0, 2, 6, 10, 0, 0, 0, 0]);
        assert_eq!(plan.reject_rows, [false, false, false, false, false, false, true, true, true, true, false, false, false]);
        let mut ids = vec![-1; 20];
        (ids[2], ids[6], ids[10]) = (21, 22, 23);
        assert_eq!(plan.draft_ids, ids);
        assert!(plan.base_pass, "a greedy request keeps the base kernels' token");
        // The padding rows of a bucketed launch copy row 0.
        let padded = plan.clone().padded(16).unwrap();
        assert_eq!(padded.rows(), 16);
        assert!(padded.is_verify[13..].iter().all(|&v| v == plan.is_verify[0]));
        assert!(padded.read_rows[13..].iter().all(|&r| r == plan.read_rows[0]));
        assert!(padded.reject_rows[13..].iter().all(|&r| r == plan.reject_rows[0]));
        assert!(plan.clone().padded(12).is_err());
        // Merged tokens: the rejection rows from the reject kernel, the others from the base pass.
        let base: Vec<usize> = (0..13).collect();
        let reject: Vec<usize> = (100..113).collect();
        assert_eq!(plan.merge(Some(&base), &reject).unwrap(), [0, 1, 2, 3, 4, 5, 106, 107, 108, 109, 10, 11, 12]);
        assert!(plan.merge(None, &reject).is_err(), "a base pass was planned");
    }

    #[test]
    fn a_launch_without_rejection_requests_has_no_plan_and_one_without_greedy_rows_no_base_pass() {
        let (a, b) = ([1, 2, 3, 4, 5], [6, 7]);
        let equality = [
            RequestRows { acceptance: Acceptance::Equality, drafts: &a, greedy: true },
            RequestRows { acceptance: Acceptance::Equality, drafts: &b, greedy: false },
        ];
        assert_eq!(RejectPlan::build(&equality, POOL).unwrap(), None);
        assert_eq!(RejectPlan::build(&[], POOL).unwrap(), None);
        let sampled = [
            RequestRows { acceptance: Acceptance::Reject { index: 0 }, drafts: &a, greedy: false },
            RequestRows { acceptance: Acceptance::Equality, drafts: &b, greedy: false },
            RequestRows { acceptance: Acceptance::Reject { index: 3 }, drafts: &[], greedy: false },
        ];
        let plan = RejectPlan::build(&sampled, POOL).unwrap().unwrap();
        assert!(!plan.base_pass);
        assert_eq!(plan.is_verify, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(plan.read_rows, [0, 4, 8, 12, 16, 0, 0, 0, 0, 0]);
        let reject: Vec<usize> = (0..10).collect();
        assert_eq!(plan.merge(None, &reject).unwrap(), reject);
        // A rejection request outside the pool's launch is refused.
        let outside = [RequestRows { acceptance: Acceptance::Reject { index: 4 }, drafts: &a, greedy: false }];
        assert!(RejectPlan::build(&outside, POOL).is_err());
    }

    #[test]
    fn accepted_counts_the_run_of_accepted_rows_or_the_equal_prefix() {
        let drafts = [5, 6, 7, 8];
        let reject = Acceptance::Reject { index: 0 };
        // Rows 0 and 1 accepted (their tokens are the drafts), row 2 rejected with a residual draw.
        assert_eq!(accepted(reject, &drafts, &[5, 6, 9, 8, 4], &[true, true, false, true, true]).unwrap(), 2);
        // Every row accepted: the bonus row's token is a fresh sample.
        assert_eq!(accepted(reject, &drafts, &[5, 6, 7, 8, 3], &[true; 5]).unwrap(), 4);
        // The first row rejected: its token is the residual draw.
        assert_eq!(accepted(reject, &drafts, &[1, 6, 7, 8, 3], &[false, true, true, true, true]).unwrap(), 0);
        // An accepted row must carry its draft token.
        assert!(accepted(reject, &drafts, &[5, 1, 7, 8, 3], &[true, true, false, true, true]).is_err());
        assert!(accepted(reject, &drafts, &[5, 6, 7, 8, 3], &[true; 4]).is_err());
        // Equality ignores accept results.
        assert_eq!(accepted(Acceptance::Equality, &drafts, &[5, 6, 9, 8, 4], &[]).unwrap(), 2);
        assert_eq!(accepted(Acceptance::Equality, &drafts, &[5, 6, 7, 8, 4], &[]).unwrap(), 4);
        assert_eq!(accepted(Acceptance::Equality, &[], &[4], &[]).unwrap(), 0);
        assert_eq!(accepted(reject, &[], &[4], &[true]).unwrap(), 0);
        assert!(accepted(Acceptance::Equality, &drafts, &[5, 6], &[]).is_err());
    }

    /// The closed-loop probe (greedy, the reference of the official benchmark) keeps the equality
    /// rule and the base kernels: it stages no reject plan and drafts at the greedy row. The only
    /// plan comes from serve's verify launch, built against the draft pool that exists only with
    /// the switch on; the sampler loads the reject kernels only with the switch and runs the
    /// base kernels whenever no plan, or a plan with a base pass, is staged.
    #[test]
    fn the_probe_stays_on_equality_and_the_base_sampler() {
        let code = |source: &'static str| &source[..source.find("#[cfg(test)]").unwrap_or(source.len())];
        // The whole probe file (a test-only helper module sits near its top).
        let probe = include_str!("closed_loop_batch_probe.rs");
        assert!(probe.contains("let accepted = (0..k).take_while(|&j| draft[j] == targets[j]).count();"));
        assert!(probe.contains("params: RowParams::GREEDY,"));
        for name in ["set_reject_plan", "take_accept_results", "dspark_reject", "draft_pool", "launch_rows_strided"] {
            assert!(!probe.contains(name), "the probe uses {name}");
        }
        let serve = code(include_str!("serve_rank.rs"));
        assert_eq!(serve.matches("self.sampler.set_reject_plan(").count(), 2, "staged once, cleared once");
        assert!(serve.contains("let pool = self.engine.draft_pool();"));
        assert!(serve.contains("let reject_plan = match pool {"));
        let sampler = code(include_str!("decode_native_sampler.rs"));
        assert!(sampler.contains(
            "\"DS41F_R10_NATIVE_FUSED_SAMPLER_DIR\",\n            \"5bbd918281a60064768be378ef9f08f36d61fe75848677547a07814a8a904a17\","
        ));
        assert!(sampler.contains("let reject = if reject_sampling() {"));
        assert!(sampler.contains("if plan.is_some() && self.reject.is_none() {"));
        assert!(sampler.contains("let base_pass = reject.as_ref().is_none_or(|plan| plan.base_pass);"));
        assert_eq!(sampler.matches("if base_pass {\n            self.module.launch_grid(").count(), 2, "both base kernels");
        let draft = code(include_str!("dspark_draft.rs"));
        assert!(draft.contains("row_params: reject_sampling().then("));
        assert!(draft.contains("let logprobs_row = if params.is_some() { step * bucket } else { 0 };"));
        assert!(draft.contains("self.pool = self.row_params.is_some()"));
    }

    /// DeepInfer's `DRAFT_PROB_PENALTY` (`layers/tilelang_ops/common.py`).
    const PENALTY: f64 = 5e-5;
    const V: usize = 4;
    const K: usize = 3;

    /// splitmix64: deterministic, so the statistical checks below never flake.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A draw from unnormalized `weights` with `u` in [0, 1); `None` when they sum to zero.
    fn draw(weights: &[f64], u: f64) -> Option<usize> {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return None;
        }
        let mut acc = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            acc += w;
            if u * total < acc {
                return Some(i);
            }
        }
        Some(weights.iter().rposition(|&w| w > 0.0).expect("positive mass"))
    }

    /// DeepInfer's reference verify row (`fused_sample_ref`, `layers/tilelang_ops/fused_sample.py`):
    /// accept the draft when U < exp(min(log p(d) - log q(d), 0)); otherwise sample the residual
    /// max(p - exp(log q - penalty), 0), the first maximum of p when it is empty. `biased` drops
    /// the residual's subtraction (a wrong rule the check must catch).
    fn reference_row(p: &[f64], q: &[f64], draft: usize, rng: &mut Rng, biased: bool) -> (bool, usize) {
        let accept_lp = (p[draft].ln() - q[draft].ln()).min(0.0);
        if rng.next() < accept_lp.exp() {
            return (true, draft);
        }
        let residual: Vec<f64> = if biased {
            p.to_vec()
        } else {
            p.iter().zip(q).map(|(&p, &q)| (p - (q.ln() - PENALTY).exp()).max(0.0)).collect()
        };
        let u = rng.next();
        let first_max = (0..p.len()).fold(0, |m, i| if p[i] > p[m] { i } else { m });
        (false, draw(&residual, u).unwrap_or(first_max))
    }

    /// The target chain p(next | prev) and a draft q(next | prev) that differs from it (with zero
    /// mass where a top-k draft would cut a token).
    const P: [[f64; V]; V] =
        [[0.5, 0.3, 0.15, 0.05], [0.1, 0.6, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25], [0.05, 0.05, 0.1, 0.8]];
    const Q: [[f64; V]; V] =
        [[0.7, 0.2, 0.1, 0.0], [0.2, 0.4, 0.4, 0.0], [0.4, 0.3, 0.2, 0.1], [0.1, 0.0, 0.2, 0.7]];

    /// Speculative decoding of `tokens` tokens of the chain, `reject_share` of the steps verified
    /// by rejection and the others by equality; returns the transition counts of the emitted
    /// sequence.
    fn decode(tokens: usize, seed: u64, biased: bool, reject_share: f64) -> [[u64; V]; V] {
        let mut rng = Rng(seed);
        let mut counts = [[0u64; V]; V];
        let mut last = 0usize;
        let mut emitted = 0usize;
        while emitted < tokens {
            let reject = rng.next() < reject_share;
            let mode = if reject { Acceptance::Reject { index: 0 } } else { Acceptance::Equality };
            // Drafts from q, chained on the previous draft.
            let mut drafts = [0usize; K];
            let mut prev = last;
            for d in &mut drafts {
                *d = draw(&Q[prev], rng.next()).unwrap();
                prev = *d;
            }
            // One target row per draft plus the bonus row; row j conditions on draft j - 1.
            let mut targets = [0usize; K + 1];
            let mut accept = [true; K + 1];
            for j in 0..=K {
                let prev = if j == 0 { last } else { drafts[j - 1] };
                if reject && j < K {
                    (accept[j], targets[j]) = reference_row(&P[prev], &Q[prev], drafts[j], &mut rng, biased);
                } else {
                    targets[j] = draw(&P[prev], rng.next()).unwrap();
                }
            }
            let n = accepted(mode, &drafts, &targets, if reject { &accept } else { &[] }).unwrap();
            for &token in &targets[..=n] {
                counts[last][token] += 1;
                last = token;
            }
            emitted += n + 1;
        }
        counts
    }

    fn chi_square(counts: &[[u64; V]; V]) -> f64 {
        let mut stat = 0.0;
        for (prev, row) in counts.iter().enumerate() {
            let total: u64 = row.iter().sum();
            for next in 0..V {
                let expected = total as f64 * P[prev][next];
                stat += (row[next] as f64 - expected).powi(2) / expected;
            }
        }
        stat
    }

    /// The emitted sequence follows the target chain whichever rule verifies a step: rejection
    /// sampling (DeepInfer's reference row composed with `accepted`), the equality rule over
    /// sampled drafts, and any mix of the two. Chi-square over the 4 x 4 transitions has 12
    /// degrees of freedom: 45 is beyond the 1e-5 quantile. A rule without the residual's
    /// subtraction is caught.
    #[test]
    fn monte_carlo_emitted_tokens_follow_the_target_under_either_rule() {
        for (share, seed) in [(1.0, 1), (0.0, 2), (0.5, 3)] {
            let counts = decode(400_000, seed, false, share);
            let stat = chi_square(&counts);
            assert!(stat < 45.0, "reject share {share}: chi-square {stat:.1} over {counts:?}");
        }
        let counts = decode(400_000, 4, true, 1.0);
        let stat = chi_square(&counts);
        assert!(stat > 1000.0, "the biased rule must fail: chi-square {stat:.1}");
    }

    /// Rejection sampling accepts sum_t min(p, q) per row in expectation, more than the equality
    /// rule's sum_t p q over sampled drafts: the reason for the switch.
    #[test]
    fn monte_carlo_rejection_accepts_more_than_equality() {
        let mut rng = Rng(9);
        let (mut reject_hits, mut equal_hits, trials) = (0u64, 0u64, 200_000u64);
        let prev = 1;
        for _ in 0..trials {
            let draft = draw(&Q[prev], rng.next()).unwrap();
            reject_hits += u64::from(reference_row(&P[prev], &Q[prev], draft, &mut rng, false).0);
            equal_hits += u64::from(draw(&P[prev], rng.next()).unwrap() == draft);
        }
        let min_mass: f64 = (0..V).map(|t| P[prev][t].min(Q[prev][t])).sum();
        let product: f64 = (0..V).map(|t| P[prev][t] * Q[prev][t]).sum();
        let (reject_rate, equal_rate) = (reject_hits as f64 / trials as f64, equal_hits as f64 / trials as f64);
        assert!((reject_rate - min_mass).abs() < 0.005, "{reject_rate} vs sum min(p, q) = {min_mass}");
        assert!((equal_rate - product).abs() < 0.005, "{equal_rate} vs sum p q = {product}");
        assert!(reject_rate > equal_rate + 0.2);
    }
}
