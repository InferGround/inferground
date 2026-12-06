//! Per-request length geometry of the DSV41F engine (YOCO prefill split, tail
//! padding, KV pages, cache-hit cap).
//!
//! Pure host arithmetic. It encodes the constraints the frozen engine places on a
//! prompt (packed prefill chunking, the YOCO tail block, odd producer boundaries,
//! the context tiers) and the prefix-cache hit rule, so the serve loop, the cache spec and
//! the tests share one definition.
//!
//! Engine facts mirrored here (the frozen engine, official configuration):
//! - layers 0..20 are YOCO producers, 20..40 consumers; a prompt's last
//!   `YOCO_KEEP` rows are the only rows that run the consumer layers;
//! - the tail dispatch rounds the keep count up to a multiple of 8 rows
//!   (`decode_scheduler.rs` `yoco_tail_rows`: the layer-20 candidate builder
//!   needs a multiple of 8 rows);
//! - KV is paged in 128-token pages (`layer0::KV_ALLOCATION_PAGE`).

use std::ops::Range;

/// KV allocation and cache page size in tokens.
pub const PAGE_TOKENS: u32 = 128;
/// SWA window of every attention layer.
pub const SWA_WINDOW: u32 = 128;
/// DSpark draft length of the official configuration.
pub const NEXTN: u32 = 5;
/// SWA ring rows per layer: window plus speculative backtracking (DeepInfer
/// `cache_engine.py`: window + max(nextn + 1, 1)).
pub const SWA_RING: u32 = SWA_WINDOW + NEXTN + 1;
/// YOCO keep count of the official configuration (DeepInfer
/// `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`, at least window + 12).
pub const YOCO_KEEP: u32 = 140;
/// Row multiple of the tail (full 40-layer) prefill dispatch.
pub const TAIL_ROW_MULTIPLE: u32 = 8;
/// YOCO producer layers (0..20) whose SWA ring a cache snapshot must hold.
pub const PRODUCER_LAYERS: u32 = 20;
/// Bytes per token of one SWA ring row (MXFP8 SWA KV, `layer0::MLA_KV_BYTES_PER_TOKEN`).
pub const SWA_ROW_BYTES: u32 = 528;
/// Bytes of one producer SWA ring snapshot (equals DeepInfer's
/// `state_size_to_disk`, deployment Q&A: 20 x 134 x 528).
pub const SWA_SNAPSHOT_BYTES: u64 =
    PRODUCER_LAYERS as u64 * SWA_RING as u64 * SWA_ROW_BYTES as u64;
/// Requests per rank the engine can run at once (DSpark draft rows 160 / 5,
/// prefill metadata `MAX_REQUESTS`).
pub const MAX_RUNNING_PER_RANK: u32 = 32;
/// Context limit of the native index path (`decode40::NATIVE_INDEX_MAX_CONTEXT`):
/// the 16K tier, whose pins every build carries.
pub const NATIVE_INDEX_MAX_CONTEXT: u32 = 16384;
/// The longest context tier the linked engine has passed (the engine's long-context gates:
/// 32K, 128K and 1M, all on the on-demand KV arena above 16K); the engine refuses a
/// longer `DS41F_OSS_MAX_MODEL_LEN`
/// at start-up. The engine picks its context tier from the deployment's length;
/// `defaults/b200x8.toml` sets the default [`DEFAULT_MAX_MODEL_LEN`] to this limit,
/// and a shorter tier is an explicit `--max-model-len`.
pub const ENGINE_MAX_MODEL_LEN: u32 = 1 << 20;
/// The default `max-model-len` of `defaults/b200x8.toml`: the 1M tier.
pub const DEFAULT_MAX_MODEL_LEN: u32 = ENGINE_MAX_MODEL_LEN;

/// Rows of the tail dispatch for a keep count.
pub const fn tail_rows(keep: u32) -> u32 {
    keep.div_ceil(TAIL_ROW_MULTIPLE) * TAIL_ROW_MULTIPLE
}

/// How one prompt is prefilled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptPlan {
    /// Rows that run only the producer layers (P dispatches).
    pub producer: Range<u32>,
    /// Rows that run all 40 layers (one F dispatch).
    pub tail: Range<u32>,
    /// Placeholder rows the F dispatch adds in front of a short tail so its
    /// row count is a multiple of 8 (the placeholder rows belong to no request).
    pub tail_pad_rows: u32,
    /// First row of the consumer-layer visibility rectangle (`L - keep`, or 0).
    pub keep_start: u32,
    /// The producer/tail boundary is odd, so the ratio-2 compressor leaves one
    /// pending row there. The frozen engine rejects this; it is reported so the
    /// scheduler can refuse or route the request where the engine has no odd-boundary support.
    pub odd_boundary: bool,
}

impl PromptPlan {
    /// Total rows the F dispatch runs, padding included.
    pub fn tail_dispatch_rows(&self) -> u32 {
        self.tail.end - self.tail.start + self.tail_pad_rows
    }
}

/// Split a prompt of `len` tokens (`len >= 1`) for the YOCO prefill.
pub fn plan_prompt(len: u32, keep: u32) -> PromptPlan {
    assert!(len >= 1, "a prompt has at least one token");
    let rows = tail_rows(keep);
    if len <= rows {
        // DeepInfer `yoco_equiv.py` "N < keep_tokens": the rectangle covers the
        // whole sequence and the truncation degenerates to the identity.
        PromptPlan {
            producer: 0..0,
            tail: 0..len,
            tail_pad_rows: len.next_multiple_of(TAIL_ROW_MULTIPLE) - len,
            keep_start: len.saturating_sub(keep),
            odd_boundary: false,
        }
    } else {
        let split = len - rows;
        PromptPlan {
            producer: 0..split,
            tail: split..len,
            tail_pad_rows: 0,
            keep_start: len - keep,
            odd_boundary: !split.is_multiple_of(2),
        }
    }
}

/// Largest cache hit (tokens) a prompt of `len` tokens may reuse exactly:
/// the last page boundary at or before the tail dispatch (the YOCO tail block is
/// always recomputed: its consumer layers were never run by a producer dispatch),
/// `floor((L - 144) / 128) * 128` with the 144-row YOCO tail block. A hit or
/// snapshot point exactly at the tail start (`L - 144` a multiple of 128) is
/// accepted by the engine's `submit_cached` / `submit_resumed`: the request then
/// runs only its tail dispatch. The hit is only usable where an SWA snapshot was
/// stored at that position.
pub fn cache_hit_cap(len: u32, keep: u32) -> u32 {
    let plan = plan_prompt(len, keep);
    plan.producer.end / PAGE_TOKENS * PAGE_TOKENS
}

/// Position at which a request inserted into the cache must end a producer
/// chunk so its SWA ring can be snapshotted; `None` when nothing is cacheable.
pub fn snapshot_point(len: u32, keep: u32) -> Option<u32> {
    Some(cache_hit_cap(len, keep)).filter(|&point| point > 0)
}

/// Producer ranges a request still has to run after a cache hit of `hit`
/// tokens, cut at the snapshot point so the ring can be captured there. Budget
/// packing across requests is the scheduler's job; these are the mandatory
/// boundaries only.
pub fn producer_segments(len: u32, keep: u32, hit: u32, snapshot: bool) -> Vec<Range<u32>> {
    let plan = plan_prompt(len, keep);
    assert!(hit <= cache_hit_cap(len, keep) && hit.is_multiple_of(PAGE_TOKENS), "invalid cache hit");
    let mut cuts = vec![hit];
    if let Some(point) = snapshot_point(len, keep).filter(|&point| snapshot && point > hit) {
        cuts.push(point);
    }
    cuts.push(plan.producer.end);
    cuts.dedup();
    cuts.windows(2).map(|pair| pair[0]..pair[1]).filter(|range| !range.is_empty()).collect()
}

/// Why a request cannot be admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitError {
    /// Empty prompt or zero `max_new_tokens`.
    Invalid(&'static str),
    /// Prompt plus output exceeds the context limit.
    TooLong { max: u32 },
    /// A length the current engine build cannot run yet (explicit refusal
    /// instead of a failure inside the engine).
    Unsupported(String),
}

/// What the linked engine accepts. The serve interface itself takes any
/// length; this is the gate in front of the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineLimits {
    /// `Some(set)`: only these prompt lengths (the frozen engine's lengths).
    pub prompt_lengths: Option<&'static [u32]>,
    /// Largest `max_new_tokens`.
    pub max_new_tokens: u32,
    /// Largest prompt plus output.
    pub max_model_len: u32,
}

/// The frozen engine (`decode_scheduler.rs` `submit_with_output`): prompts of
/// 16, 512, 1024 or 8192 tokens, at most 1024 output tokens.
pub const R11_ENGINE_LIMITS: EngineLimits = EngineLimits {
    prompt_lengths: Some(&[16, 512, 1024, 8192]),
    max_new_tokens: 1024,
    max_model_len: 8192 + 1024,
};

/// Phase one of variable-length support, the engine's freeze point (any
/// prompt, outputs up to the model length, below the native index context
/// limit). The long-context tiers raise the limit as their gates pass.
pub const PHASE1_ENGINE_LIMITS: EngineLimits = EngineLimits {
    prompt_lengths: None,
    max_new_tokens: ENGINE_MAX_MODEL_LEN - 1,
    max_model_len: ENGINE_MAX_MODEL_LEN,
};

/// The engine's model length for a served `max_model_len`
/// (`DS41F_OSS_MAX_MODEL_LEN`): a multiple of 128 in 1024..=ENGINE_MAX_MODEL_LEN, at least
/// the served length (which admission keeps at or below [`PHASE1_ENGINE_LIMITS`]).
pub fn engine_model_len(max_model_len: u32) -> u32 {
    max_model_len.div_ceil(128).saturating_mul(128).clamp(1024, ENGINE_MAX_MODEL_LEN)
}

impl EngineLimits {
    /// The prompt length for the frontend's warmup and `/health_generate`
    /// probes while only some lengths are accepted (the shortest of them);
    /// `None` once any length is, so the frontend uses its own short probe.
    pub fn warmup_prompt_len(&self) -> Option<u32> {
        self.prompt_lengths.and_then(|lens| lens.iter().copied().min())
    }

    /// Admit a request: the context limit first, then the engine's own set.
    /// Returns the KV pages the request needs.
    pub fn admit(&self, prompt: u32, max_new: u32) -> Result<u32, AdmitError> {
        let pages = admit(prompt, max_new, self.max_model_len)?;
        if let Some(lengths) = self.prompt_lengths {
            if !lengths.contains(&prompt) {
                return Err(AdmitError::Unsupported(format!(
                    "this build runs prompts of {lengths:?} tokens only (got {prompt}); arbitrary lengths are pending"
                )));
            }
        }
        if max_new > self.max_new_tokens {
            return Err(AdmitError::Unsupported(format!(
                "this build generates at most {} tokens per request (asked {max_new})",
                self.max_new_tokens
            )));
        }
        Ok(pages)
    }
}

/// Check a request against the context limit; returns the KV pages it needs.
/// The last output token is never fed back, so the KV holds
/// `prompt + max_new - 1` positions (`DecodeScheduler::allocated_kv_blocks`).
pub fn admit(prompt: u32, max_new: u32, max_model_len: u32) -> Result<u32, AdmitError> {
    if prompt == 0 {
        return Err(AdmitError::Invalid("empty prompt"));
    }
    if max_new == 0 {
        return Err(AdmitError::Invalid("max_new_tokens must be at least 1"));
    }
    let total = prompt.checked_add(max_new).ok_or(AdmitError::TooLong { max: max_model_len })?;
    if prompt >= max_model_len || total > max_model_len {
        return Err(AdmitError::TooLong { max: max_model_len });
    }
    Ok((total - 1).div_ceil(PAGE_TOKENS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_prompt_len_is_an_admitted_length() {
        let len = R11_ENGINE_LIMITS.warmup_prompt_len().unwrap();
        assert_eq!(len, 16);
        assert!(R11_ENGINE_LIMITS.admit(len, 1).is_ok());
        assert_eq!(PHASE1_ENGINE_LIMITS.warmup_prompt_len(), None);
    }

    #[test]
    fn official_prompt_matches_the_r11_split() {
        // An 8192 prompt runs producer rows 0..8048 and one 144-row tail.
        let plan = plan_prompt(8192, YOCO_KEEP);
        assert_eq!((plan.producer, plan.tail.clone(), plan.tail_pad_rows), (0..8048, 8048..8192, 0));
        assert_eq!((plan.keep_start, plan.odd_boundary), (8052, false));
        assert_eq!(tail_rows(YOCO_KEEP), 144);
        assert_eq!(SWA_RING, 134);
        assert_eq!(SWA_SNAPSHOT_BYTES, 1_415_040);
    }

    #[test]
    fn every_length_covers_each_row_once_and_respects_the_dispatch_rules() {
        for len in 1..ENGINE_MAX_MODEL_LEN {
            let plan = plan_prompt(len, YOCO_KEEP);
            assert_eq!(plan.producer.start, 0);
            assert_eq!(plan.producer.end, plan.tail.start, "len {len}");
            assert_eq!(plan.tail.end, len);
            assert_eq!(plan.tail_dispatch_rows() % TAIL_ROW_MULTIPLE, 0, "len {len}");
            assert!(plan.tail.end - plan.tail.start >= len.min(YOCO_KEEP));
            assert!(plan.keep_start >= plan.tail.start);
            assert_eq!(plan.odd_boundary, !plan.producer.end.is_multiple_of(2));
            let cap = cache_hit_cap(len, YOCO_KEEP);
            assert!(cap.is_multiple_of(PAGE_TOKENS) && cap <= plan.producer.end, "len {len}");
            assert!(cap == 0 || len - cap >= tail_rows(YOCO_KEEP));
        }
    }

    #[test]
    fn short_prompts_run_all_layers_with_front_padding() {
        let plan = plan_prompt(1, YOCO_KEEP);
        assert_eq!((plan.producer, plan.tail, plan.tail_pad_rows), (0..0, 0..1, 7));
        let plan = plan_prompt(144, YOCO_KEEP);
        assert_eq!((plan.tail, plan.tail_pad_rows, plan.keep_start), (0..144, 0, 4));
        let plan = plan_prompt(145, YOCO_KEEP);
        assert_eq!((plan.producer, plan.tail, plan.odd_boundary), (0..1, 1..145, true));
        assert_eq!(cache_hit_cap(271, YOCO_KEEP), 0);
        assert_eq!(cache_hit_cap(272, YOCO_KEEP), 128, "a producer part of exactly one page");
        assert_eq!(cache_hit_cap(273, YOCO_KEEP), 128);
        assert_eq!(cache_hit_cap(8336, YOCO_KEEP), 8192);
    }

    #[test]
    fn producer_segments_start_at_the_hit_and_cut_at_the_snapshot() {
        assert_eq!(producer_segments(8192, YOCO_KEEP, 0, false), vec![0..8048]);
        assert_eq!(producer_segments(8192, YOCO_KEEP, 0, true), [0..7936, 7936..8048]);
        assert_eq!(producer_segments(8192, YOCO_KEEP, 7936, true), vec![7936..8048]);
        assert_eq!(producer_segments(100, YOCO_KEEP, 0, true), Vec::<Range<u32>>::new());
        for len in [273u32, 1000, 4097, 16383] {
            for hit in (0..=cache_hit_cap(len, YOCO_KEEP)).step_by(PAGE_TOKENS as usize) {
                let segments = producer_segments(len, YOCO_KEEP, hit, true);
                let covered: u32 = segments.iter().map(|r| r.end - r.start).sum();
                assert_eq!(covered, plan_prompt(len, YOCO_KEEP).producer.end - hit);
            }
        }
    }

    #[test]
    fn engine_limits_refuse_unsupported_lengths_explicitly() {
        assert_eq!(R11_ENGINE_LIMITS.admit(8192, 1024), Ok(72));
        assert!(matches!(R11_ENGINE_LIMITS.admit(8191, 16), Err(AdmitError::Unsupported(_))));
        assert!(matches!(R11_ENGINE_LIMITS.admit(512, 1025), Err(AdmitError::Unsupported(_))));
        assert_eq!(R11_ENGINE_LIMITS.admit(8192, 1025), Err(AdmitError::TooLong { max: 9216 }));
        assert_eq!(PHASE1_ENGINE_LIMITS.admit(7, 4096), Ok(33));
        assert_eq!(PHASE1_ENGINE_LIMITS.admit(32767, 2), Ok(256));
        assert_eq!(PHASE1_ENGINE_LIMITS.admit((1 << 20) - 1, 2), Err(AdmitError::TooLong { max: 1 << 20 }));
        assert_eq!(PHASE1_ENGINE_LIMITS.admit(16383, 2), Ok(128));
        assert_eq!(engine_model_len(16384), 16384);
        assert_eq!(engine_model_len(32768), 32768);
        assert_eq!(engine_model_len(5000), 5120);
        assert_eq!(engine_model_len(7), 1024);
        assert_eq!(engine_model_len(131072), 131072);
        assert_eq!(engine_model_len(1 << 20), 1 << 20);
        assert_eq!(engine_model_len(1 << 21), 1 << 20);
    }

    #[test]
    fn admission_checks_the_context_limit() {
        assert_eq!(admit(8192, 1024, 16384), Ok(72));
        assert_eq!(admit(8192, 1026, 16384), Ok(73));
        assert_eq!(admit(0, 1, 16384), Err(AdmitError::Invalid("empty prompt")));
        assert!(matches!(admit(1, 0, 16384), Err(AdmitError::Invalid(_))));
        assert_eq!(admit(16384, 1, 16384), Err(AdmitError::TooLong { max: 16384 }));
        assert_eq!(admit(16383, 1, 16384), Ok(128));
        assert_eq!(admit(8000, 9000, 16384), Err(AdmitError::TooLong { max: 16384 }));
    }
}
