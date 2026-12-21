//! Host sampling over f32 logits.
//!
//! The official defaults are the checkpoint's own, cited from the artifact the runtime
//! reads: `generation_config.json:9` is `"temperature": 1.0`, `generation_config.json:10`
//! is `"top_p": 0.95`, and the same file pins `eos_token_id: [154820, 154827, 154829]`
//! (`:3-7`) and `pad_token_id: 154820` (`:8`). The engine does not re-read that file: the
//! loader already owns JSON parsing and these three numbers are part of the contract, so
//! they live here as constants with the citation next to them.
//!
//! # Scope
//!
//! This is the **host reference sampler**: one row of f32 logits in, one token id out. The
//! device-side sampler (a greedy/sampled step inside a capture window) is not part of this module,
//! and neither are `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`,
//! logprobs or beam search.
//!
//! # The PRNG is an in-house choice, not an upstream port
//!
//! The build host is offline and this crate may not grow a dependency, so the draw uses a
//! self-contained `xorshift64*` generator. Upstream stacks use `torch.Generator` (Philox /
//! MT19937) or their own device generators, so a same-seed stream here is **not**
//! bit-compatible with them. The sampler is judged by unit tests (seed reproducibility,
//! greedy equivalence, the top-p boundary), not by cross-implementation stream equality;
//! distribution-level agreement is recorded as an open question and is
//! Phase 6 work. The generator is fully specified in [`xorshift64_star`], so a future
//! port can replace it without touching the sampling rule.

use crate::{Error, Result};

/// Official `temperature` from `generation_config.json:9`.
pub const OFFICIAL_TEMPERATURE: f32 = 1.0;
/// Official `top_p` from `generation_config.json:10`.
pub const OFFICIAL_TOP_P: f32 = 0.95;

/// The seed substituted when the caller passes 0.
///
/// `xorshift64*` has a fixed point at zero, so a raw 0 seed would produce an all-zero
/// stream. Rather than special-casing the draw, the seed is mapped to a documented
/// constant; every other `u64` is used as-is.
const SEED_ZERO_SUBSTITUTE: u64 = 0x9E37_79B9_7F4A_7C15;

/// The `xorshift64*` multiplier (Vigna's published constant).
const XORSHIFT64_STAR_MULTIPLIER: u64 = 0x2545_F491_4F6C_DD1D;

/// Sampling parameters for one decode step.
///
/// `top_k == 0` means "disabled", matching the official `generation_config.json`, which
/// carries no `top_k` at all. A negative `top_k` (some stacks spell "disabled" as `-1`)
/// is **refused** by [`SamplingParams::validate`] rather than reinterpreted: the lifecycle's
/// fail-fast rule forbids silently guessing what the caller meant.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::official()
    }
}

impl SamplingParams {
    /// `temperature = 1.0`, `top_p = 0.95`, `top_k` disabled, `seed = 0`.
    pub fn official() -> Self {
        Self {
            temperature: OFFICIAL_TEMPERATURE,
            top_p: OFFICIAL_TOP_P,
            top_k: 0,
            seed: 0,
        }
    }

    /// The deterministic arm: `temperature = 0` selects [`Sampler::sample`]'s argmax path.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        }
    }

    /// True when the draw is exact argmax (temperature is exactly zero).
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// Refuse values that cannot mean anything.
    ///
    /// * `temperature` must be finite and `>= 0` (0 is the greedy arm, not a draw).
    /// * `top_p` must be finite and inside `(0, 1]`.
    /// * `top_k` must be `>= 0` (0 disables it; `-1` is not silently accepted).
    ///
    /// `seed` is never invalid: every `u64` names a stream.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Error::new(format!(
                "sampling: temperature is {}, must be finite and >= 0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Error::new(format!(
                "sampling: top_p is {}, must be finite and inside (0, 1]",
                self.top_p
            )));
        }
        if self.top_k < 0 {
            return Err(Error::new(format!(
                "sampling: top_k is {}, must be >= 0 (0 disables it; -1 is not a synonym)",
                self.top_k
            )));
        }
        Ok(())
    }
}

/// The exact-argmax index, ties broken by the lowest index.
///
/// The check is strict `>`, so the first of several equal maxima wins. This is the same
/// tie rule the router (contract D9 / S-25) and the MTP greedy path use, which is
/// why the comparison is not `>=`.
pub fn argmax(logits: &[f32]) -> Result<u32> {
    check_logits(logits)?;
    let mut best = 0usize;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

/// Every logit must be finite: NaN silently loses every comparison and `-inf` would make
/// the softmax divide by a non-finite mass, so both are named instead of absorbed.
fn check_logits(logits: &[f32]) -> Result<()> {
    if logits.is_empty() {
        return Err(Error::new("sampling: logits is empty, there is no token to draw"));
    }
    for (i, v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::new(format!(
                "sampling: logits[{i}] is {v}, every logit must be finite"
            )));
        }
    }
    Ok(())
}

/// One step of the documented `xorshift64*` generator.
///
/// This is Vigna's 2016 variant: xor-shift with `(12, 25, 27)`, then multiply by the
/// odd constant [`XORSHIFT64_STAR_MULTIPLIER`] to spread the low bits. It has a full
/// period of `2^64 - 1` for any non-zero state, which is why [`SEED_ZERO_SUBSTITUTE`]
/// exists.
pub fn xorshift64_star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(XORSHIFT64_STAR_MULTIPLIER)
}

/// The sampler: parameters plus the PRNG state.
///
/// The state advances once per drawn token, including on the greedy path, so a caller
/// that switches from greedy to sampled mid-stream gets a stream position that depends
/// only on the number of draws and not on which arm produced them. `draws` is the
/// observable counter a lane can print.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    state: u64,
    draws: u64,
}

impl Sampler {
    /// Validate the parameters and seed the generator.
    pub fn new(params: SamplingParams) -> Result<Self> {
        params.validate()?;
        let state = if params.seed == 0 {
            SEED_ZERO_SUBSTITUTE
        } else {
            params.seed
        };
        Ok(Self {
            params,
            state,
            draws: 0,
        })
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// How many tokens this sampler has produced.
    pub fn draws(&self) -> u64 {
        self.draws
    }

    /// Draw the next token id.
    ///
    /// `temperature == 0` returns [`argmax`] bit-identically and does not touch the
    /// distribution path. Otherwise the nucleus distribution is built by
    /// [`nucleus_distribution`] and one value is drawn from it.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        check_logits(logits)?;
        self.draws = self.draws.saturating_add(1);
        if self.params.is_greedy() {
            return argmax(logits);
        }
        let support = nucleus_distribution(logits, &self.params)?;
        let r = self.next_f64();
        let mut acc = 0.0f64;
        for (index, prob) in &support {
            acc += *prob;
            if r < acc {
                return Ok(*index);
            }
        }
        // The support is renormalised to sum to 1, and `r` is in [0, 1), so the walk
        // always returns above; this is the belt-and-braces tail for a compiler that
        // reassociates the accumulation.
        support
            .last()
            .map(|(index, _)| *index)
            .ok_or_else(|| Error::new("sampling: the nucleus support is empty"))
    }

    /// A uniform `f64` in `[0, 1)`: the top 53 bits of one generator step.
    fn next_f64(&mut self) -> f64 {
        let x = xorshift64_star(&mut self.state);
        (x >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// The nucleus (top-p) support after temperature, top-k and top-p, in descending
/// probability order, renormalised so the returned masses sum to 1.
///
/// The computation is f64 throughout, including the temperature division and the two
/// normalisations: the f32 logits are widened first, so the only f32 loss is in the
/// logits themselves. The unit tests pin `sum - 1` to `1e-12`.
///
/// Order of operations (the standard one, and the one the tests pin):
/// 1. scale by `temperature` and exponentiate relative to the row maximum (no overflow);
/// 2. keep the `top_k` largest scores, ties broken by lowest index;
/// 3. normalise the kept mass to 1;
/// 4. walk the descending order and stop at the first prefix whose cumulative
///    probability is `>= top_p`, always keeping at least one token;
/// 5. renormalise the prefix to 1.
pub fn nucleus_distribution(
    logits: &[f32],
    params: &SamplingParams,
) -> Result<Vec<(u32, f64)>> {
    check_logits(logits)?;
    params.validate()?;
    if params.is_greedy() {
        return Err(Error::new(
            "sampling: nucleus_distribution is undefined at temperature 0; \
             temperature 0 is the exact-argmax arm",
        ));
    }

    let temperature = params.temperature as f64;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut support: Vec<(u32, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, ((*v as f64 - max as f64) / temperature).exp()))
        .collect();

    // Descending by score, and by ascending index where scores tie. `total_cmp` is
    // total even for the finite values `check_logits` guarantees; the index tie-break
    // keeps the output independent of the sort's stability.
    support.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });

    if params.top_k > 0 {
        let k = params.top_k as usize;
        support.truncate(k.min(support.len()));
    }

    let mass: f64 = support.iter().map(|(_, p)| *p).sum();
    if !mass.is_finite() || mass <= 0.0 {
        return Err(Error::new(format!(
            "sampling: the temperature-scaled mass is {mass}, the logits cannot be normalised"
        )));
    }
    for (_, p) in support.iter_mut() {
        *p /= mass;
    }

    let mut cumulative = 0.0f64;
    let mut keep = 0usize;
    for (_, p) in support.iter() {
        cumulative += *p;
        keep += 1;
        if cumulative >= params.top_p as f64 {
            break;
        }
    }
    support.truncate(keep.max(1));

    let prefix_mass: f64 = support.iter().map(|(_, p)| *p).sum();
    for (_, p) in support.iter_mut() {
        *p /= prefix_mass;
    }
    Ok(support)
}
