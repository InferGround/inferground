//! ig-prefill-step-plan -- Stage-2 T-1 (route 3 / TTFT) CPU-only capacity
//! self-check for the prefill step ceiling tiers.
//!
//! Two modes, one switch:
//!
//!   * IG_PREFILL_MOE_STEP_CAP unset / empty -> one JSON SKIP line, rc=0, and
//!     ZERO engine calls: the lane is default-off, so the default layout is
//!     never even read here. The default-off evidence boundary is the same one
//!     Route-E0 states (source/artifact identity plus zero lane calls, not an
//!     end-to-end bit-identical device run).
//!
//!   * IG_PREFILL_MOE_STEP_CAP set to a declared tier -> print the capacity
//!     ledger the tier implies, computed from the engine's own ceilings, row
//!     basis and capacity formulas (never re-derived here), plus the fail-loud
//!     negatives. ok:0 and rc=1 when any check fails.
//!
//! No CUDA, no device, no model file: the whole lane is host arithmetic over
//! the engine's pure functions, so it runs on the CPU red line.

use ig_engine::{
    comp5b_max_comp, devcsr_rows_cap, prefill_alloc_rows, prefill_step_cap,
    prefill_step_min_prompt, prefill_t_max, resolve_prefill_moe_step, state_batch_floor,
    state_recv_rows, PREFILL_MOE_STEP_CAP_ENV, PREFILL_MOE_STEP_MAX, PREFILL_MOE_STEP_TIERS,
    PREFILL_STEP_MIN_PROMPT_ENV,
};

/// The device-CSR lane floor (dsv4::FP8_DEVCSR_MAX_ROWS); the lane cap must be
/// at least this, so the check below uses it as the floor argument.
const DEVCSR_FLOOR_ROWS: usize = 128;

fn env_u32(key: &str) -> Option<u32> {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok())
}

fn main() {
    let raw = std::env::var(PREFILL_MOE_STEP_CAP_ENV).ok();
    let armed = raw.as_deref().map(str::trim).map(|s| !s.is_empty()).unwrap_or(false);
    if !armed {
        // Default-off PATH: no engine call, no CUDA, no allocation. The factory
        // tier is the literal below and is pinned by an engine unit test.
        println!(
            "{{\"lane\":\"prefill-step-plan\",\"switch\":\"{PREFILL_MOE_STEP_CAP_ENV}\",\"enabled\":0,\"verdict\":\"SKIP\",\"factory_tier\":{PREFILL_MOE_STEP_MAX},\"engine_calls\":0}}"
        );
        return;
    }

    // From here on the switch is armed and the engine surface is read.
    let tier = prefill_step_cap();
    let guard = prefill_step_min_prompt();
    let tm = prefill_t_max();
    let step = ig_engine::moe_dispatch_rows();
    let alloc_rows = prefill_alloc_rows();
    let comp_rows = ig_engine::comp5b_rows();
    let mb = state_batch_floor(step);
    let world = env_u32("IG_EP_WORLD").unwrap_or(1) as usize;
    let deepe_cabi = std::env::var("IG_EP_DEEPE_CABI").as_deref() == Ok("1");
    let mb_moe = if deepe_cabi { mb * world.max(1) } else { mb };
    let recv_rows = state_recv_rows(mb_moe as u32, mb as u32) as usize;
    let recv_cap = mb.saturating_mul(world.max(1)).min(recv_rows);
    // Per-dispatch bound: the outer prefill chunk is capped by State::max_batch
    // (= the batch floor), and bound_r = min(outer chunk, dispatch width).
    let bound_r = mb.min(step).max(1);
    let recv_bound = world.max(1) * bound_r;
    // comp5b emitters: one full step must fit for every declared ratio.
    // Per-ratio closure: the comp row basis (comp5b_rows) must cover one full
    // step of compressed rows at EVERY declared ratio -- a max-need against a
    // min-cap comparison would be a category error, so both are tracked per
    // ratio and the worst slack is reported.
    let ratios: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];
    let mut comp_need = 0u32;
    let mut comp_slack_min = i64::MAX;
    for r in ratios {
        let need = (step as u32).div_ceil(r) + 1;
        let cap = comp5b_max_comp(comp_rows as u32, 16, r);
        comp_need = comp_need.max(need);
        comp_slack_min = comp_slack_min.min(i64::from(cap) - i64::from(need));
    }
    let devcsr_cap = devcsr_rows_cap(world, alloc_rows, DEVCSR_FLOOR_ROWS);

    let mut ok = 1u32;
    let check = |name: &str, pass: bool, ok: &mut u32, out: &mut Vec<String>| {
        out.push(format!("\"{name}\":{}", u32::from(pass)));
        if !pass {
            *ok = 0;
        }
    };
    let mut checks: Vec<String> = Vec::new();
    // The tier itself: declared, and the guard witness is present.
    check(
        "tier_declared",
        PREFILL_MOE_STEP_TIERS.contains(&tier),
        &mut ok,
        &mut checks,
    );
    check(
        "guard_armed",
        tier == PREFILL_MOE_STEP_MAX || guard > 0,
        &mut ok,
        &mut checks,
    );
    // Over-cap negative: a step above the armed ceiling must be refused, not
    // clamped. cap * 2 is the first illegal power of two above the tier.
    let over = resolve_prefill_moe_step(Some(&(tier * 2).to_string()), tm, tier);
    check("over_cap_refused", over.is_err(), &mut ok, &mut checks);
    // The armed step is inside the ceiling it was validated for.
    check("step_within_cap", step <= tier, &mut ok, &mut checks);
    check("step_is_power_of_two", step.is_power_of_two(), &mut ok, &mut checks);
    // Receive side: the static receive bound may never exceed the slot scratch.
    check("recv_bound_within_cap", recv_bound <= recv_cap, &mut ok, &mut checks);
    // comp5b: a full step of compressed rows must fit at every ratio.
    check(
        "comp_rows_cover_step",
        comp_slack_min >= 0,
        &mut ok,
        &mut checks,
    );
    // Device-CSR lane: the cap must follow the row basis times the world.
    check(
        "devcsr_covers_world_alloc",
        devcsr_cap >= world.max(1) * alloc_rows,
        &mut ok,
        &mut checks,
    );
    // The batch floor must have followed the step, otherwise the outer chunk
    // (State::max_batch) would cap bound_r below the armed dispatch width.
    check("batch_floor_follows_step", mb >= step, &mut ok, &mut checks);
    // The row basis must follow the step (the S0/S1 identity).
    check("alloc_rows_follow_step", alloc_rows >= step, &mut ok, &mut checks);
    check(
        "comp_rows_follow_step",
        comp_rows >= step as u32,
        &mut ok,
        &mut checks,
    );

    println!(
        "{{\"lane\":\"prefill-step-plan\",\"switch\":\"{PREFILL_MOE_STEP_CAP_ENV}\",\"enabled\":1,\"switch_raw\":\"{}\",\"tier_cap\":{tier},\"factory_tier\":{PREFILL_MOE_STEP_MAX},\"tiers\":{:?},\"guard_env\":\"{PREFILL_STEP_MIN_PROMPT_ENV}\",\"guard_min_prompt\":{guard},\"t_max\":{tm},\"step\":{step},\"alloc_rows\":{alloc_rows},\"comp_rows\":{comp_rows},\"batch_floor\":{mb},\"world\":{world},\"deepe_cabi\":{},\"recv_rows\":{recv_rows},\"recv_cap\":{recv_cap},\"bound_r\":{bound_r},\"recv_bound\":{recv_bound},\"comp5b_need\":{comp_need},\"comp5b_slack_min\":{comp_slack_min},\"devcsr_cap_rows\":{devcsr_cap},\"checks\":{{{}}},\"ok\":{ok}}}",
        raw.as_deref().unwrap_or(""),
        PREFILL_MOE_STEP_TIERS,
        u32::from(deepe_cabi),
        checks.join(",")
    );
    if ok == 0 {
        std::process::exit(1);
    }
}
