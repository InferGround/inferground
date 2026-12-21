//! Sandbox gates: the per-rank KV / indexer-K byte ledger and the
//! per-rank tier budget.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5D5-11 eight ranks of the real geometry reproduce the known 1M totals | `p5d5_per_rank_kv_bytes_reconcile` |
//! | G-P5D5-11b a rank just under and just over the tier budget | `p5d5_per_rank_tier_budget_refuses_by_name` |
//! | G-P5D5-11b spill then fit (the 1M single sequence on one card) | `p5d5_kv_ledger_spills_then_fits` |
//! | G-P5D5-11 the ledger is keyed to the plan's rank set | `p5d5_kv_ledger_wrong_rank_set_is_refused` |
//! | G-P5D5-11 a tampered witness line does not add up | `p5d5_kv_ledger_tampered_byte_count_is_refused` |
//!
//! Every number here is derived from `KvConfig` / `KvDtype` / the 1M capacity
//! module, never re-typed: 78 layers, the 21-full-layer schedule, 656 B MLA rows,
//! 132 B indexer-K rows, 2048-key selection width and the 44 GiB per-card budget.
//! Nothing here needs a GPU.

use mimo26f_engine::dp_attn::ReqOwnership;
use mimo26f_engine::kv::KvConfig;
use mimo26f_engine::kv_ledger::{
    check_witness_line, LedgerGeometry, PerRankKvLedger, RankTierBudget, RequestKv, SpillPolicy,
    GIB_BYTES,
};
use mimo26f_engine::kv_tier_1m::{one_m_kv_config, OneMCapacity};
use mimo26f_engine::RankPlan;

/// The real checkpoint geometry: 78 trunk layers, 21 full layers, FP8 rows, 1M
/// max tokens, 128-token blocks.
fn real_cfg() -> KvConfig {
    one_m_kv_config()
}

fn real_geometry() -> LedgerGeometry {
    LedgerGeometry::real()
}

/// The 44 GiB per-card budget and the 1M capacity the known totals come from.
fn real_budget_and_capacity(cfg: &KvConfig) -> (RankTierBudget, OneMCapacity) {
    let capacity = OneMCapacity::from_config(cfg).expect("the real 1M capacity");
    (RankTierBudget::per_card(), capacity)
}

/// Eight requests of 131072 tokens each, one per rank: the 1M context split evenly
/// over the eight-card DP group.
fn eight_by_eighth(cfg: &KvConfig) -> (RankPlan, ReqOwnership, Vec<RequestKv>) {
    let plan = RankPlan::contiguous(8).expect("eight cards");
    let mut own = ReqOwnership::new(8).expect("eight-card ownership");
    let tokens = (cfg.max_tokens / 8) as u64;
    let requests = (0..8)
        .map(|req| {
            own.admit(req, req as u64).expect("in-order admission");
            RequestKv::new(req, tokens)
        })
        .collect();
    (plan, own, requests)
}

/// G-P5D5-11: the per-rank ledger of the real geometry. Eight ranks of 131072
/// tokens each reproduce the known 1M totals exactly (`one_m_bytes`), the
/// per-layer vectors sum to the totals, and `per_rank_kv_bytes` reports the rank's
/// own footprint rather than a global or cards-divided scalar.
#[test]
fn p5d5_per_rank_kv_bytes_reconcile() {
    let cfg = real_cfg();
    let (plan, own, requests) = eight_by_eighth(&cfg);
    let (budget, capacity) = real_budget_and_capacity(&cfg);
    let ledger =
        PerRankKvLedger::build(&plan, &own, &cfg, &requests, budget, SpillPolicy::Spill)
            .expect("eight eighth-context ranks fit the 44 GiB per-card budget");

    assert_eq!(ledger.cards(), 8);
    assert_eq!(ledger.ranks(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(ledger.rows().len(), 8);
    assert_eq!(
        ledger.total_bytes(),
        capacity.one_m_bytes,
        "eight ranks of 131072 tokens must add up to the known 1M total"
    );
    assert_eq!(ledger.total_bytes(), 56_560_189_440);
    assert_eq!(geometry_per_token(&ledger), 53_940);
    assert_eq!(ledger.total_tokens(), cfg.max_tokens as u64);

    // The known per-rank split of the 1M geometry (derived, then pinned once).
    let kv_rows = 131_072 * 78;
    let kv_bytes = kv_rows * 656;
    let indexer_rows = 131_072 * 21;
    let indexer_bytes = indexer_rows * 132;
    for row in ledger.rows() {
        assert_eq!(row.tokens(), 131_072, "rank {}", row.rank());
        assert_eq!(row.kv_rows(), kv_rows);
        assert_eq!(row.kv_bytes(), kv_bytes);
        assert_eq!(row.indexer_k_rows(), indexer_rows);
        assert_eq!(row.indexer_k_bytes(), indexer_bytes);
        assert_eq!(row.total_bytes(), kv_bytes + indexer_bytes);
        assert_eq!(row.device_bytes(), row.total_bytes());
        assert_eq!(row.host_bytes(), 0);
        assert_eq!(row.spilled_bytes(), 0);
        assert_eq!(row.kv_by_layer().len(), 78);
        assert_eq!(row.kv_by_layer()[0], 131_072 * 656);
        assert_eq!(row.indexer_k_by_layer().len(), 21);
        assert_eq!(row.indexer_k_by_layer()[0].1, 131_072 * 132);
        row.check_layers().expect("the per-layer sums are the totals");

        // The per-rank accessor is the row's own footprint, never a divided total.
        assert_eq!(
            mimo26f_engine::per_rank_kv_bytes(&ledger, row.rank()).expect("a bound rank"),
            row.total_bytes()
        );
    }
    assert_eq!(kv_bytes + indexer_bytes, 7_070_023_680);
    assert_eq!(ledger.total_bytes() / 8, 7_070_023_680);

    // Negative: a rank outside the plan's set is refused by name, not divided.
    let err = mimo26f_engine::per_rank_kv_bytes(&ledger, 8).expect_err("rank 8 is not bound");
    assert!(
        err.to_string()
            .contains("per-rank kv ledger: rank 8 is not bound by the plan's rank set"),
        "{err}"
    );

    // The witness line of every rank is recomputable by the judge side.
    for row in ledger.rows() {
        let line = ledger.line(row.rank()).expect("a bound rank line");
        assert!(
            line.starts_with(&format!(
                "mimo26f-p5d5-kv-ledger detail cards=8 rank={} ranks=<0,1,2,3,4,5,6,7>",
                row.rank()
            )),
            "{line}"
        );
        let checked = check_witness_line(&real_geometry(), 8, &budget, &line)
            .expect("the witness line adds up");
        assert_eq!(checked.total_bytes, row.total_bytes());
        assert_eq!(checked.tokens, 131_072);
        eprintln!("{line}");
    }
    eprintln!(
        "mimo26f-p5d5-kv-ledger OK cards=8 ranks=8 per_token=53940 one_m=56560189440 \
         rank_total=7070023680 budget=47244640256 spills=0"
    );
}

fn geometry_per_token(ledger: &PerRankKvLedger) -> u64 {
    ledger.geometry().per_token_bytes()
}

/// G-P5D5-11b: a rank just under the device budget fits with no spill; one row
/// more spills and is refused (no host tier by default), and with a host tier the
/// spill is recorded. Spilling refused (`SpillPolicy::Refuse`) is the device-tier
/// refusal, and a tighter aggregate cap is the total-tier refusal.
#[test]
fn p5d5_per_rank_tier_budget_refuses_by_name() {
    let cfg = real_cfg();
    let per_token = real_geometry().per_token_bytes();
    let budget = RankTierBudget::per_card();
    assert_eq!(budget.device_bytes(), 44 * GIB_BYTES);
    assert_eq!(budget.host_bytes(), 0);
    assert_eq!(budget.total_bytes(), 44 * GIB_BYTES);

    // The exact token counts on both sides of the 44 GiB line.
    let under = budget.device_bytes() / per_token;
    assert_eq!(under, 875_873);
    assert_eq!(under * per_token, 47_244_589_620);
    let over = under + 1;
    assert_eq!(over * per_token, 47_244_643_560);

    let plan = RankPlan::contiguous(1).expect("one card");
    let mut own = ReqOwnership::new(1).expect("ownership");
    own.admit(0, 0).expect("admission");

    // Just under: fully device resident, nothing spilled.
    let fits = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &[RequestKv::new(0, under)],
        budget,
        SpillPolicy::Spill,
    )
    .expect("a rank just under the device budget fits");
    let row = fits.row(0).expect("rank 0");
    assert_eq!(row.total_bytes(), 47_244_589_620);
    assert_eq!(row.device_bytes(), row.total_bytes());
    assert_eq!(row.spilled_bytes(), 0);

    // Just over: the device tier cannot hold it and no host tier is declared, so
    // the arm is refused **before** any allocation, naming the host tier.
    let err = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &[RequestKv::new(0, over)],
        budget,
        SpillPolicy::Spill,
    )
    .expect_err("one row over the device budget cannot fit a device-only budget");
    let msg = err.to_string();
    assert!(
        msg.contains("per-rank kv ledger: rank 0 kv_bytes=47244643560 exceeds the host tier budget 0"),
        "{msg}"
    );
    assert!(msg.contains("spilled=3304"), "{msg}");

    // Device refusal: the same rank with the spill refused instead of spilled.
    let err = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &[RequestKv::new(0, over)],
        budget,
        SpillPolicy::Refuse,
    )
    .expect_err("a device-only policy refuses the overflow");
    let msg = err.to_string();
    assert!(
        msg.contains("per-rank kv ledger: rank 0 kv_bytes=47244643560 exceeds the device tier budget 47244640256"),
        "{msg}"
    );
    assert!(msg.contains("spill is refused by the policy"), "{msg}");

    // The host spill policy: 3304 B spilled, device at the budget, total unchanged.
    let spill_budget = RankTierBudget::new(44 * GIB_BYTES, 3_304).expect("a 3304 B host tier");
    let spilled = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &[RequestKv::new(0, over)],
        spill_budget,
        SpillPolicy::Spill,
    )
    .expect("the overflow fits the declared host tier");
    let row = spilled.row(0).expect("rank 0");
    assert_eq!(row.device_bytes(), 47_244_640_256);
    assert_eq!(row.host_bytes(), 3_304);
    assert_eq!(row.spilled_bytes(), 3_304);
    assert_eq!(row.total_bytes(), 47_244_643_560);

    // Total refusal: the aggregate cap is tighter than the two tiers.
    let tight_total = RankTierBudget::with_total(44 * GIB_BYTES, 3_304, 47_244_589_620)
        .expect("an aggregate cap equal to the just-under footprint");
    let err = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &[RequestKv::new(0, over)],
        tight_total,
        SpillPolicy::Spill,
    )
    .expect_err("one row over the aggregate cap is the total-tier refusal");
    let msg = err.to_string();
    assert!(
        msg.contains("per-rank kv ledger: rank 0 kv_bytes=47244643560 exceeds the total tier budget 47244589620"),
        "{msg}"
    );
    assert!(msg.contains("device=47244640256 host=3304"), "{msg}");

    // A budget whose total is larger than its tiers is refused as incoherent.
    let err = RankTierBudget::with_total(1 << 20, 0, (1 << 20) + 1)
        .expect_err("a total above the tier sum cannot be a cap");
    assert!(
        err.to_string().contains("larger than the two tiers it caps"),
        "{err}"
    );
    // A zero device budget would refuse every rank and is refused itself.
    assert!(RankTierBudget::new(0, 0).is_err());
}

/// G-P5D5-11b: the documented 52.68 GiB single sequence landed on one card. With
/// the plan's 44 GiB cap it is refused (device-only and tighter-total forms); with
/// an explicit host tier equal to the known 9.32 GiB deficit it spills and fits.
/// The deficit is [`OneMCapacity`]'s, not a retyped literal.
#[test]
fn p5d5_kv_ledger_spills_then_fits() {
    let cfg = real_cfg();
    let (device_budget, capacity) = real_budget_and_capacity(&cfg);
    let one_m = capacity.one_m_bytes;
    assert_eq!(one_m, 56_560_189_440);
    let deficit = capacity.deficit_bytes;
    assert_eq!(deficit, 9_315_549_184);

    let plan = RankPlan::contiguous(8).expect("eight cards");
    let mut own = ReqOwnership::new(8).expect("ownership");
    own.admit(0, 0).expect("admission");
    let single = [RequestKv::new(0, cfg.max_tokens as u64)];

    // The overflow is a host-tier refusal on the device-only budget.
    let err = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &single,
        device_budget,
        SpillPolicy::Spill,
    )
    .expect_err("a 52.68 GiB sequence cannot fit a 44 GiB device tier");
    assert!(
        err.to_string().contains("exceeds the host tier budget 0"),
        "{err}"
    );

    // The DoD negative: a 44 GiB **aggregate** cap refuses it even with a host tier.
    let capped = RankTierBudget::with_total(44 * GIB_BYTES, deficit, 44 * GIB_BYTES)
        .expect("the plan's 44 GiB aggregate cap");
    let err = PerRankKvLedger::build(&plan, &own, &cfg, &single, capped, SpillPolicy::Spill)
        .expect_err("52.68 GiB exceeds the 44 GiB aggregate cap");
    let msg = err.to_string();
    assert!(
        msg.contains("per-rank kv ledger: rank 0 kv_bytes=56560189440 exceeds the total tier budget 47244640256"),
        "{msg}"
    );

    // Spill then fit: the host tier holds exactly the known deficit.
    let budget = RankTierBudget::new(44 * GIB_BYTES, deficit).expect("a host tier of the deficit");
    let ledger =
        PerRankKvLedger::build(&plan, &own, &cfg, &single, budget, SpillPolicy::Spill)
            .expect("52.68 GiB fits 44 GiB device + 9.32 GiB host");
    let row = ledger.row(0).expect("rank 0");
    assert_eq!(row.kv_bytes(), 53_653_536_768);
    assert_eq!(row.indexer_k_bytes(), 2_906_652_672);
    assert_eq!(row.total_bytes(), one_m);
    assert_eq!(row.device_bytes(), 47_244_640_256);
    assert_eq!(row.host_bytes(), deficit);
    assert_eq!(row.spilled_bytes(), deficit);
    assert_eq!(row.total_bytes(), row.device_bytes() + row.host_bytes());
    assert_eq!(ledger.row(1).expect("rank 1").tokens(), 0);
    assert_eq!(ledger.row(1).expect("rank 1").total_bytes(), 0);
    assert_eq!(ledger.total_bytes(), one_m);

    // One byte less host capacity is a named refusal, not a rounded fit.
    let short = RankTierBudget::new(44 * GIB_BYTES, deficit - 1).expect("one byte short");
    let err = PerRankKvLedger::build(&plan, &own, &cfg, &single, short, SpillPolicy::Spill)
        .expect_err("the host tier is one byte short");
    assert!(
        err.to_string()
            .contains("exceeds the host tier budget 9315549183"),
        "{err}"
    );

    // The witness line the judge recomputes carries the split and the budget.
    let line = ledger.line(0).expect("rank 0 line");
    assert!(
        line.contains("spilled=9315549184")
            && line.contains("device_bytes=47244640256")
            && line.contains("host_bytes=9315549184")
            && line.contains("budget=56560189440"),
        "{line}"
    );
    let checked = check_witness_line(&real_geometry(), 8, &budget, &line)
        .expect("the spilled line adds up");
    assert_eq!(checked.host_bytes, deficit);
}

/// G-P5D5-11 (rank-set leg): the ledger is keyed to the same rank set B6 judges.
/// An ownership table with a different card count, a ledger line carrying another
/// `cards`/`ranks` set, and a line whose rank is outside its own set are refused.
#[test]
fn p5d5_kv_ledger_wrong_rank_set_is_refused() {
    let cfg = real_cfg();
    let (plan8, own8, requests8) = eight_by_eighth(&cfg);
    let budget = RankTierBudget::per_card();
    let ledger =
        PerRankKvLedger::build(&plan8, &own8, &cfg, &requests8, budget, SpillPolicy::Spill)
            .expect("eight ranks fit");

    // The ownership table has eight cards but the plan B6 judges has four.
    let plan4 = RankPlan::contiguous(4).expect("four cards");
    let err = PerRankKvLedger::build(&plan4, &own8, &cfg, &requests8, budget, SpillPolicy::Spill)
        .expect_err("a plan and an ownership table for different card counts cannot share a ledger");
    let msg = err.to_string();
    assert!(
        msg.contains("the rank plan has 4 card(s) but the ownership table has 8"),
        "{msg}"
    );
    assert!(msg.contains("the same rank set B6 judges"), "{msg}");

    // A line keyed to four ranks is refused against the eight-rank judgement.
    let line = ledger.line(0).expect("rank 0 line");
    let four_card_line = line
        .replace("cards=8 rank=0 ranks=<0,1,2,3,4,5,6,7>", "cards=4 rank=0 ranks=<0,1,2,3>");
    let err = check_witness_line(&real_geometry(), 8, &budget, &four_card_line)
        .expect_err("a ledger keyed to four ranks cannot satisfy an eight-rank judgement");
    assert!(
        err.to_string()
            .contains("the witness line is keyed to cards=4, but the judged rank set has 8"),
        "{err}"
    );

    // The same line re-keyed to eight cards but with a rank missing is refused.
    let short_line = line.replace("ranks=<0,1,2,3,4,5,6,7>", "ranks=<0,1,2,3,4,5,6>");
    let err = check_witness_line(&real_geometry(), 8, &budget, &short_line)
        .expect_err("a rank set with a missing rank is not the judged set");
    assert!(
        err.to_string().contains("is not the judged set"),
        "{err}"
    );

    // A duplicate rank in the line's own set is refused too.
    let dup_line = line.replace("ranks=<0,1,2,3,4,5,6,7>", "ranks=<0,1,2,3,4,5,6,6>");
    assert!(
        check_witness_line(&real_geometry(), 8, &budget, &dup_line).is_err(),
        "a duplicate rank must not pass the set check"
    );

    // A request that is not admitted is refused before any byte is accounted.
    let mut own_unadmitted = ReqOwnership::new(8).expect("ownership");
    own_unadmitted.admit(0, 0).expect("admission");
    let err = PerRankKvLedger::build(
        &plan8,
        &own_unadmitted,
        &cfg,
        &[RequestKv::new(1, 16)],
        budget,
        SpillPolicy::Spill,
    )
    .expect_err("request 1 was never admitted");
    assert!(err.to_string().contains("request 1 is not admitted"), "{err}");
}

/// G-P5D5-11 (arithmetic leg): the judge recomputes the witness line from
/// `tokens` and the frozen geometry. A tampered byte count, a tier split that does
/// not add up, a widened budget and a wrong row geometry are each refused.
#[test]
fn p5d5_kv_ledger_tampered_byte_count_is_refused() {
    let cfg = real_cfg();
    let (plan, own, requests) = eight_by_eighth(&cfg);
    let budget = RankTierBudget::per_card();
    let ledger = PerRankKvLedger::build(&plan, &own, &cfg, &requests, budget, SpillPolicy::Spill)
        .expect("eight ranks fit the budget");
    let line = ledger.line(3).expect("rank 3 line");
    check_witness_line(&real_geometry(), 8, &budget, &line).expect("the pristine line is accepted");

    // Tampered kv_bytes: the recomputation from tokens disagrees.
    let tampered = line.replace("kv_bytes=6706692096", "kv_bytes=6706692097");
    let err = check_witness_line(&real_geometry(), 8, &budget, &tampered)
        .expect_err("a tampered kv_bytes must not pass the recomputation");
    assert!(
        err.to_string().contains("bytes do not add up"),
        "{err}"
    );

    // A tier split that does not add up (device+host != kv+indexer).
    let split = line.replace("device_bytes=7070023680", "device_bytes=7070023679");
    let err = check_witness_line(&real_geometry(), 8, &budget, &split)
        .expect_err("a split that loses a byte must not pass");
    assert!(err.to_string().contains("tier split does not add up"), "{err}");

    // A line that widens its own budget instead of fitting the judged one.
    let widened = line.replace(
        "device_budget=47244640256 host_budget=0 budget=47244640256",
        "device_budget=999999999999 host_budget=0 budget=999999999999",
    );
    let err = check_witness_line(&real_geometry(), 8, &budget, &widened)
        .expect_err("a self-declared wider budget must not be believed");
    assert!(err.to_string().contains("not the judged budget"), "{err}");

    // A row geometry the kernel does not have (a 656 B row retyped as 600).
    let row_geometry = line.replace("kv_row_bytes=656", "kv_row_bytes=600");
    let err = check_witness_line(&real_geometry(), 8, &budget, &row_geometry)
        .expect_err("a retyped row geometry must not pass");
    assert!(err.to_string().contains("is not the frozen geometry"), "{err}");

    // A line whose judge token is not `fit`.
    let not_fit = line.replace("judge=fit", "judge=none");
    assert!(check_witness_line(&real_geometry(), 8, &budget, &not_fit).is_err());

}
