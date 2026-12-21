//! Data-parallel sandbox gates: the process-group `pass_cores_busy` aggregate and its
//! judgement.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5D5-6 the group aggregate is `sum(cpu_i)/max(wall_i)`, judged against 1.0 | `p5d5_parallel_group_aggregate_is_the_section_25_form` |
//! | G-P5D5-6 the lane log recomputes the aggregate from the printed rows | `p5d5_parallel_lane_log_recomputes_from_printed_rows` |
//! | G-P5D5-6 a real concurrent group reads above the ceiling | `p5d5_parallel_real_group_is_above_the_ceiling` |
//! | G-P5D5-6R negative: a real single-executor group is refused | `p5d5_parallel_real_single_executor_is_refused` |
//! | G-P5D5-6 an unmeasurable aggregate is a named refusal | `p5d5_parallel_unmeasured_is_a_named_refusal` |
//! | G-P5D5-6 the judged summary line only swaps the judge token | `p5d5_parallel_judged_summary_line_swaps_only_the_token` |
//!
//! Every negative is constructive: a single busy executor, an aggregate at the
//! ceiling, an empty pid set, a bad pid, a missing printed row, and a phase line
//! wearing a group judge. The real-process tests spawn `/bin/sh` children, so the
//! `/proc/<pid>/stat` window is observed rather than declared. Nothing here needs
//! a GPU.

use mimo26f_engine::ep8_moe::{
    check_multi_card_host_parallelism, multi_card_host_paths, MULTI_CARD_HOST_RULE,
};
use mimo26f_engine::forward_device::{check_phase_time_line, Phase, PhaseLedger};
use mimo26f_engine::{
    aggregate_group_cpu, aggregate_rank_readings, check_host_parallel_judgement, judge_host_parallel,
    parse_rank_pass_reading, CardLauncher, GroupCoresBusy, HostParallelWindow, PassCpuWindow,
    RankPassReading, RankPlan, WorkerProgram, MIN_PARALLEL_EXECUTORS, SERIAL_CEILING_CORES_BUSY,
};

fn group(executors: usize, busy: usize, cpu_ns: u128, wall_ns: u128, cores: f64) -> GroupCoresBusy {
    GroupCoresBusy {
        executors,
        busy_executors: busy,
        cpu_ns,
        wall_ns,
        cores_busy: cores,
    }
}

/// G-P5D5-6: the aggregate is exactly `sum(cpu_ns) / max(wall_ns)`, the judge is
/// `> 1.0` with at least two busy executors, and the single-card lane is exempt
/// (`judge=none`) so the new judgement never fires there.
#[test]
fn p5d5_parallel_group_aggregate_is_the_section_25_form() {
    // Eight one-card processes, each pegged at one core for the same pass wall:
    // the aggregate is 8.0, well above the serial ceiling.
    let windows: Vec<PassCpuWindow> = (0..8)
        .map(|i| PassCpuWindow {
            pid: 1000 + i,
            cpu_ns: 500_000_000,
            wall_ns: 500_000_000,
        })
        .collect();
    let g = aggregate_group_cpu(&windows).expect("the group aggregates");
    assert_eq!(g.executors, 8);
    assert_eq!(g.busy_executors, 8);
    assert!((g.cores_busy - 8.0).abs() < 1e-9, "{}", g.cores_busy);
    assert_eq!(judge_host_parallel(8, &g), "parallel");
    assert_eq!(
        check_host_parallel_judgement(8, &g).expect("eight executors is parallel"),
        "parallel"
    );
    assert!(g.line(8).contains("judge=parallel"), "{}", g.line(8));
    assert!(g.line(8).contains("ceiling=1.0"), "{}", g.line(8));

    // The denominator is the **longest** executor's wall, not the sum: a group
    // whose second executor only ran half the pass wall still reads against the
    // longer one.
    let mixed = vec![
        PassCpuWindow {
            pid: 1,
            cpu_ns: 500_000_000,
            wall_ns: 500_000_000,
        },
        PassCpuWindow {
            pid: 2,
            cpu_ns: 250_000_000,
            wall_ns: 250_000_000,
        },
    ];
    let g = aggregate_group_cpu(&mixed).expect("the mixed group aggregates");
    assert_eq!(g.wall_ns, 500_000_000);
    assert!((g.cores_busy - 1.5).abs() < 1e-9, "{}", g.cores_busy);
    assert_eq!(judge_host_parallel(8, &g), "parallel");

    // The single-card lane is the documented exemption: even a hard serial
    // reading stays `judge=none`.
    let serial = group(1, 1, 500_000_000, 500_000_000, 1.0);
    assert_eq!(judge_host_parallel(1, &serial), "none");
    assert_eq!(
        check_host_parallel_judgement(1, &serial).expect("one card is exempt"),
        "none"
    );

    // The floor is strict: exactly the ceiling is not parallel.
    let at_ceiling = group(2, 2, 500_000_000, 500_000_000, 1.0);
    assert_eq!(judge_host_parallel(8, &at_ceiling), "serial");
    assert!(check_host_parallel_judgement(8, &at_ceiling).is_err());
    assert_eq!(SERIAL_CEILING_CORES_BUSY, 1.0);
    assert_eq!(MIN_PARALLEL_EXECUTORS, 2);

    // Printed-row form: eight `pass_cores_busy=1.000`, `pass_ms=500.000` rows
    // aggregate to 8.0.
    let rows: Vec<RankPassReading> = (0..8)
        .map(|_| RankPassReading {
            cores_busy: 1.0,
            pass_ms: 500.0,
        })
        .collect();
    let g = aggregate_rank_readings(&rows).expect("the printed rows aggregate");
    assert!((g.cores_busy - 8.0).abs() < 1e-9, "{}", g.cores_busy);
    assert_eq!(judge_host_parallel(8, &g), "parallel");

    let line = "mimo26f-phase-time summary host=ms:1.000 pass_ms=500.000 pass_cores_busy=1.000 \
                judge=none";
    assert_eq!(
        parse_rank_pass_reading(line),
        Some(RankPassReading {
            cores_busy: 1.0,
            pass_ms: 500.0
        })
    );
    assert_eq!(parse_rank_pass_reading("mimo26f-phase-time detail=phase=host"), None);
    assert_eq!(
        parse_rank_pass_reading("mimo26f-phase-time summary pass_ms=abc pass_cores_busy=1.0"),
        None
    );
}

/// G-P5D5-6: the launcher's lane log carries the aggregate recomputed from the
/// per-rank printed rows, and the witness line names the judge. A four-process
/// group each printing `pass_cores_busy=1.000` is 4.0, not 1.0.
#[test]
fn p5d5_parallel_lane_log_recomputes_from_printed_rows() {
    let plan = RankPlan::contiguous(4).expect("four cards");
    let script = "printf 'mimo26f-phase-time summary host=ms:1.000 h2d=ms:2.000 device=ms:3.000 \
                  d2h=ms:0.001 judge=ms:0.002 pass_ms=400.000 device_drain_ms=0.001 \
                  host_stall_ms=1.000 stall_fraction=0.5000 prefetch_hits=1 prefetch_skips=0 \
                  windows=2 pass_cores_busy=1.000 judge=none\\n'";
    let launcher = CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), script.to_string()]),
    )
    .expect("a launcher");
    let log = launcher.run().expect("every worker exits zero");
    assert_eq!(log.cards(), 4);
    assert_eq!(log.rank_pass_readings().len(), 4);
    let g = log.group_pass_cores_busy().expect("the lane log aggregates");
    assert_eq!(g.executors, 4);
    assert_eq!(g.busy_executors, 4);
    assert!((g.cores_busy - 4.0).abs() < 1e-9, "{}", g.cores_busy);
    let line = log.group_cores_busy_line().expect("the witness line renders");
    assert!(line.starts_with("mimo26f-p5d5-cores-busy-group detail=cards=4"), "{line}");
    assert!(line.contains("executors=4 busy=4"), "{line}");
    assert!(line.contains("judge=parallel"), "{line}");

    // The literal wiring: the lane's `mimo26f-phase-time summary` line with its
    // `pass_cores_busy` swapped for the group aggregate and its judge set.
    let judged = log.judged_summary_line().expect("the judged line renders");
    assert!(judged.starts_with("mimo26f-phase-time summary "), "{judged}");
    assert!(judged.contains("pass_cores_busy=4.000"), "{judged}");
    assert!(judged.ends_with("judge=parallel"), "{judged}");
    assert!(
        check_phase_time_line(&judged).is_ok(),
        "the judged summary line validates: {judged}"
    );

    // Constructive negative: a lane log whose processes printed nothing usable
    // is a named refusal, not a zero aggregate.
    let plan = RankPlan::contiguous(4).expect("four cards");
    let silent = CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), "printf 'no timing here\\n'".to_string()]),
    )
    .expect("a launcher");
    let log = silent.run().expect("every worker exits zero");
    assert!(log.group_pass_cores_busy().is_err(), "a silent lane must not aggregate");
}

/// The real-process leg: two `/bin/sh` workers burning CPU concurrently, sampled
/// through `/proc/<pid>/stat` from the launcher's window. The aggregate must read
/// above the serial ceiling even though each child is single-threaded, because
/// the group has two live executors.
#[test]
fn p5d5_parallel_real_group_is_above_the_ceiling() {
    let plan = RankPlan::contiguous(2).expect("two cards");
    let burn = "i=0; while [ $i -lt 900000 ]; do i=$((i+1)); done";
    let launcher = CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), burn.to_string()]),
    )
    .expect("a launcher");
    let run = launcher.spawn().expect("the group starts");
    let window = run.begin_pass_window().expect("the pids are readable");
    let (log, g) = run.wait_measured(window).expect("the group is measured");
    assert_eq!(log.cards(), 2);
    assert_eq!(g.executors, 2);
    assert_eq!(g.busy_executors, 2, "both workers burned CPU: {g:?}");
    assert!(
        g.cores_busy > SERIAL_CEILING_CORES_BUSY,
        "two concurrent executors must read above the ceiling: {g:?}"
    );
    assert_eq!(judge_host_parallel(2, &g), "parallel");
    assert_eq!(
        check_host_parallel_judgement(2, &g).expect("two executors is parallel"),
        "parallel"
    );
    assert!(g.line(2).contains("judge=parallel"), "{}", g.line(2));
}

/// The real single-executor negative (G-P5D5-6R's constructive negative): two
/// card processes, but only one of them does the host work while the other
/// waits. The aggregate reads `~1.0` on one busy executor, so the lane is
/// refused by name -- the excluded "one process does it all" shape.
#[test]
fn p5d5_parallel_real_single_executor_is_refused() {
    let plan = RankPlan::contiguous(2).expect("two cards");
    let script = "if [ \"$IG_MIMO26F_P5D5_RANK\" = 0 ]; then \
                    i=0; while [ $i -lt 900000 ]; do i=$((i+1)); done; \
                  else sleep 0.3; fi";
    let launcher = CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), script.to_string()]),
    )
    .expect("a launcher");
    let run = launcher.spawn().expect("the group starts");
    let window = run.begin_pass_window().expect("the pids are readable");
    let (_log, g) = run.wait_measured(window).expect("the group is measured");
    assert_eq!(g.executors, 2);
    assert_eq!(g.busy_executors, 1, "only one card did the host work: {g:?}");
    assert!(
        g.cores_busy <= SERIAL_CEILING_CORES_BUSY + 0.5,
        "one busy executor cannot read far above the ceiling: {g:?}"
    );
    assert_eq!(judge_host_parallel(2, &g), "serial");
    let err = check_host_parallel_judgement(2, &g).expect_err("one executor is refused");
    assert!(err.to_string().contains("1 busy executor"), "{err}");

    // The window refuses a reaped pid: after `wait` removed the process there is
    // no `/proc/<pid>/stat`, so `finish` is a named refusal rather than a zero.
    let plan = RankPlan::contiguous(2).expect("two cards");
    let launcher = CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), "true".to_string()]),
    )
    .expect("a launcher");
    let run = launcher.spawn().expect("the group starts");
    let window = run.begin_pass_window().expect("the pids are readable");
    let _log = run.wait().expect("the group exits zero");
    let err = window.finish().expect_err("a reaped pid cannot be re-read");
    assert!(err.to_string().contains("cannot re-read /proc/"), "{err}");
}

/// G-P5D5-6: an aggregate that cannot be computed -- no pid, a bad pid, no
/// printed row, a bad wall, a length mismatch -- is a **named refusal**, never a
/// silent pass. A claimed `judge=parallel` with a single busy executor is the
/// same refusal.
#[test]
fn p5d5_parallel_unmeasured_is_a_named_refusal() {
    let err = aggregate_group_cpu(&[]).expect_err("an empty group cannot aggregate");
    assert!(err.to_string().contains("cannot be computed"), "{err}");

    let err = HostParallelWindow::start(&[]).expect_err("no pid to sample");
    assert!(err.to_string().contains("no executor pid"), "{err}");

    let err = HostParallelWindow::start(&[u32::MAX]).expect_err("a bad pid is refused");
    assert!(err.to_string().contains("/proc/4294967295/stat"), "{err}");

    let zero_wall = vec![PassCpuWindow {
        pid: 7,
        cpu_ns: 5,
        wall_ns: 0,
    }];
    assert!(aggregate_group_cpu(&zero_wall).is_err(), "a zero wall is refused");

    let err = aggregate_rank_readings(&[]).expect_err("no printed row cannot aggregate");
    assert!(err.to_string().contains("cannot be computed"), "{err}");

    // A claimed parallel with a single busy executor (one process that used more
    // than one core -- the excluded one-process-many-cards tier) is refused.
    let one_executor = group(1, 1, 2_000_000_000, 500_000_000, 4.0);
    assert_eq!(judge_host_parallel(8, &one_executor), "serial");
    let err = check_host_parallel_judgement(8, &one_executor).expect_err("one executor is refused");
    assert!(err.to_string().contains("1 busy executor"), "{err}");

    // An uncomputable group on a multi-card lane is refused by name, never
    // silently passed.
    let unmeasured = group(0, 0, 0, 0, 0.0);
    assert_eq!(judge_host_parallel(8, &unmeasured), "unmeasured");
    let err = check_host_parallel_judgement(8, &unmeasured).expect_err("unmeasured is refused");
    assert!(err.to_string().contains("cannot be computed"), "{err}");

    // A `serial` (below-ceiling) reading on a multi-card lane is refused and
    // names the ceiling.
    let below = group(4, 4, 1_600_000_000, 500_000_000, 0.8);
    let err = check_host_parallel_judgement(4, &below).expect_err("below the ceiling is refused");
    assert!(err.to_string().contains("serial ceiling 1.0"), "{err}");
}

/// G-P5D5-6 structural leg: the launcher is registered in the checked host-path
/// table with `threaded: true`, and registering it `threaded: false` (a serial
/// launcher) is refused by name. This is the second leg beside the aggregate: a
/// launcher that does not actually run one process per card is red even before
/// any `/proc` reading is judged.
#[test]
fn p5d5_parallel_serial_launcher_entry_is_refused() {
    let mut paths = multi_card_host_paths();
    let launcher = paths
        .iter_mut()
        .find(|p| p.path.contains("CardLauncher::spawn"))
        .expect("the launcher is registered");
    assert!(launcher.threaded, "the landed launcher is one process per card");
    launcher.threaded = false;

    let err = check_multi_card_host_parallelism(&paths)
        .expect_err("a serial launcher entry must be refused");
    let msg = err.to_string();
    assert!(msg.contains("CardLauncher::spawn"), "{msg}");
    assert!(msg.contains(MULTI_CARD_HOST_RULE), "{msg}");
}

/// G-P5D5-6: the judged summary line is the same line with the process-group
/// reading and the judge token; the per-phase lines stay observation-only, and a
/// token outside `none/parallel/serial` is refused.
#[test]
fn p5d5_parallel_judged_summary_line_swaps_only_the_token() {
    let ledger = PhaseLedger::default();
    let single = ledger.summary_line();
    assert!(single.contains("pass_cores_busy=0.000 judge=none"), "{single}");
    assert!(
        check_phase_time_line(&single).is_ok(),
        "{:?} :: {single}",
        check_phase_time_line(&single)
    );

    let judged = ledger.summary_line_judged(7.5, "parallel");
    assert!(judged.starts_with("mimo26f-phase-time summary "), "{judged}");
    assert!(judged.contains("pass_cores_busy=7.500 judge=parallel"), "{judged}");
    assert!(check_phase_time_line(&judged).is_ok(), "a judged summary validates");

    let serial = ledger.summary_line_judged(1.0, "serial");
    assert!(check_phase_time_line(&serial).is_ok(), "the red token is still a valid line");

    // A per-phase line may not wear the group judge.
    let phase = "mimo26f-phase-time detail=phase=host kind=host wall_ms=1.000 \
                 cores_busy=1.000 calls=1 judge=parallel";
    assert!(
        check_phase_time_line(phase).is_err(),
        "only the summary is judged"
    );
    // A threshold smuggled into the judge slot is refused, as before.
    let threshold = ledger.summary_line_judged(1.0, "5e-3");
    assert!(check_phase_time_line(&threshold).is_err());
    // A missing judge token is refused too.
    let no_judge = "mimo26f-phase-time summary host=ms:1.000 pass_ms=1.000 host_stall_ms=1.000 \
                    stall_fraction=0.500 prefetch_hits=0 prefetch_skips=0 windows=1 \
                    pass_cores_busy=1.000";
    assert!(check_phase_time_line(no_judge).is_err());
    // The phase enum stays reachable through the judged renderer's inputs.
    assert_eq!(Phase::all().len(), 5);

    eprintln!(
        "mimo26f-p5d5-parallel OK aggregate=sum(cpu_ns)/max(wall_ns) ceiling=1.0 \
         min_executors=2 single_card=none contradicted=refused unmeasured=refused \
         lanes=5 negatives=9 ledger=checked judge=parallel"
    );
}

