//! `index-chunk-probe`: the packed index selection of one synthetic dispatch, run whole and in
//! query-row chunks, compared byte for byte.
//!
//! The operands are random FP4 queries and keys with UE8M0 scales near 1 and BF16 head weights,
//! for two packed requests: the first one's rows see up to the whole context width, the second
//! one's a short prefix (rows with fewer than 512 visible keys). The selection runs whole twice
//! (it must repeat), then once per plane bound of `--caps` (in rows; 0 is no bound), chunked as
//! the engine chunks it ([`super::index_chunk_rows_in`]), and once with the raw `--probe-step`
//! chunk, which may put chunks under DeepSelect's one-wave bound (reported, not judged). At
//! ratio 1 the dispatch is the candidate source: the candidate state's blocks, compact lengths
//! and sparse schedule are compared as well. Exit 0 when every judged run equals the whole one.
//!
//! The serving worker runs the same probe on rank 0 before the model loads when
//! `DS41F_INDEX_CHUNK_PROBE` holds one or more argument lists separated by `;` (diagnostics,
//! unset by default): the same backend and kernels as the served engine, no separate build. Each
//! verdict line goes to the worker's log; the start goes on whatever the probe says.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use ds41f_sys::abi::{dtype, status};
use serde_json::{json, Value};

use super::{
    d41f_r10_packed_prefill_index_select, d41f_r10_prefill_candidates_fingerprint, engram_last_error,
    index_chunk_rows_in, index_plane_row_bytes, indexer_q_sf_view, IndexerArgs, NativePrefillCandidates,
    INDEX_SELECT_ONE_WAVE_ROWS, INDEX_TOP_K,
};
use crate::layer0::{self, Buffer};

struct Options {
    ratio: usize,
    rows: usize,
    caps: Vec<usize>,
    probe_step: usize,
    seed: u64,
    out: PathBuf,
}

fn parse(args: &[String]) -> Result<Options, String> {
    const USAGE: &str = "usage: index-chunk-probe --ratio 1|2 --rows N --caps C[,C...] [--probe-step ROWS] [--seed S] --out NEW_DIR";
    let (mut ratio, mut rows, mut caps, mut probe_step, mut seed, mut out) = (None, None, None, 144, 1, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(USAGE)?;
        let number = |text: &str| text.parse::<usize>().map_err(|_| format!("{flag}: not a number: {text}"));
        match flag.as_str() {
            "--ratio" => ratio = Some(number(value)?),
            "--rows" => rows = Some(number(value)?),
            "--caps" => caps = Some(value.split(',').map(number).collect::<Result<Vec<_>, _>>()?),
            "--probe-step" => probe_step = number(value)?,
            "--seed" => seed = number(value)? as u64,
            "--out" => out = Some(PathBuf::from(value)),
            _ => return Err(USAGE.into()),
        }
    }
    let (ratio, rows, caps, out) = (ratio.ok_or(USAGE)?, rows.ok_or(USAGE)?, caps.ok_or(USAGE)?, out.ok_or(USAGE)?);
    if !matches!(ratio, 1 | 2) || rows < 16 || !probe_step.is_multiple_of(8) {
        return Err("--ratio is 1 or 2, --rows at least 16, --probe-step a multiple of 8".into());
    }
    Ok(Options { ratio, rows, caps, probe_step, seed, out })
}

/// xorshift64*: the same operands for the same seed on every host.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| (self.next() >> 56) as u8).collect()
    }

    /// Four UE8M0 scales per word, exponents 124..=130 (2^-3..=2^3).
    fn scales(&mut self, words: usize) -> Vec<u8> {
        (0..words * 4).map(|_| 124 + (self.next() % 7) as u8).collect()
    }

    /// BF16 values in [-1, 1).
    fn bf16(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let value = ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }
}

/// One synthetic dispatch: operands and the packed spans of its two requests.
struct Dispatch {
    q: Buffer,
    q_sf: Buffer,
    k: Buffer,
    k_sf: Buffer,
    weights: Buffer,
    start: Buffer,
    end: Buffer,
    rows: usize,
    width: usize,
}

fn dispatch(options: &Options, width: usize) -> Dispatch {
    let n = options.rows;
    let first = (n / 2).next_multiple_of(8).min(n);
    let short_prefix = 64;
    // Request one: its rows see width - first + 1 ..= width keys; request two: 65 ..= 64 + rest.
    let kv_rows = width + short_prefix + (n - first);
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    for row in 0..n {
        let (start, visible) = if row < first {
            (0, width - first + row + 1)
        } else {
            (width, short_prefix + (row - first) + 1)
        };
        starts.push(start as i32);
        ends.push((start + visible) as i32);
    }
    let mut rng = Rng(options.seed.max(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let i32_bytes = |values: &[i32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    Dispatch {
        q: Buffer::from_bytes(&[n, 32, 64], dtype::U8, rng.bytes(n * 32 * 64)),
        q_sf: Buffer::from_bytes(&[n, 32], dtype::I32, rng.scales(n * 32)),
        k: Buffer::from_bytes(&[kv_rows, 64], dtype::U8, rng.bytes(kv_rows * 64)),
        k_sf: Buffer::from_bytes(&[kv_rows], dtype::I32, rng.scales(kv_rows)),
        weights: Buffer::from_bytes(&[n, 32], dtype::BF16, rng.bf16(n * 32)),
        start: Buffer::from_bytes(&[n], dtype::I32, i32_bytes(&starts)),
        end: Buffer::from_bytes(&[n], dtype::I32, i32_bytes(&ends)),
        rows: n,
        width,
    }
}

/// The selection's top-k rows and, at the candidate source, the candidate state's fingerprints.
struct Selection {
    topk: Vec<u8>,
    candidates: Option<[u64; 6]>,
}

fn select(d: &Dispatch, chunk_rows: usize, candidate_source: bool) -> Result<Selection, String> {
    let q_sf = indexer_q_sf_view(&d.q_sf, d.rows)?;
    let output = Buffer::zeros(&[d.rows, INDEX_TOP_K], dtype::I32);
    let args = IndexerArgs {
        q: d.q.ptr(), q_sf: &q_sf, k: d.k.ptr(), k_sf: d.k_sf.ptr(), weights: d.weights.ptr(),
        cu_seq_len_k_start: d.start.ptr(), cu_seq_len_k_end: d.end.ptr(),
        scores: std::ptr::null_mut(), topk_indices: output.out_ptr(), top_k: INDEX_TOP_K as i64,
        softmax_scale: 0.088_388_346, head_scale: 0.176_776_69,
    };
    let mut state = std::ptr::null_mut();
    let (blocks, lens, state_out) = if candidate_source {
        let (blocks, lens) = NativePrefillCandidates::folders(layer0::Geometry::Long)?;
        (blocks.as_ptr(), lens.as_ptr(), &mut state as *mut _)
    } else {
        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
    };
    let stream = ds41f_shim::stream::entry("d41f_r10_packed_prefill_index_select")?;
    // SAFETY: every operand buffer outlives the call on this stream.
    let code = unsafe {
        d41f_r10_packed_prefill_index_select(&args, d.width as i32, chunk_rows as i32, blocks, lens, state_out, stream)
    };
    if code != status::OK {
        return Err(format!("packed prefill index select (chunk {chunk_rows}): {code}: {}", engram_last_error()));
    }
    let candidates = match std::ptr::NonNull::new(state).map(NativePrefillCandidates) {
        Some(state) => {
            let mut prints = [0u64; 6];
            // SAFETY: the state is live until `state` drops at the end of this arm.
            let code = unsafe { d41f_r10_prefill_candidates_fingerprint(state.0.as_ptr(), prints.as_mut_ptr(), stream) };
            if code != status::OK {
                return Err(format!("candidate fingerprint: {code}: {}", engram_last_error()));
            }
            Some(prints)
        }
        None if candidate_source => return Err("Missing packed prefill candidate state".into()),
        None => None,
    };
    Ok(Selection { topk: output.read_dense()?, candidates })
}

/// Two candidate states' prints compared part by part: (blocks, compact lengths, sparse schedule),
/// each print together with its element count. The blocks and lengths are judged; the schedule is
/// only reported. DeepGEMM allocates the schedule buffer uninitialized at the size of the densest
/// schedule and writes only the part the blocks need, so its print can differ between two identical
/// calls. One call builds the schedule over all rows from the same start and end offsets and the
/// blocks, in the whole selection and in the chunked one, so equal blocks give an equal schedule.
fn candidate_parts(a: &Option<[u64; 6]>, b: &Option<[u64; 6]>) -> (bool, bool, bool) {
    match (a, b) {
        (Some(a), Some(b)) => (a[0..2] == b[0..2], a[2..4] == b[2..4], a[4..6] == b[4..6]),
        (None, None) => (true, true, true),
        _ => (false, false, false),
    }
}

fn differing_rows(a: &[u8], b: &[u8]) -> usize {
    let row = INDEX_TOP_K * 4;
    a.chunks(row).zip(b.chunks(row)).filter(|(x, y)| x != y).count()
}

/// The chunks the shim runs for `rows` rows at `chunk` rows per chunk (0: one call).
fn chunks_of(rows: usize, chunk: usize) -> Vec<usize> {
    if chunk == 0 || chunk >= rows {
        return vec![rows];
    }
    (0..rows).step_by(chunk).map(|first| chunk.min(rows - first)).collect()
}

pub(crate) fn run(args: &[String]) -> ExitCode {
    match probe(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("index-chunk-probe: {error}");
            ExitCode::from(2)
        }
    }
}

/// The probe's device path is compiled in: the CUDA memory backend and the vendor entries. The
/// serving engine's build asserts it at compile time; a build without it answers `verdict=ERROR`.
pub(crate) const DEVICE_BUILD: bool = cfg!(all(feature = "cuda-mem", feature = "cuda-ops"));

/// `DS41F_INDEX_CHUNK_PROBE` in the serving worker: on rank 0, each `;`-separated argument list
/// in turn, before the model loads. A probe error is logged as `verdict=ERROR`; nothing stops.
///
/// The worker's buffer mode is its model load's to set, so the mode the probe found is put back.
pub(crate) fn run_in_serve(rank: u16) {
    let Ok(specs) = std::env::var("DS41F_INDEX_CHUNK_PROBE") else { return };
    if rank != 0 {
        return;
    }
    let mode = crate::cudamem::mode();
    eprintln!("INDEX-CHUNK-PROBE start device_build={DEVICE_BUILD} backend={} mode={mode:?}",
              crate::cudamem::compiled_backend());
    for spec in specs.split(';').map(str::trim).filter(|spec| !spec.is_empty()) {
        let args: Vec<String> = spec.split_whitespace().map(String::from).collect();
        if let Err(error) = probe(&args) {
            eprintln!("INDEX-CHUNK-PROBE verdict=ERROR args=[{spec}] {error}");
        }
    }
    crate::cudamem::set_mode(mode);
}

fn probe(args: &[String]) -> Result<bool, String> {
    let options = parse(args)?;
    // The probe admits the device and switches to device buffers itself: the serving worker sets
    // the buffer mode only when its model loads, after the probe, and the command line has no
    // other step that would.
    crate::decode40::device_admission()?;
    std::fs::create_dir(&options.out).map_err(|e| format!("{}: {e}", options.out.display()))?;
    super::init_device()?;
    let limit = layer0::model_context_limit();
    let width = limit / options.ratio;
    let row_bytes = index_plane_row_bytes(limit, options.ratio);
    let candidate_source = options.ratio == 1;
    let d = dispatch(&options, width);
    let whole = select(&d, 0, candidate_source)?;
    let again = select(&d, 0, candidate_source)?;
    let (blocks_equal, lens_equal, schedule_equal) = candidate_parts(&whole.candidates, &again.candidates);
    let repeats = whole.topk == again.topk && blocks_equal && lens_equal;
    let mut runs = vec![json!({"label": "whole-repeat", "chunk_rows": 0, "judged": true,
        "rows_differ": differing_rows(&whole.topk, &again.topk),
        "candidates_equal": blocks_equal && lens_equal, "blocks_equal": blocks_equal, "lens_equal": lens_equal,
        "schedule_print_equal": schedule_equal})];
    let mut pass = repeats;
    let mut plans: Vec<(String, usize, bool)> = options.caps.iter().map(|&cap| {
        let chunk = if cap == 0 { 0 } else { index_chunk_rows_in(d.rows, row_bytes, cap * row_bytes, 0) };
        (format!("cap-{cap}"), chunk, true)
    }).collect();
    plans.push((format!("probe-step-{}", options.probe_step), options.probe_step, false));
    for (label, chunk, judged) in plans {
        let chunks = chunks_of(d.rows, chunk);
        let crosses = chunks.iter().any(|&rows| rows <= INDEX_SELECT_ONE_WAVE_ROWS) != (d.rows <= INDEX_SELECT_ONE_WAVE_ROWS);
        let got = select(&d, chunk, candidate_source)?;
        let rows_differ = differing_rows(&whole.topk, &got.topk);
        let (blocks_equal, lens_equal, schedule_equal) = candidate_parts(&whole.candidates, &got.candidates);
        let candidates_equal = blocks_equal && lens_equal;
        if judged {
            pass &= rows_differ == 0 && candidates_equal && !crosses;
        }
        runs.push(json!({"label": label, "chunk_rows": chunk, "chunks": chunks.len(),
            "last_chunk": chunks.last(), "crosses_one_wave_bound": crosses, "judged": judged,
            "rows_differ": rows_differ, "candidates_equal": candidates_equal, "blocks_equal": blocks_equal,
            "lens_equal": lens_equal, "schedule_print_equal": schedule_equal,
            "topk_sha256": crate::tapio::sha256_hex(&got.topk)}));
    }
    let verdict = if pass { "PASS" } else { "FAIL" };
    let report: Value = json!({"verdict": verdict, "ratio": options.ratio, "rows": d.rows, "width": width,
        "row_bytes": row_bytes, "whole_plane_bytes": d.rows * row_bytes, "seed": options.seed,
        "whole_repeats": repeats, "candidate_source": candidate_source,
        "whole_topk_sha256": crate::tapio::sha256_hex(&whole.topk),
        "whole_candidates": whole.candidates.map(|p| p.iter().map(|v| format!("{v:016x}")).collect::<Vec<_>>()),
        "again_candidates": again.candidates.map(|p| p.iter().map(|v| format!("{v:016x}")).collect::<Vec<_>>()),
        "runs": runs});
    let text = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::File::create(options.out.join("probe.json")).and_then(|mut f| f.write_all(&text))
        .map_err(|e| e.to_string())?;
    eprintln!("INDEX-CHUNK-PROBE verdict={verdict} ratio={} rows={} out={} {report}", options.ratio, d.rows,
              options.out.display());
    Ok(pass)
}

#[cfg(test)]
mod tests {
    use super::{candidate_parts, chunks_of, parse, Rng, DEVICE_BUILD};

    /// The probe brings up the device itself, before its first buffer, instead of trusting a
    /// buffer mode that the serving worker has not set yet when the probe runs; the worker gets
    /// its own mode back. A host-mode gate here made every served probe answer `verdict=ERROR`.
    #[test]
    fn the_probe_admits_the_device_before_its_first_buffer() {
        let this = include_str!("index_chunk_probe.rs");
        let tests_at = this.find(&["#[cfg(", "test)]"].concat()).expect("tests");
        let probe = &this[this.find("fn probe(").expect("probe")..tests_at];
        let admit = probe.find("crate::decode40::device_admission()?").expect("the probe admits the device");
        let mode = probe.find("super::init_device()?").expect("the probe sets device buffers");
        let first_buffer = probe.find("dispatch(&options").expect("the probe builds its dispatch");
        assert!(admit < mode && mode < first_buffer, "admission, then device buffers, then the operands");
        assert!(!probe.contains(&["device", "_mode()"].concat()), "the probe does not gate on the buffer mode");
        let serve = &this[this.find("pub(crate) fn run_in_serve(").expect("serve hook")..];
        let saved = serve.find("let mode = crate::cudamem::mode();").expect("the hook saves the mode");
        let run = serve.find("probe(&args)").expect("the hook runs the probe");
        let restored = serve.find("crate::cudamem::set_mode(mode);").expect("the hook restores the mode");
        assert!(saved < run && run < restored);
        // The flag names the backend the probe needs, without installing anything.
        assert_eq!(DEVICE_BUILD, crate::cudamem::compiled_backend() == "cuda" && cfg!(feature = "cuda-ops"));
    }

    #[test]
    fn options_and_chunks() {
        let args: Vec<String> = "--ratio 2 --rows 8192 --caps 0,2048,1000,304 --out /nonexistent"
            .split(' ').map(String::from).collect();
        let options = parse(&args).expect("options");
        assert_eq!((options.ratio, options.rows, options.caps.as_slice(), options.probe_step), (2, 8192, &[0, 2048, 1000, 304][..], 144));
        assert!(parse(&args[..4]).is_err());
        assert_eq!(chunks_of(300, 144), vec![144, 144, 12]);
        assert_eq!(chunks_of(300, 0), vec![300]);
        let mut rng = Rng(7);
        assert!(rng.scales(64).iter().all(|e| (124..=130).contains(e)));
        assert_eq!(rng.bf16(3).len(), 6);
    }

    /// The candidate state is judged on its blocks and compact lengths; a schedule print that
    /// differs (bytes DeepGEMM never wrote) is reported, a block or length difference fails.
    #[test]
    fn candidate_parts_judge_blocks_and_lengths() {
        let whole = Some([1, 4, 2, 8, 3, 16]);
        assert_eq!(candidate_parts(&whole, &whole), (true, true, true));
        assert_eq!(candidate_parts(&whole, &Some([1, 4, 2, 8, 9, 16])), (true, true, false));
        assert_eq!(candidate_parts(&whole, &Some([5, 4, 2, 8, 3, 16])), (false, true, true));
        assert_eq!(candidate_parts(&whole, &Some([1, 4, 2, 7, 3, 16])), (true, false, true));
        assert_eq!(candidate_parts(&None, &None), (true, true, true));
        assert_eq!(candidate_parts(&whole, &None), (false, false, false));
    }
}
