//! `logits-diff`: compare two f32 logit tensors produced by different engines.
//!
//! The port's own taps are compared by `layer0-diff`, which reads a tap set with
//! `fingerprints.json`. The DeepInfer baseline will arrive as a plain f32 file plus
//! a JSON manifest (the Stage-F payload writes `rank<r>/logits_ep<e>_rank<r>.f32`
//! and a `rank<r>.json` that states its shape), so no existing command can compare
//! the two. This one reads little-endian f32 from both files and takes the shape
//! from `--shape` or from a manifest that names the file.
//!
//! What it reports is what the acceptance judgement needs: top-1 agreement and, for
//! every disagreement, the two tokens, their logits and each side's top-2 margin.
//! The margin is not decoration: this port has already had one undecidable tie
//! (token 9, `t14_logits`), and a comparator that reported only the token ids would
//! have made it look like a wrong token.
//!
//! The thresholds are measured, not invented; see the constants.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// thresholds: derived from the measured single-GPU floor
// ---------------------------------------------------------------------------

/// Top-1 agreement required for acceptance: 15 of 16 tokens.
///
/// The floor behind it is measured, not assumed: a single-GPU run
/// compared the port's logits with the reference and got `equal=15 tie=1
/// differ=0 of 16`. The sixteenth token was an exact tie, not a wrong token, which
/// is why a disagreement is not automatically a failure (see [`TIE_ABS`]).
pub const TOP1_MIN_NUM: usize = 15;
/// See [`TOP1_MIN_NUM`].
pub const TOP1_MIN_DEN: usize = 16;

/// Relative L2 tolerance for the logits, from the same floor.
///
/// The gate sets 3e-3; the measured `t14_logits` floor was
/// l2_rel 1.7e-3 with a worst point of 2.7%, so this is the floor's own scale and
/// not a new number. The relative L2 is `||a - b|| / ||a||`, the same definition
/// `layer0-diff` uses for the taps.
pub const L2_REL_MAX: f64 = 3e-3;

/// The per-element distance the "fraction within" line reports.
///
/// This is a report, not a gate. The gate is [`L2_REL_MAX`]: the measured floor's
/// worst point was 4.4e-2 absolute (0.27% at logit ~ -16), so a hard per-element
/// 1e-3 test would fail a comparison the floor already accepted.
pub const WITHIN_ABS: f32 = 1e-3;

/// The absolute top-2 pair gap within which a top-1 disagreement is a tie.
///
/// 4.4e-2 is the measured worst-point |difference| between the port's logits and
/// the reference on the single-GPU floor. Two candidates whose logits differ by no
/// more than the engine-to-engine error at the worst measured point cannot be
/// ordered by either engine, so the disagreement is a tie and is reported as one.
///
/// Why a margin and not bit equality: the port's own tap comparison calls an
/// exactly bit-identical maximum a tie (`ref_layer0::top1_tally`), which is right
/// for two producers that must agree bitwise. Two independently produced files will
/// never share that bit pattern, so equality there would classify every near-tie as
/// a defect.
pub const TIE_ABS: f32 = 4.4e-2;

// ---------------------------------------------------------------------------
// loading: shape from an argument or from a manifest that names the file
// ---------------------------------------------------------------------------

/// One side's logits, decoded.
struct Side {
    shape: [usize; 2],
    /// Where the shape came from: `--shape` or the manifest path and field.
    shape_from: String,
    /// The row `--a-row` / `--b-row` selected, when one was given. The port's logits
    /// tap is `[tokens, vocab]` over the positions of one sequence, while the
    /// Stage-F payload writes the last position's logits as `[1, vocab]`; selecting
    /// the port's last row is the comparison, and the selected row is stated rather
    /// than inferred from a row count.
    row: Option<usize>,
    sha256: String,
    values: Vec<f32>,
    non_finite: usize,
}

/// `N,V` for `--shape`.
fn parse_shape_arg(text: &str) -> Result<[usize; 2], String> {
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    if parts.len() != 2 {
        return Err(format!("--shape expects N,V (rows,vocab), got {text:?}"));
    }
    let mut shape = [0usize; 2];
    for (at, part) in parts.iter().enumerate() {
        shape[at] = part
            .parse::<usize>()
            .map_err(|_| format!("--shape expects two positive counts, got {text:?}"))?;
        if shape[at] == 0 {
            return Err(format!("--shape counts must be non-zero, got {text:?}"));
        }
    }
    if shape[1] < 2 {
        return Err(format!(
            "--shape V must be at least 2, otherwise there is no top-2 margin: {text:?}"
        ));
    }
    Ok(shape)
}

/// A JSON shape array as `[rows, vocab]`. A one-element array is one row.
///
/// Every element must be a non-negative integer: dropping one that is not would
/// turn `[16, 129280.5]` into a one-row shape that then "fits" nothing and fails
/// with a byte-count message instead of naming the malformed manifest.
fn shape_array(value: &Value) -> Option<[usize; 2]> {
    let items = value.as_array()?;
    let mut counts = Vec::with_capacity(items.len());
    for item in items {
        counts.push(item.as_u64()? as usize);
    }
    match counts.as_slice() {
        [vocab] => Some([1, *vocab]),
        [rows, vocab] => Some([*rows, *vocab]),
        _ => None,
    }
}

/// The shape `doc` states for `file`, if it states one.
///
/// The four forms are the ones the two sides actually write:
/// * `{"logits": {"file": "x.f32", "shape": [N, V]}}` - the Stage-F rank record;
/// * `{"ranks": [{"logits": {"file": "x.f32", "shape": [N, V]}}]}` - its summary;
/// * `{"taps": [{"name": "M_t14_logits", "shape": [N, V]}]}` - the port's tap
///   manifest (`model40.json` / `fingerprints.json`);
/// * a sidecar dedicated to the file: a bare top-level `shape`.
///
/// A record only counts when it names *this* file, so an unrelated manifest in the
/// same directory cannot supply a shape that happens to fit the byte count.
fn shape_named_by(doc: &Value, file: &Path, sidecar: bool) -> Option<([usize; 2], String)> {
    let name = file.file_name()?.to_str()?;
    let stem = file.file_stem()?.to_str()?;

    fn logits_record(record: &Value, name: &str) -> Option<([usize; 2], String)> {
        if record.get("file").and_then(Value::as_str) != Some(name) {
            return None;
        }
        let shape = record.get("shape").and_then(shape_array)?;
        Some((shape, format!("logits.file={name}")))
    }

    if let Some(found) = doc.get("logits").and_then(|r| logits_record(r, name)) {
        return Some(found);
    }
    if let Some(ranks) = doc.get("ranks").and_then(Value::as_array) {
        for rank in ranks {
            if let Some(found) = rank.get("logits").and_then(|r| logits_record(r, name)) {
                return Some(found);
            }
        }
    }
    if let Some(taps) = doc.get("taps").and_then(Value::as_array) {
        for tap in taps {
            if tap.get("name").and_then(Value::as_str) == Some(stem) {
                if let Some(shape) = tap.get("shape").and_then(shape_array) {
                    return Some((shape, format!("taps.name={stem}")));
                }
            }
        }
    }
    if sidecar {
        if let Some(shape) = doc.get("shape").and_then(shape_array) {
            return Some((shape, "sidecar shape".to_string()));
        }
        if let Some(shape) = doc.get("logits_shape").and_then(shape_array) {
            return Some((shape, "sidecar logits_shape".to_string()));
        }
    }
    None
}

fn add_candidate(list: &mut Vec<(PathBuf, bool)>, path: PathBuf, sidecar: bool) {
    if path.is_file() && !list.iter().any(|(seen, _)| *seen == path) {
        list.push((path, sidecar));
    }
}

/// The shape for `file`: `--shape` when given, else the first manifest that names it.
///
/// Candidate manifests, in order: `<file>.json`, `<stem>.json`, every `*.json` in
/// the file's own directory, then the three manifests this tree writes one
/// directory up (`model40.json`, `fingerprints.json`, `manifest.json`). The parent
/// directory is not scanned in general: a stray JSON in `/tmp` must not be able to
/// supply a shape.
fn resolve_shape(file: &Path, told: Option<[usize; 2]>) -> Result<([usize; 2], String), String> {
    if let Some(shape) = told {
        return Ok((shape, "--shape".to_string()));
    }
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    let mut sidecar = file.as_os_str().to_owned();
    sidecar.push(".json");
    add_candidate(&mut candidates, PathBuf::from(sidecar), true);
    add_candidate(&mut candidates, file.with_extension("json"), true);

    let parent = file.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        let mut in_dir: Vec<PathBuf> = std::fs::read_dir(dir)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("json"))
                    .collect()
            })
            .unwrap_or_default();
        in_dir.sort();
        for path in in_dir {
            add_candidate(&mut candidates, path, false);
        }
        if let Some(up) = dir.parent() {
            for name in ["model40.json", "fingerprints.json", "manifest.json"] {
                add_candidate(&mut candidates, up.join(name), false);
            }
        }
    }

    let mut errors: Vec<String> = Vec::new();
    for (candidate, is_sidecar) in &candidates {
        let text = match std::fs::read_to_string(candidate) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("{}: {err}", candidate.display()));
                continue;
            }
        };
        let doc: Value = match serde_json::from_str(&text) {
            Ok(doc) => doc,
            Err(err) => {
                errors.push(format!("{}: {err}", candidate.display()));
                continue;
            }
        };
        if let Some((shape, how)) = shape_named_by(&doc, file, *is_sidecar) {
            return Ok((shape, format!("{} ({how})", candidate.display())));
        }
    }
    Err(format!(
        "cannot determine the shape of {}: no --shape was given and no manifest states it{}; \
         pass --shape N,V (rows,vocab) or put the shape in {}.json",
        file.display(),
        if errors.is_empty() {
            String::new()
        } else {
            format!(" (unreadable manifests: {})", errors.join("; "))
        },
        file.display()
    ))
}

fn load_side(path: &Path, told: Option<[usize; 2]>, row: Option<usize>) -> Result<Side, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let (shape, shape_from) = resolve_shape(path, told)?;
    if shape[1] < 2 {
        return Err(format!(
            "{}: shape [{}, {}] (from {}) has fewer than 2 columns, so there is no top-2 margin",
            path.display(),
            shape[0],
            shape[1],
            shape_from
        ));
    }
    let elements = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| format!("{}: shape [{}, {}] overflows", path.display(), shape[0], shape[1]))?;
    let want = elements
        .checked_mul(4)
        .ok_or_else(|| format!("{}: shape [{}, {}] overflows", path.display(), shape[0], shape[1]))?;
    if bytes.len() != want {
        return Err(format!(
            "{} is {} bytes, but shape [{}, {}] (from {}) needs {} bytes at 4 bytes per f32: \
             the file and the shape disagree, so this is an encoding error and not a numeric one",
            path.display(),
            bytes.len(),
            shape[0],
            shape[1],
            shape_from,
            want
        ));
    }
    let mut values = Vec::with_capacity(elements);
    for chunk in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let (shape, values) = match row {
        Some(row) => {
            if row >= shape[0] {
                return Err(format!(
                    "{} has {} row(s) (shape [{}, {}]), so the selected row {row} does not exist",
                    path.display(),
                    shape[0],
                    shape[0],
                    shape[1]
                ));
            }
            let start = row * shape[1];
            let selected = values[start..(start + shape[1])].to_vec();
            ([1usize, shape[1]], selected)
        }
        None => (shape, values),
    };
    // Counted over the compared values, not the whole file: a NaN in a row the user
    // did not select must not fail the comparison, and one in a selected row must.
    let non_finite = values.iter().filter(|value| !value.is_finite()).count();
    Ok(Side {
        shape,
        shape_from,
        row,
        sha256: crate::tapio::sha256_hex(&bytes),
        values,
        non_finite,
    })
}

// ---------------------------------------------------------------------------
// comparison
// ---------------------------------------------------------------------------

/// The top-1 and top-2 indices of one row; an exact tie goes to the lower index.
///
/// The `>` comparison is the one `ref_layer0::top1_tally` uses, so the two tools
/// cannot disagree about which token won.
fn top2(row: &[f32]) -> (usize, usize) {
    let mut best = (f32::NEG_INFINITY, 0usize);
    for (index, value) in row.iter().enumerate() {
        if *value > best.0 {
            best = (*value, index);
        }
    }
    let mut second = (f32::NEG_INFINITY, usize::MAX);
    for (index, value) in row.iter().enumerate() {
        if index != best.1 && *value > second.0 {
            second = (*value, index);
        }
    }
    if second.1 == usize::MAX {
        // No numeric runner-up: every other value was NaN, which never compares
        // greater. Name a real index so the caller's subtraction yields NaN instead
        // of indexing out of bounds; the non-finite gate already fails such a file.
        second.1 = (0..row.len()).find(|index| *index != best.1).unwrap_or(best.1);
    }
    (best.1, second.1)
}

/// One top-1 disagreement, with the numbers that decide whether it is a tie.
struct Disagreement {
    row: usize,
    a_top1: usize,
    b_top1: usize,
    a_top1_logit: f32,
    b_top1_logit: f32,
    a_top2: usize,
    b_top2: usize,
    /// `side[top1] - side[top2]`: how decisively that side chose.
    a_margin: f32,
    b_margin: f32,
    /// `side[own top1] - side[other top1]`: the gap between the two disputed
    /// candidates on that side. This is the number the tie test uses, because a
    /// small margin alone can sit next to a second candidate other than the one the
    /// other engine chose.
    a_gap: f32,
    b_gap: f32,
    tie: bool,
}

/// A JSON number, or null when the float is not finite.
///
/// `serde_json` refuses NaN and infinity (a `json!` on one panics), and a logits
/// file that contains one is a finding to report, not a reason to abort the tool.
fn finite(value: f32) -> Value {
    if value.is_finite() {
        json!(value as f64)
    } else {
        Value::Null
    }
}

fn finite64(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

impl Disagreement {
    fn to_json(&self) -> Value {
        json!({
            "row": self.row,
            "a_top1": self.a_top1,
            "b_top1": self.b_top1,
            "a_top1_logit": finite(self.a_top1_logit),
            "b_top1_logit": finite(self.b_top1_logit),
            "a_top2": self.a_top2,
            "b_top2": self.b_top2,
            "a_margin": finite(self.a_margin),
            "b_margin": finite(self.b_margin),
            "a_gap": finite(self.a_gap),
            "b_gap": finite(self.b_gap),
            "tie": self.tie,
        })
    }

    fn line(&self) -> String {
        format!(
            "LOGITS-DIFF disagree row={} a_top1={} (logit {:.6e}) b_top1={} (logit {:.6e}) \
             a_top2={} b_top2={} a_margin={:.6e} b_margin={:.6e} a_gap={:.6e} b_gap={:.6e} \
             tie={}\n",
            self.row,
            self.a_top1,
            self.a_top1_logit,
            self.b_top1,
            self.b_top1_logit,
            self.a_top2,
            self.b_top2,
            self.a_margin,
            self.b_margin,
            self.a_gap,
            self.b_gap,
            if self.tie { "yes" } else { "no" },
        )
    }
}

/// A finished comparison: the text to print, the JSON to write, and the verdict.
#[derive(Debug)]
pub struct Comparison {
    pub text: String,
    pub json: Value,
    pub pass: bool,
}

/// Compares two f32 logits files. `shape` overrides both manifests when given;
/// `a_row` / `b_row` select one row of a file whose shape is as stated.
pub fn compare(
    a: &Path,
    b: &Path,
    shape: Option<[usize; 2]>,
    a_row: Option<usize>,
    b_row: Option<usize>,
    json_path: Option<&Path>,
) -> Result<Comparison, String> {
    let a_side = load_side(a, shape, a_row)?;
    let b_side = load_side(b, shape, b_row)?;
    if a_side.shape != b_side.shape {
        return Err(format!(
            "shapes differ: {} is [{}, {}] (from {}{}), {} is [{}, {}] (from {}{})",
            a.display(),
            a_side.shape[0],
            a_side.shape[1],
            a_side.shape_from,
            row_note(a_side.row),
            b.display(),
            b_side.shape[0],
            b_side.shape[1],
            b_side.shape_from,
            row_note(b_side.row)
        ));
    }
    let (rows, vocab) = (a_side.shape[0], a_side.shape[1]);
    if a_side.values.len() != b_side.values.len() {
        return Err(format!(
            "{} holds {} values and {} holds {}",
            a.display(),
            a_side.values.len(),
            b.display(),
            b_side.values.len()
        ));
    }

    let mut sum_abs = 0f64;
    let mut max_abs = 0f32;
    let mut max_at = (0usize, 0usize);
    let mut norm_diff = 0f64;
    let mut norm_ref = 0f64;
    let mut within = 0usize;
    for (index, (va, vb)) in a_side.values.iter().zip(&b_side.values).enumerate() {
        // The difference is taken in the files' own precision (f32) and only then
        // accumulated in f64, exactly as `layer0-diff` does for the float taps.
        let diff = *va - *vb;
        let delta = f64::from(diff);
        sum_abs += delta.abs();
        if diff.abs() > max_abs {
            max_abs = diff.abs();
            max_at = (index / vocab, index % vocab);
        }
        norm_diff += delta * delta;
        norm_ref += f64::from(*va) * f64::from(*va);
        if diff.abs() <= WITHIN_ABS {
            within += 1;
        }
    }
    // ||a - b|| / ||a||, as `layer0-diff` defines it for the float taps. Two exactly
    // zero files are identical, not undefined: only a zero `a` against a non-zero
    // `b` has no denominator, and then the ratio is infinite rather than absent.
    let l2_relative = if norm_ref > 0.0 {
        (norm_diff / norm_ref).sqrt()
    } else if norm_diff == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let elements = a_side.values.len();

    let mut equal = 0usize;
    let mut disagreements: Vec<Disagreement> = Vec::new();
    for row in 0..rows {
        let a_row = &a_side.values[row * vocab..(row + 1) * vocab];
        let b_row = &b_side.values[row * vocab..(row + 1) * vocab];
        let (a_top1, a_top2) = top2(a_row);
        let (b_top1, b_top2) = top2(b_row);
        if a_top1 == b_top1 {
            equal += 1;
            continue;
        }
        let a_gap = a_row[a_top1] - a_row[b_top1];
        let b_gap = b_row[b_top1] - b_row[a_top1];
        disagreements.push(Disagreement {
            row,
            a_top1,
            b_top1,
            a_top1_logit: a_row[a_top1],
            b_top1_logit: b_row[b_top1],
            a_top2,
            b_top2,
            a_margin: a_row[a_top1] - a_row[a_top2],
            b_margin: b_row[b_top1] - b_row[b_top2],
            a_gap,
            b_gap,
            // Both sides must be unable to separate the two disputed tokens. One
            // small margin is not enough: it can belong to a different runner-up.
            tie: a_gap <= TIE_ABS && b_gap <= TIE_ABS,
        });
    }
    let tie_explained = disagreements.iter().filter(|d| d.tie).count();
    let unexplained = disagreements.len() - tie_explained;
    let non_finite = a_side.non_finite + b_side.non_finite;
    let top1_pass = equal * TOP1_MIN_DEN >= TOP1_MIN_NUM * rows;
    let l2_pass = l2_relative.is_finite() && l2_relative <= L2_REL_MAX;
    let finite_pass = non_finite == 0;
    let tie_pass = unexplained == 0;
    let pass = top1_pass && tie_pass && l2_pass && finite_pass;

    let mut reasons: Vec<String> = Vec::new();
    if !top1_pass {
        reasons.push(format!(
            "top-1 agreement {equal}/{rows} is below {TOP1_MIN_NUM}/{TOP1_MIN_DEN}"
        ));
    }
    if !tie_pass {
        reasons.push(format!(
            "{unexplained} disagreement(s) are not explained by a tie (a disputed pair gap exceeds {TIE_ABS:.6e})"
        ));
    }
    if !l2_pass {
        reasons.push(format!(
            "relative L2 error {l2_relative:.6e} exceeds {L2_REL_MAX:.3e}"
        ));
    }
    if !finite_pass {
        reasons.push(format!(
            "non-finite logits: --a {} --b {}",
            a_side.non_finite, b_side.non_finite
        ));
    }

    let mut text = String::new();
    text.push_str(&format!(
        "LOGITS-DIFF a={} shape=[{}, {}]{} from={} sha256={} non_finite={}\n",
        a.display(),
        a_side.shape[0],
        a_side.shape[1],
        row_note(a_side.row),
        a_side.shape_from,
        a_side.sha256,
        a_side.non_finite
    ));
    text.push_str(&format!(
        "LOGITS-DIFF b={} shape=[{}, {}]{} from={} sha256={} non_finite={}\n",
        b.display(),
        b_side.shape[0],
        b_side.shape[1],
        row_note(b_side.row),
        b_side.shape_from,
        b_side.sha256,
        b_side.non_finite
    ));
    text.push_str(&format!(
        "LOGITS-DIFF top1: equal={equal} of {rows} rate={rate:.6} disagreements={count} \
         tie_explained={tie_explained} unexplained={unexplained} threshold={TOP1_MIN_NUM}/{TOP1_MIN_DEN}\n",
        rate = equal as f64 / rows as f64,
        count = disagreements.len()
    ));
    for disagreement in &disagreements {
        text.push_str(&disagreement.line());
    }
    text.push_str(&format!(
        "LOGITS-DIFF abs: mean={:.6e} max={:.6e} max_at=[{}, {}]\n",
        sum_abs / elements as f64,
        max_abs,
        max_at.0,
        max_at.1
    ));
    text.push_str(&format!(
        "LOGITS-DIFF l2: diff={:.6e} reference_norm={:.6e} relative={:.6e} relative_to=a limit={L2_REL_MAX:.3e}\n",
        norm_diff.sqrt(),
        norm_ref.sqrt(),
        l2_relative
    ));
    text.push_str(&format!(
        "LOGITS-DIFF within: abs<={WITHIN_ABS:.6e} {within}/{elements} = {:.6}\n",
        within as f64 / elements as f64
    ));
    if rows < TOP1_MIN_DEN {
        // The rate is evaluated literally (a single disagreeing row is 0 of 1, below
        // 15/16), so say why a single-row comparison can only pass by agreeing: the
        // threshold is a rate over sixteen tokens, not a per-row tolerance.
        text.push_str(&format!(
            "LOGITS-DIFF note: the top-1 threshold is {TOP1_MIN_NUM}/{TOP1_MIN_DEN} over rows; \
             this comparison has {rows} row(s), so any disagreement is above that rate\n"
        ));
    }
    if pass {
        text.push_str(&format!(
            "LOGITS-DIFF PASS top1 {equal}/{rows} >= {TOP1_MIN_NUM}/{TOP1_MIN_DEN}, \
             {tie_explained} disagreement(s) all tie-explained, l2_rel {l2_relative:.6e} <= {L2_REL_MAX:.3e}\n"
        ));
    } else {
        text.push_str(&format!("LOGITS-DIFF FAIL {}\n", reasons.join("; ")));
    }

    let json = json!({
        "schema": "dsv41f-logits-diff/1",
        "producer": "ig-cli-v41f logits-diff",
        "a": {
            "path": a.display().to_string(),
            "shape": [a_side.shape[0], a_side.shape[1]],
            "row": a_side.row,
            "shape_from": a_side.shape_from,
            "sha256": a_side.sha256,
            "non_finite": a_side.non_finite,
        },
        "b": {
            "path": b.display().to_string(),
            "shape": [b_side.shape[0], b_side.shape[1]],
            "row": b_side.row,
            "shape_from": b_side.shape_from,
            "sha256": b_side.sha256,
            "non_finite": b_side.non_finite,
        },
        "rows": rows,
        "vocab": vocab,
        "elements": elements,
        "top1": {
            "equal": equal,
            "rows": rows,
            "rate": equal as f64 / rows as f64,
            "disagreements": disagreements.len(),
            "tie_explained": tie_explained,
            "unexplained": unexplained,
            "threshold_num": TOP1_MIN_NUM,
            "threshold_den": TOP1_MIN_DEN,
            "pass": top1_pass,
        },
        "disagreements": disagreements.iter().map(Disagreement::to_json).collect::<Vec<_>>(),
        "abs_diff": {
            "mean": finite64(sum_abs / elements as f64),
            "max": finite(max_abs),
            "max_at": [max_at.0, max_at.1],
        },
        "l2": {
            "diff": finite64(norm_diff.sqrt()),
            "reference_norm": finite64(norm_ref.sqrt()),
            "relative": finite64(l2_relative),
            "relative_to": "a",
            "limit": L2_REL_MAX,
            "pass": l2_pass,
        },
        "within_abs": {
            "abs": WITHIN_ABS as f64,
            "count": within,
            "fraction": within as f64 / elements as f64,
        },
        "non_finite": {"a": a_side.non_finite, "b": b_side.non_finite},
        "thresholds": {
            "top1": format!("{TOP1_MIN_NUM}/{TOP1_MIN_DEN}"),
            "top1_num": TOP1_MIN_NUM,
            "top1_den": TOP1_MIN_DEN,
            "l2_relative": L2_REL_MAX,
            "within_abs": WITHIN_ABS as f64,
            "tie_abs": TIE_ABS as f64,
            "basis": "measured single-GPU floor, t14_logits: \
                      top1 equal=15 tie=1 differ=0 of 16, l2_rel 1.7e-3, worst point 0.27%, max_abs 4.4e-2",
        },
        "pass": pass,
        "reasons": reasons,
    });

    if let Some(path) = json_path {
        let text = serde_json::to_string_pretty(&json).map_err(|e| format!("serialise report: {e}"))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    }

    Ok(Comparison { text, json, pass })
}

/// ` row=N` when a row was selected, empty otherwise.
fn row_note(row: Option<usize>) -> String {
    match row {
        Some(row) => format!(" row={row}"),
        None => String::new(),
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

pub fn diff(args: &[String]) -> ExitCode {
    const USAGE: &str = "usage: ig-cli-v41f logits-diff --a FILE --b FILE [--shape N,V] [--json PATH]\n\
         \x20                              [--a-row N] [--b-row N]\n\
         \n\
         Both files are raw little-endian f32, row-major. The shape comes from --shape\n\
         (rows,vocab, the shape of both files) or from a manifest that names the file.\n\
         --a-row / --b-row compare one row of a file whose shape is as stated: the\n\
         port's logits tap is [tokens, vocab] over the positions of one sequence, while\n\
         a Stage-F logits file is [1, vocab], so the last port row is the row to\n\
         compare. Two files of different shapes need their manifests, because --shape\n\
         describes one shape for both.\n\
         l2_rel is ||a - b|| / ||a||, as in layer0-diff.\n\
         Exit code: 0 pass, 1 fail, 2 usage or an unreadable input.";
    let (Some(a), Some(b)) = (flag(args, "--a"), flag(args, "--b")) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let shape = match flag(args, "--shape") {
        Some(text) => match parse_shape_arg(&text) {
            Ok(shape) => Some(shape),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };
    let parse_row = |name: &str| -> Result<Option<usize>, String> {
        match flag(args, name) {
            Some(text) => text
                .parse::<usize>()
                .map(Some)
                .map_err(|_| format!("{name} expects a row index, got {text:?}")),
            None => Ok(None),
        }
    };
    let (a_row, b_row) = match (parse_row("--a-row"), parse_row("--b-row")) {
        (Ok(a_row), Ok(b_row)) => (a_row, b_row),
        (Err(err), _) | (_, Err(err)) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let json_path = flag(args, "--json").map(PathBuf::from);
    match compare(Path::new(&a), Path::new(&b), shape, a_row, b_row, json_path.as_deref()) {
        Ok(report) => {
            print!("{}", report.text);
            if let Some(path) = &json_path {
                println!("LOGITS-DIFF JSON {}", path.display());
            }
            if report.pass {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("LOGITS-DIFF FAILED: {err}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "dsv41f-logits-diff-{tag}-{}",
            std::process::id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn write_values(path: &Path, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write logits");
    }

    /// `rows` x `vocab` logits whose top-1 is the last column of every row and
    /// whose top-2 margin is 0.01. No column is tied, so the only disagreement a
    /// test can create is the one it swaps in.
    fn near_tie_fixture(rows: usize, vocab: usize) -> Vec<f32> {
        let mut values = vec![0.0f32; rows * vocab];
        for row in 0..rows {
            let base = 1.0 + 0.001 * row as f32;
            values[row * vocab + (vocab - 1)] = base;
            values[row * vocab + (vocab - 2)] = base - 0.01;
        }
        values
    }

    /// The same fixture with row `row`'s top-2 pair swapped.
    fn swapped(values: &[f32], vocab: usize, row: usize) -> Vec<f32> {
        let mut out = values.to_vec();
        let hi = row * vocab + (vocab - 1);
        let lo = row * vocab + (vocab - 2);
        out.swap(hi, lo);
        out
    }

    #[test]
    fn identical_files_agree_completely_and_have_zero_error() {
        let dir = temp_dir("identical");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let values = near_tie_fixture(16, 8);
        write_values(&a, &values);
        write_values(&b, &values);
        let report = compare(&a, &b, Some([16, 8]), None, None, None).expect("compare");
        assert!(report.pass, "identical files must pass: {}", report.text);
        assert_eq!(report.json["top1"]["equal"], json!(16));
        assert_eq!(report.json["top1"]["rate"], json!(1.0));
        assert_eq!(report.json["top1"]["disagreements"], json!(0));
        assert_eq!(report.json["abs_diff"]["mean"], json!(0.0));
        assert_eq!(report.json["abs_diff"]["max"], json!(0.0));
        assert_eq!(report.json["l2"]["relative"], json!(0.0));
        assert_eq!(report.json["within_abs"]["fraction"], json!(1.0));
        assert!(report.text.contains("LOGITS-DIFF PASS"), "{}", report.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Exactly one disagreement, and both margins in the report. The margin is what
    /// a reader needs: a disagreement with a margin at or below the measured floor
    /// is a tie, one with a larger gap is a defect. This test pins the numbers and
    /// their presence, so a comparator that ignores margins is red here.
    #[test]
    fn one_swapped_pair_reports_one_disagreement_and_both_margins() {
        let dir = temp_dir("swapped");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let values = near_tie_fixture(16, 8);
        let swapped_values = swapped(&values, 8, 7);
        write_values(&a, &values);
        write_values(&b, &swapped_values);
        let expected_a_margin = values[7 * 8 + 7] - values[7 * 8 + 6];
        let expected_b_margin = swapped_values[7 * 8 + 6] - swapped_values[7 * 8 + 7];
        let report = compare(&a, &b, Some([16, 8]), None, None, None).expect("compare");
        assert_eq!(report.json["top1"]["disagreements"], json!(1), "{}", report.text);
        assert_eq!(report.json["top1"]["equal"], json!(15));
        assert_eq!(report.json["top1"]["tie_explained"], json!(1));
        assert_eq!(report.json["top1"]["unexplained"], json!(0));
        let disagreement = &report.json["disagreements"][0];
        assert_eq!(disagreement["row"], json!(7));
        assert_eq!(disagreement["a_top1"], json!(7));
        assert_eq!(disagreement["b_top1"], json!(6));
        assert_eq!(disagreement["a_margin"].as_f64(), Some(expected_a_margin as f64));
        assert_eq!(disagreement["b_margin"].as_f64(), Some(expected_b_margin as f64));
        assert_eq!(disagreement["tie"], json!(true));
        assert_eq!(report.json["top1"]["pass"], json!(true));
        assert!(report.pass, "15/16 with one tie is the measured floor: {}", report.text);
        // Printed, not just stored: a reader of the text output must see both.
        assert!(
            report.text.contains(&format!("a_margin={expected_a_margin:.6e}")),
            "the --a margin is missing from:\n{}",
            report.text
        );
        assert!(
            report.text.contains(&format!("b_margin={expected_b_margin:.6e}")),
            "the --b margin is missing from:\n{}",
            report.text
        );
        assert!(report.text.contains("tie=yes"), "{}", report.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The same one-disagreement shape, but the disputed pair differs by 1.0: far
    /// above the measured floor, so this is a defect and the verdict must say so.
    /// A comparator that excuses any disagreement, or any small per-side margin,
    /// fails here.
    #[test]
    fn a_large_margin_swap_is_not_excused_as_a_tie() {
        let dir = temp_dir("large-margin");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let mut values = vec![0.0f32; 16 * 8];
        for row in 0..16 {
            values[row * 8 + 7] = 1.0;
            values[row * 8 + 6] = 0.0;
        }
        values[7 * 8 + 7] = 5.0;
        values[7 * 8 + 6] = 4.0;
        let swapped_values = swapped(&values, 8, 7);
        write_values(&a, &values);
        write_values(&b, &swapped_values);
        let report = compare(&a, &b, Some([16, 8]), None, None, None).expect("compare");
        assert_eq!(report.json["top1"]["disagreements"], json!(1));
        assert_eq!(report.json["top1"]["equal"], json!(15));
        assert_eq!(report.json["top1"]["tie_explained"], json!(0));
        assert_eq!(report.json["top1"]["unexplained"], json!(1));
        let disagreement = &report.json["disagreements"][0];
        assert_eq!(disagreement["tie"], json!(false));
        assert_eq!(disagreement["a_gap"].as_f64(), Some(1.0));
        assert_eq!(disagreement["b_gap"].as_f64(), Some(1.0));
        assert!(!report.pass, "a 1.0 pair gap is not a tie: {}", report.text);
        assert!(report.text.contains("LOGITS-DIFF FAIL"), "{}", report.text);
        assert!(report.text.contains("not explained by a tie"), "{}", report.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The shape is read from the manifests the two sides actually write, not
    /// guessed from the byte count (a 16x6 table is not a square; that guess cost a
    /// device run once already).
    #[test]
    fn the_shape_comes_from_the_manifest_that_names_the_file() {
        // The Stage-F rank record, next to the logits file it names.
        let dir = temp_dir("rank-manifest");
        let logits = dir.join("logits_ep1_rank0.f32");
        write_values(&logits, &near_tie_fixture(2, 8));
        std::fs::write(
            dir.join("rank0.json"),
            r#"{"logits":{"file":"logits_ep1_rank0.f32","shape":[2,8]}}"#,
        )
        .expect("write rank record");
        let report = compare(&logits, &logits, None, None, None, None).expect("shape from the rank record");
        assert_eq!(report.json["a"]["shape"], json!([2, 8]));
        assert!(report.json["a"]["shape_from"].as_str().unwrap().contains("rank0.json"));
        assert!(report.pass);

        // The port's tap manifest, one directory above the tap file.
        let dir = temp_dir("tap-manifest");
        let taps = dir.join("taps");
        std::fs::create_dir_all(&taps).expect("mkdir taps");
        let tap = taps.join("M_t14_logits.bin");
        write_values(&tap, &near_tie_fixture(3, 8));
        std::fs::write(
            dir.join("model40.json"),
            r#"{"taps":[{"name":"t14_logits","shape":[9,9]},{"name":"M_t14_logits","shape":[3,8],"dtype":"f32"}]}"#,
        )
        .expect("write tap manifest");
        let report = compare(&tap, &tap, None, None, None, None).expect("shape from the tap manifest");
        assert_eq!(report.json["a"]["shape"], json!([3, 8]));
        assert!(report.json["a"]["shape_from"].as_str().unwrap().contains("model40.json"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Sizes and shapes are refused before any arithmetic: a file that does not
    /// match its shape is an encoding error, and comparing it would produce numbers
    /// from a misread layout.
    /// Row selection is explicit because the two sides do not mean the same thing by
    /// a row: the port's tap is [positions, vocab] over one sequence, the Stage-F
    /// file is [1, vocab] for the last position. Comparing the whole port file with
    /// a batch file would compare rows that mean different things, so the row is a
    /// stated choice and the report records it.
    #[test]
    fn selecting_a_row_compares_only_that_row() {
        let dir = temp_dir("row-select");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let values = near_tie_fixture(3, 8);
        let mut other = values.clone();
        other[0] = 100.0; // row 0 differs; row 2 is identical
        write_values(&a, &values);
        write_values(&b, &other);
        let whole = compare(&a, &b, Some([3, 8]), None, None, None).expect("whole compare");
        assert_eq!(whole.json["a"]["row"], Value::Null);
        assert_eq!(whole.json["top1"]["disagreements"], json!(1));
        assert!(!whole.pass);
        let selected = compare(&a, &b, Some([3, 8]), Some(2), Some(2), None).expect("row compare");
        assert_eq!(selected.json["a"]["shape"], json!([1, 8]));
        assert_eq!(selected.json["a"]["row"], json!(2));
        assert_eq!(selected.json["top1"]["rows"], json!(1));
        assert_eq!(selected.json["top1"]["equal"], json!(1));
        assert!(selected.pass, "{}", selected.text);
        assert!(selected.text.contains("row=2"), "{}", selected.text);
        // A row outside the file is an error, not a clamp.
        let err = compare(&a, &b, Some([3, 8]), Some(3), None, None).expect_err("row 3 of 3");
        assert!(err.contains("selected row 3"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A NaN row used to be the index-out-of-bounds path in the top-2 scan: no
    /// value compares greater than the -inf initialiser, so the runner-up stayed at
    /// `usize::MAX`. The report must fail on the non-finite count instead of
    /// panicking or silently picking a winner.
    #[test]
    fn a_non_finite_logit_fails_the_verdict_instead_of_panicking() {
        let dir = temp_dir("non-finite");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let mut values = near_tie_fixture(2, 8);
        for col in 0..8 {
            values[col] = f32::NAN; // row 0 of --b is entirely non-finite
        }
        write_values(&a, &near_tie_fixture(2, 8));
        write_values(&b, &values);
        let report = compare(&a, &b, Some([2, 8]), None, None, None).expect("compare must not panic");
        assert!(!report.pass, "{}", report.text);
        assert_eq!(report.json["non_finite"]["a"], json!(0));
        assert_eq!(report.json["non_finite"]["b"], json!(8));
        assert_eq!(report.json["top1"]["disagreements"], json!(1));
        assert_eq!(report.json["disagreements"][0]["b_margin"], Value::Null);
        assert!(report.text.contains("non-finite"), "{}", report.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Two all-zero files are identical, not "undefined": the L2 denominator is
    /// zero, and the comparison must still report 100% agreement and zero error.
    #[test]
    fn two_all_zero_files_are_identical() {
        let dir = temp_dir("all-zero");
        let a = dir.join("a.f32");
        let b = dir.join("b.f32");
        let zeros = vec![0.0f32; 16 * 8];
        write_values(&a, &zeros);
        write_values(&b, &zeros);
        let report = compare(&a, &b, Some([16, 8]), None, None, None).expect("compare");
        assert_eq!(report.json["top1"]["equal"], json!(16));
        assert_eq!(report.json["l2"]["relative"], json!(0.0));
        assert!(report.pass, "{}", report.text);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_that_does_not_match_its_shape_is_refused() {
        let dir = temp_dir("size-mismatch");
        let a = dir.join("a.f32");
        write_values(&a, &near_tie_fixture(2, 8));
        let err = compare(&a, &a, Some([3, 8]), None, None, None).expect_err("64 bytes is not 3x8 f32");
        assert!(err.contains("64 bytes"), "{err}");
        assert!(err.contains("needs 96 bytes"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
