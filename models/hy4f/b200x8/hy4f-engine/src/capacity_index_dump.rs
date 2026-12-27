//! A diagnostic dump of the indexer's inputs and selection on chosen full layers, rows and steps (not
//! a serving setting). Off unless its five variables are set: the forward then holds no dump,
//! allocates nothing for it, and tests one cached flag at each of its two sites (the end of the
//! layer's projections in `prepare`, and the DSA call of the capacity forward), so the step runs as
//! without this module.
//!
//! Interface (the five set together, or none of them):
//! - `HY4F_INDEX_DUMP=<absolute dir>`: the dump root, as the layer dump's (`HY4F_CAPACITY_LAYER_DUMP`):
//!   an absolute path without `.`, `..` or empty components; every rank writes a new `rank-<r>/`.
//! - `HY4F_INDEX_DUMP_LAYERS=0,1,5`: trunk layers (below 78), no repeats. The index points exist on
//!   the full layers only (the layers with an indexer, `hy4f_contract::FULL_LAYERS`); a shared layer
//!   writes only `attn_in` and `q_a`, if they are asked for.
//! - `HY4F_INDEX_DUMP_EPOCHS=1,sha:<64 hex>`: the dumped steps, no repeats: a step epoch (from 1), or
//!   `sha:` and the sha256 of the step's token ids (u32 little-endian, in row order), which picks one
//!   chunk of a request whatever steps ran before it (the harness computes it from the prompt's ids).
//! - `HY4F_INDEX_DUMP_POINTS=attn_in,q_a,index_topk,index_scores`: the points, some of
//!   - `attn_in` [rows, 6144] BF16: input_layernorm's output, the input of the IndexLinear (wk and the
//!     head gates) and of q_a;
//!   - `q_a` [rows, 2048] BF16: the q_a norm's output, the input of the index query GEMM (wq_b),
//!     before the GEMM's FP8 activation quantization;
//!   - `index_key` [rows, 160] BF16: the IndexLinear output (128 key columns, then the 32 head gates);
//!   - `index_query` [rows, 4096] BF16: the index query GEMM's output (32 heads of 128);
//!   - `index_topk` [rows, 2048] I32: each row's selected LOGICAL key indices as the exact selection
//!     wrote them, before their map to the paged cache (`-1`: no key in that slot); a row's logical
//!     index is a token position of its sequence (0 .. its causal length);
//!   - `index_scores` [rows, stride] F32: the indexer's logits of each row before selection, a row
//!     of the step's score stride; for row `r` the columns `row_starts[r] .. row_ends[r]` hold its
//!     keys (the index records both, per file row), other columns are not defined.
//! - `HY4F_INDEX_DUMP_ROWS=1:2048-4096,sha:<64 hex>:1894-1904+2040-2048`: per dumped step (as named in
//!   the previous variable), its step rows, half-open ranges joined by `+`; every dumped step has
//!   exactly one entry. Rows past the step's are left out (the index lists the rows written).
//! - `HY4F_INDEX_DUMP_MAX_BYTES` (optional): the most one rank writes in one dumped step, default
//!   268,435,456 (256 MiB), at most 1,073,741,824 (1 GiB). A step whose fixed-width points (all but
//!   `index_scores`) exceed it is refused before any file is written; `index_scores`, whose width is
//!   the step's, is counted as it is written, and the file that would exceed it is refused. A refused
//!   step fails (its epoch directory stays without `index.json`, so incomplete).
//!
//! Layout: `<root>/rank-<r>/epoch-<e>/layer-<L>/<point>.bin`, and `epoch-<e>/index.json` written at the
//! end of the step: the format, the step's rows, the selected rows, per file its layer, point, dtype,
//! shape, the step rows of its file rows, byte length and sha256 (and the score stride), and per
//! dumped full layer the DSA row layout of the selected rows (sequence, key range, causal length) with
//! the step's `cu_key`. Files are the device bytes, row-major, little-endian. Before each read the
//! dump synchronizes the forward's stream; it only reads, so no computed value changes. A dumped step
//! runs eagerly: inside a graph capture it is refused. On a dumped full layer the DSA call takes its
//! observed form (the score chunks are read as they are computed, which forces the historical-key
//! path of a decode step); a dump is meant for extend steps.
//!
//! The variables reach the workers through the front's inherit list (`INFERGROUND_INHERIT_ENV`).
use crate::forward_device::sync_kernel_writes;
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Stream};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub(crate) const DIR_ENV: &str = "HY4F_INDEX_DUMP";
pub(crate) const LAYERS_ENV: &str = "HY4F_INDEX_DUMP_LAYERS";
pub(crate) const EPOCHS_ENV: &str = "HY4F_INDEX_DUMP_EPOCHS";
pub(crate) const POINTS_ENV: &str = "HY4F_INDEX_DUMP_POINTS";
pub(crate) const ROWS_ENV: &str = "HY4F_INDEX_DUMP_ROWS";
pub(crate) const MAX_ENV: &str = "HY4F_INDEX_DUMP_MAX_BYTES";
const FORMAT: &str = "hy4f-index-dump-1";
pub(crate) const DEFAULT_MAX_BYTES: usize = 256 << 20;
pub(crate) const LIMIT_MAX_BYTES: usize = 1 << 30;
const TRUNK_LAYERS: u16 = crate::hy4f_contract::LAYERS as u16;
/// Selected keys per row (the exact selection's width).
const TOPK: usize = 2048;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("index-dump: {value}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Point {
    AttnIn,
    QA,
    IndexKey,
    IndexQuery,
    IndexTopk,
    IndexScores,
}

impl Point {
    const ALL: [Point; 6] = [Self::AttnIn, Self::QA, Self::IndexKey, Self::IndexQuery, Self::IndexTopk, Self::IndexScores];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::AttnIn => "attn_in",
            Self::QA => "q_a",
            Self::IndexKey => "index_key",
            Self::IndexQuery => "index_query",
            Self::IndexTopk => "index_topk",
            Self::IndexScores => "index_scores",
        }
    }

    fn dtype(self) -> (&'static str, usize) {
        match self {
            Self::IndexTopk => ("i32", 4),
            Self::IndexScores => ("f32", 4),
            _ => ("bf16", 2),
        }
    }

    /// Elements per row; None for `index_scores` (the step's score stride).
    fn width(self) -> Option<usize> {
        match self {
            Self::AttnIn => Some(crate::hy4f_contract::HIDDEN),
            Self::QA => Some(2048),
            Self::IndexKey => Some(160),
            Self::IndexQuery => Some(32 * 128),
            Self::IndexTopk => Some(TOPK),
            Self::IndexScores => None,
        }
    }

    /// Only a full layer (one with an indexer) has it.
    fn full_only(self) -> bool {
        !matches!(self, Self::AttnIn | Self::QA)
    }
}

/// A dumped step: by its epoch, or by the sha256 of its token ids (u32 little-endian, in row order),
/// which picks one chunk of a request whatever steps ran before it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Selector {
    Epoch(u64),
    Tokens(String),
}

impl Selector {
    fn json(&self) -> serde_json::Value {
        match self {
            Self::Epoch(e) => serde_json::json!({"epoch": e}),
            Self::Tokens(h) => serde_json::json!({"token_ids_sha256": h}),
        }
    }
}

/// A step epoch (decimal, from 1) or `sha:<64 lowercase hex>`.
fn selector(name: &str, text: &str) -> Result<Selector> {
    if let Some(hex) = text.strip_prefix("sha:") {
        if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Ok(Selector::Tokens(hex.to_string()));
        }
        return Err(error(format!("{name}: {text:?}: sha: takes 64 lowercase hex digits")));
    }
    let epoch = numbers(name, text)?[0];
    if epoch == 0 {
        return Err(error(format!("{name}: step epochs start at 1")));
    }
    Ok(Selector::Epoch(epoch))
}

/// The sha256 of a step's token ids, u32 little-endian in row order.
fn tokens_sha256(token_ids: &[u32]) -> String {
    let bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    crate::mtp_head::sha256_hex(&bytes)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    root: PathBuf,
    layers: Vec<u16>,
    epochs: Vec<Selector>,
    points: Vec<Point>,
    /// Per dumped step (ascending), its half-open step-row ranges (ascending, disjoint).
    rows: Vec<(Selector, Vec<Range<usize>>)>,
    max_bytes: usize,
}

/// The dump's configuration from the environment: `None` when none of the five is set (the
/// optional byte limit alone is refused, as any incomplete set).
pub(crate) fn requested() -> Result<Option<Config>> {
    let read = |name: &str| match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(error(format!("{name}: {e}"))),
    };
    let mut got = Vec::new();
    for name in [DIR_ENV, LAYERS_ENV, EPOCHS_ENV, POINTS_ENV, ROWS_ENV, MAX_ENV] {
        got.push(read(name)?);
    }
    parse([got[0].as_deref(), got[1].as_deref(), got[2].as_deref(), got[3].as_deref(), got[4].as_deref(), got[5].as_deref()])
}

fn parse(v: [Option<&str>; 6]) -> Result<Option<Config>> {
    let [dir, layers, epochs, points, rows, max] = v;
    let (dir, layers, epochs, points, rows) = match (dir, layers, epochs, points, rows) {
        (None, None, None, None, None) if max.is_none() => return Ok(None),
        (Some(d), Some(l), Some(e), Some(p), Some(r)) => (d, l, e, p, r),
        _ => {
            return Err(error(format!(
                "{DIR_ENV}, {LAYERS_ENV}, {EPOCHS_ENV}, {POINTS_ENV} and {ROWS_ENV} are set together or not at all \
                 ({MAX_ENV} only with them)"
            )));
        }
    };
    let root = root(dir)?;
    let mut layer_list = Vec::new();
    for value in numbers(LAYERS_ENV, layers)? {
        let layer = u16::try_from(value).ok().filter(|&l| l < TRUNK_LAYERS).ok_or_else(|| {
            error(format!("{LAYERS_ENV}: unknown trunk layer {value} (0..={})", TRUNK_LAYERS - 1))
        })?;
        layer_list.push(layer);
    }
    layer_list.sort_unstable();
    let mut epoch_list = Vec::new();
    for token in epochs.split(',') {
        let s = selector(EPOCHS_ENV, token)?;
        if epoch_list.contains(&s) {
            return Err(error(format!("{EPOCHS_ENV}: {token} repeats")));
        }
        epoch_list.push(s);
    }
    epoch_list.sort();
    let mut point_list = Vec::new();
    for token in points.split(',') {
        let point = Point::ALL
            .into_iter()
            .find(|p| p.name() == token)
            .ok_or_else(|| error(format!("{POINTS_ENV}: unknown point {token:?}")))?;
        if point_list.contains(&point) {
            return Err(error(format!("{POINTS_ENV}: {token} repeats")));
        }
        point_list.push(point);
    }
    point_list.sort_unstable();
    let rows = row_ranges(rows, &epoch_list)?;
    let max_bytes = match max {
        None => DEFAULT_MAX_BYTES,
        Some(text) => {
            let value = numbers(MAX_ENV, text)?;
            match value.as_slice() {
                [n] if (1..=LIMIT_MAX_BYTES as u64).contains(n) => *n as usize,
                _ => return Err(error(format!("{MAX_ENV}: one byte count in 1..={LIMIT_MAX_BYTES}"))),
            }
        }
    };
    Ok(Some(Config { root, layers: layer_list, epochs: epoch_list, points: point_list, rows, max_bytes }))
}

/// `<step>:<a>-<b>[+<a>-<b>...]` per dumped step (an epoch or `sha:<hex>`), comma-separated: each
/// dumped step once, its ranges non-empty, ascending and disjoint.
fn row_ranges(text: &str, epochs: &[Selector]) -> Result<Vec<(Selector, Vec<Range<usize>>)>> {
    let mut out: Vec<(Selector, Vec<Range<usize>>)> = Vec::new();
    for entry in text.split(',') {
        let (key, ranges) = entry
            .rsplit_once(':')
            .ok_or_else(|| error(format!("{ROWS_ENV}: {entry:?} is not <step>:<a>-<b>[+<a>-<b>...]")))?;
        let epoch = selector(ROWS_ENV, key)?;
        if !epochs.contains(&epoch) || out.iter().any(|(e, _)| *e == epoch) {
            return Err(error(format!("{ROWS_ENV}: {key} is not a dumped step, or repeats")));
        }
        let mut list: Vec<Range<usize>> = Vec::new();
        for range in ranges.split('+') {
            let (a, b) = range
                .split_once('-')
                .ok_or_else(|| error(format!("{ROWS_ENV}: {range:?} is not <a>-<b>")))?;
            let (a, b) = (numbers(ROWS_ENV, a)?[0] as usize, numbers(ROWS_ENV, b)?[0] as usize);
            if a >= b || list.last().is_some_and(|last| last.end > a) {
                return Err(error(format!("{ROWS_ENV}: {range} is empty, or not after the range before it")));
            }
            list.push(a..b);
        }
        out.push((epoch, list));
    }
    if out.len() != epochs.len() {
        return Err(error(format!("{ROWS_ENV}: every dumped epoch needs its rows")));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// An absolute path with no `.`, `..` or empty component (one trailing `/` aside), not `/`.
fn root(dir: &str) -> Result<PathBuf> {
    let trimmed = dir.strip_suffix('/').unwrap_or(dir);
    let mut components = trimmed.split('/');
    let admitted = !trimmed.is_empty()
        && components.next() == Some("")
        && components.all(|c| !c.is_empty() && c != "." && c != "..");
    if !admitted {
        return Err(error(format!("{DIR_ENV} must be an absolute path without '.', '..' or empty components: {dir:?}")));
    }
    Ok(PathBuf::from(trimmed))
}

/// Comma-separated canonical decimal numbers (no sign, blank or leading zero), no repeats.
fn numbers(name: &str, text: &str) -> Result<Vec<u64>> {
    let mut values = Vec::new();
    for token in text.split(',') {
        let value = token
            .parse::<u64>()
            .ok()
            .filter(|value| value.to_string() == token)
            .ok_or_else(|| error(format!("{name}: {token:?} is not a decimal number")))?;
        if values.contains(&value) {
            return Err(error(format!("{name}: {value} repeats")));
        }
        values.push(value);
    }
    Ok(values)
}

/// The selected step rows of a step of `step_rows` rows, ascending.
fn selected_rows(ranges: &[Range<usize>], step_rows: usize) -> Vec<usize> {
    ranges.iter().flat_map(|r| r.start.min(step_rows)..r.end.min(step_rows)).collect()
}

/// Consecutive runs of `rows` as (first row, count).
fn runs(rows: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &r in rows {
        match out.last_mut() {
            Some((first, count)) if *first + *count == r => *count += 1,
            _ => out.push((r, 1)),
        }
    }
    out
}

/// `name` in `directory` appears complete or not at all: written to a sibling, synced, renamed.
fn write_atomically(directory: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let target = directory.join(name);
    if std::fs::symlink_metadata(&target).is_ok() {
        return Err(error(format!("{} already exists", target.display())));
    }
    let partial = directory.join(format!("{name}.partial"));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)
        .map_err(|e| error(format!("{}: {e}", partial.display())))?;
    file.write_all(bytes).map_err(error)?;
    file.sync_all().map_err(error)?;
    drop(file);
    std::fs::rename(&partial, &target).map_err(error)?;
    std::fs::File::open(directory).and_then(|d| d.sync_all()).map_err(error)
}

/// The root exists as a real directory (created if absent) that holds only `rank-<k>` directories.
fn admit_root(root: &Path) -> Result<()> {
    match std::fs::symlink_metadata(root) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(root).map_err(|e| error(format!("{}: {e}", root.display())))
        }
        Err(e) => Err(error(format!("{}: {e}", root.display()))),
        Ok(m) if !m.is_dir() => Err(error(format!("{} is not a directory", root.display()))),
        Ok(_) => {
            for entry in std::fs::read_dir(root).map_err(error)? {
                let name = entry.map_err(error)?.file_name();
                let name = name.to_string_lossy();
                let rank = name.strip_prefix("rank-").and_then(|r| r.parse::<u32>().ok());
                if rank.map(|r| format!("rank-{r}")) != Some(name.to_string()) {
                    return Err(error(format!("{} holds {name:?}, not only rank directories", root.display())));
                }
            }
            Ok(())
        }
    }
}

struct Entry {
    layer: u16,
    point: Point,
    rows: Vec<usize>,
    cols: usize,
    bytes: usize,
    sha256: String,
    score_stride: Option<u32>,
}

struct Epoch {
    epoch: u64,
    /// The selector that picked the step.
    selected_by: serde_json::Value,
    tokens_sha256: Option<String>,
    directory: PathBuf,
    step_rows: usize,
    rows: Vec<usize>,
    written: usize,
    files: Vec<Entry>,
    layouts: Vec<serde_json::Value>,
    /// The open layer's `index_scores` rows so far (its score chunks), written by `finish_scores`.
    scores: Vec<u8>,
    score_rows: Vec<usize>,
    score_stride: Option<u32>,
}

/// One rank's dump.
pub(crate) struct Dump {
    config: Config,
    rank: i32,
    directory: PathBuf,
    current: Option<Epoch>,
}

impl Dump {
    pub(crate) fn open(config: Config, rank: i32) -> Result<Self> {
        if rank < 0 {
            return Err(error("negative rank"));
        }
        admit_root(&config.root)?;
        let directory = config.root.join(format!("rank-{rank}"));
        std::fs::create_dir(&directory).map_err(|e| {
            error(format!("{}: {e} (the rank's dump directory must not exist yet)", directory.display()))
        })?;
        Ok(Self { config, rank, directory, current: None })
    }

    pub(crate) fn selects_layer(&self, layer: u16) -> bool {
        self.config.layers.binary_search(&layer).is_ok()
    }

    pub(crate) fn wants(&self, point: Point) -> bool {
        self.config.points.contains(&point)
    }

    /// Start step `epoch` of `token_ids` (one per step row); true when it is dumped (its directory
    /// is then created). Refused when the fixed-width points of its selected rows exceed the byte
    /// limit. The token hash is computed only when a `sha:` selector asks for it.
    pub(crate) fn begin_epoch(&mut self, epoch: u64, token_ids: &[u32]) -> Result<bool> {
        self.current = None;
        let step_rows = token_ids.len();
        let tokens = self
            .config
            .rows
            .iter()
            .any(|(s, _)| matches!(s, Selector::Tokens(_)))
            .then(|| tokens_sha256(token_ids));
        let Some((selected_by, ranges)) = self.config.rows.iter().find(|(s, _)| match s {
            Selector::Epoch(e) => *e == epoch,
            Selector::Tokens(h) => tokens.as_deref() == Some(h.as_str()),
        }) else {
            return Ok(false);
        };
        let selected_by = selected_by.json();
        if hy4f_kernels::CaptureGuard::active() {
            return Err(error("a dumped step must run eagerly, not inside a graph capture"));
        }
        let rows = selected_rows(ranges, step_rows);
        let bound = self.fixed_bound(rows.len());
        if bound > self.config.max_bytes {
            return Err(error(format!(
                "step {epoch}: {} rows x the fixed-width points x {} layers is {bound} bytes, over {MAX_ENV} {} (refused)",
                rows.len(),
                self.config.layers.len(),
                self.config.max_bytes
            )));
        }
        let directory = self.directory.join(format!("epoch-{epoch}"));
        std::fs::create_dir(&directory).map_err(|e| error(format!("{}: {e}", directory.display())))?;
        self.current = Some(Epoch {
            epoch,
            selected_by,
            tokens_sha256: tokens,
            directory,
            step_rows,
            rows,
            written: 0,
            files: Vec::new(),
            layouts: Vec::new(),
            scores: Vec::new(),
            score_rows: Vec::new(),
            score_stride: None,
        });
        Ok(true)
    }

    /// The bytes of the fixed-width points over `rows` rows on every dumped layer.
    fn fixed_bound(&self, rows: usize) -> usize {
        let per_row: usize = self
            .config
            .points
            .iter()
            .filter_map(|p| p.width().map(|w| w * p.dtype().1))
            .sum();
        per_row * rows * self.config.layers.len()
    }

    fn epoch(&mut self) -> Result<&mut Epoch> {
        self.current.as_mut().ok_or_else(|| error("no dumped step is open"))
    }

    /// The step's selected rows (empty without an open dumped step).
    #[cfg(test)]
    pub(crate) fn rows(&self) -> &[usize] {
        self.current.as_ref().map(|e| e.rows.as_slice()).unwrap_or(&[])
    }

    fn guard(stream: &Stream) -> Result<()> {
        if hy4f_kernels::CaptureGuard::active() || stream.is_capturing().map_err(error)? {
            return Err(error("a dumped step must run eagerly, not inside a graph capture"));
        }
        if sync_kernel_writes(stream, "index dump").is_err() {
            eprintln!("index-dump: unknown completion; abort with all owners live");
            std::process::abort();
        }
        Ok(())
    }

    /// A fixed-width point of `layer` over the step's rows (`value`: [step rows, width], the
    /// point's dtype): its selected rows into a new file.
    pub(crate) fn capture(&mut self, stream: &Stream, layer: u16, point: Point, value: &DeviceBuf) -> Result<()> {
        if !self.wants(point) {
            return Ok(());
        }
        let width = point.width().ok_or_else(|| error("index_scores is captured by its chunks"))?;
        let row_bytes = width * point.dtype().1;
        let (step_rows, rows) = {
            let e = self.epoch()?;
            (e.step_rows, e.rows.clone())
        };
        if value.bytes() < step_rows * row_bytes {
            return Err(error(format!("point {} holds {} bytes, below {step_rows} rows", point.name(), value.bytes())));
        }
        Self::guard(stream)?;
        let mut bytes = vec![0u8; rows.len() * row_bytes];
        let mut at = 0;
        for (first, count) in runs(&rows) {
            value.read(first * row_bytes, &mut bytes[at..at + count * row_bytes]).map_err(error)?;
            at += count * row_bytes;
        }
        self.store(layer, point, &bytes, rows, width, None)
    }

    /// `index_topk` of `layer` from the selection's raw (logical) indices, [step rows, 2048] I32.
    pub(crate) fn capture_topk(&mut self, stream: &Stream, layer: u16, raw: &DeviceBuf) -> Result<()> {
        self.capture(stream, layer, Point::IndexTopk, raw)
    }

    /// One score chunk of `layer` (the DSA observer, after the chunk's scores completed): its step
    /// rows `chunk`, `stride` F32 per row in `logits` from chunk row 0. Its selected rows are kept
    /// for the layer's `index_scores` file, which `finish_scores` writes after the selection.
    pub(crate) fn capture_scores(
        &mut self,
        stream: &Stream,
        layer: u16,
        chunk: Range<usize>,
        stride: u32,
        logits: &DeviceBuf,
    ) -> Result<()> {
        if !self.wants(Point::IndexScores) {
            return Ok(());
        }
        let max = self.config.max_bytes;
        let row_bytes = stride as usize * 4;
        let epoch = self.epoch()?;
        let rows: Vec<usize> = epoch.rows.iter().copied().filter(|r| chunk.contains(r)).collect();
        if rows.is_empty() {
            return Ok(());
        }
        if epoch.score_stride.is_some_and(|s| s != stride) {
            return Err(error(format!("layer {layer}: the score stride changed within the step")));
        }
        if epoch.written + epoch.scores.len() + rows.len() * row_bytes > max {
            return Err(error(format!(
                "layer {layer}: index_scores of {} rows at stride {stride} would take the step over {MAX_ENV} {max} (refused)",
                epoch.score_rows.len() + rows.len()
            )));
        }
        if logits.bytes() < chunk.len() * row_bytes {
            return Err(error(format!("layer {layer}: the score chunk holds {} bytes", logits.bytes())));
        }
        Self::guard(stream)?;
        let epoch = self.epoch()?;
        for (first, count) in runs(&rows) {
            let at = epoch.scores.len();
            epoch.scores.resize(at + count * row_bytes, 0);
            logits.read((first - chunk.start) * row_bytes, &mut epoch.scores[at..]).map_err(error)?;
        }
        epoch.score_rows.extend(rows);
        epoch.score_stride = Some(stride);
        Ok(())
    }

    /// Write `layer`'s collected `index_scores` rows (none collected: no file).
    pub(crate) fn finish_scores(&mut self, layer: u16) -> Result<()> {
        let epoch = self.epoch()?;
        let bytes = std::mem::take(&mut epoch.scores);
        let rows = std::mem::take(&mut epoch.score_rows);
        let Some(stride) = epoch.score_stride.take() else {
            return Ok(());
        };
        self.store(layer, Point::IndexScores, &bytes, rows, stride as usize, Some(stride))
    }

    /// The DSA row layout of `layer`'s selected rows (from the step's metadata).
    pub(crate) fn record_layout(
        &mut self,
        layer: u16,
        token_to_sequence: &[i32],
        row_starts: &[i32],
        row_ends: &[i32],
        causal_lengths: &[i32],
        cu_key: &[i32],
    ) -> Result<()> {
        let epoch = self.epoch()?;
        let pick = |v: &[i32]| epoch.rows.iter().map(|&r| v.get(r).copied()).collect::<Vec<_>>();
        let layout = serde_json::json!({
            "layer": layer,
            "rows": epoch.rows,
            "sequence": pick(token_to_sequence),
            "row_starts": pick(row_starts),
            "row_ends": pick(row_ends),
            "causal_lengths": pick(causal_lengths),
            "cu_key": cu_key,
        });
        epoch.layouts.push(layout);
        Ok(())
    }

    /// Write one file of host bytes (`rows` file rows of `cols` elements) and record it; refused over
    /// the step's byte limit.
    fn store(&mut self, layer: u16, point: Point, bytes: &[u8], rows: Vec<usize>, cols: usize, score_stride: Option<u32>) -> Result<()> {
        if point.full_only() && !crate::hy4f_contract::FULL_LAYERS.contains(&layer) {
            return Err(error(format!("point {} refused on the shared layer {layer}", point.name())));
        }
        let max = self.config.max_bytes;
        let epoch = self.epoch()?;
        if bytes.len() != rows.len() * cols * point.dtype().1 {
            return Err(error(format!("point {} extent changed", point.name())));
        }
        if epoch.written + bytes.len() > max {
            return Err(error(format!(
                "layer {layer} {}: {} more bytes would take the step over {MAX_ENV} {max} (refused)",
                point.name(),
                bytes.len()
            )));
        }
        let directory = epoch.directory.join(format!("layer-{layer}"));
        if !directory.is_dir() {
            std::fs::create_dir(&directory).map_err(|e| error(format!("{}: {e}", directory.display())))?;
        }
        write_atomically(&directory, &format!("{}.bin", point.name()), bytes)?;
        epoch.written += bytes.len();
        epoch.files.push(Entry {
            layer,
            point,
            rows,
            cols,
            bytes: bytes.len(),
            sha256: crate::mtp_head::sha256_hex(bytes),
            score_stride,
        });
        Ok(())
    }

    /// End the dumped step: its `index.json` (no dumped step open: nothing).
    pub(crate) fn finish_epoch(&mut self) -> Result<()> {
        let Some(epoch) = self.current.take() else {
            return Ok(());
        };
        let index = serde_json::json!({
            "format": FORMAT,
            "rank": self.rank,
            "epoch": epoch.epoch,
            "selected_by": epoch.selected_by,
            "token_ids_sha256": epoch.tokens_sha256,
            "step_rows": epoch.step_rows,
            "rows": epoch.rows,
            "layers": self.config.layers,
            "points": self.config.points.iter().map(|p| p.name()).collect::<Vec<_>>(),
            "max_bytes": self.config.max_bytes,
            "written_bytes": epoch.written,
            "byte_order": "little",
            "files": epoch.files.iter().map(|f| serde_json::json!({
                "path": format!("layer-{}/{}.bin", f.layer, f.point.name()),
                "layer": f.layer,
                "point": f.point.name(),
                "dtype": f.point.dtype().0,
                "shape": [f.rows.len(), f.cols],
                "step_rows": f.rows,
                "bytes": f.bytes,
                "sha256": f.sha256,
                "score_stride": f.score_stride,
            })).collect::<Vec<_>>(),
            "layouts": epoch.layouts,
        });
        let text = serde_json::to_vec_pretty(&index).map_err(error)?;
        write_atomically(&epoch.directory, "index.json", &text)
    }
}

/// `prepare`'s points of a dumped layer: `attn_in` and `q_a`, and on a full layer (`index`: the index
/// key and query) `index_key` and `index_query`, each if asked for.
pub(crate) fn capture_inputs(
    dump: &mut Dump,
    stream: &Stream,
    layer: u16,
    attn_in: &DeviceBuf,
    q_a: &DeviceBuf,
    index: Option<(&DeviceBuf, &DeviceBuf)>,
) -> Result<()> {
    dump.capture(stream, layer, Point::AttnIn, attn_in)?;
    dump.capture(stream, layer, Point::QA, q_a)?;
    if let Some((key, query)) = index {
        dump.capture(stream, layer, Point::IndexKey, key)?;
        dump.capture(stream, layer, Point::IndexQuery, query)?;
    }
    Ok(())
}

/// The DSA call of a dumped full layer: the rows' layout, the observed form of `full` (its score
/// chunks into `index_scores`), then the selection's raw indices into `index_topk`.
///
/// # Safety
/// As [`crate::serving_dsa::Step::full_observed`]: the observer only reads (it synchronizes the
/// stream and copies to the host), retains no buffer and enqueues nothing.
pub(crate) unsafe fn full<'s, D: crate::rank_arena::ArenaDevice>(
    dump: &mut Dump,
    stream: &Stream,
    dsa: &'s mut crate::serving_dsa::Step<'_, '_, '_, D>,
    layer: u16,
    projection: crate::serving_dsa::Projection<'_>,
) -> Result<crate::serving_dsa::Selection<'s>> {
    {
        let m = dsa.metadata();
        dump.record_layout(layer, m.token_to_sequence(), m.row_starts(), m.row_ends(), m.causal_lengths(), m.cu_key())?;
    }
    let selection = {
        let mut observe = |chunk: Range<usize>, stride: u32, logits: &DeviceBuf| -> Result<()> {
            dump.capture_scores(stream, layer, chunk, stride, logits)
        };
        unsafe { dsa.full_observed(layer, projection, Some(&mut observe))? }
    };
    dump.finish_scores(layer)?;
    if dump.wants(Point::IndexTopk) {
        let (raw, _, _) = unsafe { selection.buffers(stream)? };
        dump.capture_topk(stream, layer, raw)?;
    }
    Ok(selection)
}

/// Whether a layer is dumped: the forward's cached flag (false without a dump, an undumped step or
/// an unselected layer).
pub(crate) fn layer_flag(dump: Option<&Dump>, epoch_dumped: bool, layer: u16) -> bool {
    epoch_dumped && dump.is_some_and(|d| d.selects_layer(layer))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(dir: &str, layers: &str, epochs: &str, points: &str, rows: &str, max: Option<&str>) -> Result<Option<Config>> {
        parse([Some(dir), Some(layers), Some(epochs), Some(points), Some(rows), max])
    }

    #[test]
    fn off_without_the_variables_and_refused_when_incomplete() {
        assert_eq!(parse([None; 6]).unwrap(), None);
        // Off: no dump, so the forward's per-layer flag is false whatever the layer or step.
        for layer in 0..TRUNK_LAYERS {
            assert!(!layer_flag(None, true, layer));
            assert!(!layer_flag(None, false, layer));
        }
        assert!(parse([Some("/d"), None, None, None, None, None]).is_err());
        assert!(parse([None, None, None, None, None, Some("1024")]).is_err());
        assert!(parse([Some("/d"), Some("0"), Some("1"), Some("q_a"), None, None]).is_err());
    }

    #[test]
    fn selective_by_layer_epoch_point_and_rows() {
        let c = cfg("/d/", "5,0,1", "2,1", "index_scores,attn_in,index_topk", "1:2048-4096,2:1894-1904+2040-2048", None)
            .unwrap()
            .unwrap();
        assert_eq!(c.root, PathBuf::from("/d"));
        assert_eq!(c.layers, vec![0, 1, 5]);
        assert_eq!(c.epochs, vec![Selector::Epoch(1), Selector::Epoch(2)]);
        assert_eq!(c.points, vec![Point::AttnIn, Point::IndexTopk, Point::IndexScores]);
        assert_eq!(c.rows, vec![(Selector::Epoch(1), vec![Range { start: 2048, end: 4096 }]), (Selector::Epoch(2), vec![1894..1904, 2040..2048])]);
        assert_eq!(c.max_bytes, DEFAULT_MAX_BYTES);
        assert_eq!(selected_rows(&c.rows[1].1, 1904), (1894..1904).collect::<Vec<_>>());
        assert_eq!(runs(&[1, 2, 3, 7, 8]), vec![(1, 3), (7, 2)]);
        for bad in [
            cfg("rel", "0", "1", "q_a", "1:0-1", None),
            cfg("/d", "78", "1", "q_a", "1:0-1", None),
            cfg("/d", "0", "0", "q_a", "0:0-1", None),
            cfg("/d", "0", "1", "everything", "1:0-1", None),
            cfg("/d", "0", "1", "q_a,q_a", "1:0-1", None),
            cfg("/d", "0", "1,2", "q_a", "1:0-1", None),
            cfg("/d", "0", "1", "q_a", "1:5-5", None),
            cfg("/d", "0", "1", "q_a", "1:5-9+8-10", None),
            cfg("/d", "0", "1", "q_a", "3:0-1", None),
            cfg("/d", "0", "1", "q_a", "1:0-1", Some("0")),
            cfg("/d", "0", "1", "q_a", "1:0-1", Some("1073741825")),
        ] {
            assert!(bad.is_err());
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let base = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("hy4f-index-dump-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn over_the_byte_limit_is_refused() {
        let root = scratch("limit");
        // attn_in on 2 layers over 100 rows: 100 * 3072 * 2 * 2 = 1,228,800 bytes, over 1,000,000.
        let c = cfg(root.join("a").to_str().unwrap(), "0,1", "1", "attn_in", "1:0-100", Some("1000000")).unwrap().unwrap();
        let mut d = Dump::open(c, 0).unwrap();
        assert!(d.begin_epoch(1, &[0; 4096]).unwrap_err().to_string().contains("refused"));
        // Within the bound at the step's begin, a later file over it is refused.
        let c = cfg(root.join("b").to_str().unwrap(), "0", "1", "q_a,index_scores", "1:0-10", Some("50000")).unwrap().unwrap();
        let mut d = Dump::open(c, 0).unwrap();
        assert!(d.begin_epoch(1, &[0; 10]).unwrap());
        d.store(0, Point::QA, &vec![0u8; 10 * 1024 * 2], (0..10).collect(), 1024, None).unwrap();
        let big = vec![0u8; 10 * 1000 * 4];
        assert!(d.store(0, Point::IndexScores, &big, (0..10).collect(), 1000, Some(1000)).unwrap_err().to_string().contains("refused"));
        // An undumped epoch opens nothing.
        assert!(!d.begin_epoch(2, &[0; 10]).unwrap());
    }

    #[test]
    fn a_step_is_picked_by_its_token_ids() {
        let root = scratch("tokens");
        let ids: Vec<u32> = (0..5).collect();
        let h = tokens_sha256(&ids);
        // sha256 of the u32 little-endian ids 0..5 (as numpy's array(ids, "<u4").tobytes()).
        let mut bytes = Vec::new();
        for t in 0u32..5 {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        assert_eq!(h, crate::mtp_head::sha256_hex(&bytes));
        let c = cfg(root.join("t").to_str().unwrap(), "0", &format!("sha:{h}"), "q_a", &format!("sha:{h}:0-2"), None)
            .unwrap()
            .unwrap();
        let mut d = Dump::open(c, 0).unwrap();
        assert!(!d.begin_epoch(7, &[9, 9, 9]).unwrap());
        assert!(d.begin_epoch(8, &ids).unwrap());
        assert_eq!(d.rows(), &[0, 1]);
        assert!(cfg("/d", "0", "sha:ABC", "q_a", "sha:ABC:0-1", None).is_err());
        assert!(cfg("/d", "0", &format!("sha:{h}"), "q_a", "1:0-1", None).is_err());
    }

    #[test]
    fn a_dumped_step_writes_its_files_and_index() {
        let root = scratch("files");
        let c = cfg(root.join("d").to_str().unwrap(), "0,2", "1", "q_a,index_topk", "1:1-3", None).unwrap().unwrap();
        let mut d = Dump::open(c, 3).unwrap();
        assert!(d.selects_layer(0) && !d.selects_layer(1));
        assert!(layer_flag(Some(&d), true, 2) && !layer_flag(Some(&d), false, 2));
        assert!(d.begin_epoch(1, &[0; 2]).unwrap());
        assert_eq!(d.rows(), &[1]);
        d.store(0, Point::QA, &vec![7u8; 2048 * 2], vec![1], 2048, None).unwrap();
        d.store(0, Point::IndexTopk, &vec![1u8; TOPK * 4], vec![1], TOPK, None).unwrap();
        // Layer 2 is a shared layer: no index point there.
        assert!(d.store(2, Point::IndexTopk, &vec![1u8; TOPK * 4], vec![1], TOPK, None).is_err());
        d.record_layout(0, &[0, 0], &[0, 0], &[1, 2], &[1, 2], &[0, 2]).unwrap();
        d.finish_epoch().unwrap();
        let dir = root.join("d/rank-3/epoch-1");
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
        assert_eq!(index["format"], FORMAT);
        assert_eq!(index["files"][0]["path"], "layer-0/q_a.bin");
        assert_eq!(index["files"][0]["shape"], serde_json::json!([1, 2048]));
        assert_eq!(index["files"][1]["dtype"], "i32");
        assert_eq!(index["layouts"][0]["causal_lengths"], serde_json::json!([2]));
        assert_eq!(std::fs::read(dir.join("layer-0/q_a.bin")).unwrap().len(), 4096);
        // A rank directory is never reused.
        let c = cfg(root.join("d").to_str().unwrap(), "0", "1", "q_a", "1:0-1", None).unwrap().unwrap();
        assert!(Dump::open(c, 3).is_err());
    }
}
