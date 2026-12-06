//! Per-position digests of a prefill's intermediate rows, to find
//! the first operator where a padded prompt tail and an unpadded one part ways.
//!
//! Diagnostic recipes only. Off unless `IG_PRO_PADDING_DUMP` names an existing
//! absolute directory; then every worker writes `rank-<rank>-<pid>.jsonl` there (and
//! `.bin` for raw rows). Rows are keyed by token position, not by row in the step, so
//! one prompt chunked two ways (a padded 128-row tail, or 64 + 8 + ... + 1 rows) lines
//! up row for row. `IG_PRO_PADDING_DUMP_POSITIONS` ("a..b,c..d") picks the positions;
//! `IG_PRO_PADDING_DUMP_RAW` ("p,q,...") keeps the raw bytes of a few of them in
//! layers 0-2. Every record is one line:
//! `{"o":request ordinal,"s":step ordinal,"l":layer,"g":stage,"p":position,"h":sha256/16,
//!   "n":bytes,"t":span tokens,"r":span real rows[,"raw":[offset,bytes]]}`
//! (compressor stages key "p" by their logical compressed row and add "k":"c").
use super::{DeviceBuf, Result};
use crate::pro_schedule::{SequenceSpan, StepId};
use ring::digest::{digest, SHA256};
use std::{
    cell::RefCell,
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    ops::Range,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) const ENV: &str = "IG_PRO_PADDING_DUMP";
const POSITIONS_ENV: &str = "IG_PRO_PADDING_DUMP_POSITIONS";
const RAW_ENV: &str = "IG_PRO_PADDING_DUMP_RAW";
const RAW_LAYERS: usize = 3;
static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static DUMP: RefCell<Option<Dump>> = const { RefCell::new(None) };
}

struct Dump {
    lines: BufWriter<File>,
    raw: BufWriter<File>,
    raw_bytes: u64,
    positions: Vec<Range<usize>>,
    raw_positions: Vec<usize>,
}

/// Where the dump goes when the diagnostic is on (`None`: off, the default).
pub(super) fn requested() -> Result<Option<PathBuf>> {
    match std::env::var_os(ENV) {
        None => Ok(None),
        Some(value) => {
            let root = PathBuf::from(value);
            if !root.is_absolute() || !root.is_dir() {
                return Err("IG_PRO_PADDING_DUMP must name an existing absolute directory".into());
            }
            Ok(Some(root))
        }
    }
}

fn parse_ranges(text: &str) -> Result<Vec<Range<usize>>> {
    text.split(',').filter(|part| !part.trim().is_empty()).map(|part| {
        let (start, end) = part.trim().split_once("..").ok_or("padding dump range needs a..b")?;
        let range = start.parse::<usize>()?..end.parse::<usize>()?;
        if range.is_empty() {
            return Err("padding dump range is empty".into());
        }
        Ok(range)
    }).collect()
}

fn parse_list(text: &str) -> Result<Vec<usize>> {
    text.split(',').filter(|part| !part.trim().is_empty()).map(|part| Ok(part.trim().parse()?)).collect()
}

pub(super) fn open(root: &std::path::Path, rank: usize) -> Result<()> {
    let positions = parse_ranges(&std::env::var(POSITIONS_ENV).unwrap_or_else(|_| "0..1048576".into()))?;
    let raw_positions = parse_list(&std::env::var(RAW_ENV).unwrap_or_default())?;
    let dump = create(root, rank, positions, raw_positions)?;
    DUMP.with_borrow_mut(|slot| *slot = Some(dump));
    ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

fn create(root: &std::path::Path, rank: usize, positions: Vec<Range<usize>>, raw_positions: Vec<usize>) -> Result<Dump> {
    let stem = format!("rank-{rank}-{}", std::process::id());
    let open = |suffix: &str| OpenOptions::new().write(true).create_new(true).open(root.join(format!("{stem}.{suffix}")));
    Ok(Dump {
        lines: BufWriter::new(open("jsonl")?),
        raw: BufWriter::new(open("bin")?),
        raw_bytes: 0,
        positions,
        raw_positions,
    })
}

pub(super) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Rows of `source` (`row_bytes` each) named by `keys` as (row, key): one record per
/// row whose key passes the position filter (compressor rows always pass).
#[allow(clippy::too_many_arguments)]
fn rows(
    dump: &mut Dump, id: StepId, layer: usize, stage: &str, span: &SequenceSpan,
    source: &DeviceBuf, row_bytes: usize, keys: impl Iterator<Item = (usize, usize)>, compressed: bool,
) -> Result<()> {
    let keys = selected(dump, keys, compressed);
    let Some(last) = keys.iter().map(|&(row, _)| row).max() else {
        return Ok(());
    };
    let bytes = (last + 1) * row_bytes;
    if bytes > source.bytes() {
        return Err(format!("padding dump stage {stage} reads past its buffer").into());
    }
    let mut host = vec![0u8; bytes];
    source.read(0, &mut host)?;
    record(dump, id, layer, stage, span, &host, row_bytes, &keys, compressed)
}

fn selected(dump: &Dump, keys: impl Iterator<Item = (usize, usize)>, compressed: bool) -> Vec<(usize, usize)> {
    keys.filter(|&(_, key)| compressed || dump.positions.iter().any(|range| range.contains(&key))).collect()
}

#[allow(clippy::too_many_arguments)]
fn record(
    dump: &mut Dump, id: StepId, layer: usize, stage: &str, span: &SequenceSpan,
    host: &[u8], row_bytes: usize, keys: &[(usize, usize)], compressed: bool,
) -> Result<()> {
    for &(row, key) in keys {
        let data = &host[row * row_bytes..(row + 1) * row_bytes];
        let sha: String = digest(&SHA256, data).as_ref()[..16].iter().map(|b| format!("{b:02x}")).collect();
        let mut line = format!(
            "{{\"o\":{},\"s\":{},\"l\":{layer},\"g\":\"{stage}\",\"p\":{key},\"h\":\"{sha}\",\"n\":{row_bytes},\"t\":{},\"r\":{}",
            span.request.ordinal, id.ordinal, span.tokens.len(), span.positions.len(),
        );
        if compressed {
            line.push_str(",\"k\":\"c\"");
        } else if layer < RAW_LAYERS && dump.raw_positions.contains(&key) {
            dump.raw.write_all(data)?;
            line.push_str(&format!(",\"raw\":[{},{row_bytes}]", dump.raw_bytes));
            dump.raw_bytes += row_bytes as u64;
        }
        line.push_str("}\n");
        dump.lines.write_all(line.as_bytes())?;
    }
    Ok(())
}

/// Record the real rows of every prefill span's activation (row `r` is position
/// `positions.start + r`; padding rows past them are skipped).
pub(super) fn spans(
    id: StepId, layer: usize, stage: &str, spans: &[SequenceSpan], values: &[&DeviceBuf], row_bytes: usize,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    DUMP.with_borrow_mut(|dump| {
        let Some(dump) = dump.as_mut() else { return Ok(()) };
        for (span, value) in spans.iter().zip(values) {
            let start = span.positions.start;
            rows(dump, id, layer, stage, span, value, row_bytes,
                (0..span.positions.len()).map(|row| (row, start + row)), false)?;
        }
        Ok(())
    })
}

/// Record one span's rows of a stage whose rows follow its real positions.
pub(super) fn span_rows(
    id: StepId, layer: usize, stage: &str, span: &SequenceSpan, value: &DeviceBuf, rows_count: usize, row_bytes: usize,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    DUMP.with_borrow_mut(|dump| {
        let Some(dump) = dump.as_mut() else { return Ok(()) };
        let start = span.positions.start;
        rows(dump, id, layer, stage, span, value, row_bytes, (0..rows_count).map(|row| (row, start + row)), false)
    })
}

/// Record compressor output rows, keyed by their logical compressed row, for spans
/// that overlap the selected positions.
#[allow(clippy::too_many_arguments)]
pub(super) fn compressed_rows(
    id: StepId, layer: usize, stage: &str, span: &SequenceSpan, first: usize, value: &DeviceBuf,
    rows_count: usize, row_bytes: usize,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    DUMP.with_borrow_mut(|dump| {
        let Some(dump) = dump.as_mut() else { return Ok(()) };
        if !dump.positions.iter().any(|r| r.start < span.positions.end && span.positions.start < r.end) {
            return Ok(());
        }
        rows(dump, id, layer, stage, span, value, row_bytes, (0..rows_count).map(|row| (row, first + row)), true)
    })
}

/// End of a forward: make the step's records durable.
pub(super) fn flush() -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    DUMP.with_borrow_mut(|dump| {
        if let Some(dump) = dump.as_mut() {
            dump.lines.flush()?;
            dump.raw.flush()?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_the_environment_variable() {
        // The diagnostic is off unless a recipe sets IG_PRO_PADDING_DUMP: no file is
        // opened and every hook returns at once.
        if std::env::var_os(ENV).is_none() {
            assert!(requested().unwrap().is_none());
        }
        assert!(!enabled());
        let id = StepId { epoch: 1, ordinal: 1 };
        spans(id, 0, "layer_in", &[], &[], 1).unwrap();
        flush().unwrap();
        assert!(DUMP.with_borrow(|dump| dump.is_none()));
    }

    #[test]
    fn records_real_rows_by_position_and_skips_padding() {
        use crate::pro_schedule::{RequestId, SlotId};
        let root = std::env::temp_dir().join(format!("ig-padding-dump-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut dump = create(&root, 3, vec![5..9], vec![6]).unwrap();
        // A padded span: 3 real rows (positions 4..7) in 8 token rows of 4 bytes.
        let span = SequenceSpan {
            request: RequestId { epoch: 1, ordinal: 42 }, slot: SlotId { owner: 3, index: 0, generation: 1 },
            tokens: 0..8, positions: 4..7, sample: true,
        };
        let host: Vec<u8> = (0..32).collect();
        let id = StepId { epoch: 1, ordinal: 9 };
        let keys = selected(&dump, (0..span.positions.len()).map(|row| (row, span.positions.start + row)), false);
        // Position 4 is outside 5..9 and rows 3..8 are padding: rows 1 and 2 remain.
        assert_eq!(keys, vec![(1, 5), (2, 6)]);
        record(&mut dump, id, 0, "layer_in", &span, &host, 4, &keys, false).unwrap();
        let compressed = selected(&dump, [(0, 1usize), (1, 2)].into_iter(), true);
        record(&mut dump, id, 0, "compressed", &span, &host, 4, &compressed, true).unwrap();
        dump.lines.flush().unwrap();
        dump.raw.flush().unwrap();
        let stem = root.join(format!("rank-3-{}", std::process::id()));
        let text = std::fs::read_to_string(stem.with_extension("jsonl")).unwrap();
        let lines: Vec<serde_json::Value> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(lines.len(), 4);
        let sha = |row: usize| -> String {
            digest(&SHA256, &host[row * 4..row * 4 + 4]).as_ref()[..16].iter().map(|b| format!("{b:02x}")).collect()
        };
        assert_eq!((lines[0]["p"].as_u64(), lines[0]["h"].as_str()), (Some(5), Some(sha(1).as_str())));
        assert!(lines[0].get("raw").is_none());
        assert_eq!((lines[1]["p"].as_u64(), lines[1]["raw"].clone()), (Some(6), serde_json::json!([0, 4])));
        assert_eq!((lines[1]["o"].as_u64(), lines[1]["s"].as_u64(), lines[1]["t"].as_u64(), lines[1]["r"].as_u64()),
                   (Some(42), Some(9), Some(8), Some(3)));
        assert_eq!((lines[2]["k"].as_str(), lines[2]["p"].as_u64()), (Some("c"), Some(1)));
        assert_eq!(std::fs::read(stem.with_extension("bin")).unwrap(), host[8..12].to_vec());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn ranges_and_lists_parse() {
        assert_eq!(parse_ranges("128..200, 1280..1500").unwrap(), vec![128..200, 1280..1500]);
        assert!(parse_ranges("5..5").is_err());
        assert!(parse_ranges("12").is_err());
        assert_eq!(parse_list("1407,1499").unwrap(), vec![1407, 1499]);
        assert!(parse_list("").unwrap().is_empty());
    }
}
