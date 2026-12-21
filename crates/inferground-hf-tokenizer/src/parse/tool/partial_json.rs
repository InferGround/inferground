//! Parsing of incomplete JSON, as SGLang's streaming tool-call parsers do it:
//! `partial_json_parser.loads` (promplate/partial-json-parser 0.2.1.1.post7,
//! MIT: `core/myelin.py` `fix_fast` and `core/complete.py`) behind SGLang
//! 0.5.23's `_partial_json_loads`, `_is_complete_json` and
//! `_find_common_prefix` (`python/sglang/srt/function_call/utils.py`,
//! Apache-2.0).
//!
//! The parser completes a JSON prefix (closing open strings and containers,
//! dropping what cannot be completed) and decodes the result. Indices are
//! Python string indices (characters). One deliberate difference: a number
//! made only of sign, dot and exponent characters (`-.`, `-e`), which Python
//! walks with negative indices, is malformed here; JSON never contains one.

use serde_json::Value;

use crate::py::py_strip;

const STR: u16 = 1;
const NUM: u16 = 2;
const ARR: u16 = 4;
const OBJ: u16 = 8;
const NULL: u16 = 16;
const BOOL: u16 = 32;
const NAN: u16 = 64;
const INFINITY: u16 = 128;
const NEG_INFINITY: u16 = 256;
const ALL: u16 = 511;

/// An exception inside `complete.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Raised {
    Index,
    Assert,
    Malformed,
}

/// A completion: `True` (already complete) or the suffix that completes it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Completion {
    Done,
    Tail(String),
}

/// `(length, completion)`, or `None` for Python's `False` (partial).
type Completed = Result<Option<(usize, Completion)>, Raised>;

/// An exception out of `fix_fast`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixError {
    /// `PartialJSON`.
    Partial,
    /// `MalformedJSON`.
    Malformed,
    /// An `AssertionError` of `fix_fast` itself.
    Assert,
    /// `IndexError("pop from empty list")`: more closers than openers.
    PopEmpty,
}

/// How `_partial_json_loads` failed, as its callers tell the cases apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadError {
    /// `MalformedJSON` or `json.JSONDecodeError`: callers may retry elsewhere.
    Malformed,
    /// Any other exception.
    Other,
}

fn is_blank(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn skip_blank(s: &[char], mut i: usize) -> usize {
    while i < s.len() && is_blank(s[i]) {
        i += 1;
    }
    i
}

fn at(s: &[char], i: usize) -> Result<char, Raised> {
    s.get(i).copied().ok_or(Raised::Index)
}

fn starts_with(s: &[char], word: &str) -> bool {
    let mut it = s.iter();
    word.chars().all(|c| it.next() == Some(&c))
}

/// `word.startswith(s)`.
fn prefix_of(s: &[char], word: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    s.len() <= w.len() && w[..s.len()] == *s
}

/// Python's slice bounds for `s[start:end]`.
fn bounds(len: usize, start: isize, end: Option<isize>) -> (usize, usize) {
    let norm = |i: isize| -> usize {
        if i < 0 {
            (len as isize + i).max(0) as usize
        } else {
            (i as usize).min(len)
        }
    };
    (norm(start), end.map_or(len, norm))
}

/// `s.rfind(pat, start, end)`.
fn rfind(s: &[char], pat: &str, start: isize, end: Option<isize>) -> Option<usize> {
    let p: Vec<char> = pat.chars().collect();
    let (a, b) = bounds(s.len(), start, end);
    if b < a || b - a < p.len() {
        return None;
    }
    (a..=b - p.len()).rev().find(|&i| s[i..i + p.len()] == *p)
}

fn slice(s: &[char], start: isize, end: Option<isize>) -> &[char] {
    let (a, b) = bounds(s.len(), start, end);
    if a >= b {
        &[]
    } else {
        &s[a..b]
    }
}

fn contains(s: &[char], c: char) -> bool {
    s.contains(&c)
}

fn string(s: &[char]) -> String {
    s.iter().collect()
}

fn py_strip_chars(s: &[char]) -> Vec<char> {
    py_strip(&string(s)).chars().collect()
}

/// The backslashes right before `index`.
fn backslashes_before(s: &[char], index: usize) -> usize {
    s[..index.min(s.len())].iter().rev().take_while(|&&c| c == '\\').count()
}

fn complete_any(s: &[char], allow: u16, top: bool) -> Completed {
    let i = skip_blank(s, 0);
    let c = at(s, i)?;
    if c == '"' {
        return complete_str(s, allow);
    }
    if c.is_ascii_digit() {
        return complete_num(s, allow, top);
    }
    if c == '[' {
        return complete_arr(s, allow);
    }
    if c == '{' {
        return complete_obj(s, allow);
    }
    for (word, flag) in [("null", NULL), ("true", BOOL), ("false", BOOL), ("Infinity", INFINITY)] {
        if starts_with(s, word) {
            return Ok(Some((word.chars().count(), Completion::Done)));
        }
        if prefix_of(s, word) {
            return Ok((allow & flag != 0).then(|| (0, Completion::Tail(word.into()))));
        }
    }
    if c == '-' {
        if s.len() == 1 {
            return Ok(None);
        } else if s[1] != 'I' {
            return complete_num(s, allow, top);
        }
    }
    for (word, flag) in [("-Infinity", NEG_INFINITY), ("NaN", NAN)] {
        if starts_with(s, word) {
            return Ok(Some((word.chars().count(), Completion::Done)));
        }
        if prefix_of(s, word) {
            return Ok((allow & flag != 0).then(|| (0, Completion::Tail(word.into()))));
        }
    }
    Err(Raised::Malformed)
}

fn complete_str(s: &[char], allow: u16) -> Completed {
    if at(s, 0)? != '"' {
        return Err(Raised::Assert);
    }
    let length = s.len();
    let mut i = 1;
    while let Some(&c) = s.get(i) {
        if c == '\\' {
            if i + 1 == length {
                break;
            }
            i += 2;
            continue;
        }
        if c == '"' {
            return Ok(Some((i + 1, Completion::Done)));
        }
        i += 1;
    }
    if allow & STR == 0 {
        return Ok(None);
    }
    let not_escaped = |index: usize| backslashes_before(s, index).is_multiple_of(2);
    // `\uXXXX`, `\UXXXXXXXX`, `\xXX` cut before an incomplete escape.
    for (esc, back) in [("\\u", 5), ("\\U", 9), ("\\x", 3)] {
        if let Some(e) = rfind(s, esc, (i as isize - back).max(0), Some(i as isize)) {
            if not_escaped(e) {
                return Ok(Some((e, Completion::Tail("\"".into()))));
            }
        }
    }
    Ok(Some((i, Completion::Tail("\"".into()))))
}

fn complete_arr(s: &[char], allow: u16) -> Completed {
    if at(s, 0)? != '[' {
        return Err(Raised::Assert);
    }
    let mut i = 1;
    let mut j = 1;
    let partial = |i: usize| Ok((allow & ARR != 0).then(|| (i, Completion::Tail("]".into()))));
    let body = (|| -> Completed {
        loop {
            j = skip_blank(s, j);
            if at(s, j)? == ']' {
                return Ok(Some((j + 1, Completion::Done)));
            }
            match complete_any(&s[j..], allow, false)? {
                None => return partial(i),
                Some((n, Completion::Done)) => {
                    j += n;
                    i = j;
                }
                Some((n, Completion::Tail(t))) => {
                    return Ok((allow & ARR != 0).then(|| (j + n, Completion::Tail(t + "]"))));
                }
            }
            j = skip_blank(s, j);
            match at(s, j)? {
                ',' => j += 1,
                ']' => return Ok(Some((j + 1, Completion::Done))),
                _ => return Err(Raised::Malformed),
            }
        }
    })();
    match body {
        Err(Raised::Index) => partial(i),
        other => other,
    }
}

fn complete_obj(s: &[char], allow: u16) -> Completed {
    if at(s, 0)? != '{' {
        return Err(Raised::Assert);
    }
    let mut i = 1;
    let mut j = 1;
    let partial = |i: usize| Ok((allow & OBJ != 0).then(|| (i, Completion::Tail("}".into()))));
    let body = (|| -> Completed {
        loop {
            j = skip_blank(s, j);
            if at(s, j)? == '}' {
                return Ok(Some((j + 1, Completion::Done)));
            }
            match complete_str(&s[j..], allow)? {
                Some((n, Completion::Done)) => j += n,
                _ => return partial(i),
            }
            j = skip_blank(s, j);
            if at(s, j)? != ':' {
                return Err(Raised::Malformed);
            }
            j += 1;
            j = skip_blank(s, j);
            match complete_any(&s[j..], allow, false)? {
                None => return partial(i),
                Some((n, Completion::Done)) => {
                    j += n;
                    i = j;
                }
                Some((n, Completion::Tail(t))) => {
                    return Ok((allow & OBJ != 0).then(|| (j + n, Completion::Tail(t + "}"))));
                }
            }
            j = skip_blank(s, j);
            match at(s, j)? {
                ',' => j += 1,
                '}' => return Ok(Some((j + 1, Completion::Done))),
                _ => return Err(Raised::Malformed),
            }
        }
    })();
    match body {
        Err(Raised::Index) => partial(i),
        other => other,
    }
}

fn complete_num(s: &[char], allow: u16, top: bool) -> Completed {
    let number = |c: char| "1234567890.-+eE".contains(c);
    let tail = |c: char| ".-+eE".contains(c);
    let length = s.len();
    let mut i = 1;
    while i < length && number(s[i]) {
        i += 1;
    }
    let mut modified = false;
    while tail(at(s, i - 1)?) {
        modified = true;
        i -= 1;
        if i == 0 {
            return Err(Raised::Index);
        }
    }
    if modified || (i == length && !top) {
        Ok((allow & NUM != 0).then_some((i, Completion::Tail(String::new()))))
    } else {
        Ok(Some((i, Completion::Done)))
    }
}

/// `_fix`: the kept prefix and the completing suffix.
fn fix(s: &[char], allow: u16, top: bool) -> Result<(Vec<char>, String), FixError> {
    let stripped = py_strip_chars(s);
    match complete_any(&stripped, allow, top) {
        Ok(None) => Err(FixError::Partial),
        Ok(Some((index, completion))) => {
            let head = s[..index.min(s.len())].to_vec();
            Ok((head, match completion {
                Completion::Done => String::new(),
                Completion::Tail(t) => t,
            }))
        }
        Err(_) => Err(FixError::Malformed),
    }
}

fn closing(stack: &[(usize, char)]) -> String {
    stack.iter().rev().map(|&(_, c)| if c == '{' { '}' } else { ']' }).collect()
}

fn joined(a: &[char], b: &[char]) -> Vec<char> {
    let mut v = a.to_vec();
    v.extend_from_slice(b);
    v
}

/// `head[1:] + tail[:-1].strip()` is empty.
fn empty_after_open(head: &[char], tail: &str) -> bool {
    let t: Vec<char> = tail.chars().collect();
    head.len() <= 1 && py_strip_chars(slice(&t, 0, Some(-1))).is_empty()
}

/// `fix_fast`: the kept prefix and the completing suffix.
fn fix_fast(s: &[char], allow: u16) -> Result<(Vec<char>, String), FixError> {
    let escaped = |index: usize| backslashes_before(s, index) % 2 == 1;
    let tokens: Vec<(usize, char)> = s.iter().enumerate().filter(|(_, c)| matches!(c, '"' | '[' | ']' | '{' | '}')).map(|(i, &c)| (i, c)).collect();
    if tokens.first().is_none_or(|t| t.1 == '"') {
        return fix(s, allow, true);
    }
    let mut stack: Vec<(usize, char)> = Vec::new();
    let mut in_string = false;
    let mut last_string_start: isize = -1;
    let mut last_string_end: isize = -1;
    for &(i, c) in &tokens {
        if c == '"' {
            if !in_string {
                in_string = true;
                last_string_start = i as isize;
            } else if !escaped(i) {
                in_string = false;
                last_string_end = i as isize;
            }
        } else if !in_string {
            if c == '}' || c == ']' {
                let (_, open) = stack.pop().ok_or(FixError::PopEmpty)?;
                if open != if c == '}' { '{' } else { '[' } {
                    return Err(FixError::Assert);
                }
            } else {
                stack.push((i, c));
            }
        }
    }
    // The loop variable outlives the loop in Python.
    let (mut i, mut c) = *tokens.last().expect("tokens is not empty");
    if stack.is_empty() {
        return Ok((s.to_vec(), String::new()));
    }
    let top = *stack.last().expect("stack is not empty");

    let truncate_before_last_key_start = |container_start: usize, last_string_end: isize, stack: &[(usize, char)]| {
        let mut last_key_start = last_string_end;
        loop {
            match rfind(s, "\"", container_start as isize, Some(last_key_start)) {
                None => return (s[..container_start + 1].to_vec(), closing(stack)),
                Some(k) if escaped(k) => last_key_start = k as isize - 1,
                Some(k) => {
                    return match rfind(s, ",", container_start as isize, Some(k as isize)) {
                        None => (s[..container_start + 1].to_vec(), closing(stack)),
                        Some(comma) => (s[..comma].to_vec(), closing(stack)),
                    };
                }
            }
        }
    };

    if allow & STR == 0 && in_string {
        if top.0 as isize > last_string_end && top.1 == '{' {
            return Ok((s[..top.0 + 1].to_vec(), closing(&stack)));
        }
        let from = (top.0 as isize).max(last_string_end);
        if let Some(comma) = rfind(s, ",", from + 1, Some(last_string_start)) {
            return Ok((s[..comma].to_vec(), closing(&stack)));
        }
        return Ok(truncate_before_last_key_start(top.0, last_string_end, &stack));
    }

    if in_string != (last_string_end < last_string_start) {
        return Err(FixError::Assert);
    }

    let lss = last_string_start.max(0) as usize;
    if in_string {
        if top.1 == '[' {
            let (head, tail) = fix(&s[lss..], allow, false)?;
            return Ok((joined(&s[..lss], &head), tail + &closing(&stack)));
        }
        if top.1 != '{' {
            return Err(FixError::Assert);
        }
        let start = (last_string_end).max(top.0 as isize);
        let between = slice(s, start + 1, Some(last_string_start));
        if contains(between, ',') {
            let comma = rfind(s, ",", start, Some(last_string_start)).ok_or(FixError::Assert)?;
            let (head, tail) = fix(&joined(&[top.1], &s[comma + 1..]), allow, false)?;
            return Ok((joined(&s[..comma], slice(&head, 1, None)), tail + &closing(&stack[..stack.len() - 1])));
        }
        if contains(between, ':') {
            let (head, tail) = fix(&s[lss..], allow, false)?;
            return Ok((joined(&s[..lss], &head), tail + &closing(&stack)));
        }
        return Ok((s[..lss].to_vec(), closing(&stack)));
    }

    let last_comma = rfind(s, ",", last_string_end.max(i as isize) + 1, None);
    if let Some(comma) = last_comma {
        c = top.1;
        if py_strip_chars(&s[comma + 1..]).is_empty() {
            return Ok((s[..comma].to_vec(), closing(&stack)));
        }
        if c != '[' {
            return Err(FixError::Assert);
        }
        let (head, tail) = fix(&joined(&[c], &s[comma + 1..]), allow, false)?;
        let rest = closing(&stack[..stack.len() - 1]);
        if empty_after_open(&head, &tail) {
            return Ok((joined(&s[..comma], slice(&head, 1, None)), tail + &rest));
        }
        return Ok((joined(&s[..comma + 1], slice(&head, 1, None)), tail + &rest));
    }

    if c == ']' || c == '}' {
        if !py_strip_chars(slice(s, i as isize + 1, None)).is_empty() {
            return Err(FixError::Assert);
        }
        return Ok((s.to_vec(), closing(&stack)));
    }
    if c == '[' || c == '{' {
        let (head, tail) = fix(&s[i..], allow, false)?;
        return Ok((joined(&s[..i], &head), tail + &closing(&stack[..stack.len() - 1])));
    }
    if c != '"' {
        return Err(FixError::Assert);
    }
    (i, c) = top;
    if c == '[' {
        return Ok((s.to_vec(), closing(&stack)));
    }
    if c != '{' {
        return Err(FixError::Assert);
    }
    let last_colon = rfind(s, ":", last_string_end, None);
    let last_comma = rfind(s, ",", i as isize + 1, Some(last_string_start));
    let Some(comma) = last_comma else {
        let (head, tail) = fix(&s[i..], allow, false)?;
        return Ok((joined(&s[..i], &head), tail + &closing(&stack[..stack.len() - 1])));
    };
    let rewrap = |rest_stack: &[(usize, char)]| -> Result<(Vec<char>, String), FixError> {
        let (head, tail) = fix(&joined(&['{'], &s[comma + 1..]), allow, false)?;
        if empty_after_open(&head, &tail) {
            return Ok((joined(&s[..comma], slice(&head, 1, None)), tail + &closing(&stack[..stack.len() - 1])));
        }
        Ok((joined(&s[..comma + 1], slice(&head, 1, None)), tail + &closing(rest_stack)))
    };
    match last_colon {
        None => {
            if rfind(s, ":", i.max(comma) as isize + 1, Some(last_string_start)).is_some() {
                return Ok((s.to_vec(), closing(&stack)));
            }
            rewrap(&stack)
        }
        Some(colon) => {
            if colon <= comma {
                return Err(FixError::Assert);
            }
            rewrap(&stack[..stack.len() - 1])
        }
    }
}

/// `text` with each integer `-0` outside strings written `0`, and the
/// character positions of the dropped signs. Python decodes `-0` as the
/// integer 0 (`json.dumps` writes `0`); serde_json keeps a float `-0.0`.
pub(crate) fn python_ints(text: &str) -> (String, Vec<usize>) {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut dropped = Vec::new();
    let mut in_string = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            if c == '\\' && i + 1 < chars.len() {
                out.push(c);
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            in_string = c != '"';
        } else if c == '"' {
            in_string = true;
        } else if c == '-'
            && chars.get(i + 1) == Some(&'0')
            && !chars.get(i + 2).is_some_and(|n| n.is_ascii_digit() || matches!(n, '.' | 'e' | 'E'))
            && !(i > 0 && (chars[i - 1].is_ascii_digit() || matches!(chars[i - 1], '.' | 'e' | 'E')))
        {
            dropped.push(i);
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    (out, dropped)
}

/// Why `json.loads` failed.
enum DecodeError {
    /// A value followed by more than whitespace ("Extra data").
    ExtraData,
    Other,
}

fn json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// `json.loads`.
fn json_loads(text: &str) -> Result<Value, DecodeError> {
    let (text, _) = python_ints(text);
    let text = text.as_str();
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    match values.next() {
        Some(Ok(value)) => {
            if text[values.byte_offset()..].chars().all(json_space) {
                Ok(value)
            } else {
                Err(DecodeError::ExtraData)
            }
        }
        _ => Err(DecodeError::Other),
    }
}

/// `JSONDecoder().raw_decode(text, start)` at character `start`: the value
/// and the character index where it ends.
fn raw_decode(text: &str, start: usize) -> Option<(Value, usize)> {
    let from = text.char_indices().nth(start).map_or(text.len(), |(b, _)| b);
    if text[from..].starts_with(json_space) {
        return None;
    }
    let (rest, dropped) = python_ints(&text[from..]);
    let mut values = serde_json::Deserializer::from_str(&rest).into_iter::<Value>();
    let value = values.next()?.ok()?;
    // Map the end back over the signs `python_ints` dropped.
    let mut end = rest[..values.byte_offset()].chars().count();
    for d in dropped {
        if d <= end {
            end += 1;
        }
    }
    Some((value, start + end))
}

/// `_partial_json_loads(text, flags)` with `Allow.ALL` (`allow_partial_strings`)
/// or `Allow.ALL & ~Allow.STR`: the value and the characters it took.
pub(crate) fn partial_json_loads(text: &str, allow_partial_strings: bool) -> Result<(Value, usize), LoadError> {
    let allow = if allow_partial_strings { ALL } else { ALL & !STR };
    let chars: Vec<char> = text.chars().collect();
    let extra = || {
        let start = text.chars().take_while(|&c| json_space(c)).count();
        raw_decode(text, start).ok_or(LoadError::Malformed)
    };
    match fix_fast(&chars, allow) {
        Ok((head, tail)) => {
            let completed: String = head.iter().collect::<String>() + &tail;
            match json_loads(&completed) {
                Ok(value) => Ok((value, chars.len())),
                Err(DecodeError::ExtraData) => extra(),
                Err(DecodeError::Other) => Err(LoadError::Malformed),
            }
        }
        Err(FixError::PopEmpty) => extra(),
        Err(FixError::Malformed | FixError::Assert) => Err(LoadError::Malformed),
        Err(FixError::Partial) => Err(LoadError::Other),
    }
}

/// `_is_complete_json`.
pub(crate) fn is_complete_json(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok()
}

/// `_find_common_prefix`.
pub(crate) fn common_prefix(a: &str, b: &str) -> String {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).map(|(x, _)| x).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn loads(text: &str, strings: bool) -> Option<(Value, usize)> {
        partial_json_loads(text, strings).ok()
    }

    #[test]
    fn completes_partial_objects() {
        assert_eq!(loads(r#"{"name": "f", "parameters": {"city": "Ber"#, true), Some((json!({"name": "f", "parameters": {"city": "Ber"}}), 41)));
        assert_eq!(loads(r#"{"name": "get_w"#, false), Some((json!({}), 15)));
        assert_eq!(loads(r#"{"name": "f", "parameters": {"n": 12"#, true).map(|v| v.0), Some(json!({"name": "f", "parameters": {"n": 12}})));
        assert_eq!(loads(r#"{"name": "f"}, {"name"#, true), Some((json!({"name": "f"}), 13)));
        assert_eq!(loads(r#"{"name": "f"}]"#, true), Some((json!({"name": "f"}), 13)));
    }

    /// Every prefix of a few texts against SGLang 0.5.23's
    /// `_partial_json_loads` (`tests/parity/gen_parsers_json_array.py`).
    #[test]
    fn prefixes_match_sglang() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures/parsers_json_array.json");
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let entries = fx["partial_json"].as_array().unwrap();
        assert!(entries.len() > 200);
        let mut failures = Vec::new();
        for e in entries {
            let text = e["text"].as_str().unwrap();
            let got = match partial_json_loads(text, e["strings"].as_bool().unwrap()) {
                Ok((value, end)) => json!({"value": value, "end": end}),
                Err(LoadError::Malformed) => json!({"error": "malformed"}),
                Err(LoadError::Other) => json!({"error": "other"}),
            };
            let want = match e.get("error") {
                Some(error) => json!({"error": error}),
                None => json!({"value": e["value"], "end": e["end"]}),
            };
            if got != want {
                failures.push(format!("{text:?} strings={}: got {got} want {want}", e["strings"]));
            }
        }
        assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures[..failures.len().min(20)].join("\n"));
    }

    #[test]
    fn helpers() {
        assert_eq!(python_ints(r#"[-0, -0.5, "-0", 1e-0, -01, -0e1]"#).0, r#"[0, -0.5, "-0", 1e-0, -01, -0e1]"#);
        assert_eq!(raw_decode("[-0, -0] x", 0), Some((json!([0, 0]), 8)));
        assert!(is_complete_json(" {\"a\": 1} "));
        assert!(!is_complete_json("{\"a\": 1"));
        assert_eq!(common_prefix("{\"a\": \"xy\"}", "{\"a\": \"xyz\"}"), "{\"a\": \"xy");
    }
}
