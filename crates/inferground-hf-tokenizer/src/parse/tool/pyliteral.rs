//! The Python value conversions SGLang's GLM-4.7 detector applies to argument
//! text: `int()`, `float()`, `json.loads` and a JSON-representable subset of
//! `ast.literal_eval` (strings, numbers, `True`/`False`/`None`, lists, tuples
//! and dicts).
//!
//! Values Python keeps but JSON cannot hold here (integers beyond 64 bits,
//! non-finite floats, bytes, sets, complex numbers) are reported as failures,
//! so the caller falls through to its next strategy; SGLang would keep them.

use serde_json::{Map, Number, Value};

/// Python's `str.isspace` (Unicode whitespace plus U+001C..U+001F).
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Digits with single underscores between them, as Python number literals
/// and `int()` / `float()` accept them.
fn strip_underscores(text: &str) -> Option<String> {
    if text.starts_with('_') || text.ends_with('_') || text.contains("__") {
        return None;
    }
    Some(text.replace('_', ""))
}

fn int_value(digits: &str, negative: bool, radix: u32) -> Option<Value> {
    let magnitude = u64::from_str_radix(digits, radix).ok()?;
    if negative {
        if magnitude <= i64::MAX as u64 + 1 {
            return Some(Value::Number(Number::from((magnitude as i128).wrapping_neg() as i64)));
        }
        return None;
    }
    Some(Value::Number(Number::from(magnitude)))
}

/// Python's `int(text)` for base 10.
pub(crate) fn py_int(text: &str) -> Option<Value> {
    let text = text.trim_matches(py_space);
    let (negative, body) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit() || b == b'_') {
        return None;
    }
    int_value(&strip_underscores(body)?, negative, 10)
}

/// Python's `float(text)`, for finite results.
pub(crate) fn py_float(text: &str) -> Option<Value> {
    let text = text.trim_matches(py_space);
    let lower = text.to_ascii_lowercase();
    let body = lower.trim_start_matches(['+', '-']);
    if matches!(body, "inf" | "infinity" | "nan") {
        return None;
    }
    if !text
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        return None;
    }
    let cleaned = if text.contains('_') {
        // Underscores only between digits.
        let bytes = text.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'_' {
                let ok = i > 0
                    && i + 1 < bytes.len()
                    && bytes[i - 1].is_ascii_digit()
                    && bytes[i + 1].is_ascii_digit();
                if !ok {
                    return None;
                }
            }
        }
        text.replace('_', "")
    } else {
        text.to_owned()
    };
    let value: f64 = cleaned.parse().ok()?;
    Number::from_f64(value).map(Value::Number)
}

/// `json.loads(text)`.
pub(crate) fn json_loads(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok()
}

/// `ast.literal_eval(text)` for the JSON-representable literals.
pub(crate) fn literal_eval(text: &str) -> Option<Value> {
    let text = text.trim_start_matches([' ', '\t']);
    let mut parser = LiteralParser {
        chars: text.chars().collect(),
        pos: 0,
        depth: 0,
    };
    let value = parser.top()?;
    parser.skip_trivia(true);
    (parser.pos == parser.chars.len()).then_some(value)
}

struct LiteralParser {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
}

const MAX_DEPTH: usize = 200;

impl LiteralParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    /// Spaces, tabs, comments, and inside brackets also newlines.
    fn skip_trivia(&mut self, newlines: bool) {
        while let Some(c) = self.peek() {
            match c {
                ' ' | '\t' | '\x0c' => self.pos += 1,
                '\n' | '\r' if newlines => self.pos += 1,
                '\\' if self.chars.get(self.pos + 1) == Some(&'\n') => self.pos += 2,
                '#' => {
                    while self.peek().is_some_and(|c| c != '\n') {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    /// An expression, where a top-level comma makes a tuple.
    fn top(&mut self) -> Option<Value> {
        self.skip_trivia(false);
        let first = self.value(false)?;
        self.skip_trivia(false);
        if self.peek() != Some(',') {
            // A trailing newline ends the expression.
            self.skip_trivia(true);
            return Some(first);
        }
        let mut items = vec![first];
        while self.peek() == Some(',') {
            self.pos += 1;
            self.skip_trivia(false);
            if matches!(self.peek(), None | Some('\n') | Some('\r')) {
                break;
            }
            items.push(self.value(false)?);
            self.skip_trivia(false);
        }
        self.skip_trivia(true);
        Some(Value::Array(items))
    }

    fn value(&mut self, in_brackets: bool) -> Option<Value> {
        self.skip_trivia(in_brackets);
        match self.peek()? {
            '[' => self.sequence(']'),
            '(' => self.sequence(')'),
            '{' => self.dict(),
            '"' | '\'' => self.strings(in_brackets),
            'r' | 'R' | 'u' | 'U' if matches!(self.chars.get(self.pos + 1), Some('"' | '\'')) => {
                self.strings(in_brackets)
            }
            '+' | '-' => {
                let negative = self.peek() == Some('-');
                self.pos += 1;
                self.skip_trivia(in_brackets);
                let value = self.value(in_brackets)?;
                match value {
                    Value::Number(n) if negative => {
                        if let Some(i) = n.as_i64() {
                            Some(Value::Number(Number::from(i.checked_neg()?)))
                        } else if let Some(u) = n.as_u64() {
                            int_value(&u.to_string(), true, 10)
                        } else {
                            Number::from_f64(-n.as_f64()?).map(Value::Number)
                        }
                    }
                    Value::Number(n) => Some(Value::Number(n)),
                    // `-True` is -1 in Python; JSON has no such value here.
                    _ => None,
                }
            }
            c if c.is_ascii_digit() || c == '.' => self.number(),
            c if c.is_alphabetic() || c == '_' => {
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
                    self.pos += 1;
                }
                let word: String = self.chars[start..self.pos].iter().collect();
                match word.as_str() {
                    "True" => Some(Value::Bool(true)),
                    "False" => Some(Value::Bool(false)),
                    "None" => Some(Value::Null),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn enter(&mut self) -> Option<()> {
        self.depth += 1;
        (self.depth <= MAX_DEPTH).then_some(())
    }

    fn sequence(&mut self, close: char) -> Option<Value> {
        self.enter()?;
        self.pos += 1;
        let mut items = Vec::new();
        let mut trailing_comma = false;
        loop {
            self.skip_trivia(true);
            if self.peek() == Some(close) {
                self.pos += 1;
                break;
            }
            items.push(self.value(true)?);
            self.skip_trivia(true);
            match self.peek()? {
                ',' => {
                    self.pos += 1;
                    trailing_comma = true;
                }
                c if c == close => {
                    self.pos += 1;
                    trailing_comma = false;
                    break;
                }
                _ => return None,
            }
        }
        self.depth -= 1;
        // `(x)` is x itself, `(x,)` a tuple.
        if close == ')' && items.len() == 1 && !trailing_comma {
            return items.pop();
        }
        Some(Value::Array(items))
    }

    fn dict(&mut self) -> Option<Value> {
        self.enter()?;
        self.pos += 1;
        let mut fields = Map::new();
        loop {
            self.skip_trivia(true);
            if self.peek() == Some('}') {
                self.pos += 1;
                break;
            }
            let key = self.value(true)?;
            self.skip_trivia(true);
            if self.peek()? != ':' {
                // A set literal, which JSON cannot hold.
                return None;
            }
            self.pos += 1;
            let value = self.value(true)?;
            // `json.dumps` turns scalar keys into strings.
            let key = match key {
                Value::String(s) => s,
                Value::Bool(b) => if b { "true" } else { "false" }.to_owned(),
                Value::Null => "null".to_owned(),
                Value::Number(n) => match n.as_f64() {
                    Some(f) if n.is_f64() => crate::py::python_float(f),
                    _ => n.to_string(),
                },
                _ => return None,
            };
            fields.insert(key, value);
            self.skip_trivia(true);
            match self.peek()? {
                ',' => self.pos += 1,
                '}' => {
                    self.pos += 1;
                    break;
                }
                _ => return None,
            }
        }
        self.depth -= 1;
        Some(Value::Object(fields))
    }

    fn number(&mut self) -> Option<Value> {
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            let c = self.peek().expect("peeked");
            self.pos += 1;
            if matches!(c, 'e' | 'E') && matches!(self.peek(), Some('+' | '-')) {
                self.pos += 1;
            }
        }
        let literal: String = self.chars[start..self.pos].iter().collect();
        let lower = literal.to_ascii_lowercase();
        for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
            if let Some(digits) = lower.strip_prefix(prefix) {
                let digits = digits.strip_prefix('_').unwrap_or(digits);
                return int_value(&strip_underscores(digits)?, false, radix);
            }
        }
        if lower.ends_with('j') || lower.ends_with('l') {
            return None;
        }
        if lower.contains(['.', 'e']) {
            return py_float(&literal);
        }
        let digits = strip_underscores(&literal)?;
        // Python rejects leading zeros in non-zero decimal integers.
        if digits.len() > 1 && digits.starts_with('0') && digits.bytes().any(|b| b != b'0') {
            return None;
        }
        int_value(&digits, false, 10)
    }

    /// One or more adjacent string literals, concatenated.
    fn strings(&mut self, in_brackets: bool) -> Option<Value> {
        let mut out = String::new();
        let mut any = false;
        loop {
            self.skip_trivia(in_brackets);
            let mut raw = false;
            match self.peek() {
                Some('r' | 'R') if matches!(self.chars.get(self.pos + 1), Some('"' | '\'')) => {
                    raw = true;
                    self.pos += 1;
                }
                Some('u' | 'U') if matches!(self.chars.get(self.pos + 1), Some('"' | '\'')) => {
                    self.pos += 1;
                }
                Some('"' | '\'') => {}
                _ => break,
            }
            out.push_str(&self.string(raw)?);
            any = true;
        }
        any.then_some(Value::String(out))
    }

    fn string(&mut self, raw: bool) -> Option<String> {
        let quote = self.peek()?;
        let triple = self.chars.get(self.pos + 1) == Some(&quote)
            && self.chars.get(self.pos + 2) == Some(&quote);
        self.pos += if triple { 3 } else { 1 };
        let mut out = String::new();
        loop {
            let c = self.peek()?;
            if c == quote {
                if !triple {
                    self.pos += 1;
                    return Some(out);
                }
                if self.chars.get(self.pos + 1) == Some(&quote)
                    && self.chars.get(self.pos + 2) == Some(&quote)
                {
                    self.pos += 3;
                    return Some(out);
                }
            }
            if (c == '\n' || c == '\r') && !triple {
                return None;
            }
            self.pos += 1;
            if c != '\\' {
                out.push(c);
                continue;
            }
            let next = self.peek()?;
            self.pos += 1;
            if raw {
                out.push('\\');
                out.push(next);
                continue;
            }
            match next {
                '\n' => {}
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                'a' => out.push('\u{7}'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'v' => out.push('\u{b}'),
                'x' => out.push(self.hex(2)?),
                'u' => out.push(self.hex(4)?),
                'U' => out.push(self.hex(8)?),
                '0'..='7' => {
                    let mut code = next.to_digit(8)?;
                    for _ in 0..2 {
                        match self.peek().and_then(|c| c.to_digit(8)) {
                            Some(d) => {
                                code = code * 8 + d;
                                self.pos += 1;
                            }
                            None => break,
                        }
                    }
                    out.push(char::from_u32(code)?);
                }
                // `\N{...}` needs the Unicode name table; unknown escapes stay.
                'N' => return None,
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        }
    }

    fn hex(&mut self, n: usize) -> Option<char> {
        let digits: String = self.chars.get(self.pos..self.pos + n)?.iter().collect();
        if !digits.chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        self.pos += n;
        char::from_u32(u32::from_str_radix(&digits, 16).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn literal_eval_subset() {
        assert_eq!(literal_eval("True"), Some(json!(true)));
        assert_eq!(literal_eval("'a\\nb'"), Some(json!("a\nb")));
        assert_eq!(literal_eval("[1, 'x', None, (2,)]"), Some(json!([1, "x", null, [2]])));
        assert_eq!(literal_eval("{'k': -1.5}"), Some(json!({"k": -1.5})));
        assert_eq!(literal_eval("1, 2"), Some(json!([1, 2])));
        assert_eq!(literal_eval("{1, 2}"), None);
        assert_eq!(literal_eval("foo"), None);
        assert_eq!(literal_eval("0x1F"), Some(json!(31)));
    }

    #[test]
    fn int_and_float() {
        assert_eq!(py_int(" +1_000 "), Some(json!(1000)));
        assert_eq!(py_int("1.5"), None);
        assert_eq!(py_float("1e3"), Some(json!(1000.0)));
        assert_eq!(py_float("inf"), None);
    }
}
