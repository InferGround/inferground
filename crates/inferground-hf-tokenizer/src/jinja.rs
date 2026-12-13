//! A minijinja environment that renders HF chat templates as `transformers`'
//! `render_jinja_template` does: `trim_blocks`, `lstrip_blocks`, loop
//! controls, Python string methods, the `tojson` filter `transformers`
//! registers, `raise_exception`, `strftime_now`, and Python's printing of
//! floats, booleans and `None`.
//!
//! The filter and formatter set follows ai-dynamo/frontend-crates
//! `dynamo-renderer` 7.1.1 `src/template/{formatters,tokcfg}.rs` (Apache-2.0).

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Output, State, Value};

use crate::py::{python_float, write_python_str};

/// Name the template is registered under.
pub const TEMPLATE_NAME: &str = "chat";

/// A compiled chat template.
pub struct JinjaTemplate {
    env: Environment<'static>,
}

impl std::fmt::Debug for JinjaTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JinjaTemplate")
    }
}

impl JinjaTemplate {
    pub fn new(source: &str) -> Result<Self, Error> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_formatter(python_formatter);
        env.add_filter("tojson", tojson);
        env.add_filter("string", python_string);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_test("iterable", python_iterable);
        env.add_template_owned(TEMPLATE_NAME, source.to_owned())?;
        Ok(Self { env })
    }

    /// Render with a context built from serializable values.
    pub fn render(&self, context: Value) -> Result<String, Error> {
        self.env.get_template(TEMPLATE_NAME)?.render(context)
    }
}

/// Jinja2's `iterable` test (`iter(value)` succeeds): unlike minijinja's,
/// false for `None`, which templates check before taking a length.
fn python_iterable(value: &Value) -> bool {
    value.kind() != ValueKind::None && value.try_iter().is_ok()
}

/// Python's `str()` of a value as Jinja prints it: floats as `repr`, booleans
/// as `True`/`False`, none as `None`.
fn python_display(value: &Value) -> Option<String> {
    match value.kind() {
        ValueKind::Bool => Some(if value.is_true() { "True" } else { "False" }.into()),
        ValueKind::None => Some("None".into()),
        ValueKind::Number if !value.is_integer() => {
            f64::try_from(value.clone()).ok().map(python_float)
        }
        _ => None,
    }
}

fn python_formatter(out: &mut Output, state: &State, value: &Value) -> Result<(), Error> {
    match python_display(value) {
        Some(text) => out.write_str(&text).map_err(Error::from),
        None => minijinja::escape_formatter(out, state, value),
    }
}

fn python_string(state: &State, value: &Value) -> Result<Value, Error> {
    match python_display(value) {
        Some(text) => Ok(Value::from(text)),
        None => minijinja::filters::string(state, value),
    }
}

fn raise_exception(message: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// `strftime_now(format)`: the local time with a C `strftime` format. Only the
/// common conversions are supported; templates use it for a date line.
fn strftime_now(format: String) -> Result<String, Error> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?
        .as_secs() as i64;
    Ok(strftime_utc(&format, now))
}

/// A UTC `strftime` over Unix seconds, for `%Y %m %d %H %M %S %B %b %A %a %j %%`.
fn strftime_utc(format: &str, secs: i64) -> String {
    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ];
    const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let cumulative = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let yday = cumulative[(month - 1) as usize] + day + i64::from(leap && month > 2);
    let weekday = (days + 3).rem_euclid(7) as usize;
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('H') => out.push_str(&format!("{:02}", rem / 3600)),
            Some('M') => out.push_str(&format!("{:02}", rem / 60 % 60)),
            Some('S') => out.push_str(&format!("{:02}", rem % 60)),
            Some('B') => out.push_str(MONTHS[(month - 1) as usize]),
            Some('b') => out.push_str(&MONTHS[(month - 1) as usize][..3]),
            Some('A') => out.push_str(DAYS[weekday]),
            Some('a') => out.push_str(&DAYS[weekday][..3]),
            Some('j') => out.push_str(&format!("{yday:03}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// `transformers`' `tojson(x, ensure_ascii=False, indent=None,
/// separators=None, sort_keys=False)`, which is `json.dumps` with those
/// arguments.
fn tojson(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<Value> = kwargs.get("indent")?;
    let separators: Option<Value> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let json: serde_json::Value = serde_json::to_value(&value).map_err(|e| {
        Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(e)
    })?;
    let indent = match indent {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) if v.kind() == ValueKind::String => Some(v.as_str().unwrap_or("").to_owned()),
        Some(v) => Some(" ".repeat(i64::try_from(v).unwrap_or(0).max(0) as usize)),
    };
    let (item_sep, key_sep) = match separators {
        Some(seps) if !seps.is_none() => {
            let item = seps.get_item(&Value::from(0))?;
            let key = seps.get_item(&Value::from(1))?;
            (
                item.as_str().unwrap_or(",").to_owned(),
                key.as_str().unwrap_or(":").to_owned(),
            )
        }
        _ if indent.is_some() => (",".to_owned(), ": ".to_owned()),
        _ => (", ".to_owned(), ": ".to_owned()),
    };
    let mut out = String::new();
    let options = DumpOptions {
        ascii: ensure_ascii.unwrap_or(false),
        indent: indent.as_deref(),
        item_sep: &item_sep,
        key_sep: &key_sep,
        sort_keys: sort_keys.unwrap_or(false),
    };
    dump(&json, &options, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

struct DumpOptions<'a> {
    ascii: bool,
    indent: Option<&'a str>,
    item_sep: &'a str,
    key_sep: &'a str,
    sort_keys: bool,
}

/// `json.dumps` with Python's float repr, separators, indent and key order.
fn dump(value: &serde_json::Value, options: &DumpOptions<'_>, level: usize, out: &mut String) {
    use serde_json::Value as J;
    let newline = |out: &mut String, level: usize| {
        if let Some(indent) = options.indent {
            out.push('\n');
            for _ in 0..level {
                out.push_str(indent);
            }
        }
    };
    match value {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => out.push_str(&python_float(f)),
            _ => out.push_str(&n.to_string()),
        },
        J::String(s) => write_python_str(s, options.ascii, out),
        J::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(options.item_sep);
                }
                newline(out, level + 1);
                dump(item, options, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        J::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            if options.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(options.item_sep);
                }
                newline(out, level + 1);
                write_python_str(key, options.ascii, out);
                out.push_str(options.key_sep);
                dump(item, options, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tojson_matches_python() {
        let t = JinjaTemplate::new(
            "{{ x | tojson }}|{{ x | tojson(ensure_ascii=True) }}|{{ 1.0 }}|{{ none }}|{{ true }}",
        )
        .unwrap();
        let out = t
            .render(minijinja::context! { x => serde_json::json!({"b": 1, "a": [1.5, "é"]}) })
            .unwrap();
        assert_eq!(
            out,
            "{\"b\": 1, \"a\": [1.5, \"é\"]}|{\"b\": 1, \"a\": [1.5, \"\\u00e9\"]}|1.0|None|True"
        );
    }

    #[test]
    fn strftime_formats_utc() {
        // 2026-11-18 00:00:00 UTC.
        assert_eq!(strftime_utc("%Y-%m-%d %A %b %j", 1_794_960_000), "2026-11-18 Wednesday Nov 322");
    }
}
