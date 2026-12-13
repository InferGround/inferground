//! Stop strings, matched by the frontend on the detokenized stream (stop
//! tokens are the backend's). Text that could still grow into a stop string is held back,
//! so a streamed response never shows a partial stop string.

/// Stop-string state of one request.
pub(crate) struct StopStrings {
    stops: Vec<String>,
    no_stop_trim: bool,
    pending: String,
}

/// Result of feeding text.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StopOut {
    /// Safe to emit; no stop string seen yet.
    Text(String),
    /// A stop string matched: emit this text, then end the request.
    Hit { emit: String, matched: String },
}

impl StopStrings {
    pub fn new(stops: Vec<String>, no_stop_trim: bool) -> Self {
        Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), no_stop_trim, pending: String::new() }
    }

    /// No stop strings at all.
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Feed a text delta.
    pub fn push(&mut self, text: &str) -> StopOut {
        self.pending.push_str(text);
        if let Some((emit, matched)) = self.check() {
            return StopOut::Hit { emit, matched };
        }
        StopOut::Text(self.take_safe())
    }

    /// End of stream: feed the final delta and flush everything held back.
    pub fn finish(&mut self, text: &str) -> StopOut {
        self.pending.push_str(text);
        if let Some((emit, matched)) = self.check() {
            return StopOut::Hit { emit, matched };
        }
        StopOut::Text(std::mem::take(&mut self.pending))
    }

    /// Earliest stop-string hit: the text before it (plus the stop string
    /// with `no_stop_trim`).
    fn check(&mut self) -> Option<(String, String)> {
        let (pos, stop) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()).map(|p| (p, s.clone())))
            .min_by_key(|(p, _)| *p)?;
        let end = if self.no_stop_trim { pos + stop.len() } else { pos };
        let emit = self.pending[..end].to_string();
        self.pending.clear();
        Some((emit, stop))
    }

    /// Emit `pending` except the longest suffix that is a proper prefix of a
    /// stop string.
    fn take_safe(&mut self) -> String {
        let hold = self
            .stops
            .iter()
            .map(|s| {
                let max = s.len().saturating_sub(1).min(self.pending.len());
                (1..=max)
                    .rev()
                    .find(|&k| {
                        let at = self.pending.len() - k;
                        self.pending.is_char_boundary(at) && s.starts_with(&self.pending[at..])
                    })
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let at = self.pending.len() - hold;
        let out = self.pending[..at].to_string();
        self.pending.drain(..at);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], trim: bool, deltas: &[&str]) -> (String, Option<String>) {
        let mut s = StopStrings::new(stops.iter().map(|x| x.to_string()).collect(), trim);
        let mut out = String::new();
        for (i, d) in deltas.iter().enumerate() {
            let r = if i + 1 == deltas.len() { s.finish(d) } else { s.push(d) };
            match r {
                StopOut::Text(t) => out.push_str(&t),
                StopOut::Hit { emit, matched } => {
                    out.push_str(&emit);
                    return (out, Some(matched));
                }
            }
        }
        (out, None)
    }

    #[test]
    fn hit_across_deltas_is_trimmed() {
        assert_eq!(run(&["STOP"], false, &["abcST", "OPdef", ""]), ("abc".into(), Some("STOP".into())));
    }

    #[test]
    fn no_stop_trim_keeps_the_stop_string() {
        assert_eq!(run(&["STOP"], true, &["abcSTOPx", ""]), ("abcSTOP".into(), Some("STOP".into())));
    }

    #[test]
    fn partial_match_is_held_back_then_released() {
        let mut s = StopStrings::new(vec!["STOP".into()], false);
        assert_eq!(s.push("abcST"), StopOut::Text("abc".into()));
        assert_eq!(s.push("x"), StopOut::Text("STx".into()));
        assert_eq!(s.finish("ST"), StopOut::Text("ST".into()));
    }

    #[test]
    fn earliest_of_several_stops_wins() {
        assert_eq!(run(&["world", "lo"], false, &["hello world", ""]), ("hel".into(), Some("lo".into())));
    }

    #[test]
    fn multibyte_text_is_never_split() {
        // "é" is two bytes; the stop starts with the same lead byte as "é" never
        // does, but the hold-back scan must stay on char boundaries.
        assert_eq!(run(&["éx"], false, &["caf", "é", "!", ""]), ("café!".into(), None));
        assert_eq!(run(&["éx"], false, &["café", "x", ""]), ("caf".into(), Some("éx".into())));
    }

    #[test]
    fn empty_stops_are_ignored() {
        assert_eq!(run(&[""], false, &["abc", ""]), ("abc".into(), None));
    }
}
