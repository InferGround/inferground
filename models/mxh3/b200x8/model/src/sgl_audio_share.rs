//! R3 G8b: SGLang's rank-0 reference audio (`stages/audio_encoding.py` `_encode_references_from_plan`): only
//! replica rank 0 loads each reference waveform (`minimax_h3_encode_reference_audio_rows` decodes and resamples
//! it) and runs the audio VAE; the other ranks receive the payload (rows, `ref_audio_t`) by broadcast and never
//! decode the soundtrack. mxh3 already encodes on rank 0 and all-gathers the rows; the layout needs every
//! audio's length before that, so rank 0 decodes once per audio-bearing condition, keeps the waveforms, and sends
//! each condition's sample count on the control channel (`ashare ok <index>:<n>,...` or `ashare err <message>`).
//! The other ranks take the counts and build the same layout without a waveform. There is no per-rank decode
//! fallback in the server: a decode failure on rank 0 fails the request on every rank.
//! English-only code.

use std::collections::BTreeMap;

/// One audio-bearing condition: its 32 kHz sample count, and on rank 0 the waveform [2, n] channel major.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedAudio {
    pub n: usize,
    pub wave: Option<Vec<f32>>,
}

/// The audio-bearing conditions of one output, by condition index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SharedAudios {
    items: BTreeMap<usize, SharedAudio>,
}

impl SharedAudios {
    pub fn insert(&mut self, index: usize, n: usize, wave: Option<Vec<f32>>) {
        self.items.insert(index, SharedAudio { n, wave });
    }

    pub fn get(&self, index: usize) -> Option<&SharedAudio> {
        self.items.get(&index)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Sum of the sample counts.
    pub fn total_samples(&self) -> usize {
        self.items.values().map(|a| a.n).sum()
    }

    /// (index, n) in index order: what rank 0 sends.
    pub fn lengths(&self) -> Vec<(usize, usize)> {
        self.items.iter().map(|(&i, a)| (i, a.n)).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &SharedAudio)> {
        self.items.iter().map(|(&i, a)| (i, a))
    }

    /// What a rank other than 0 holds: the counts only.
    pub fn from_lengths(items: &[(usize, usize)]) -> SharedAudios {
        let mut s = SharedAudios::default();
        for &(i, n) in items {
            s.insert(i, n, None);
        }
        s
    }
}

/// Rank 0's control line for one output.
pub fn encode_line(r: &Result<Vec<(usize, usize)>, String>) -> String {
    match r {
        Ok(v) => {
            let items: Vec<String> = v.iter().map(|(i, n)| format!("{i}:{n}")).collect();
            format!("ashare ok {}", items.join(","))
        }
        Err(e) => format!("ashare err {}", e.replace('\n', " ")),
    }
}

/// Parse rank 0's line: Ok(list of (index, n)) or Err(rank 0's message).
pub fn decode_line(line: &str) -> Result<Result<Vec<(usize, usize)>, String>, String> {
    if let Some(e) = line.strip_prefix("ashare err ") {
        return Ok(Err(e.to_string()));
    }
    let rest = line.strip_prefix("ashare ok").ok_or(format!("expected an ashare line, got {line:?}"))?.trim();
    if rest.is_empty() {
        return Ok(Ok(Vec::new()));
    }
    let mut out = Vec::new();
    for item in rest.split(',') {
        let (i, n) = item.split_once(':').ok_or(format!("bad ashare item {item:?}"))?;
        let i = i.parse().map_err(|_| format!("bad ashare index {item:?}"))?;
        let n = n.parse().map_err(|_| format!("bad ashare count {item:?}"))?;
        out.push((i, n));
    }
    Ok(Ok(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_round_trip() {
        let v = vec![(0usize, 165376usize), (3, 1)];
        let line = encode_line(&Ok(v.clone()));
        assert_eq!(line, "ashare ok 0:165376,3:1");
        assert_eq!(decode_line(&line).unwrap().unwrap(), v);
        assert_eq!(decode_line(&encode_line(&Ok(Vec::new()))).unwrap().unwrap(), Vec::<(usize, usize)>::new());
        let e = encode_line(&Err("ffmpeg exited\nwith 1".into()));
        assert_eq!(decode_line(&e).unwrap().unwrap_err(), "ffmpeg exited with 1");
        assert!(decode_line("vshare ok").is_err());
        assert!(decode_line("ashare ok 0").is_err());
        assert!(decode_line("ashare ok x:1").is_err());
    }

    #[test]
    fn lengths_only_keeps_the_counts() {
        let mut s = SharedAudios::default();
        s.insert(2, 10, Some(vec![0.5; 20]));
        s.insert(0, 4, Some(vec![0.0; 8]));
        assert_eq!(s.lengths(), vec![(0, 4), (2, 10)]);
        assert_eq!(s.total_samples(), 14);
        let r = SharedAudios::from_lengths(&s.lengths());
        assert_eq!(r.get(2), Some(&SharedAudio { n: 10, wave: None }));
        assert_eq!(r.len(), 2);
    }
}
