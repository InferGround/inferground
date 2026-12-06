//! Incremental detokenization, as SGLang's `DetokenizerManager`
//! (`python/sglang/srt/managers/detokenizer_manager.py`, SGLang 0.5.22,
//! Apache-2.0) does it, itself based on vLLM's `detokenize_incrementally`.
//!
//! Each step decodes the ids from the surrounding offset to the end and to the
//! read offset, and emits the difference. Text ending in U+FFFD (an incomplete
//! UTF-8 sequence from byte-level or byte-fallback tokens) is not committed:
//! only its printable prefix (`find_printable_text`) is sent, and the offsets
//! stay so the next step retries with more tokens. A multi-token character
//! therefore appears once, whole. Offsets into text count characters, as in
//! Python.

use crate::tokenizer::{HfResult, HfTokenizer};

/// `INIT_INCREMENTAL_DETOKENIZATION_OFFSET`: prompt ids decoded as context.
pub const INIT_OFFSET: usize = 5;

/// Incremental decoding state of one request.
#[derive(Debug, Clone)]
pub struct IncrementalDetokenizer {
    skip_special_tokens: bool,
    ids: Vec<u32>,
    surr_offset: usize,
    read_offset: usize,
    decoded_text: String,
    decoded_text_len: usize,
    sent_offset: usize,
    context_len: usize,
}

impl IncrementalDetokenizer {
    /// `prompt_ids` are the request's prompt; its last [`INIT_OFFSET`] ids are
    /// decoded as context so the first output token keeps its leading space.
    pub fn new(prompt_ids: &[u32], skip_special_tokens: bool) -> Self {
        let tail = &prompt_ids[prompt_ids.len().saturating_sub(INIT_OFFSET)..];
        Self {
            skip_special_tokens,
            ids: tail.to_vec(),
            surr_offset: 0,
            read_offset: tail.len(),
            decoded_text: String::new(),
            decoded_text_len: 0,
            sent_offset: 0,
            context_len: tail.len(),
        }
    }

    fn new_text(&self, tokenizer: &HfTokenizer) -> HfResult<String> {
        let surr = tokenizer.decode(&self.ids[self.surr_offset..self.read_offset], self.skip_special_tokens)?;
        let read = tokenizer.decode(&self.ids[self.surr_offset..], self.skip_special_tokens)?;
        Ok(read.chars().skip(surr.chars().count()).collect())
    }

    /// Append one step's ids and return the text to stream.
    pub fn push(&mut self, tokenizer: &HfTokenizer, new_ids: &[u32]) -> HfResult<String> {
        self.ids.extend_from_slice(new_ids);
        let new_text = self.new_text(tokenizer)?;
        let pending = self.sent_offset - self.decoded_text_len;
        if !new_text.is_empty() && !new_text.ends_with('\u{FFFD}') {
            let count = new_text.chars().count();
            self.decoded_text.push_str(&new_text);
            self.decoded_text_len += count;
            self.surr_offset = self.read_offset;
            self.read_offset = self.ids.len();
            self.sent_offset = self.decoded_text_len;
            return Ok(new_text.chars().skip(pending).collect());
        }
        let printable = find_printable_text(&new_text);
        self.sent_offset = self.decoded_text_len + printable.chars().count();
        Ok(printable.chars().skip(pending).collect())
    }

    /// Append the last step's ids and return the rest of the text. With a
    /// matched stop string, the output ends at its first occurrence (or after
    /// it when `no_stop_trim`).
    pub fn finish(
        &mut self,
        tokenizer: &HfTokenizer,
        new_ids: &[u32],
        matched_stop: Option<&str>,
        no_stop_trim: bool,
    ) -> HfResult<String> {
        self.ids.extend_from_slice(new_ids);
        let new_text = self.new_text(tokenizer)?;
        let mut output = std::mem::take(&mut self.decoded_text) + &new_text;
        if let Some(stop) = matched_stop {
            if let Some(pos) = output.find(stop) {
                output.truncate(if no_stop_trim { pos + stop.len() } else { pos });
            }
        }
        let tail: String = output.chars().skip(self.sent_offset).collect();
        self.sent_offset = output.chars().count();
        self.decoded_text = output;
        self.decoded_text_len = self.sent_offset;
        Ok(tail)
    }

    /// All ids decoded so far, after the prompt context.
    pub fn output_ids(&self) -> &[u32] {
        &self.ids[self.context_len..]
    }
}

/// `sglang.utils.find_printable_text`: the longest prefix made of whole words.
pub fn find_printable_text(text: &str) -> String {
    if text.ends_with('\n') {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    if let Some(&last) = chars.last() {
        if is_chinese_char(last) {
            return text.to_owned();
        }
    }
    if chars.len() > 1 && is_chinese_char(chars[chars.len() - 2]) {
        return chars[..chars.len() - 1].iter().collect();
    }
    match text.rfind(' ') {
        Some(idx) => text[..idx + 1].to_owned(),
        None => String::new(),
    }
}

/// `_is_chinese_char`: the CJK Unified Ideograph blocks.
fn is_chinese_char(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printable_text_rules() {
        assert_eq!(find_printable_text("hello wor"), "hello ");
        assert_eq!(find_printable_text("line\n"), "line\n");
        assert_eq!(find_printable_text("\u{4f60}\u{597d}"), "\u{4f60}\u{597d}");
        assert_eq!(find_printable_text("\u{4f60}a"), "\u{4f60}");
    }
}
