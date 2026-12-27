//! Text codec seam: tokenizer + chat template, provided by the format layer
//! (HF `tokenizers` + minijinja, session oss-format). The frontend only needs
//! this object-safe trait; the incremental detokenizer and the byte-level
//! codec used by the mock backend live here.

use anyhow::{bail, Result};

/// A rendered chat prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered {
    /// Prompt token ids.
    pub token_ids: Vec<u32>,
    /// The model starts its answer inside a reasoning block (the reasoning
    /// parser's `force_reasoning`).
    pub force_reasoning: bool,
    /// Image URLs in the order of their placeholder tokens.
    pub images: Vec<String>,
}

/// Turns generated ids into text, one request at a time.
pub trait TokenDecoder: Send {
    /// Newly stable text after appending `ids`.
    fn push(&mut self, ids: &[u32]) -> Result<String>;
    /// Flush the text still held back at the end of the stream.
    fn finish(&mut self) -> Result<String>;
}

/// Tokenizer plus chat template of the served model.
pub trait TextCodec: Send + Sync {
    /// Encode text. `add_special_tokens` adds BOS-style tokens as the
    /// tokenizer config says (false for rendered chat templates).
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;
    /// Decode ids. Invalid trailing UTF-8 becomes U+FFFD.
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String>;
    /// Render and tokenize an OpenAI chat request (`messages`, `tools`,
    /// `tool_choice`, `chat_template_kwargs`, `continue_final_message`, ...)
    /// exactly as the reference server does.
    fn render_chat(&self, request: &serde_json::Value) -> Result<Rendered>;
    /// A fresh incremental decoder for one request.
    fn decoder(&self, prompt_ids: &[u32], skip_special_tokens: bool) -> Box<dyn TokenDecoder>;
    /// Vocabulary size (grammar bitmap width, logit_bias bound).
    fn vocab_size(&self) -> u32;
    /// The cache chat prompts are tokenized through, if this codec has one.
    fn tokenize_cache(&self) -> Option<&super::tokcache::TokenizeCache> {
        None
    }
}

/// Incremental detokenizer (the prefix/read offset scheme of vLLM and SGLang):
/// decode a small window of recent ids and emit only the stable suffix, so
/// multi-token characters and byte-fallback sequences are never split.
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
    skip_special: bool,
}

impl IncrementalDecoder {
    /// Fresh decoder.
    pub fn new(skip_special: bool) -> Self {
        Self { ids: Vec::new(), prefix_offset: 0, read_offset: 0, skip_special }
    }

    /// Add ids; returns the newly stable text.
    pub fn push(&mut self, codec: &dyn TextCodec, new_ids: &[u32]) -> Result<String> {
        self.ids.extend_from_slice(new_ids);
        let prefix = codec.decode(&self.ids[self.prefix_offset..self.read_offset], self.skip_special)?;
        let full = codec.decode(&self.ids[self.prefix_offset..], self.skip_special)?;
        if full.len() > prefix.len() && !full.ends_with('\u{FFFD}') {
            if let Some(delta) = full.get(prefix.len()..) {
                if full.starts_with(&prefix) {
                    self.prefix_offset = self.read_offset;
                    self.read_offset = self.ids.len();
                    return Ok(delta.to_string());
                }
            }
        }
        Ok(String::new())
    }

    /// Flush whatever is still held back (end of generation).
    pub fn finish(&mut self, codec: &dyn TextCodec) -> Result<String> {
        let prefix = codec.decode(&self.ids[self.prefix_offset..self.read_offset], self.skip_special)?;
        let full = codec.decode(&self.ids[self.prefix_offset..], self.skip_special)?;
        self.prefix_offset = self.ids.len();
        self.read_offset = self.ids.len();
        Ok(full.get(prefix.len()..).unwrap_or_default().to_string())
    }
}

/// Marker in `tokenizer.json` selecting [`ByteCodec`] (mock weights only).
pub const MOCK_TOKENIZER_MARKER: &str = "inferground_mock_tokenizer";

/// Byte-level codec for the CPU mock backend: ids 0..4 are the specials
/// below, byte `b` is id `b + 4`. The chat template is ChatML.
pub struct ByteCodec;

const SPECIALS: [&str; 4] = ["<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>"];

impl ByteCodec {
    /// End-of-turn id (`<|im_end|>`).
    pub const IM_END: u32 = 3;
    /// End-of-sequence id.
    pub const EOS: u32 = 1;
}

impl TextCodec for ByteCodec {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() + 1);
        if add_special_tokens {
            out.push(0);
        }
        let b = text.as_bytes();
        let mut i = 0;
        'outer: while i < b.len() {
            if b[i] == b'<' {
                for (id, s) in SPECIALS.iter().enumerate() {
                    if b[i..].starts_with(s.as_bytes()) {
                        out.push(id as u32);
                        i += s.len();
                        continue 'outer;
                    }
                }
            }
            out.push(b[i] as u32 + 4);
            i += 1;
        }
        Ok(out)
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            match id {
                0..=3 if skip_special_tokens => {}
                0..=3 => bytes.extend_from_slice(SPECIALS[id as usize].as_bytes()),
                4..=259 => bytes.push((id - 4) as u8),
                _ => bail!("token id {id} out of the byte vocabulary"),
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn render_chat(&self, request: &serde_json::Value) -> Result<Rendered> {
        let mut s = String::new();
        let tools_off = request.get("tool_choice").and_then(|v| v.as_str()) == Some("none");
        if let Some(tools) = request.get("tools").and_then(|v| v.as_array()).filter(|t| !t.is_empty() && !tools_off) {
            s.push_str("<|im_start|>system\n# Tools\n");
            for t in tools {
                s.push_str(&t.to_string());
                s.push('\n');
            }
            s.push_str("<|im_end|>\n");
        }
        let empty = Vec::new();
        for m in request.get("messages").and_then(|v| v.as_array()).unwrap_or(&empty) {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = content_text(m.get("content"));
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            s.push_str(&content);
            if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for c in calls {
                    s.push_str("<tool_call>");
                    s.push_str(&c.get("function").map(|f| f.to_string()).unwrap_or_default());
                    s.push_str("</tool_call>");
                }
            }
            s.push_str("<|im_end|>\n");
        }
        if request.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true) {
            s.push_str("<|im_start|>assistant\n");
        }
        Ok(Rendered { token_ids: self.encode(&s, false)?, force_reasoning: false, images: Vec::new() })
    }

    fn decoder(&self, _prompt_ids: &[u32], skip_special_tokens: bool) -> Box<dyn TokenDecoder> {
        Box::new(ByteDecoder(IncrementalDecoder::new(skip_special_tokens)))
    }

    fn vocab_size(&self) -> u32 {
        260
    }
}

struct ByteDecoder(IncrementalDecoder);

impl TokenDecoder for ByteDecoder {
    fn push(&mut self, ids: &[u32]) -> Result<String> {
        self.0.push(&ByteCodec, ids)
    }
    fn finish(&mut self) -> Result<String> {
        self.0.finish(&ByteCodec)
    }
}

/// Text of an OpenAI message `content` (string or text parts joined by a
/// space, as the reference server does).
pub fn content_text(v: Option<&serde_json::Value>) -> String {
    match v {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// Renders on a blocking thread, so a long prompt's tokenization does not hold
/// an HTTP worker; hands the request back with the result.
pub async fn render_chat_blocking(codec: &std::sync::Arc<dyn TextCodec>, request: serde_json::Value) -> (serde_json::Value, Result<Rendered>) {
    let codec = codec.clone();
    match tokio::task::spawn_blocking(move || {
        let r = codec.render_chat(&request);
        (request, r)
    })
    .await
    {
        Ok(out) => out,
        Err(e) => (serde_json::Value::Null, Err(anyhow::anyhow!("render task: {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_codec_roundtrip_and_incremental_utf8() {
        let c = ByteCodec;
        let ids = c.encode("<|im_start|>hé", false).unwrap();
        assert_eq!(ids[0], 2);
        assert_eq!(c.decode(&ids, true).unwrap(), "hé");
        let mut d = IncrementalDecoder::new(true);
        let mut out = String::new();
        for id in &ids {
            out.push_str(&d.push(&c, &[*id]).unwrap());
        }
        out.push_str(&d.finish(&c).unwrap());
        assert_eq!(out, "hé");
    }
}
