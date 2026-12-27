//! Glue to the format layer (`inferground-hf-tokenizer`, `inferground-grammar`):
//! HF tokenizer and chat formats, SGLang 0.5.22 reasoning and tool parsers,
//! and llguidance grammar handles behind the frontend seams.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use inferground_backend::{GrammarHandle, ModelProfile};
use inferground_grammar::dsml_tool_grammar::{dsml_tool_lark, DsmlDialect};
use inferground_grammar::{ReasoningGate, ReasoningMarkers, ToolStart};
use inferground_grammar::glm_tool_grammar::glm47_assistant_lark;
use inferground_grammar::hy4_tool_grammar::{hy4_tool_lark, Hy4Choice, Hy4Tool};
use inferground_grammar::json_tool_schema::{llguidance_schema, tool_call_array_schema, JsonTool};
use inferground_grammar::tool_tags::{tool_tag_lark, TagChoice, TagStyle, TagTool};
use inferground_grammar::{GrammarCompiler as HfGrammarCompiler, GrammarHandle as HfHandle, GrammarSpec};
use inferground_hf_tokenizer::chat::EffortProfile;
use inferground_hf_tokenizer::parse::reasoning::{reasoning_config, ReasoningOptions, ReasoningParser as HfReasoningParser, TagConfig};
use inferground_hf_tokenizer::parse::tool::{parse_forced_output, tool_call_id, JsonArrayDetector, ToolCallParser, ToolDetector};
use inferground_hf_tokenizer::{ChatFormat, ChatFormatter, HfTokenizer, IncrementalDetokenizer};
use serde_json::Value;

use super::codec::{Rendered, TextCodec, TokenDecoder};
use super::tokcache::TokenizeCache;
use super::parse::{ParseCtx, Parsers, ReasoningFactory, ReasoningParser, Split, ToolCallChunk, ToolFactory, ToolOut, ToolParser};
use super::{Constraint, GrammarCompiler};

/// HF tokenizer + the checkpoint's chat format.
pub struct HfCodec {
    tok: Arc<HfTokenizer>,
    fmt: ChatFormatter,
    vocab: u32,
    /// Chat prompts are tokenized through it (off until given a capacity).
    cache: Arc<TokenizeCache>,
}

impl HfCodec {
    /// Load from a checkpoint directory.
    /// Load from a checkpoint directory; `model` names the model in the
    /// tokenize cache's warnings.
    pub fn load(dir: &Path, config: &Value, reasoning_parser: Option<&str>, image_token_id: Option<u32>, model: &str) -> Result<Self> {
        let tok = Arc::new(HfTokenizer::from_dir(dir).map_err(|e| anyhow!("{e}"))?);
        let tokenizer_json = std::fs::read_to_string(dir.join("tokenizer.json")).context("read tokenizer.json")?;
        let cache = Arc::new(TokenizeCache::new(model, tok.clone(), &tokenizer_json));
        let mut fmt = ChatFormatter::new(ChatFormat::from_model_config(config), &tok, reasoning_parser)
            .map_err(|e| anyhow!("chat format: {e}"))?;
        fmt.set_effort_profile(EffortProfile::detect(dir));
        if let Some(id) = image_token_id {
            let token = tok.id_to_token(id).with_context(|| format!("image token id {id} is not in the vocabulary"))?;
            fmt.set_image_token(Some(token));
        }
        // The model's embedding size bounds token ids; fall back to the tokenizer.
        let vocab = config
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(tok.vocab_size() as u32);
        fmt.set_prompt_encoder(Some(cache.clone()));
        Ok(Self { tok, fmt, vocab, cache })
    }
}

impl TextCodec for HfCodec {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.tok.encode(text, add_special_tokens).map_err(|e| anyhow!("{e}"))
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tok.decode(ids, skip_special_tokens).map_err(|e| anyhow!("{e}"))
    }

    fn render_chat(&self, request: &Value) -> Result<Rendered> {
        let p = self.fmt.render(&self.tok, request, &HashMap::new()).map_err(|e| anyhow!("{e}"))?;
        Ok(Rendered { token_ids: p.token_ids, force_reasoning: p.force_reasoning, images: p.images })
    }

    fn decoder(&self, prompt_ids: &[u32], skip_special_tokens: bool) -> Box<dyn TokenDecoder> {
        Box::new(HfDecoder { tok: self.tok.clone(), d: IncrementalDetokenizer::new(prompt_ids, skip_special_tokens) })
    }

    fn vocab_size(&self) -> u32 {
        self.vocab
    }

    fn tokenize_cache(&self) -> Option<&TokenizeCache> {
        Some(&self.cache)
    }
}

struct HfDecoder {
    tok: Arc<HfTokenizer>,
    d: IncrementalDetokenizer,
}

impl TokenDecoder for HfDecoder {
    fn push(&mut self, ids: &[u32]) -> Result<String> {
        self.d.push(&self.tok, ids).map_err(|e| anyhow!("{e}"))
    }

    fn finish(&mut self) -> Result<String> {
        // Stop strings are matched by the frontend (StopStrings), not here.
        self.d.finish(&self.tok, &[], None, false).map_err(|e| anyhow!("{e}"))
    }
}

// ---------------------------------------------------------------------------
// Parsers
// ---------------------------------------------------------------------------

struct HfReasoning(HfReasoningParser);

impl ReasoningParser for HfReasoning {
    fn feed(&mut self, text: &str) -> Split {
        let (reasoning, content) = self.0.push(text);
        Split { reasoning, content }
    }

    fn finish(&mut self) -> Split {
        let (reasoning, content) = self.0.finish();
        Split { reasoning, content }
    }
}

/// SGLang `serving_chat` streaming of tool calls: an item with a name opens a
/// call (fresh `call_` id), items without one carry argument fragments.
struct HfTools {
    p: ToolCallParser,
}

impl HfTools {
    fn map(items: Vec<inferground_hf_tokenizer::parse::tool::ToolCallItem>) -> Vec<ToolCallChunk> {
        items
            .into_iter()
            .map(|it| {
                let index = it.tool_index.max(0) as u32;
                if it.name.is_empty() {
                    ToolCallChunk { index, id: None, name: None, arguments: it.parameters }
                } else {
                    ToolCallChunk { index, id: Some(tool_call_id()), name: Some(it.name), arguments: it.parameters }
                }
            })
            .collect()
    }
}

impl ToolParser for HfTools {
    fn feed(&mut self, text: &str) -> ToolOut {
        let (text, items) = self.p.parse_stream_chunk(text);
        ToolOut { text, calls: Self::map(items) }
    }

    fn finish(&mut self) -> ToolOut {
        let (text, items) = self.p.parse_stream_end();
        let mut calls = Self::map(items);
        if let Some((idx, rest)) = self.p.unstreamed_arguments() {
            if !rest.is_empty() {
                calls.push(ToolCallChunk { index: idx.max(0) as u32, id: None, name: None, arguments: rest });
            }
        }
        ToolOut { text, calls }
    }
}

/// Forced tool calls written as a JSON array (the [`ToolFamily::JsonArray`]
/// constraint), parsed as SGLang 0.5.23 does apart from the model's parser:
/// streamed through `JsonArrayParser`; a whole output as one JSON value
/// (`_process_tool_calls`), which keeps the text as content when it does not
/// decode.
struct ForcedJsonArray {
    d: JsonArrayDetector,
    stream: bool,
    /// The whole output of a non-streaming response.
    whole: String,
}

impl ToolParser for ForcedJsonArray {
    fn feed(&mut self, text: &str) -> ToolOut {
        if !self.stream {
            self.whole.push_str(text);
            return ToolOut::default();
        }
        let (text, items) = self.d.parse_streaming_increment(text);
        ToolOut { text, calls: HfTools::map(items) }
    }

    fn finish(&mut self) -> ToolOut {
        if !self.stream {
            let whole = std::mem::take(&mut self.whole);
            return match parse_forced_output(&whole) {
                Some(items) => ToolOut { text: String::new(), calls: HfTools::map(items) },
                None => ToolOut { text: whole, calls: Vec::new() },
            };
        }
        let (text, items) = self.d.finish();
        let mut calls = HfTools::map(items);
        if let Some((idx, rest)) = self.d.unstreamed_arguments() {
            if !rest.is_empty() {
                calls.push(ToolCallChunk { index: idx.max(0) as u32, id: None, name: None, arguments: rest });
            }
        }
        ToolOut { text, calls }
    }
}

/// Parser set for the profile's SGLang parser names; the built-in generic
/// detectors (`think-tags`, `hermes`) stay available for the mock.
pub fn parsers(reasoning: Option<&str>, tools: Option<&str>) -> Parsers {
    let mut p = Parsers::builtin(reasoning, tools);
    if let Some(name) = reasoning.filter(|n| reasoning_config(n).is_some()) {
        let name = name.to_string();
        let f: ReasoningFactory = Arc::new(move |cx: &ParseCtx| {
            let cfg = reasoning_config(&name)?;
            let opts = ReasoningOptions { force_reasoning: Some(cx.force_reasoning), ..Default::default() };
            Some(Box::new(HfReasoning(HfReasoningParser::new(cfg, &opts))) as Box<dyn ReasoningParser>)
        });
        p.reasoning = Some(f);
    }
    if let Some(name) = tools.filter(|n| inferground_hf_tokenizer::parse::tool::TOOL_PARSER_NAMES.contains(n)) {
        let json_array = tool_family(Some(name)) == Some(ToolFamily::JsonArray);
        let name = name.to_string();
        let f: ToolFactory = Arc::new(move |cx: &ParseCtx| {
            if json_array && cx.forced {
                let parser = ForcedJsonArray { d: JsonArrayDetector::new(&cx.tools), stream: cx.stream, whole: String::new() };
                return Some(Box::new(parser) as Box<dyn ToolParser>);
            }
            ToolCallParser::new(&name, &cx.tools).map(|p| Box::new(HfTools { p }) as Box<dyn ToolParser>)
        });
        p.tools = Some(f);
    }
    p
}

// ---------------------------------------------------------------------------
// Grammar
// ---------------------------------------------------------------------------

/// Tool-call grammar family of the served model (by its tool parser).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolFamily {
    /// `glm47`: SGLang's whole-turn grammar whenever tools are offered and
    /// none is strict; the `glm_4_7` tag, behind the reasoning gate, otherwise.
    Glm,
    /// `deepseekv4` / `deepseekv41`: DSML structural tag behind the reasoning
    /// gate, for required or named tool_choice, and for auto once a tool is
    /// strict; every tool but an explicit `strict: false` gets its schema.
    Dsml(DsmlDialect),
    /// `hunyuan` (SGLang 74c6c8e, Hy4 dialect): the Hy4 structural tag behind the
    /// reasoning gate, for required or named tool_choice and for auto once a
    /// tool is strict; every tool's argument keys are constrained.
    Hy4,
    /// `mimo` (SGLang 0.5.23): no model-native constraint; tool_choice
    /// required or named forces a JSON array of calls (`json_schema`),
    /// behind the reasoning gate, which [`ForcedJsonArray`] parses.
    JsonArray,
}

/// The grammar family of a `--tool-call-parser` name.
fn tool_family(tool_parser: Option<&str>) -> Option<ToolFamily> {
    match tool_parser {
        Some("glm47") => Some(ToolFamily::Glm),
        Some("deepseekv4") => Some(ToolFamily::Dsml(DsmlDialect::V4)),
        Some("deepseekv41") => Some(ToolFamily::Dsml(DsmlDialect::V41)),
        Some("hunyuan") => Some(ToolFamily::Hy4),
        Some("mimo") => Some(ToolFamily::JsonArray),
        _ => None,
    }
}

/// Which tool-call constraint a request gets.
#[derive(Debug, Clone, PartialEq)]
enum ToolPlan {
    /// None (DSML with tool_choice auto and no strict tool).
    None,
    /// The model-native tag; only the tools marked strict get their schema.
    Tag(TagStyle, Vec<TagTool>, TagChoice),
    /// GLM's whole-turn grammar (no strict tool).
    GlmWholeTurn,
    /// The DSML block with any parameters (a forced call where every tool
    /// says `strict: false`): the tag without schemas.
    DsmlAnyParameters(DsmlDialect),
    /// The Hy4 structural tag.
    Hy4(Hy4Choice),
    /// The JSON array of forced calls.
    JsonArray,
}

/// The constraint SGLang builds: 0.5.22 for GLM; for DSML the Pro reference,
/// SGLang 297e54fd, whose xgrammar tag reads an absent `strict` as true (a
/// forced call then constrains those tools' parameters; only an explicit
/// `strict: false` leaves them free). tool_choice auto stays unconstrained
/// without an explicit `strict: true`, as in both.
fn tool_plan(family: ToolFamily, t: &super::ToolConstraint) -> ToolPlan {
    if family == ToolFamily::JsonArray {
        // `get_structure_constraint`: required and named only; `strict` changes nothing.
        return if t.required { ToolPlan::JsonArray } else { ToolPlan::None };
    }
    if family == ToolFamily::Hy4 {
        // `get_structure_constraint`: required and named, or auto with a strict tool.
        return match (t.named, t.required) {
            (true, _) => ToolPlan::Hy4(Hy4Choice::Named(t.functions[0].name.clone())),
            (false, true) => ToolPlan::Hy4(Hy4Choice::Required),
            (false, false) if t.any_strict => ToolPlan::Hy4(Hy4Choice::Auto),
            (false, false) => ToolPlan::None,
        };
    }
    let (style, schema_strict): (TagStyle, fn(&super::ToolFunction) -> bool) = match family {
        ToolFamily::Glm => (TagStyle::Glm, |f| f.strict == Some(true)),
        ToolFamily::Dsml(dialect) => (TagStyle::Dsml(dialect), |f| f.strict != Some(false)),
        ToolFamily::Hy4 | ToolFamily::JsonArray => unreachable!("handled above"),
    };
    let forced_schema = matches!(family, ToolFamily::Dsml(_)) && t.required && t.functions.iter().any(schema_strict);
    if t.any_strict || forced_schema {
        let tools = t
            .functions
            .iter()
            .map(|f| TagTool { name: f.name.clone(), parameters: f.parameters.clone(), strict: schema_strict(f) })
            .collect();
        let choice = match (t.named, t.required) {
            (true, _) => TagChoice::Named(t.functions[0].name.clone()),
            (false, true) => TagChoice::Required,
            (false, false) => TagChoice::Auto,
        };
        return ToolPlan::Tag(style, tools, choice);
    }
    match family {
        ToolFamily::Glm => ToolPlan::GlmWholeTurn,
        ToolFamily::Dsml(_) if !t.required => ToolPlan::None,
        ToolFamily::Dsml(dialect) => ToolPlan::DsmlAnyParameters(dialect),
        ToolFamily::Hy4 | ToolFamily::JsonArray => unreachable!("handled above"),
    }
}

/// llguidance compiler over the checkpoint's `tokenizer.json`, with the
/// SGLang 0.5.22 tool-call constraints and the reasoning gate.
pub struct HfGrammar {
    gc: HfGrammarCompiler,
    tools: Option<ToolFamily>,
    /// What ends the reasoning block; `None` without a reasoning parser.
    reasoning: Option<Arc<ReasoningMarkers>>,
}

impl HfGrammar {
    /// Build from the tokenizer file, the model vocabulary, the EOS set, the
    /// tool parser and the reasoning parser's tags.
    pub fn load(tokenizer_json: &Path, vocab: u32, eos: &[u32], tool_parser: Option<&str>, reasoning: Option<TagConfig>) -> Result<Self> {
        let json = std::fs::read_to_string(tokenizer_json).with_context(|| format!("read {}", tokenizer_json.display()))?;
        let gc = HfGrammarCompiler::from_tokenizer_json(&json, Some(vocab as usize), eos)?;
        let tools = tool_family(tool_parser);
        // The DSML grammars of a forced call start with a blank line.
        let lead = if matches!(tools, Some(ToolFamily::Dsml(_))) { "\n\n" } else { "" };
        let reasoning = reasoning.map(|cfg| {
            let tool_start = cfg.tool_start.map(|text| ToolStart { text, at_line_start: cfg.tool_start_at_line_start, lead });
            Arc::new(gc.reasoning_markers(cfg.end, tool_start))
        });
        Ok(Self { gc, tools, reasoning })
    }

    /// The constraint applies only after the reasoning block (SGLang
    /// `ReasonerGrammarObject`), when the model has a reasoning parser.
    /// `block_eos` refuses EOS while reasoning (a forced tool_choice with
    /// `forced_tool_block_eos_in_reasoning` on, or `ignore_eos`).
    fn gated(&self, h: HfHandle, force_reasoning: bool, block_eos: bool) -> GrammarHandle {
        match &self.reasoning {
            None => GrammarHandle::new(h),
            Some(markers) => {
                GrammarHandle::new(ReasoningGate::new(h, Arc::clone(markers), force_reasoning).block_eos_while_reasoning(block_eos))
            }
        }
    }
}

impl GrammarCompiler for HfGrammar {
    fn compile(&self, c: &Constraint, force_reasoning: bool, ignore_eos: bool) -> Result<Option<GrammarHandle>> {
        let spec = match c {
            Constraint::JsonSchema(v) => GrammarSpec::JsonSchema(v.to_string()),
            Constraint::JsonObject => GrammarSpec::JsonObject,
            Constraint::Regex(r) => GrammarSpec::Regex(r.clone()),
            Constraint::Ebnf(e) => GrammarSpec::Ebnf(e.clone()),
            Constraint::Tools(t) => {
                let Some(family) = self.tools else {
                    return Ok(None);
                };
                return match tool_plan(family, t) {
                    ToolPlan::None => Ok(None),
                    ToolPlan::Tag(style, tools, choice) => {
                        let lark = tool_tag_lark(style, &tools, &choice, t.parallel, |m| self.gc.special_token(m).is_some())
                            .map_err(|e| anyhow!("tool-call grammar: {e}"))?;
                        Ok(Some(self.gated(self.gc.compile(&GrammarSpec::Lark(lark))?, force_reasoning, t.block_eos_in_reasoning || ignore_eos)))
                    }
                    // Whole turn, reasoning included: never gated.
                    ToolPlan::GlmWholeTurn => {
                        let functions: Vec<(String, Value)> = t.functions.iter().map(|f| (f.name.clone(), f.parameters.clone())).collect();
                        let lark = glm47_assistant_lark(t.enable_thinking, &functions, t.required, t.parallel, |m| {
                            self.gc.special_token(m).is_some()
                        })
                        .map_err(|e| anyhow!("tool-call grammar: {e}"))?;
                        Ok(Some(GrammarHandle::new(self.gc.compile(&GrammarSpec::Lark(lark))?)))
                    }
                    ToolPlan::Hy4(choice) => {
                        let tools: Vec<Hy4Tool> =
                            t.functions.iter().map(|f| Hy4Tool { name: f.name.clone(), parameters: f.parameters.clone() }).collect();
                        let lark = hy4_tool_lark(
                            inferground_hf_tokenizer::parse::reasoning::HY4_TOKEN_SUFFIX,
                            &tools,
                            &choice,
                            t.parallel,
                            |m| self.gc.special_token(m).is_some(),
                        )
                        .map_err(|e| anyhow!("tool-call grammar: {e}"))?;
                        Ok(Some(self.gated(self.gc.compile(&GrammarSpec::Lark(lark))?, force_reasoning, t.block_eos_in_reasoning || ignore_eos)))
                    }
                    ToolPlan::JsonArray => {
                        let tools: Vec<JsonTool> =
                            t.functions.iter().map(|f| JsonTool { name: f.name.clone(), parameters: f.parameters.clone() }).collect();
                        let named = t.named.then(|| t.functions[0].name.as_str());
                        let schema = tool_call_array_schema(&tools, named, t.parallel)
                            .map_err(|e| anyhow!("tool-call schema: {e}"))?
                            .ok_or_else(|| anyhow!("tool_choice names a tool the request does not offer"))?;
                        let spec = GrammarSpec::JsonSchema(llguidance_schema(&schema).to_string());
                        Ok(Some(self.gated(self.gc.compile(&spec)?, force_reasoning, t.block_eos_in_reasoning || ignore_eos)))
                    }
                    ToolPlan::DsmlAnyParameters(dialect) => {
                        let names: Vec<String> = t.functions.iter().map(|f| f.name.clone()).collect();
                        let lark = dsml_tool_lark(dialect, &names, t.named, t.parallel);
                        Ok(Some(self.gated(self.gc.compile(&GrammarSpec::Lark(lark))?, force_reasoning, t.block_eos_in_reasoning || ignore_eos)))
                    }
                };
            }
        };
        Ok(Some(self.gated(self.gc.compile(&spec)?, force_reasoning, ignore_eos)))
    }
}

/// The format layer of an HF checkpoint.
pub fn load(profile: &ModelProfile, image_hook: Option<Arc<dyn inferground_backend::ImagePreprocessor>>) -> Result<super::Format> {
    let dir = profile.tokenizer.tokenizer_json.parent().context("tokenizer.json has no directory")?;
    let cfg_path = dir.join("config.json");
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?)
        .with_context(|| format!("parse {}", cfg_path.display()))?;
    let codec = HfCodec::load(
        dir,
        &config,
        profile.reasoning_parser.as_deref(),
        profile.vision.as_ref().map(|v| v.image_token_id),
        &profile.served_name,
    )?;
    // A model with its own preprocessor owns `profile.vision.params`.
    let vision = match image_hook {
        Some(_) => None,
        None => match super::vision::VisionPipeline::from_profile(profile, codec.vocab_size()) {
            None => None,
            Some(v) => Some(Arc::new(v.map_err(|e| anyhow!("vision profile: {e}"))?)),
        },
    };
    let grammar = HfGrammar::load(
        &profile.tokenizer.tokenizer_json,
        codec.vocab_size(),
        &profile.eos_token_ids,
        profile.tool_parser.as_deref(),
        profile.reasoning_parser.as_deref().and_then(reasoning_config),
    )?;
    Ok(super::Format {
        codec: Arc::new(codec),
        parsers: parsers(profile.reasoning_parser.as_deref(), profile.tool_parser.as_deref()),
        grammar: Some(Arc::new(grammar)),
        vision,
        image_hook,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{ToolConstraint, ToolFunction};
    use crate::frontend::parse::{ToolOut, ToolParser};
    use serde_json::json;

    fn constraint(strict: &[Option<bool>], choice: &str) -> ToolConstraint {
        let mut functions: Vec<ToolFunction> = strict
            .iter()
            .enumerate()
            .map(|(i, s)| ToolFunction { name: format!("t{i}"), parameters: json!({"type": "object"}), strict: *s })
            .collect();
        let any_strict = functions.iter().any(|f| f.strict == Some(true));
        if choice == "named" {
            functions.truncate(1);
        }
        ToolConstraint {
            functions,
            any_strict,
            required: choice != "auto",
            named: choice == "named",
            parallel: true,
            enable_thinking: true,
            block_eos_in_reasoning: false,
        }
    }

    /// Which tools get their schema, for a tag plan.
    fn schemas(plan: &ToolPlan) -> Option<Vec<bool>> {
        match plan {
            ToolPlan::Tag(_, tools, _) => Some(tools.iter().map(|t| t.strict).collect()),
            _ => None,
        }
    }

    /// DSML against the constraints SGLang 297e54fd builds (its
    /// `_process_messages` on the same tools; a tag tool with `json_schema:
    /// true` has any parameters).
    #[test]
    fn dsml_tool_plans_follow_the_pro_reference() {
        let v4 = ToolFamily::Dsml(DsmlDialect::V4);
        let any = ToolPlan::DsmlAnyParameters(DsmlDialect::V4);
        for (strict, choice, want) in [
            (vec![None, None], "required", Some(vec![true, true])),
            (vec![None, None], "named", Some(vec![true])),
            (vec![None, Some(false)], "required", Some(vec![true, false])),
            (vec![Some(true), Some(true)], "required", Some(vec![true, true])),
            (vec![Some(true), Some(false)], "auto", Some(vec![true, false])),
            (vec![Some(true), None], "auto", Some(vec![true, true])),
            (vec![Some(false), Some(true)], "named", Some(vec![false])),
        ] {
            let plan = tool_plan(v4, &constraint(&strict, choice));
            assert_eq!(schemas(&plan), want, "{strict:?} {choice}: {plan:?}");
        }
        for (strict, choice, want) in [
            (vec![Some(false), Some(false)], "required", any.clone()),
            (vec![Some(false), None], "named", any.clone()),
            (vec![None, None], "auto", ToolPlan::None),
            (vec![Some(false), None], "auto", ToolPlan::None),
        ] {
            assert_eq!(tool_plan(v4, &constraint(&strict, choice)), want, "{strict:?} {choice}");
        }
        let ToolPlan::Tag(_, _, choice) = tool_plan(v4, &constraint(&[None, None], "named")) else { panic!() };
        assert_eq!(choice, TagChoice::Named("t0".into()));
    }

    /// Hy4 against SGLang 74c6c8e (`gen_chat_hy4.py` records the constraint
    /// type per request): forced choices always, auto only with a strict tool.
    #[test]
    fn hy4_tool_plans_follow_sglang() {
        assert_eq!(tool_plan(ToolFamily::Hy4, &constraint(&[None, None], "auto")), ToolPlan::None);
        assert_eq!(tool_plan(ToolFamily::Hy4, &constraint(&[None, Some(true)], "auto")), ToolPlan::Hy4(Hy4Choice::Auto));
        assert_eq!(tool_plan(ToolFamily::Hy4, &constraint(&[None, None], "required")), ToolPlan::Hy4(Hy4Choice::Required));
        assert_eq!(tool_plan(ToolFamily::Hy4, &constraint(&[Some(false)], "named")), ToolPlan::Hy4(Hy4Choice::Named("t0".into())));
    }

    /// MiMo against SGLang 0.5.23 (`gen_chat_mimo.py` records the constraint
    /// type per request): the JSON array for required and named, whatever
    /// `strict` says; nothing for auto.
    #[test]
    fn mimo_tool_plans_follow_sglang() {
        assert_eq!(tool_family(Some("mimo")), Some(ToolFamily::JsonArray));
        for strict in [vec![None, None], vec![Some(true), None], vec![Some(false), Some(false)]] {
            assert_eq!(tool_plan(ToolFamily::JsonArray, &constraint(&strict, "auto")), ToolPlan::None, "{strict:?}");
            for choice in ["required", "named"] {
                assert_eq!(tool_plan(ToolFamily::JsonArray, &constraint(&strict, choice)), ToolPlan::JsonArray, "{strict:?} {choice}");
            }
        }
    }

    fn mimo_ctx(forced: bool, stream: bool) -> ParseCtx {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}})];
        ParseCtx { tools, thinking: false, force_reasoning: false, forced, stream }
    }

    fn run(parser: &mut Box<dyn ToolParser>, chunks: &[&str]) -> (String, Vec<ToolCallChunk>) {
        let mut text = String::new();
        let mut calls: Vec<ToolCallChunk> = Vec::new();
        let mut outs: Vec<ToolOut> = chunks.iter().map(|c| parser.feed(c)).collect();
        outs.push(parser.finish());
        for o in outs {
            text.push_str(&o.text);
            for c in o.calls {
                match calls.iter_mut().find(|x| x.index == c.index) {
                    Some(x) => x.arguments.push_str(&c.arguments),
                    None => calls.push(c),
                }
            }
        }
        (text, calls)
    }

    /// A forced MiMo request parses the JSON array (streamed or whole); auto
    /// keeps MiMo's own `<tool_call>` parser.
    #[test]
    fn mimo_forced_calls_parse_as_a_json_array() {
        let factory = parsers(Some("mimo"), Some("mimo")).tools.unwrap();
        let out = r#"[{"name": "get_weather", "parameters": {"city": "\u5317\u4eac"}}]"#;
        let chunks: Vec<&str> = vec![&out[..9], &out[9..30], &out[30..]];
        for stream in [true, false] {
            let (text, calls) = run(&mut factory(&mimo_ctx(true, stream)).unwrap(), &chunks);
            assert_eq!(text, "", "stream {stream}");
            assert_eq!(calls.len(), 1, "stream {stream}");
            assert_eq!((calls[0].name.as_deref(), calls[0].arguments.as_str()), (Some("get_weather"), "{\"city\": \"\u{5317}\u{4eac}\"}"));
            assert!(calls[0].id.as_deref().is_some_and(|id| id.starts_with("call_")));
        }
        // A whole output that does not decode stays content, without calls.
        let (text, calls) = run(&mut factory(&mimo_ctx(true, false)).unwrap(), &["[{\"name\": \"get_weather\"", ", \"parameters\": {"]);
        assert_eq!((text.as_str(), calls.len()), ("[{\"name\": \"get_weather\", \"parameters\": {", 0));
        // tool_choice auto: the model's own format.
        let native = "<tool_call>\n<function=get_weather>\n<parameter=city>A</parameter>\n</function>\n</tool_call>";
        let (_, calls) = run(&mut factory(&mimo_ctx(false, false)).unwrap(), &[native]);
        assert_eq!(calls.len(), 1);
        let (text, calls) = run(&mut factory(&mimo_ctx(false, true)).unwrap(), &[out]);
        assert_eq!((text.as_str(), calls.len()), (out, 0));
    }

    /// The MiMo grammar compiles SGLang's JSON-array schema behind the
    /// reasoning gate, and refuses conflicting `$defs` (a 400, as SGLang).
    /// Runs when `IG_PARITY_MIMO_DIR` names the checkpoint.
    #[test]
    fn mimo_forced_constraint_compiles() {
        let Some(dir) = std::env::var_os("IG_PARITY_MIMO_DIR").map(std::path::PathBuf::from) else {
            eprintln!("SKIP: IG_PARITY_MIMO_DIR is unset");
            return;
        };
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let eos: Vec<u32> = match &config["eos_token_id"] {
            Value::Array(ids) => ids.iter().map(|v| v.as_u64().unwrap() as u32).collect(),
            v => vec![v.as_u64().unwrap() as u32],
        };
        let vocab = config["vocab_size"].as_u64().unwrap() as u32;
        let g = HfGrammar::load(&dir.join("tokenizer.json"), vocab, &eos, Some("mimo"), None).unwrap();
        let f = |name: &str, parameters: Value| ToolFunction { name: name.into(), parameters, strict: None };
        let mut t = ToolConstraint {
            functions: vec![f("a", json!({"$defs": {"X": {"type": "integer"}}})), f("b", json!(null))],
            any_strict: false,
            required: true,
            named: false,
            parallel: false,
            enable_thinking: false,
            block_eos_in_reasoning: false,
        };
        assert!(g.compile(&Constraint::Tools(t.clone()), false, false).unwrap().is_some());
        t.named = true;
        assert!(g.compile(&Constraint::Tools(t.clone()), false, false).unwrap().is_some());
        t.named = false;
        t.functions.push(f("c", json!({"$defs": {"X": {"type": "string"}}})));
        let e = g.compile(&Constraint::Tools(t.clone()), false, false).expect_err("conflicting $defs");
        assert!(format!("{e:#}").contains("'X' has multiple schemas"), "{e:#}");
        t.required = false;
        assert!(g.compile(&Constraint::Tools(t), false, false).unwrap().is_none());
    }

    /// GLM stays on SGLang 0.5.22: an absent `strict` is not strict.
    #[test]
    fn glm_tool_plans_keep_0_5_22() {
        for choice in ["auto", "required", "named"] {
            assert_eq!(tool_plan(ToolFamily::Glm, &constraint(&[None, Some(false)], choice)), ToolPlan::GlmWholeTurn, "{choice}");
        }
        let plan = tool_plan(ToolFamily::Glm, &constraint(&[Some(true), None], "auto"));
        assert_eq!(schemas(&plan), Some(vec![true, false]));
    }

    /// The gate and the reasoning parser agree, token by token, on where the
    /// reasoning ends, however the markers are spelled, and what the parser
    /// then hands out as the answer is text the constraint allows. Random
    /// token streams made of marker pieces, over each checkpoint that an
    /// `IG_PARITY_*_DIR` variable names.
    #[test]
    fn constraints_start_where_the_parser_ends_the_reasoning() {
        use inferground_grammar::GrammarSpec;
        let families = [
            ("IG_PARITY_GLM_DIR", "glm45", "glm47"),
            ("IG_PARITY_DEEPSEEK_V4_DIR", "deepseek-v4", "deepseekv4"),
            ("IG_PARITY_DEEPSEEK_V41_DIR", "deepseek-v41", "deepseekv41"),
            ("IG_PARITY_HY4_DIR", "hunyuan", "hunyuan"),
            ("IG_PARITY_MIMO_DIR", "mimo", "mimo"),
        ];
        for (var, parser, tool_parser) in families {
            let Some(dir) = std::env::var_os(var).map(std::path::PathBuf::from) else {
                eprintln!("SKIP {parser}: {var} is unset");
                continue;
            };
            let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
            let get = |k: &str| config.get(k).or_else(|| config["text_config"].get(k)).cloned().unwrap();
            let eos: Vec<u32> = match get("eos_token_id") {
                Value::Array(ids) => ids.iter().map(|v| v.as_u64().unwrap() as u32).collect(),
                v => vec![v.as_u64().unwrap() as u32],
            };
            let vocab = get("vocab_size").as_u64().unwrap() as u32;
            let cfg = reasoning_config(parser).unwrap();
            let g = HfGrammar::load(&dir.join("tokenizer.json"), vocab, &eos, Some(tool_parser), Some(cfg)).unwrap();
            let tok = HfTokenizer::from_dir(&dir).unwrap();

            // Pieces: the markers as added tokens, spelled whole and byte by
            // byte, cut anywhere, with text before and after, and plain text.
            let mut pieces: Vec<Vec<u32>> = Vec::new();
            for marker in [Some(cfg.end), cfg.tool_start].into_iter().flatten() {
                pieces.push(tok.encode(marker, false).unwrap());
                for text in [marker.to_owned(), format!("\n{marker}\n"), format!(".{marker}{{"), format!("{marker}\n\n"), format!("{marker}(5")] {
                    pieces.push(tok.encode_plain(&text).unwrap());
                }
                for (cut, _) in marker.char_indices().skip(1) {
                    pieces.push(tok.encode_plain(&marker[..cut]).unwrap());
                    pieces.push(tok.encode_plain(&marker[cut..]).unwrap());
                    pieces.push(tok.encode_plain(&format!("{}\n", &marker[cut..])).unwrap());
                }
            }
            for text in ["plan", " the", "\n", "\n\n", ".", "{", "(555)", "\u{4f60}\u{597d}"] {
                pieces.push(tok.encode_plain(text).unwrap());
            }

            let forced = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
            let tools = |strict| {
                Constraint::Tools(ToolConstraint {
                    functions: vec![ToolFunction { name: "f".into(), parameters: forced.clone(), strict }],
                    any_strict: strict == Some(true),
                    required: true,
                    named: false,
                    parallel: true,
                    enable_thinking: true,
                    block_eos_in_reasoning: false,
                })
            };
            let whole_turn = matches!(g.tools, Some(ToolFamily::Glm));
            let mut constraints = vec![
                Constraint::Regex(r"\(\d{3}\) \d{3}-\d{4}".into()),
                Constraint::JsonObject,
                tools(Some(true)),
            ];
            if !whole_turn {
                constraints.push(tools(None));
            }
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            let mut below = |n: usize| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % n as u64) as usize
            };
            let (mut opened, mut refused) = (0, 0);
            for c in &constraints {
                for _ in 0..120 {
                    let mut gate = g.compile(c, true, false).unwrap().unwrap();
                    let mut answer = g.compile(c, false, false).unwrap().unwrap();
                    let mut row = vec![0u32; gate.vocab_words()];
                    let mut free = vec![0u32; gate.vocab_words()];
                    let opts = ReasoningOptions { force_reasoning: Some(true), ..Default::default() };
                    let mut rp = HfReasoningParser::new(cfg, &opts);
                    let mut detok = IncrementalDetokenizer::new(&[], false);
                    let mut content = String::new();
                    'stream: for _ in 0..24 {
                        for &t in &pieces[below(pieces.len())] {
                            gate.fill_mask(&mut row);
                            let allowed: u32 = row.iter().map(|w| w.count_ones()).sum();
                            assert!(allowed as usize > row.len() * 32 - 4096, "{parser} {c:?}: the constraint starts too early");
                            if row[t as usize / 32] >> (t % 32) & 1 == 0 {
                                refused += 1;
                                assert!(!gate.accept(&[t]), "{parser}: a masked token is refused");
                                break 'stream;
                            }
                            assert!(gate.accept(&[t]), "{parser}: an allowed token is accepted");
                            content += &rp.push(&detok.push(&tok, &[t]).unwrap()).1;
                            if !rp.in_reasoning() {
                                break 'stream;
                            }
                        }
                    }
                    if rp.in_reasoning() {
                        continue;
                    }
                    // The parser is in the answer: so is the gate, at the
                    // state the answer text alone leads to.
                    opened += 1;
                    let ids = tok.encode(&content, false).unwrap();
                    if !ids.is_empty() && !answer.accept(&ids) {
                        // A forced DSML call after the reasoning starts with a blank line.
                        answer = g.compile(c, false, false).unwrap().unwrap();
                        assert!(answer.accept(&tok.encode(&format!("\n\n{content}"), false).unwrap()), "{parser} {c:?}: {content:?}");
                    }
                    gate.fill_mask(&mut row);
                    answer.fill_mask(&mut free);
                    assert_eq!(row, free, "{parser} {c:?}: {content:?}");
                }
            }
            println!("{parser}: {opened} answers opened, {refused} streams stopped at a refused token");
            assert!(opened > 50 && refused > 50, "{parser}: the streams reach both ends");

            // The case this guards: the end tag spelled with ordinary tokens.
            let end = tok.encode_plain(cfg.end).unwrap();
            assert!(end.len() > 1);
            let h = g.gc.compile(&GrammarSpec::Regex("x+".into())).unwrap();
            let mut gate = ReasoningGate::new(h, Arc::clone(g.reasoning.as_ref().unwrap()), true);
            gate.accept_tokens(&end).unwrap();
            assert!(gate.in_generation(), "{parser}");
        }
    }

    /// The end tag as `</` `think` `>` and as `</` `think` `>`-with-a-newline,
    /// one merged token, on a real vocabulary. The parser ends the reasoning
    /// at both; the constraint must hold from there. Runs when
    /// `IG_PARITY_GLM_DIR` names the checkpoint.
    #[test]
    fn a_merged_newline_after_a_spelled_end_tag_is_constrained() {
        use inferground_grammar::GrammarSpec;
        let Some(dir) = std::env::var_os("IG_PARITY_GLM_DIR").map(std::path::PathBuf::from) else {
            eprintln!("SKIP: IG_PARITY_GLM_DIR is unset");
            return;
        };
        let (open, think, close, close_newline) = (522, 26779, 29, 397);
        let tok = HfTokenizer::from_dir(&dir).unwrap();
        assert_eq!(tok.decode(&[open, think, close], false).unwrap(), "</think>");
        assert_eq!(tok.decode(&[open, think, close_newline], false).unwrap(), "</think>\n");
        let cfg = reasoning_config("glm45").unwrap();
        for last in [close, close_newline] {
            let opts = ReasoningOptions { force_reasoning: Some(true), ..Default::default() };
            let mut rp = HfReasoningParser::new(cfg, &opts);
            rp.push(&tok.decode(&[open, think, last], false).unwrap());
            assert!(!rp.in_reasoning(), "token {last}");
        }
        let vocab = tok.vocab_size() as u32;
        let g = HfGrammar::load(&dir.join("tokenizer.json"), vocab, &[tok.token_to_id("<|endoftext|>").unwrap()], Some("glm47"), Some(cfg)).unwrap();
        let gate = |ebnf: &str| {
            let h = g.gc.compile(&GrammarSpec::Ebnf(ebnf.into())).unwrap();
            let mut gate = ReasoningGate::new(h, Arc::clone(g.reasoning.as_ref().unwrap()), true);
            gate.accept_tokens(&[open, think]).unwrap();
            gate
        };
        let allowed = |gate: &ReasoningGate, t: u32| {
            let mut row = vec![0u32; gate.words()];
            gate.fill_mask(0, &mut row).unwrap();
            row[t as usize / 32] >> (t % 32) & 1 == 1
        };
        let prose = tok.encode_plain("Based").unwrap()[0];
        let x = tok.encode_plain("x").unwrap()[0];

        // The answer cannot start with a newline: only the plain `>` ends the tag.
        let mut strict = gate("root ::= \"x\"");
        assert!(!allowed(&strict, close_newline) && allowed(&strict, close) && allowed(&strict, prose));
        assert_eq!(strict.validate_draft(&[close_newline, prose]).unwrap(), 0);
        strict.accept_token(close).unwrap();
        assert!(strict.in_generation() && allowed(&strict, x) && !allowed(&strict, prose));

        // It can: the newline counts as the answer's first character.
        let mut newline = gate("root ::= \"\\n\" \"x\"");
        assert_eq!(newline.validate_draft(&[close_newline, x, prose]).unwrap(), 2);
        newline.accept_token(close_newline).unwrap();
        assert!(newline.in_generation() && allowed(&newline, x) && !allowed(&newline, prose));
    }
}
