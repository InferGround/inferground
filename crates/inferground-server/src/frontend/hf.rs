//! Glue to the format layer (`inferground-hf-tokenizer`, `inferground-grammar`):
//! HF tokenizer and chat formats, SGLang 0.5.22 reasoning and tool parsers,
//! and llguidance grammar handles behind the frontend seams.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use inferground_backend::{GrammarHandle, ModelProfile};
use inferground_grammar::dsml_tool_grammar::{dsml_tool_lark, DsmlDialect};
use inferground_grammar::gate::ReasoningGate;
use inferground_grammar::glm_tool_grammar::glm47_assistant_lark;
use inferground_grammar::hy4_tool_grammar::{hy4_tool_lark, Hy4Choice, Hy4Tool};
use inferground_grammar::tool_tags::{tool_tag_lark, TagChoice, TagStyle, TagTool};
use inferground_grammar::{GrammarCompiler as HfGrammarCompiler, GrammarHandle as HfHandle, GrammarSpec};
use inferground_hf_tokenizer::chat::EffortProfile;
use inferground_hf_tokenizer::parse::reasoning::{reasoning_config, ReasoningOptions, ReasoningParser as HfReasoningParser};
use inferground_hf_tokenizer::parse::tool::{tool_call_id, ToolCallParser};
use inferground_hf_tokenizer::{ChatFormat, ChatFormatter, HfTokenizer, IncrementalDetokenizer};
use serde_json::Value;

use super::codec::{Rendered, TextCodec, TokenDecoder};
use super::parse::{ParseCtx, Parsers, ReasoningFactory, ReasoningParser, Split, ToolCallChunk, ToolFactory, ToolOut, ToolParser};
use super::{Constraint, GrammarCompiler};

/// HF tokenizer + the checkpoint's chat format.
pub struct HfCodec {
    tok: Arc<HfTokenizer>,
    fmt: ChatFormatter,
    vocab: u32,
}

impl HfCodec {
    /// Load from a checkpoint directory.
    pub fn load(dir: &Path, config: &Value, reasoning_parser: Option<&str>, image_token_id: Option<u32>) -> Result<Self> {
        let tok = HfTokenizer::from_dir(dir).map_err(|e| anyhow!("{e}"))?;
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
        Ok(Self { tok: Arc::new(tok), fmt, vocab })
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
        let name = name.to_string();
        let f: ToolFactory = Arc::new(move |cx: &ParseCtx| {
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
}

/// The constraint SGLang builds: 0.5.22 for GLM; for DSML the Pro reference,
/// SGLang 297e54fd, whose xgrammar tag reads an absent `strict` as true (a
/// forced call then constrains those tools' parameters; only an explicit
/// `strict: false` leaves them free). tool_choice auto stays unconstrained
/// without an explicit `strict: true`, as in both.
fn tool_plan(family: ToolFamily, t: &super::ToolConstraint) -> ToolPlan {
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
        ToolFamily::Hy4 => unreachable!("handled above"),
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
        ToolFamily::Hy4 => unreachable!("handled above"),
    }
}

/// llguidance compiler over the checkpoint's `tokenizer.json`, with the
/// SGLang 0.5.22 tool-call constraints and the reasoning gate.
pub struct HfGrammar {
    gc: HfGrammarCompiler,
    tools: Option<ToolFamily>,
    /// Encoded reasoning end tag (`</think>`); empty without a reasoning parser.
    think_end: Vec<u32>,
}

impl HfGrammar {
    /// Build from the tokenizer file, the model vocabulary, the EOS set, the
    /// tool parser and the encoded reasoning end tag.
    pub fn load(tokenizer_json: &Path, vocab: u32, eos: &[u32], tool_parser: Option<&str>, think_end: Vec<u32>) -> Result<Self> {
        let json = std::fs::read_to_string(tokenizer_json).with_context(|| format!("read {}", tokenizer_json.display()))?;
        let gc = HfGrammarCompiler::from_tokenizer_json(&json, Some(vocab as usize), eos)?;
        let tools = match tool_parser {
            Some("glm47") => Some(ToolFamily::Glm),
            Some("deepseekv4") => Some(ToolFamily::Dsml(DsmlDialect::V4)),
            Some("deepseekv41") => Some(ToolFamily::Dsml(DsmlDialect::V41)),
            Some("hunyuan") => Some(ToolFamily::Hy4),
            _ => None,
        };
        Ok(Self { gc, tools, think_end })
    }

    /// The constraint applies only after the reasoning block (SGLang
    /// `ReasonerGrammarObject`), when the model has a reasoning parser.
    /// `block_eos` refuses EOS while reasoning (a forced tool_choice with
    /// `forced_tool_block_eos_in_reasoning` on, or `ignore_eos`).
    fn gated(&self, h: HfHandle, force_reasoning: bool, block_eos: bool) -> GrammarHandle {
        if self.think_end.is_empty() {
            GrammarHandle::new(h)
        } else {
            GrammarHandle::new(ReasoningGate::new(h, self.think_end.clone(), force_reasoning).block_eos_while_reasoning(block_eos))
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
    let codec = HfCodec::load(dir, &config, profile.reasoning_parser.as_deref(), profile.vision.as_ref().map(|v| v.image_token_id))?;
    // A model with its own preprocessor owns `profile.vision.params`.
    let vision = match image_hook {
        Some(_) => None,
        None => match super::vision::VisionPipeline::from_profile(profile, codec.vocab_size()) {
            None => None,
            Some(v) => Some(Arc::new(v.map_err(|e| anyhow!("vision profile: {e}"))?)),
        },
    };
    let think_end = match profile.reasoning_parser.as_deref().and_then(reasoning_config) {
        Some(cfg) => codec.encode(cfg.end, false)?,
        None => Vec::new(),
    };
    let grammar = HfGrammar::load(
        &profile.tokenizer.tokenizer_json,
        codec.vocab_size(),
        &profile.eos_token_ids,
        profile.tool_parser.as_deref(),
        think_end,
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

    /// GLM stays on SGLang 0.5.22: an absent `strict` is not strict.
    #[test]
    fn glm_tool_plans_keep_0_5_22() {
        for choice in ["auto", "required", "named"] {
            assert_eq!(tool_plan(ToolFamily::Glm, &constraint(&[None, Some(false)], choice)), ToolPlan::GlmWholeTurn, "{choice}");
        }
        let plan = tool_plan(ToolFamily::Glm, &constraint(&[Some(true), None], "auto"));
        assert_eq!(schemas(&plan), Some(vec![true, false]));
    }
}
