# inferground-hf-tokenizer: the text layer of the serving front end

This crate provides all the text processing the serving front end needs. It
reads only the standard Hugging Face files of a checkpoint directory and
depends on no other `inferground-*` crate. Grammar-constrained decoding lives in
the sibling crate `inferground-grammar`.

The reference implementation is SGLang 0.5.22 (Python). Every component is a
port of the code SGLang 0.5.22 runs, or is checked against it with the parity
fixtures described below.

## Modules

`inferground-hf-tokenizer`:

| Module | Contents | Source |
|---|---|---|
| `tokenizer` | `HfTokenizer`: loads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`; `encode` / `decode` match the transformers fast tokenizer | HF `tokenizers` 0.23.2 (Apache-2.0) |
| `detok` | `IncrementalDetokenizer`: incremental detokenization, including byte fallback and characters split across tokens | the algorithm of SGLang 0.5.22 `DetokenizerManager` |
| `jinja` | An HF-compatible minijinja environment (`trim_blocks` / `lstrip_blocks`, loop controls, pycompat, `tojson`, Python-style printing) | the filter set of dynamo-renderer 7.1.1 |
| `chat` | `ChatFormatter`: request JSON -> prompt text and token ids; formats `Jinja` (GLM-5.x and other template checkpoints), `DeepSeekV4`, `DeepSeekV41` | Jinja: context construction from sglang-processor `glm53.rs` (297e54fd) with SGLang 0.5.22's pydantic serialization rules; DeepSeek: SGLang 0.5.22 `encoding_dsv4.py`, `encoding_dsv41.py`, `serving_chat.py` |
| `parse::reasoning` | `ReasoningParser`: `glm45`, `deepseek-v4`, `deepseek-v41` | sglang-processor `think/` (297e54fd), checked section by section against 0.5.22 `BaseReasoningFormatDetector` |
| `parse::tool` | `ToolCallParser`: `glm47`, `deepseekv4`, `deepseekv41`; streaming and non-streaming, and emits arguments still unsent at the end of a stream | DSML: sglang-processor `deepseek_v4.rs` (297e54fd); glm47: port of 0.5.22 `glm47_moe_detector.py` |

`inferground-grammar`:

| Module | Contents | Source |
|---|---|---|
| `handle` | `GrammarCompiler`, `GrammarHandle`: `u32` bitmap rows, per-token accept, rollback, draft validation, draft-chain masks; json_schema, json_object, regex, lark, ebnf | llguidance 1.9.1 `Matcher`, with the semantics of SGLang 0.5.22 `llguidance_backend.py` |
| `gate` | `ReasoningGate`: defers a constraint until the reasoning section ends | port of SGLang `ReasonerGrammarObject` (without strict thinking); finds the end of the reasoning by text, as the parser does (`reasoning_markers`) |
| `batch` | `fill_rows_par`, `fill_draft_rows_par`: multi-row mask filling on an explicit thread count | |
| `hf_env` | HF `tokenizer.json` -> the toktrie token byte table | `toktrie_hf_tokenizers` 1.9.1 (MIT) |
| `gbnf` | GBNF -> Lark | llguidance 1.9.1 `gbnf_to_lark.py` (MIT) |
| `glm_tool_grammar` | Whole-turn constraint for GLM requests with tools: SGLang's GBNF byte for byte, and a native llguidance version | SGLang 0.5.22 `generate_glm_grammar` |
| `dsml_tool_grammar` | DSML tool-call constraint for `required` / named `tool_choice` | equivalent of SGLang's built-in DeepSeek structural tags |
| `json_tool_schema` | JSON-array constraint of forced tool calls (MiMo), and xgrammar's schema readings made explicit for llguidance | SGLang 0.5.23 `get_json_schema_constraint` |

Every ported file names its upstream path and commit in its header.

## Format families (as SGLang 0.5.22 assigns them)

| Model | Chat encoding | Tool parser | Reasoning parser | Tokenizer |
|---|---|---|---|---|
| GLM-5.3 | the checkpoint's `chat_template.jinja` (SGLang treats it as always-reasoning) | `glm47` | `glm45` | checkpoint |
| DeepSeek-V4-Pro | `dsv4` (the effort profile follows the checkpoint's `encoding/encoding_dsv4.py`; Pro uses the preview profile) | `deepseekv4` | `deepseek-v4` | checkpoint |
| DeepSeek-V4.1-Flash | `dsv41`, with the two changes of the checkpoint's own encoder (see Known deviations) | `deepseekv41` (tags with a leading space) | `deepseek-v41` | the checkpoint's HF repository `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Hy4 | the checkpoint's `chat_template.jinja`, with SGLang 74c6c8e's request handling (`ChatFormat::Hy4`) | `hunyuan` | `hunyuan` (with the template's `hunyuan_effort` toggle) | checkpoint |
| MiMo-V2.6-Flash | the checkpoint's `chat_template.jinja`, with SGLang 0.5.23's request handling | `mimo` | `mimo` | checkpoint |

V4.1-Flash needs the tokenizer of that repository (sha256 `c90dfa01...`;
the parity test `deepseek_v41_uses_the_hf_release_tokenizer` checks it). An earlier tokenizer
revision lacks `<|System|>` (128799) and `<|deepseek_image|>` (129264), where
the bars are the fullwidth U+FF5C; with it, 44 of 62 upstream SGLang V4.1
fixtures tokenize differently.

## Why SGLang 0.5.22, and how it differs from upstream SGLang

Upstream SGLang (commit 297e54fd, 2026-10-28) renders DeepSeek prompts through
deepseek-recipe. Re-running upstream's fixture requests through 0.5.22 gives
different prompts for 23/39 DSV4, 17/59 V4.1 and 19/89 GLM cases. The
differences:

| Family | Main differences |
|---|---|
| GLM (Jinja) | Tool serialization: 0.5.22 emits `description`, `name`, `parameters` in pydantic declaration order and keeps `description: null`; upstream keeps the client's order. Also `clear_thinking`, `tool_reference`, float printing, effort defaults |
| DSV4 | Named `tool_choice`: 0.5.22 still renders every tool, upstream only the chosen one; tools carry `strict: false`; multi-part text is joined with a space in 0.5.22 and with `\n\n` upstream; placement of mid-conversation system messages; effort profile text |
| V4.1 | Tool payload format; an integer budget in the kwargs is turned into a float by pydantic and falls back to the default 75 outside [0, 0.99]; position of task and tool results; image placeholders; continuation |

The DeepSeek path therefore ports the 0.5.22 Python encoders instead of
depending on deepseek-recipe. Per module:

- reasoning parser: sglang-processor `think/`, identical in logic to 0.5.22;
- DSML detector: sglang-processor's version, checked against 0.5.22 `deepseekv32_detector.py`;
- glm47 detector and DeepSeek encoders: ports of the 0.5.22 Python;
- Jinja path: sglang-processor `glm53.rs` context construction, with 0.5.22's pydantic tool serialization.

## Validation

- Python generators run SGLang 0.5.22's own code (`OpenAIServingChat`,
  `DetokenizerManager`, `FunctionCallParser`, `ReasoningParser`) and
  llguidance 1.9.1 on the checkpoint's tokenizer and template files, and
  write JSON fixtures: `tests/parity/gen_{tokenize,chat,parsers}.py` here and
  `gen_grammar.py`, `gen_tool_grammar.py`, `gen_tool_constraints.py` in
  `inferground-grammar/tests/parity/`.
- Rust parity tests compare against those fixtures: `tests/parity.rs` here,
  `tests/hf_parity.rs`, `tests/glm_tool_grammar.rs` and
  `tests/tool_constraints.rs` in `inferground-grammar`.
- Checkpoint directories come from `IG_PARITY_GLM_DIR`,
  `IG_PARITY_DEEPSEEK_V4_DIR` and `IG_PARITY_DEEPSEEK_V41_DIR`. A family whose
  variable is unset, or whose `tokenizer.json` differs from the one the fixture
  was generated with, is skipped with a message. `IG_PARITY_REQUIRE=1` turns an
  unset variable into a failure.
- Coverage:
  - per family, 1,000 encode/decode round trips (Chinese, emoji, code; one in
    ten with special tokens), and streaming detokenization in random steps of
    1-4 tokens;
  - per family, 55 template cases (single and multi turn, system, tools,
    named / required / none `tool_choice`, tool round trips,
    `continue_final_message`, each with thinking on and off, plus effort
    profiles);
  - about 15 tool-call and reasoning cases per parser, each split per
    character, per token and at random;
  - grammar masks: six constraints per family, comparing the mask digest at
    every token, draft-chain masks and the token table digest;
  - tool_choice constraints against xgrammar (see below): without a strict
    tool GLM 9 cases, DSV4 and V4.1 5 each; with one, GLM 11, DSV4 and V4.1
    9 each (auto, required, named, single call, mixed strict and non-strict
    tools, a tool with a pattern, a length range, a `$ref`, a nullable
    string and extra parameters, and markers spelled with text tokens
    instead of their added tokens, in both families);
  - DeepSeek `response_format` prompts against the Pro reference, SGLang
    297e54fd (`gen_chat_pro297.py`, run under that SGLang): DSV4 16 cases,
    V4.1 24 (json_schema shapes, json_object, system message, tools, multi
    turn, continuation, V4.1 with thinking).

### V4.1-Flash against DeepSeek's official encoder

The checkpoint's HF repository, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, ships
its own encoder (`encoding/encoding.py`, sha256 `13231c59...`) with five golden
cases (`encoding/tests/test_input_N` -> `test_output_N`). This crate follows
that encoder on V4.1. The first three rows below were measured against an
earlier revision of the encoder whose golden cases are the same files.

| Check | Result |
|---|---|
| The five golden cases through the official `encoding.py` and through SGLang 0.5.22 `encoding_dsv41` | both 5/5 byte-identical (`tests/parity/check_official_v41_goldens.py`) |
| The five golden cases through this crate's encoder | 5/5 (unit test `chat::deepseek::tests::v41_official_golden_cases`, which reads `IG_PARITY_DEEPSEEK_V41_DIR`) |
| Encoder-level differential: the messages of this crate's 55 template cases and of upstream SGLang's 62 V4.1 cases, in chat and thinking modes, at four effort settings, official encoder vs 0.5.22 | 944/976 identical (`tests/parity/check_official_v41_differential.py`) |

All 32 differences come from two kinds of invalid input; every valid input
renders identically:

| Input | Official encoder | SGLang 0.5.22 (followed here) |
|---|---|---|
| `developer` role | raises `Unknown role: developer` | renders it as a user turn |
| A historical tool call whose arguments are `null` or not valid JSON | tolerant: parses up to two levels of JSON strings, else wraps the value as `{"arguments": value}` | the server returns 400 (`normalize_assistant_tool_call_arguments(strict=True)`) |

These are request validation policies, not the format the model sees. Should
the reference move to upstream SGLang, which adopted the official tolerant
behaviour, only the strict parsing in `message_dump` and
`encode_arguments_to_dsml` changes.

Request-level parity with the current encoder: `tests/parity/gen_chat_official_v41.py`
records 306 requests (targeted cases for tool-result turns, images in tool
results and in user content, plus every plain request of the 0.5.22 chat
fixture) in chat and thinking mode at three efforts, and the parity test
`chat_matches_the_official_v41_encoder` matches all of them in prompt text,
tokens and image order. Requests the serving layer rewrites first (a trailing
assistant message, which SGLang folds into the user turn) stay with the 0.5.22
fixture. The repository's `chat_template.jinja` (sha256 `95b7033a...`) renders
the same 306 prompts byte for byte when `thinking_mode` and `reasoning_effort`
are passed explicitly; its own defaults (thinking on, OpenAI effort names) are
not used here.

### Token-first encoding: which semantics apply

V4.1 tokenizes as the encoder of HF `deepseek-ai/DeepSeek-V4.1-Flash-1214`
does (`tokenize_prompt`, which that release adds; its prompt text is the
-1017 encoder's, byte for byte). The rendered `Prompt` keeps the byte ranges
of the control tokens the template writes: BOS, `<|System|>`, `<|User|>`,
`<|Assistant|>`, `<|latest_reminder|>`, the task tokens, `<think>` /
`</think>`, EOS, the DSML token and the image token of a real image block.
Those are encoded by id; the text between them is encoded with
`HfTokenizer::encode_plain` (no added vocabulary). So a special-token spelling
a client writes stays text: in user text, a system prompt, a tool result, a
tool schema, a tool name, or anywhere else outside assistant output. In
assistant content, reasoning, tool-call arguments and the continuation prefix
the eight grounding markers (`<|ref|>`, `<|/ref|>`, `<|box|>`, `<|/box|>`,
`<|point|>`, `<|/point|>`, `<|polygon|>`, `<|/polygon|>`) are control tokens
as well, as the model writes them there; every other spelling stays text.

A request with no special-token spelling in what the client sends gets
exactly the ids of the earlier whole-text encode (parity test
`v41_ordinary_requests_keep_their_token_ids` on the four V4.1 chat fixtures,
and the golden unit test on DeepSeek's five cases). Requests that do spell
one get other ids:

| Input | Now (-1214 encoder) | Before (whole-text encode, SGLang 0.5.22) |
|---|---|---|
| `special_token_text`: user content spells `<\|User\|>`, `</think>` | encoded as characters | recognized as control tokens, so a client could forge turns |
| A tool result, system prompt or tool description that spells EOS, `<\|Assistant\|>` or the DSML token | encoded as characters | control tokens |
| `continuation_bos`: the continuation prefix starts with the BOS spelling | kept as text | prefix encoded alone with the leading BOS id removed |
| Grounding markers in user text | encoded as characters | control tokens |
| Grounding markers in assistant content, reasoning or tool-call arguments | control tokens | control tokens (unchanged) |

The image placeholder in text is still rejected, as both encoders do.

DSV4 (Pro) tokenizes the same way, following its reference's encoder:
SGLang 297e54fd and 0.5.23 encode the `dsv4` spec with deepseek-recipe 0.2.0,
which is token first. The one difference from V4.1: in tool-call arguments
the grounding markers stay text (recipe treats only assistant content,
reasoning and a continued assistant message as assistant output). The Pro
tokenizer has no `<|System|>` or image token, and V4 renders neither, so their
spellings are text wherever a client writes them. The table above applies to
DSV4 too, except the row on tool-call arguments. Ordinary requests keep their
ids bit for bit (`v4_ordinary_requests_keep_their_token_ids` on the 0.5.22,
297e54fd and recipe fixtures).

Before, DSV4 tokenized the whole text as SGLang 0.5.22 does; vLLM 0.32
(`tokenizers/deepseek_v4.py`) still does, so special-token spellings in user
text and tool results become control tokens there.

Request-level parity with recipe: `tests/parity/gen_chat_pro_recipe.py`
writes special-token spellings into each client field (user text, a system
prompt, a tool result, a tool description, assistant content, reasoning,
tool-call arguments, a continued assistant message), thinking off and on, and
the parity test `pro_chat_matches_the_sglang_recipe` matches all 180 in text
and tokens. Three things in recipe's text differ from the Pro checkpoint's own
encoder, which the V4 renderer follows: recipe writes a reasoning-effort
preamble in thinking mode, writes a tool schema as name, description,
parameters where the encoder sorts the keys and adds `"strict": false`, and in
thinking mode closes the reasoning block before a continued assistant
message. The generator puts the encoder's text in the first two places and
re-encodes those runs as recipe encodes ordinary text (after checking that
this reproduces recipe's own ids for its text), and leaves out continued
messages in thinking mode. `tests/v4_literal_text.rs` checks the rule with a
stand-in tokenizer, without a checkpoint.

Competitors on V4.1 (12-15): SGLang 0.5.23 (deepseek-recipe 0.2.0) encodes
client text token-first in the same way, except that it leaves grounding
markers in tool-call arguments as text; vLLM 0.32 (`tokenizers/deepseek_v41.py`)
encodes the whole rendered text, so special-token spellings in user text, tool
results and system prompts become control tokens there.

Request-level parity with the -1214 encoder:
`tests/parity/gen_chat_official_v41_1214.py` records 546 requests (those of
the -1017 fixture, the requests of the -1214 `test_encoding.py` tokenization
tests, and special-token spellings written into every client field) and the
parity test `chat_matches_the_v41_1214_encoder` matches all of them in text,
tokens and image order. `tests/parity/gen_encoder_official_v41_1214.py`
records the `encode_messages` calls of the -1214 `test_encoding.py` itself;
the unit test `chat::deepseek::official_1214_tests` matches all 35 of the
calls the serving path can make. `tests/v41_literal_text.rs` checks the rule
with a stand-in tokenizer, without a checkpoint.

### Hy4: SGLang 74c6c8e

Hy4's reference is SGLang 74c6c8e, launched with `--reasoning-parser auto
--tool-call-parser auto`, which resolve to `hunyuan` on this checkpoint (the
fixtures record it). Where that release differs from 0.5.22, Hy4 follows it
and the other families keep 0.5.22:

- tool schemas keep the client's key order, and `strict` appears only when set;
- `reasoning_effort` is normalized as `normalize_hunyuan_reasoning_effort`
  does (none and no_think to `no_think`; minimal and low to `low`, which the
  template rejects with a 400; medium, high, xhigh and max to `high`; `high`
  when unset), and the request reasons unless it is `no_think`;
- image parts render as the template's own image tokens, one pad per image,
  with the URLs in `RenderedPrompt.images`; the backend expands each pad;
- roles outside SGLang's request model are rejected.

The `hunyuan` tool parser ports `HunyuanDetector` for the Hy4 dialect (no
`<tool_sep>`), with the checkpoint's `:opensource` token suffix. The
`inferground-grammar` constraint `hy4_tool_lark` is its `get_structural_tag`:
tool_choice required and named always, auto with a strict tool, argument keys
constrained and values free text without the Hy4 structural tokens.

Parity, when `IG_PARITY_HY4_DIR` names the checkpoint: 51/51 chat requests
(`gen_chat_hy4.py`), 196/196 parser cases (`gen_parsers_hy4.py`), 1000/1000
tokenizer round trips, and 11/11 tool-constraint walks against xgrammar 0.2.7
(`gen_tool_constraints_hy4.py`). `gen_chat_hy4_vllm.py` records vLLM 5790aa8
on the same requests as a secondary reference; it is not a test target.

### MiMo: SGLang 0.5.23

MiMo-V2.6-Flash's reference is SGLang 0.5.23, launched with
`--reasoning-parser mimo --tool-call-parser mimo`. Its architecture matches no
encoder, so it renders through the checkpoint's own template (`ChatFormat::Jinja`);
the `mimo` reasoning parser selects 0.5.23's request handling for it:

- tool schemas keep the client's key order, and `strict` appears only when
  set; the tool's own `defer_loading: null` stays in the dump;
- roles outside SGLang's request model are rejected;
- the template thinks unless `chat_template_kwargs.enable_thinking` is false,
  but the parser forces reasoning only when it is true
  (`explicit_enable_thinking`); otherwise the model opens `<think>` itself and
  the parser still separates it. A `<tool_call>` also ends the reasoning.
- On `/v1/messages`, a `thinking` block sets only `enable_thinking` (true for
  any type but disabled); without one nothing is set and the template's
  default, thinking, applies.

The `mimo` tool parser ports `MiMoDetector`: values are `html.unescape`d
(`py_html`, CPython's tables) and typed by the parameter's schema `type`,
never whitespace-stripped; streaming emits a call once its `</tool_call>`
arrives. SGLang has no structural tag for it: tool_choice required and named
force a JSON array of calls instead, parsed apart from the `mimo` parser, and
InferGround does the same (see tool_choice constraints below).
Image, video and audio parts are refused for now.

Parity, when `IG_PARITY_MIMO_DIR` names the checkpoint: 40/40 chat requests
(`gen_chat_mimo.py`), 212/212 parser cases (`gen_parsers_mimo.py`),
1000/1000 tokenizer round trips, and 11 forced-call walks (325 steps) against
xgrammar's masks (`gen_tool_constraints_mimo.py`). Without a checkpoint: the
13 forced-call schemas, and the JSON-array parser on 24 outputs (whole, and
streamed in three chunkings) plus 440 partial-JSON prefixes
(`gen_parsers_json_array.py`). `gen_chat_mimo_vllm.py` records vLLM 0.32 on
the same requests as a secondary reference; it is not a test target.

## Known deviations

- MiMo, tool_choice required or named: the JSON-array schema runs on
  llguidance, not xgrammar. Where the schema forces the next text (a fixed
  key, a one-value enum) llguidance allows only the longest token that spells
  it, xgrammar also its shorter prefixes (the text is the same); an `integer`
  may be `-0`, which xgrammar refuses; strings refuse the `\/` escape and a
  lone low surrogate escape, which xgrammar allows. SGLang also refuses (as an
  invalid grammar) schemas with keywords xgrammar would ignore, such as
  `uniqueItems` or `not`; llguidance enforces or refuses them itself.
- V4.1-Flash follows the checkpoint's own encoder (HF
  `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `encoding/encoding.py`) where it
  differs from SGLang 0.5.22 and 297e54fd, which render as an earlier
  revision of that encoder did:
  - A user message holding only tool results does not start a new turn. With
    thinking on and no `tools` in the request, the reasoning of the current
    turn's earlier assistant messages (before their tool calls) stays in the
    prompt; SGLang drops it and leaves `</think>`. With `tools`, all of them
    keep it.
  - Tokens follow the -1214 encoder's `tokenize_prompt` (see Token-first
    encoding): special-token spellings in client text stay text, where
    SGLang 0.5.22 recognizes them as control tokens. Requests without such a
    spelling tokenize as before.
  - Images are collected after tool results are sorted into call order, so
    the image list follows the placeholders in the prompt. SGLang collects
    them in message order first; with parallel tool results that arrive out
    of call order and carry images, its image list is in a different order
    from the placeholders.
  The 0.5.22 and 297e54fd chat fixtures contain neither case and still match.
- DSV4 tokens follow deepseek-recipe's token-first encode (see Token-first
  encoding): special-token spellings in client text stay text, where SGLang
  0.5.22 recognizes them as control tokens. Requests without such a spelling
  tokenize as before. A request that sets `task` and continues the final
  assistant message is the exception: SGLang 0.5.23 appends that message
  after the task tokens with a whole-text encode, and InferGround encodes it
  as any continued assistant message.
- DeepSeek (DSV4 / V4.1) follows its reference, SGLang 297e54fd, instead of
  0.5.22 in three places. A `response_format` of type `json_schema` writes its
  schema into the leading system message, through the encoder's own
  `response_format_template` ("## Response Format: ... {schema}", after the
  tools). A `json_object` one does the same: DSV4 appends "You are a helpful
  assistant designed to output JSON.\n## Response Format:\n\nReply with JSON
  object ONLY." to the system text, V4.1 writes `{"type": "json_object"}`
  through the schema template; with `continue_final_message` and a trailing
  assistant message a `json_object` request is rejected, as in 297e54fd.
  0.5.22 leaves the prompt as it is in both cases. A tool without `strict`
  counts as strict in the tool-call tag (see "Two semantics" below).
- Other 297e54fd differences that InferGround does not follow: with thinking on
  and no effort, DSV4 adds the maximum-effort preamble (the Pro checkpoint's
  own encoder does not); DSV4 tools are written in the client's key order
  without `strict` (0.5.22: sorted, `"strict": false`); a developer message
  is rendered as system text (on DSV4 moved into the leading system
  message), where 0.5.22 renders it as a user turn.

- The reasoning gate finds the end tag by its text, as the reasoning parser
  does, not by its token ids. A model can spell `</think>` with ordinary
  tokens (`</`, `think`, `>`). SGLang (0.5.22 to 1.0.1) then ends the
  reasoning in its parser but not in its constraint, and the whole answer goes
  out unconstrained; so does vLLM 0.35.0 with its Hy4 parser, while its GLM
  parser leaves the answer in the reasoning. Here the constraint starts at
  the spelled tag too. A token that ends the tag and carries more text (`>`
  and a newline) is allowed only if the constraint takes that text as the
  start of the answer. With the tag as its one added token, the masks are
  those of the id-based gate.
- A tool-call start inside the reasoning block also ends it for the parser.
  The gate follows, as SGLang 1.0.1 does (0.5.22 does not): the constraint
  takes over from the marker, or, if it cannot start with one (`json_schema`,
  regex), the token that would complete the marker is refused while
  reasoning. SGLang leaves DeepSeek's marker out, which counts only at the
  start of a line; the gate covers it. The GLM whole-turn grammar has no gate
  and is not affected.
- Opt-in, off by default: `[scheduler] forced_tool_block_eos_in_reasoning =
  true` (`--config`; `--print-config` and `/get_server_info` show it). With a
  required or named tool_choice, the reasoning gate then refuses EOS while
  the answer is still reasoning; every other token stays allowed, and after
  `</think>` the tool-call constraint decides alone. SGLang (its
  `ReasonerGrammarObject`) and vLLM (`should_fill_bitmask`) both allow EOS
  there, so a forced request can end inside the reasoning block with no tool
  call (SGLang, GLM-5.3, strict named tool: 13 of 450). The non-strict GLM
  path does not have this gap: its whole-turn grammar covers the reasoning
  block. Blocking EOS turns such an ending into either a recovered call or,
  if the model never closes the reasoning block, a `length` finish at
  `max_tokens`; the default stays with SGLang until measurements decide. The
  key is a front-end setting and is not passed to the backend.

- DSML parameter values (`dsml_tool_grammar` and `tool_tags`, V4 and V4.1),
  deliberate and new (no SGLang grammar does this): raw parameter text holds
  neither the invoke nor the block closing tag (`</|DSML|invoke>`,
  `</|DSML|tool_calls>`; V4.1 with its spaced tag names). xgrammar allows
  them there, but SGLang's DSML tool-call parser drops the whole call when one
  sits inside a value. Other DSML markers stay allowed in values (a parameter
  opening tag inside a value is kept as text by the parser). JSON-typed
  values (V4.1 `string="false"`, strict JSON parameters) go through the JSON
  compiler and are not covered: a JSON string could still hold these tags.
  Parity: no case walks through such a token (asserted by the generator), and
  `value_marker_refusals` checks the refusals and the normal close on both
  paths and both dialects.
- Strict GLM tool parameters (`tool_tags`), deliberate: parameter text holds
  no GLM marker (`</tool_call>`, `<arg_key>`, `<tool_call>`, `</think>`, ...),
  as in SGLang's own whole-turn GLM grammar (`text_without_special_tokens`).
  xgrammar's strict `glm_4_7` tag only refuses `</arg_value>` there, but the
  tool-call parser splits on the marker text: a value such as
  `Berlin</arg_valu>\n</tool_call>...` passes that grammar and then ends the
  call mid-value (GLM-5.3, named strict: 4 of 150). The grammar now agrees
  with the parser; the cost is that a value cannot contain these strings,
  which could not round-trip anyway. A near miss without a marker
  (`</arg_valu>`) stays allowed, as in the whole-turn grammar. Parity clears
  such tokens from xgrammar's strict masks and checks the refusals against
  the whole-turn grammar (`value_marker_refusals`).
- Added tokens in a regex or EBNF constraint: a token whose definition says
  `"special": false` (`<tool_call>`, `<think>`) matches as its text, as with
  xgrammar, the default backend of SGLang 0.5.23 and vLLM 0.34.0. One that
  says `"special": true` is never allowed, as in vLLM: by default it is left
  out of the output, whose text would then not match. SGLang allows it. The
  text itself is always allowed, spelled with ordinary tokens. In the other
  constraints no added token matches as text, as with llguidance; but
  llguidance's Python package, for text it forces, allows only the added
  token and then rejects it, where this crate forces the spelled text.
- Strict tool parameters (`tool_tags`): JSON-typed values go through
  llguidance's JSON compiler, whose strings take neither the `\/` escape nor a
  raw U+007F (xgrammar's take both; the value can always be written without
  them). `format` on a top-level string parameter is not enforced. A raw value
  with a `pattern` or length range ends at the first closing tag. A top-level
  `allOf` allows any parameters.

- Integers wider than 64 bits, non-finite floats, `-0` and lone surrogates:
  Python keeps the original value; this crate takes a fallback path.
- `strftime_now` uses UTC.

## Interface

```rust
// inferground_hf_tokenizer
let tok = HfTokenizer::from_dir(weights_dir)?;          // encode(text, add_special) / decode(ids, skip_special) / vocab_size / eos_token_id / chat_template
let mut fmt = ChatFormatter::new(ChatFormat::from_model_config(&config_json), &tok, Some("glm45"))?;
fmt.set_effort_profile(EffortProfile::detect(weights_dir));  // DeepSeek-V4 only
fmt.set_image_token(Some(token));                       // V4.1 image input only
let p = fmt.render(&tok, &request_json, &default_chat_template_kwargs)?;
// p.token_ids -> the request's input ids; p.force_reasoning -> the reasoning parser; p.images -> multimodal input

let mut detok = IncrementalDetokenizer::new(&p.token_ids, skip_special_tokens);
let delta = detok.push(&tok, &new_ids)?;                // once per batch of new tokens (one or more)
let tail  = detok.finish(&tok, &last_ids, matched_stop, no_stop_trim)?;

let mut rp = ReasoningParser::new(reasoning_config("glm45").unwrap(),
                                  &ReasoningOptions { force_reasoning: Some(p.force_reasoning), ..Default::default() });
let (reasoning_delta, normal_delta) = rp.push(&delta);  // rp.finish() at the end of a stream; rp.parse(text) when not streaming
let mut tp = ToolCallParser::new("glm47", &tools_json).unwrap();
let (content_delta, calls) = tp.parse_stream_chunk(&normal_delta);
// At the end: tp.parse_stream_end(), then tp.unstreamed_arguments(); tp.parse_non_stream(text) when not streaming.
// ToolCallItem { tool_index, name (empty in argument deltas), parameters }; tool_call_id() gives "call_" + 24 hex digits.

// inferground_grammar
let gc = GrammarCompiler::from_tokenizer_json(&tokenizer_json, Some(config_vocab_size), &eos_ids)?;
let h: GrammarHandle = gc.compile(&GrammarSpec::JsonSchema(schema))?;   // also JsonObject / Regex / Lark / Ebnf
h.fill_mask(row, &mut bitmap)?;                         // gc.words() u32 per bitmap row
h.accept_tokens(&accepted)?; h.rollback(n)?; h.validate_draft(&draft)?; h.fill_draft_masks(base_row, &draft, &mut bitmap)?;

// Batches take each source by &mut and lend it to one thread at a time (sources are Send).
// Sources: GrammarHandle, ReasoningGate, and the backend's inferground_backend::GrammarHandle.
fill_rows_par(&mut [(&mut h as &mut dyn MaskSource, row), ...], &mut bitmap, gc.words(), threads)?;
fill_draft_rows_par(&mut [DraftRows { source: &mut request_grammar, base_row, draft }], &mut bitmap, gc.words(), threads)?;
```

Front-end behaviour to keep from SGLang 0.5.22:

- When a request has tools and `tool_choice != "none"`, SGLang sets
  `skip_special_tokens` to false.
- The reasoning parser's `force_reasoning` comes from
  `RenderedPrompt::force_reasoning`. The GLM-5.3 template always ends with
  `<think>`, so it is always true there.
- This crate enables serde_json's `preserve_order` for the whole workspace:
  tool schemas must keep the client's key order, as in Python. As a side
  effect, JSON the server emits keeps insertion order instead of sorting keys.
- `GrammarHandle` is `Clone + Send + Sync`; the front end and the backend can
  each hold one.

### `GrammarMatcher` (inferground-backend) and `GrammarHandle`

`GrammarMatcher` only requires `Send`: the backend may move a matcher to, or
lend `&mut` access to, whichever thread fills its masks, and calls on one
matcher never overlap.

| `GrammarMatcher` | `GrammarHandle` | Notes |
|---|---|---|
| `fill_mask(&mut [u32])` | `fill_mask(0, row)` | `row` is the row's slice, `words()` long |
| `accept` | `accept_token(t)` / `accept_tokens(ts)` | an EOS after the grammar stopped is recorded as the end (as in SGLang), not an error |
| `valid_prefix` | `validate_draft(&draft)` | the length of the draft's legal prefix; the state does not move |
| `rollback` | `rollback(n)` | an EOS accepted after the stop counts as one token |
| `fill_draft_masks(draft, rows)` | `fill_draft_masks(0, draft, rows)` | `draft.len() + 1` rows; rows after the first illegal draft token are left as they are; returns the accepted draft length; the state is unchanged afterwards. The trait has a default built on `valid_prefix` / `fill_mask` / `accept` / `rollback`; `GrammarHandle` and `ReasoningGate` do it in one pass |
| `is_terminated` | `is_terminated() \|\| is_stopped()` | `is_terminated()`: EOS accepted after the stop (SGLang's `finished`); `is_stopped()`: the grammar cannot advance and only EOS is allowed |
| `started` | `None` | `ReasoningGate`: a flag that turns true once an accepted token has started the grammar. The server reads it when a request ends; an answer that went on without its constraint is logged and counted (`inferground:constraint_not_started_total`) |
| `vocab_words` | `words()` (also `GrammarCompiler::words()`) | `ceil(n_vocab / 32)` |

## tool_choice constraints (native llguidance grammars)

### Two semantics: `function.strict`

As in SGLang and the OpenAI API, `function.strict` decides whether a tool's
**parameters** are constrained. The call format and the function name are
constrained either way. GLM follows SGLang 0.5.22. The DeepSeek models follow
their reference, SGLang 297e54fd: there an absent `strict` counts as true for
the tag (xgrammar's builtin tag reads it so), and only an explicit
`strict: false` leaves a tool's parameters free.

| Request | Constraint |
|---|---|
| No tool is strict, tool_choice `auto` | GLM: the whole-turn grammar (call format, names, and parameter keys and value types from the schema, as SGLang's GLM grammar does). DSML: none |
| No tool is strict, `required` / named | GLM: the whole-turn grammar. DSML: the model-native tag; the parameters of every tool without `strict` must satisfy its schema, those of `strict: false` tools are free (all free when every tool says `strict: false`) |
| Some tool is strict, any tool_choice (auto included) | The model-native tag (`glm_4_7`, `deepseek_v4`, `deepseek_v4_1`): strict tools' parameters must satisfy their schema (on DSML also tools without `strict`); the other tools' parameters are free; behind the reasoning gate |

- "Some tool is strict" looks at every offered tool, also when tool_choice
  names a non-strict one, as SGLang does.
- `strict` must be a boolean; anything else is a 400. A missing or `null`
  `strict` is false on GLM, true on DSML. "Some tool is strict" (which
  constrains tool_choice `auto`) needs an explicit `strict: true` on both.
- `function.parameters` is optional, as in the OpenAI API and SGLang
  (`Function.parameters: Optional[object] = None`): a tool without it reads
  as `"parameters": null`. The prompt renders it as `null` (pydantic's
  `model_dump`), not as an empty schema. The constraints read it as SGLang
  does: no parameter constraint on GLM (`parameters or {}`), the strict tags
  (xgrammar's `_get_function_parameters`) and Hy4; on MiMo's JSON array the
  empty object schema.
- 297e54fd rejects (400) a request that mixes strict and non-strict tools
  and a strict tool whose `required` does not list every property
  (deepseek-recipe's DeepSeek API rules); InferGround accepts both.
- `SGLANG_TOOL_STRICT_LEVEL` (treat every tool as strict) has no equivalent.

MiMo (SGLang 0.5.23) has no model-native constraint: tool_choice required
and named force a JSON array of `{"name", "parameters"}` objects
(`get_json_schema_constraint`), behind the reasoning gate; tool_choice auto
is unconstrained, `strict` or not. A named tool's array items say no `type`
and carry no `$defs`; for required, every tool's `$defs` are merged at the
root, and a name two tools define differently is a 400. Empty or `null`
parameters become `{"type": "object", "properties": {}}`. The forced output
is parsed apart from the `mimo` parser: streamed, as SGLang's
`JsonArrayParser` (names first, then argument deltas; unknown names are
dropped); whole, as one JSON value (an object counts as one call; names are
not checked; text that does not decode stays content, without calls).

Where SGLang 0.5.22 adds constraints, in detail:

- **GLM**: whenever a request has tools and none is strict, it adds
  `full_assistant_ebnf`, which covers the whole turn including the reasoning
  section and is not behind the reasoning gate. With a strict tool it adds
  xgrammar's `glm_4_7` structural tag instead, behind the reasoning gate.
- **DSV4 / V4.1**: with `required` or named `tool_choice`, it adds xgrammar's
  built-in structural tag (`deepseek_v4` / `deepseek_v4_1`), behind the
  reasoning gate when a reasoning parser is configured (active after
  `</think>`). With a strict tool it adds the same tag with the strict tools'
  schemas, and for tool_choice `auto` too (free text, then any number of
  call blocks, or one with `parallel_tool_calls` false). 0.5.22 passes
  `strict: false` for a tool without `strict`; 297e54fd leaves it out, and the
  tag then takes that tool's schema. InferGround does as 297e54fd.

Both only run on xgrammar in SGLang. This crate's versions:

| Constraint | Implementation | Reference |
|---|---|---|
| GLM whole turn | `glm_tool_grammar::glm47_assistant_lark` | xgrammar's masks for SGLang's own GBNF |
| DSV4 / V4.1 DSML | `dsml_tool_grammar::dsml_tool_lark` | xgrammar's masks for SGLang's own structural tags |
| With a strict tool (GLM, DSV4, V4.1) | `tool_tags::tool_tag_lark` | xgrammar's masks for SGLang's own structural tags with the strict schemas |
| MiMo forced calls | `json_tool_schema::tool_call_array_schema`, compiled as a `json_schema` after `llguidance_schema` | SGLang 0.5.23's schema, and xgrammar's masks for it |
| Reasoning gate | `gate::ReasoningGate` | unit tests |

`inferground-grammar/tests/parity/gen_tool_constraints.py` writes the reference
masks and `tests/tool_constraints.rs` compares them. Two kinds of token differ
by design and are left out of the comparison: special tokens (llguidance never
matches them as text; xgrammar lets some, such as `[MASK]`, through as text),
and byte tokens that are not valid UTF-8 on their own. All other tokens must
match at every step.

Three problems came up while writing the llguidance versions:

1. **SGLang's GLM GBNF is too complex for llguidance.** It spells "any text
   without a special marker" as a per-character automaton, which exceeds
   llguidance's Earley item limit (`ParserTooComplex`) on the first step, also
   when SGLang itself runs it on its llguidance backend. The native grammar
   uses one lexeme, `/(?s:.+)/ & ~/(?s:.*)(markers...)(?s:.*)/`, and one lexeme
   for JSON strings. The other rules match SGLang byte for byte and the
   language is unchanged.
2. **The markers are special tokens.** `toktrie_hf_tokenizers` marks added
   tokens of the form `<...>` (`</think>`, `<tool_call>`, ...) as special, and
   text literals do not match them. Each marker is written `"text" | <token>`.
3. **llguidance forces canonical tokenization.** When a grammar forces a piece
   of text, llguidance allows only its canonical tokenization. xgrammar does
   not, and it can trap the model: the DSML `>\n` gets split and the parameter
   close tag can no longer be written. The grammars declare
   `%llguidance {"no_forcing": true}` and leave tokenization to the model, as
   xgrammar does.

DSML parameter values use a lazy lexeme,
`value_closed[lazy]: /(?s:.*)</DSML parameter>/`: a greedy "text without the
close tag" lexeme would swallow `</DSML parameter` and leave the final `>`
unreachable.

Remaining differences from SGLang (xgrammar):

- **GLM markers spelled with text tokens (no longer a difference)**: the markers (`</think>`,
  `<tool_call>`, `</arg_value>`, ...) are added tokens with `special: false`,
  and the model can also spell them with ordinary tokens (`</` `arg` `_value`
  `>`); xgrammar matches the spelling as text. Wherever free text is followed
  by a marker, both grammars (whole-turn and strict tags) take the text and
  the spelled marker as one lazy lexeme, besides the text lexeme then the
  added token: a greedy text lexeme would take the spelling's first pieces
  and leave its `>` unreachable. (Before this, a spelled `</arg_value>` could
  not be closed: GLM-5.3 named strict calls then ended malformed or at
  `max_tokens`.) Parity covers spelled closes, keys, triggers and `</think>`.
  DSML's marker (`|DSML|`, also an added token with `special: false`) can be
  spelled the same way (`|` `DS` `ML` `|`); the DSML grammars were already
  safe, since their parameter values and the auto trigger are lazy lexemes
  that include the marker, and every other marker follows whitespace or a
  literal. Parity covers spelled DSML markers too.
- **DSV4 (V4 style)**: a JSON array or object parameter value containing a
  string that spells the close tag is rejected (any other text before the
  close tag is accepted).

Wiring (server side):

- **GLM**: `GrammarSpec::Lark(glm47_assistant_lark(enable_thinking, functions, required, parallel, |m| compiler.special_token(m).is_some()))`, without the reasoning gate.
  `functions` is every tool of the request, or only the named one; `required`
  is `tool_choice` `required` or named; `enable_thinking` comes from the
  kwargs and defaults to true.
- **DSML**: `GrammarSpec::Lark(dsml_tool_lark(dialect, names, named, parallel))`
  inside `ReasoningGate::new(handle, markers, prompt.force_reasoning)`, where
  `markers` is `compiler.reasoning_markers(end_tag, tool_start)`, built once
  per model from the reasoning parser's `TagConfig`.
- **With a strict tool** (either family, any tool_choice):
  `GrammarSpec::Lark(tool_tag_lark(style, tools, choice, parallel, |m| compiler.special_token(m).is_some()))`
  inside the reasoning gate. `tools` is every offered tool with its
  `parameters` and `strict`; `choice` is `Auto`, `Required` or `Named(name)`.
- **json_schema, regex and other plain constraints**: also inside the
  reasoning gate.
- **Conflicts (as in SGLang)**: `required` or named `tool_choice` together with
  `response_format` or regex returns 400; `auto` together with
  `response_format` uses only the `response_format` constraint.

## Sampling integration: MTP drafts and per-step cost

### Drafts across the mask

The handling matches SGLang's EAGLE grammar path:

- Drafts are not masked.
- At verify, `fill_draft_masks` computes K+1 mask rows along the draft chain:
  row i is the mask after the first i draft tokens; rows after the first
  illegal draft token allow everything. The masks apply to the target logits.

Correctness:

- **Greedy**: if draft i is illegal, the target is masked at row i and cannot
  pick it, so acceptance stops at i and the bonus token comes from row i,
  which is legal. The all-allow rows after it are never used.
- **Sampling (rejection sampling)**: an illegal draft has q = 0 on the target
  side and is always rejected; the residual distribution comes from the
  masked q, so the result is legal. Leaving the draft distribution p unmasked
  does not bias the result. One-hot (lookup) drafts behave the same.
- Accepted tokens and the bonus token go to `accept_tokens`.
  `fill_draft_masks` rolls back before it returns, so the matcher stays at the
  state the step started from.
- Behind `ReasoningGate`, rows before the draft crosses the end of the
  reasoning allow everything but the few tokens the gate refuses there (see
  the reasoning gate's differences above); later rows come from the inner
  grammar.

Timing: the masks depend only on the draft tokens, not on the target logits,
so they can overlap the **verify forward**; only the sampling kernel waits for
them. Order: launch the verify forward as soon as the drafts exist, compute
and upload the masks on the host meanwhile, then launch masked sampling. The
time budget is the verify forward.

### Measurements (real vocabularies, CPU)

Method: llguidance 1.9.1's Python interface (the same core `GrammarHandle`
runs), `nice -n 19`, 8 threads, on a host that was also running GPU jobs;
script `inferground-grammar/tests/parity/bench_masks.py`. Before every timed
fill all rows advance one token, so no mask comes from llguidance's state
cache.

| Family | Constraint | Compile (with first mask) | One row per step, mean / p99 | 256 rows, no drafts, mean (max) | 256 rows, K=3 draft chain, mean (max) |
|---|---|---|---|---|---|
| GLM | json_schema | 3.5 ms | 0.026 / 0.12 ms | 2.8 (10.1) ms | 6.0 (7.4) ms |
| GLM | json_object | 0.8 ms | 0.027 / 0.13 ms | 6.5 (11.8) ms | 18.7 (22.2) ms |
| GLM | regex | 1.5 ms | 0.049 / 0.19 ms | 2.1 (8.4) ms | 6.1 (12.4) ms |
| GLM | whole-turn tool constraint (4 tools) | 5.3 ms | 0.093 / 1.50 ms | 12.5 (57.7) ms | 11.8 (16.7) ms |
| DSV4 | json_schema | 1.6 ms | 0.022 / 0.13 ms | 2.2 (7.5) ms | 4.9 (7.0) ms |
| DSV4 | json_object | 0.8 ms | 0.023 / 0.13 ms | 5.7 (11.4) ms | 16.4 (19.1) ms |
| DSV4 | regex | 2.9 ms | 0.065 / 0.56 ms | 2.4 (10.0) ms | 8.7 (25.4) ms |
| DSV4 | DSML required | 1.8 ms | 0.187 / 1.14 ms | 10.9 (19.0) ms | 29.6 (32.8) ms |
| V4.1 | json_schema | 1.8 ms | 0.022 / 0.11 ms | 3.1 (9.7) ms | 6.1 (8.3) ms |
| V4.1 | json_object | 0.8 ms | 0.022 / 0.15 ms | 8.4 (23.8) ms | 23.5 (26.2) ms |
| V4.1 | regex | 4.6 ms | 0.126 / 0.60 ms | 4.0 (16.2) ms | 14.5 (46.0) ms |
| V4.1 | DSML required | 3.9 ms | 0.135 / 1.55 ms | 9.6 (21.7) ms | 21.5 (22.6) ms |

- Building the token trie from `tokenizer.json` happens once per process and
  takes about 0.5-1 s.
- One row costs 0.02-0.19 ms per step. Tool constraints reach a p99 of
  1-2 ms on the steps that enter a call block, where the lexer switches state
  often.
- The max column is noisy under host load (for example V4.1 regex, 46 ms).

### Budget at full batch

Worst case: 256 rows, all constrained, K=3 draft chains: 5-30 ms per step,
up to about 33 ms. Compared with a verify forward of about 44 ms:

| Case | Outcome |
|---|---|
| Masks overlap the verify forward | json_schema, regex and the GLM tool constraint take 10-35% of the window, DSML and json_object 50-75%. All fit, with little margin for DSML and json_object at full batch |
| No overlap (sampling waits for masks) | +5-30 ms per step (+12-70%): a bottleneck |
| No constrained rows | no cost; unconstrained rows must not enter the grammar path or upload a bitmap |

### Mitigations, in priority order

1. **Overlap**: launch the verify forward first, compute masks on the host,
   and hand them only to the sampling kernel. A backend that cannot overlap
   per row should turn overlap off for steps with constrained rows and count
   those steps.
2. **Skip the reasoning section**: rows still in the reasoning section call no
   llguidance code, and a row that allows everything needs no bitmap upload. Requests that reason first
   spend most steps there, so the real cost is far below the full-batch
   numbers above.
3. **Resident mask workers with matcher affinity** (next sections): about
   2.5x faster than scoped threads at 8 threads.
4. **Thread count**: `grammar_mask_threads` in `[scheduler]`, default 8
   (`DEFAULT_MASK_THREADS`). With resident workers, 16 threads is about 1.4x
   faster than 8 (tool constraints about 1.6x). A model should raise it only
   when its full-batch tool-constraint case does not fit inside the verify
   forward at 8 threads, and only after checking under GPU load that the
   mask threads do not disturb pinned launch threads.
5. **Bitmap upload**: `ceil(vocab/32)` u32 per row, about 19 KB; at 256 rows
   and K=3 that is 1,024 rows, about 19.8 MB, so use a pinned buffer. Upload
   only rows that are constrained and past the reasoning section.
6. **Over budget**: drop constrained rows to K=1; a draft-chain mask costs
   about 2-3x a single row.

### json_object draft chains do not scale with threads: allocator lock

| GLM vocabulary, 256 rows, K=3, warm | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| json_schema draft chain | 16.5 ms | 9.7 | 6.7 | 4.3 |
| json_object draft chain | 19.2 ms | 15.2 | 14.8 | 17.6 |
| json_object single-row fill (no drafts) | 16.5 ms | | | 3.9 (4.2x) |

- Per-row cost is normal: measured alone, a json_object draft chain costs
  0.057 ms on average (json_schema 0.042 ms) and at most 0.10 ms, so no row
  dominates. Repeating the same inputs with a warm lexer DFA does not scale
  either, so lazy DFA construction is not the cause.
- In the timed section, json_schema makes no futex calls. json_object makes
  10,763 in 18 calls, 9,470 of them on one address in libc's data segment;
  by glibc 2.39's layout this is the `main_arena` mutex (the libc had no
  symbols to confirm it). The rest are on per-thread arena locks. There are
  no mmap, munmap or brk calls in the timed section.
- With `MALLOC_ARENA_MAX=1` both constraints slow down as threads are added
  (8 threads: json_schema 43 ms, json_object 92 ms): the draft path allocates
  heavily.
- Mechanism (Python binding): the draft path advances and rolls back each
  matcher on a worker thread, while the matcher was created and advanced on
  another thread. glibc's `realloc`, and `free` of chunks above the tcache
  limit (1,032 bytes), lock the arena a chunk belongs to, so the workers queue
  on shared arena locks. json_object keeps more Earley state than json_schema
  and hits it more often. Single-row fills only read matcher state and scale.

### Rust measurements: scoped threads, mimalloc, resident workers

Bench: `inferground-grammar/examples/mask_bench.rs` and `mask_bench_mimalloc.rs`.
Per step and constrained row, the K+1 draft-chain masks and then accepting the
step's token; 256 rows, 8 timed steps, three vocabularies, json_schema,
json_object, regex and the tool constraint, K=3 and K=5 (24 cases). Ratios
are medians over the cases of the step time (mask fill + accept).

| Arm | What changes | vs. current, 8 threads | vs. current, 16 threads |
|---|---|---|---|
| (a) current | handles on the scheduler thread; `fill_draft_rows_par` lends them to scoped threads every step; the scheduler thread accepts | 1 | 1 |
| (b) mimalloc | (a) with mimalloc as the global allocator | 0.99 (0.54-1.53) | 1.18 |
| (c) resident workers | each handle owned by one resident worker that accepts and fills it | 0.43 (0.27-0.71) | 0.53 |
| (d) mimalloc + resident | (c) with mimalloc | 1.08 of (c) | 1.03 of (c), outliers up to 12x |

Variants of (c), measured in a second run:

| Variant | vs. (c) with rows shuffled over workers, 8 threads | 16 threads |
|---|---|---|
| handles created on the calling thread and moved to their workers | 1.01 | 0.99 |
| as above, plus a `deep_clone` on the worker on receipt | 1.00 | 0.97 |
| rows dealt to workers in order (copies of one start position on one worker) | 1.05 | 1.11 |

Conclusions:

- What matters is that **one thread performs every call on a given matcher**
  (accept, draft masks, rollback). Where the matcher was created does not
  matter: a handle compiled by the front end and moved to its worker is as
  fast as one compiled on the worker, and no re-homing copy is needed.
- mimalloc gives nothing measurable once handles stay on one thread, and
  slows several cases; the system allocator stays.
- Deal requests to workers so that load spreads evenly (least-loaded or
  round-robin at admission). Rows are not stolen between workers, so the
  busiest worker sets the step time; tool constraints have a heavy per-row
  tail (p50 0.016 ms, p99 about 1.1 ms).

Worst case at full batch (256 rows, all inside a tool call), resident
workers, mean (max) per step:

| Constraint | K | 8 threads | 16 threads |
|---|---|---|---|
| GLM whole-turn tool constraint | 3 | 16.8 (23.3) ms | 11.1 (16.5) ms |
| GLM whole-turn tool constraint | 5 | 19.5 (25.0) ms | 11.2 (14.7) ms |
| DSV4 DSML | 3 | 33.6 (39.5) ms | 20.9 (26.5) ms |
| DSV4 DSML | 5 | 48.0 (50.6) ms | 25.9 (30.1) ms |
| V4.1 DSML | 3 | 19.8 (23.0) ms | 12.9 (15.1) ms |
| V4.1 DSML | 5 | 30.1 (33.8) ms | 20.4 (24.5) ms |

json_schema, json_object and regex take 3-8 ms at 8 threads in every case.

### `MaskWorkerPool`: the resident mask workers

`inferground_grammar::pool::MaskWorkerPool` implements the above; backends use
it instead of writing their own pool. One pool per backend process:

```rust
let mut pool = MaskWorkerPool::new(spec.grammar_mask_threads());

// Admission: the matcher moves to the least-loaded worker for good.
let slot: MaskSlot = pool.admit(request.grammar.take().unwrap());

// Each verify step: the scheduler writes all-allow into the constrained rows,
// then one call accepts the tokens committed last step and writes the
// draft-chain masks (rows row ..= row + draft.len()) on the owning workers.
let rows = [StepRow { slot: &slot, accept: &committed, draft: &draft, row }];
let outcomes = pool.step(&rows, host_bitmap, words)?;            // blocks
// or: let (outcomes, r) = pool.step_with(&rows, host_bitmap, words, || launch())?;
// StepOutcome { accepted, poisoned, terminated, legal_draft }: end the request
// with an error when !accepted; unless poisoned, its rows were not written.

pool.release(slot);   // request finished or aborted
```

- Affinity is enforced by the types: `admit` takes the matcher by value,
  `MaskSlot` gives no access to it and is not `Clone`, and `release` consumes
  it, so a released slot cannot be used (a doc test checks that this does not
  compile). A slot from another pool is an error.
- Workers write straight into the caller's bitmap (a pinned host buffer, for
  instance). Row ranges are checked to be in bounds and disjoint before
  anything is written; `step` and `step_with` return only after every worker
  is done with the bitmap, also when `during` panics.
- A matcher that panics on its worker (an internal assertion, say) poisons
  only its own slot: the panic is caught, the matcher dropped, and the slot
  answers `poisoned: true, accepted: false` until released (rows of the step
  in which it panicked may be partly written). The worker and every other
  slot keep running. This needs `panic = "unwind"`, the workspace default.
- Dropping the pool closes the workers' queues; each drops the matchers it
  still owns, released or not, and the pool joins every worker.
- Unconstrained requests never enter the pool.
- Assign requests by admission, not by batch slot index: the pool spreads
  them by load.
