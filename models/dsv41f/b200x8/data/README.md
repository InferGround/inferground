# models/dsv41f/b200x8/data

Binary inputs read by the Rust code. They are data, not source: nothing in the build
regenerates them, and each is addressed by its sha256.

| File | Bytes | sha256 |
| --- | ---: | --- |
| `engram-token-map.u32le` | 517,120 | `c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481` |
| `ids-512-prompt.u32` | 2,048 | `07a722bd655da21eaccbc18a6e1152d616d391a3720d4969300c3b5dd61bcf00` |
| `ids-1024-prompt.u32` | 4,096 | `f101a70dbaad51d2101f01ca7124f277cfd270c2a2168e2c54c4d4306ccf0f70` |

## engram-token-map.u32le

The Engram compressed-vocabulary map: one little-endian `u32` per raw tokenizer id, in raw-id
order (129,280 entries), holding the id's compressed id (0..=99,091; 99,092 compressed ids, the
config's `text_config.engram_compressed_vocab_size`; the pad token, raw id 2, maps to 2). The
Engram n-gram hash takes compressed ids, never raw ids. Reader: `ds41f-cli/src/engram_token_map.rs`
(embedded in the binary at build time; `DS41F_ENGRAM_TOKEN_MAP` can point at another copy).

Inputs:

- the tokenizer shipped with the published checkpoint (Hugging Face
  `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `08c8657f0229`): `tokenizer.json` sha256
  `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`, `tokenizer_config.json`
  sha256 `6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547`. The 1214
  checkpoint ships the same two files. An earlier
  internal tokenizer (`tokenizer.json` sha256 `8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf`),
  which differs only in nine added tokens, yields a byte-identical table: each added token is
  its own key whatever its text, so its compressed id does not change;
- DeepInfer at commit `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`, file
  `deepinfer/model_executor/models/v4_modules/engram_metadata.py` (sha256
  `22d694d7193fa66584320cb21bb57df913d1b98f0b771ab21cad664e5078f2db`), class
  `CompressedVocabulary` (lines 16-52): the pad assertion (lines 26-27), the normalizer sequence
  (lines 29-40: NFKC, NFD, StripAccents, Lowercase, whitespace runs to one space, a lone space to
  a sentinel, Strip, the sentinel back to a space) and the first-occurrence id assignment;
- Python 3.12 with numpy and `tokenizers` 0.23.2 (DeepInfer's own requirements pin 0.21.4; the
  table was generated, and checked against a captured reference run, with 0.23.2).

Generation (once, outside this tree; the Rust build never runs it):

```python
import numpy as np
from deepinfer.model_executor.models.v4_modules.engram_metadata import CompressedVocabulary

vocab = CompressedVocabulary("tokenizer.json")       # the c90dfa01 file; walks raw ids 0..129279
table = np.asarray(vocab.old2new, dtype=np.uint32)  # raw id -> compressed id
assert table.shape == (129280,) and int(table.max()) < len(vocab) == 99092
assert int(table[2]) == 2
table.tofile("engram-token-map.u32le")              # little-endian u32 on x86-64
```

The unit tests in `engram_token_map.rs` pin entries captured from a DeepInfer reference run
(raw -> compressed pairs of the run's prompt and both ends of the vocabularies), the length,
the value bound, the pad entry, and that the embedded bytes equal this file.

## ids-512-prompt.u32, ids-1024-prompt.u32

Synthetic prompts, not taken from any dataset: little-endian `u32` token ids
`id[k] = 1000 + (21761 * k mod 119000)` for `k = 0..n`, n = 512 and 1024 (so the 1024-token
prompt extends the 512-token one). They were the fixed inputs of the early layer-by-layer
comparisons against DeepInfer; today only unit tests in `ds41f-cli/src/model40.rs` read them
(they pin the files and the Engram rows the hash produces for them).
