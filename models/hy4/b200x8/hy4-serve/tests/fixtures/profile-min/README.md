Minimal checkpoint view for profile and config-resolution tests: the fields of the
Hy4-FP8 `config.json` (revision d063b585) that `profile()` reads (architectures, EOS,
context length, the language model geometry under `text_config` and the weight block
size of the block-FP8 config group), the release `generation_config.json` and a
placeholder `tokenizer.json`. No weights. Used by `hy4-serve`'s unit tests and, once
`model-hy4` is registered, by the `inferground` binary's config-resolution test.
