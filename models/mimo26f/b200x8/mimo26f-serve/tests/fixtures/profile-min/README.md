Minimal checkpoint view for profile and config-resolution tests: the fields of the
MiMo-V2.6-Flash `config.json` that `profile()` reads (architectures, EOS, context length,
the language model geometry, the layer patterns and the quantization block sizes; the
multimodal sub-configs and the list of unquantized layers are left out), the release
`generation_config.json` and a placeholder `tokenizer.json`. No weights. Used by
`mimo26f-serve`'s unit tests and, once `model-mimo26f` is registered, by the `inferground`
binary's config-resolution test.
