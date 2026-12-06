Weights directory for the CPU mock backend (`--features model-mock,hw-b200x8`).

`tokenizer.json` carries the byte-level mock tokenizer marker; the chat
template is ChatML. The mock echoes the prompt (stop ids removed) once and
then emits the first stop id, so `ignore_eos: true` gives arbitrarily long
outputs.

    inferground serve --model-path crates/inferground-backend/fixtures/mock-weights --cache-dir /tmp/ig-mock-cache

Prefix cache: the mock **simulates** cache hits so the protocol path can be
tested on CPU (`usage.prompt_tokens_details.cached_tokens`, `/flush_cache`,
`cache_salt` isolation, `inferground:cached_tokens_total{source="device"}`).
Within one `cache_salt`, a request reports as cached its longest common
prefix with an earlier finished prompt, aligned down to 64-token pages and at
most `prompt_len - 1`. Nothing is actually reused and latency is unchanged, so
these hits say nothing about the behaviour or speed of a real cache.
