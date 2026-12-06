# inferground-server

Serving frontend of InferGround: OpenAI and Anthropic compatible HTTP with
per-token SSE streaming, tokenization and chat templates (through the format
layer), stop strings, tool-call and reasoning parsing, cache-aware DP
routing, Prometheus metrics and the serving lifecycle (overload 503,
client-disconnect cancellation, SIGTERM drain, worker-failure exit).

It is generic over `inferground_backend::ModelBackend`; the `inferground` binary
selects the backend at compile time. See `crates/inferground`.
