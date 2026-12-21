struct r5_ragged_prefill {
    DLTensor *out;
    DLTensor *query;
    DLTensor *key;
    DLTensor *value;
    DLTensor *workspace;
    DLTensor *seq_lens;
    DLTensor *cu_query;
    DLTensor *cu_kv;
    int64_t max_query_len;
    int64_t max_kv_len;
    int64_t sm_count;
    double scale;
};

/* Causal BF16 prefill with separate dense Q/K/V and caller-owned device metadata. */
int r5_flashinfer_ragged_prefill(TVMFFISafeCallType prefill, r5_set_stream set_stream,
                                void *stream, const struct r5_ragged_prefill *p) {
    if (!prefill || !set_stream || !stream || !p || !p->query) return -1001;
    const DLDevice dev = p->query->device;
    if (dev.device_id < 0 || p->max_query_len <= 0 || p->max_kv_len <= 0 ||
        p->sm_count <= 0 || p->sm_count > INT_MAX || !isfinite(p->scale) || p->scale <= 0 ||
        !is_tensor(p->out, dev, 3, kDLBfloat, 16) ||
        !is_tensor(p->query, dev, 3, kDLBfloat, 16) ||
        !is_tensor(p->key, dev, 3, kDLBfloat, 16) ||
        !is_tensor(p->value, dev, 3, kDLBfloat, 16) ||
        !is_tensor(p->workspace, dev, 1, kDLUInt, 8) ||
        !is_tensor(p->seq_lens, dev, 1, kDLInt, 32) ||
        !is_tensor(p->cu_query, dev, 1, kDLInt, 32) ||
        !is_tensor(p->cu_kv, dev, 1, kDLInt, 32)) {
        return -1001;
    }
    const int64_t batch = p->seq_lens->shape[0];
    const int64_t q_tokens = p->query->shape[0];
    const int64_t kv_tokens = p->key->shape[0];
    if (p->cu_query->shape[0] != batch + 1 || p->cu_kv->shape[0] != batch + 1 ||
        q_tokens != p->out->shape[0] || kv_tokens != p->value->shape[0] ||
        q_tokens < batch || kv_tokens < batch || p->max_query_len > q_tokens ||
        p->max_kv_len > kv_tokens) {
        return -1001;
    }
    const DLTensor *const qkv[] = {p->out, p->query, p->key, p->value};
    for (size_t i = 0; i < sizeof(qkv) / sizeof(qkv[0]); ++i) {
        if (qkv[i]->shape[1] != 64 || qkv[i]->shape[2] != 256) return -1001;
    }
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    TVMFFIAny result = none;
    const TVMFFIAny args[] = {
        tensor(p->out), tensor(p->query), tensor(p->key), tensor(p->value),
        tensor(p->workspace), tensor(p->seq_lens), integer(p->max_query_len),
        integer(p->max_kv_len), floating(p->scale), floating(1.0), floating(1.0),
        integer(batch), integer(-1), tensor(p->cu_query), tensor(p->cu_kv),
        integer(p->sm_count), boolean(0), boolean(1), integer(p->workspace->shape[0]),
        none, none, none, none, none, none, none, none, none,
        integer(0), integer(0), integer(0), integer(0),
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 32, "Incorrect ragged MLA ABI arity");
    void *previous = NULL;
    if (set_stream(kDLCUDA, dev.device_id, stream, &previous)) return -1002;
    const int status = prefill(NULL, args, 32, &result);
    if (set_stream(kDLCUDA, dev.device_id, previous, NULL)) return -1003;
    return status;
}
