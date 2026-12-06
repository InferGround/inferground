## Summary

## Checks
- [ ] `IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo` passes locally (CPU only: check, clippy, test, dev builds)
- [ ] Everything added is in English (code, comments, strings, docs), apart from test fixtures and vendored third-party files
- [ ] GPU-affecting change: attach the testkit `result.json` (suite, model, hardware)
- [ ] Third-party code added: source, pin and license recorded in `THIRD_PARTY_NOTICES`
