## Summary

<!-- Pull requests here are reviewed but not merged directly: an accepted change goes into the
maintainers' private repository, runs the full release tests on 8x B200 and is published with the
next release that passes them. See "How a pull request is accepted" in CONTRIBUTING.md. -->

## Tests run

<!-- Which testkit suites, on which model and hardware. Attach each run's result.json. -->

## Checks
- [ ] `IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo` passes locally (CPU only: check, clippy, test, dev builds)
- [ ] testkit change: `pytest -q testkit/tests` passes
- [ ] GPU-affecting change: testkit `smoke,api,correctness` run on 8x B200 for each model changed (plus `accuracy` for numerics, `perf.official` before and after for speed), `result.json` attached; or: no 8x B200 available, said so above
- [ ] Everything added is in English (code, comments, strings, docs), apart from test fixtures and vendored third-party files
- [ ] Third-party code added: source, pin and license recorded in `THIRD_PARTY_NOTICES`
