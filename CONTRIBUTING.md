# Contributing to InferGround

Thank you for your interest. This page explains how changes are proposed,
checked and accepted.

## Ground rules

- **Port before you write.** For kernels and other system components, the
  preferred path is to port a mature open-source implementation (SGLang,
  vLLM, FlashInfer, TensorRT-LLM, DeepGEMM, ...) and regenerate it for the
  actual shapes, rather than writing a new one. Say in the pull request which
  implementation you ported and at which commit, and add it to
  `THIRD_PARTY_NOTICES`.
- **Stability and performance first.** A change that affects GPU code must not
  regress the official throughput method (see `docs/en/performance.md`) by
  more than 2%, and must keep the correctness suites passing.
- **English only.** Code, comments, string literals, identifiers and
  documentation are in English. Test fixtures may keep the characters they
  test, and vendored third-party files stay as their authors wrote them.
- **Models stay isolated.** Model-specific code lives under `models/<model>/`;
  shared crates do not name a model, and one model's code does not use
  another's.
- **No prebuilt binaries.** Third-party objects are fetched at build time by
  pinned version and SHA-256, or generated from source.

## How a pull request is accepted

Pull requests are welcome, but this repository does not merge them directly.
Every commit on `main` is a release: it was developed in our private
repository, passed the full release tests on 8x B200 and was published on its
release day, usually once a week. InferGround is system software, and many of
its failures (wrong answers, crashes under load, lost throughput) show only on
the target hardware under the full tests, which CI on GitHub cannot run. Our
own changes take the same path; nobody commits to this repository directly.

1. **Review.** You open a pull request against `main`. CI runs the CPU checks,
   and the maintainers review it on the pull request.
2. **Into the private repository.** When the change is accepted, a maintainer
   applies your commits to the private repository with you as their author.
   Adaptations to changes made there since go in separate commits, explained
   on the pull request.
3. **Full tests.** The change runs through the release tests on 8x B200:
   correctness and accuracy against reference engines, stability and
   robustness under load (soak, overload, cancellation and restart), and the
   official performance method, which it must not regress by more than 2%.
   Before release the whole tree also passes the release checks (scans for
   host paths and private data, English, model isolation, licenses). If a test
   fails, we post the failing cases and numbers on the pull request and keep
   it open for a fix.
4. **Release.** The change is published with the first release whose tests it
   passes, and we close the pull request with a link to that release. GitHub
   shows it as closed, not merged, because each release is published as one
   commit. That commit lists you as a co-author (a `Co-authored-by` line with
   the name and email of your commits), and the changelog entry credits you.

If we decline a pull request, we say why on the pull request.

## Workflow

1. Open an issue first for anything larger than a bug fix, so the design can
   be agreed before you write code.
2. Fork, create a branch, make the change with tests.
3. Test it as far as you can (next section). The more you run first, the
   faster the change goes through.
4. Open the pull request and say in it which tests you ran, on what hardware,
   and attach their `result.json` files. If you have no 8x B200, say so; we
   run the GPU tests.

## Testing before you open a pull request

Every test the maintainers run is in [`testkit/`](testkit/README.md);
[testkit/README.md](testkit/README.md) explains the suites and their verdicts.

**Any change: the CPU checks** (no GPU needed). They run cargo check, clippy
and test of the root workspace, the mock binary and every model, and each
model's dev build; CI runs the same:

```bash
IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo
```

One model only: `--only root,mock,<model>`.

**A change to testkit: its self-test and a dry run** (CPU only; the
self-test takes some 20 minutes):

```bash
pip install -e 'testkit[dev,fetch,corpus]'
pytest -q testkit/tests
testkit run --model fake --hw cpu --suite smoke --launch fake --out /tmp/testkit-demo
```

**A change that runs on the GPU, if you have 8x B200**: build each model you
changed (`./build.sh --model <model> --hw b200x8`) and run testkit against that
binary. First check everything on the CPU:

```bash
pip install -e 'testkit[fetch,corpus]'
testkit data import --allow-network      # once: download the test data

BIN=./target/release/inferground
WEIGHTS=/path/to/weights
tk() { testkit run --model <model> --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" "$@"; }

testkit preflight --model <model> --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" \
    --suite smoke,api,correctness,accuracy,perf
```

Then run what your change needs:

| Your change | Suites |
|---|---|
| Anything on the GPU | `tk --suite smoke,api --out runs/smoke-api` and `tk --suite correctness --out runs/correctness` |
| Numerics (kernels, quantization, sampling, speculative decoding) | also `tk --suite accuracy --out runs/accuracy` |
| Speed | also `tk --suite perf --only perf.official --out runs/perf`, on the change and on its parent commit |
| Scheduling, memory, cancellation, overload | also `tk --suite robust --only robust.lifecycle --out runs/lifecycle` |
| A video model | `testkit run --model <model> --hw b200x8 --suite video ...` instead of the language-model suites |

`testkit round-summary --partial runs` lists what ran and what passed. The
full list of suites and their options is in
[testkit/README.md](testkit/README.md). Attach each run's `result.json` to the
pull request. Keep the rest of the machine idle while `perf` runs; a busy host
makes the numbers unreliable.

## Commit messages

Use the imperative mood and a short subject line (`area: what changes`),
followed by a body that explains why. Sign off your commits
(`git commit -s`) to certify the
[Developer Certificate of Origin](https://developercertificate.org/).

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0, the license of this project.
