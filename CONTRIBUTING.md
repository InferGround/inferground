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

## Workflow

1. Open an issue first for anything larger than a bug fix, so the design can
   be agreed before you write code.
2. Fork, create a branch, make the change with tests.
3. Run the CPU checks locally (no GPU needed): cargo check, clippy and test
   of the root workspace, the mock binary and every model, and each model's
   dev build:
   ```bash
   IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo
   ```
   One model only: `--only root,mock,<model>`.
4. For GPU-affecting changes, run the relevant testkit suites on 8x B200 and
   attach the `result.json` files to the pull request:
   ```bash
   python -m testkit run --model <model> --hw b200x8 --suite correctness \
       --launch ./target/release/inferground --model-path /path/to/weights --out runs/x
   ```
5. Open the pull request. CI runs the same CPU checks; a maintainer runs the
   GPU suites before merging. Before each release the maintainers also run
   their release checks (scans for host paths and private data, English,
   model isolation, licenses) on the whole tree.

## Commit messages

Use the imperative mood and a short subject line (`area: what changes`),
followed by a body that explains why. Sign off your commits
(`git commit -s`) to certify the
[Developer Certificate of Origin](https://developercertificate.org/).

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0, the license of this project.
