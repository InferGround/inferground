# Models

The state of each model InferGround supports. The repository has one version,
the release date (`YEAR.MONTH.DAY`, see [CHANGELOG.md](CHANGELOG.md)); models
have no versions of their own. This table records, for each model, which
release first shipped it and which release last changed it.

| Model | Hardware | Status | First release | Last changed in | Performance data from | Last release containing it |
|---|---|---|---|---|---|---|
| GLM-5.3 | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE-v2026.12.7.md](models/glm53/b200x8/PERFORMANCE-v2026.12.7.md)) | - |
| DeepSeek-V4-Pro | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE-v2026.12.7.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.7.md)) | - |
| DeepSeek-V4.1-Flash | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE-v2026.12.7.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.7.md)) | - |
| Hy4 | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE-v2026.12.7.md](models/hy4/b200x8/PERFORMANCE-v2026.12.7.md)) | - |
| MiniMax-H3 (video) | 8x B200 | Active | 2026.12.14 | 2026.12.14 | 2026.12.14 ([PERFORMANCE-v2026.12.14.md](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md)) | - |
| MiMo-V2.6-Flash | 8x B200 | Active | 2026.12.21 | 2026.12.21 | 2026.12.21 ([PERFORMANCE-v2026.12.21.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md)) | - |

## Status

| Status | Changes accepted | Checked before each release |
|---|---|---|
| Active | Bug fixes and optimization rounds | When the model changed, or shared code it uses changed: GPU correctness, accuracy and official throughput |
| Maintenance | Bug fixes only | When the model or shared code it uses changed: GPU correctness and a smoke test |
| Frozen | Only serious bugs and security fixes | Build and CPU tests; earlier GPU results stay valid, because the model builds from its own copy of the shared code |
| Archived | None | None: the model is removed from `main`, and the `archive/<model>` branch points at the last release containing it |

"Performance data from" names the release whose measurements the model's
performance page reports. Each release has its own page,
`PERFORMANCE-v<release>.md`, frozen once the release is out; a later release
that did not change the model's kernels or binary keeps those numbers and
says so on its own page.
