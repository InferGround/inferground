# Models

The state of each model InferGround supports. The repository has one version,
the release date (`YEAR.MONTH.DAY`, see [CHANGELOG.md](CHANGELOG.md)); models
have no versions of their own. This table records, for each model, which
release first shipped it and which release last changed it.

| Model | Hardware | Status | First release | Last changed in | Performance data from | Last release containing it |
|---|---|---|---|---|---|---|
| GLM-5.3 | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE.md](models/glm53/b200x8/PERFORMANCE.md)) | - |
| DeepSeek-V4-Pro | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE.md](models/dsv4/b200x8/PERFORMANCE.md)) | - |
| DeepSeek-V4.1-Flash | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE.md](models/dsv41f/b200x8/PERFORMANCE.md)) | - |
| Hy4 | 8x B200 | Active | 2026.12.7 | 2026.12.7 | 2026.12.7 ([PERFORMANCE.md](models/hy4/b200x8/PERFORMANCE.md)) | - |

## Status

| Status | Changes accepted | Checked before each release |
|---|---|---|
| Active | Bug fixes and optimization rounds | When the model changed, or shared code it uses changed: GPU correctness, accuracy and official throughput |
| Maintenance | Bug fixes only | When the model or shared code it uses changed: GPU correctness and a smoke test |
| Frozen | Only serious bugs and security fixes | Build and CPU tests; earlier GPU results stay valid, because the model builds from its own copy of the shared code |
| Archived | None | None: the model is removed from `main`, and the `archive/<model>` branch points at the last release containing it |

"Performance data from" names the release whose measurements the model's
PERFORMANCE.md reports; a later release that did not change the model's
kernels or binary keeps those numbers and says so on that page.
