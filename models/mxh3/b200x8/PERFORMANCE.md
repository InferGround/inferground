# MiniMax-H3 on 8x B200: performance by release

Each release has its own performance page. A page is frozen once its release is out: later
measurements, changed defaults and corrections go into the page of the next release.

| Version | Page | Status |
|---|---|---|
| 2026.12.28 | no new page | speed not remeasured. Outputs checked on 2026-12-25 against SGLang 0.5.23, on the same node on the same day: all 18 test cases and all 13 jobs of the mixed-queue test are the same MP4, byte for byte. For requests with image or video inputs these are not the files of 2026.12.14's page: see [Outputs on another machine](../../../docs/en/quickstart-mxh3.md#outputs-on-another-machine) |
| 2026.12.21 | no new page | not remeasured: MiniMax-H3's only change in 2026.12.21 is the open-file limit at start-up; its results are those of 2026.12.14 |
| 2026.12.14 | [PERFORMANCE-v2026.12.14.md](PERFORMANCE-v2026.12.14.md) | first release with MiniMax-H3 |

The method shared by all pages, the rules for comparing engines and how to prepare the official
corpora are in [docs/en/performance.md](../../../docs/en/performance.md). MiniMax-H3 is a video
model, so its pages use their own method, described on each page.
