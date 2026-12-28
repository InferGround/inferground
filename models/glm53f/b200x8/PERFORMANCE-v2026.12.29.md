# GLM-5.3-Flash on 8×B200: performance, release 2026.12.29

This release fixes two defects of 2026.12.28 in GLM-5.3-Flash: the selection of the context in sparse attention, and
the time and memory large images take. This page has what they change and the checks repeated with them. Everything else,
the speed comparison with vLLM included, is on the [page of 2026.12.28](PERFORMANCE-v2026.12.28.md) and was not
measured again.

## 1. Version and setup

| Item | Value |
|---|---|
| InferGround | release 2026.12.29, code `53b1f2bb2`, at its defaults |
| Build measured | `daf9907ec`, except where a table or text names another build. For this model the release differs from it only in the text of errors after an engine process has ended, and in the limit on the total size of the images in one request: 216 MiB instead of 180. Eight images of the largest size, the most a request may have, take 144 MiB, so neither limit is reached |
| Compared with | release 2026.12.28, build `e9ec34176` |
| Model, layout and hardware | as on the [page of 2026.12.28](PERFORMANCE-v2026.12.28.md#1-version-and-setup); node A, 2026-12-27 and 2026-12-28 |

## 2. The attention fix

With more than 2,048 tokens of context, each of the 11 sparse-attention layers keeps, for every position, the 512
groups of four tokens with the highest scores. In 2026.12.28 two threads of the kernel that selects them could use the
same counter in the wrong order. The position then got too few groups, and no error was reported.

The kernel test compares every selection with an exact one computed on the CPU, on random scores, over 300 launches
per length:

| Context, tokens | Wrong per 1,000 selections, 2026.12.28 | Groups a wrong one lacked, mean | Wrong, this release |
|---:|---:|---:|---:|
| 2,052 | 0.77 | 45 | 0 |
| 2,672 | 4.24 | 388 | 0 |
| 4,000 | 0.59 | 250 | 0 |
| 8,192 | 0.10 | 79 | 0 |
| 32,768 | 0.007 | 1 | 0 |
| 131,072 | 0 | - | 0 |

A selection is one position in one layer, not a request: a prompt of 4,000 tokens needs about 21,000 of them. Real
scores are not random, so the rate in serving can differ.

**Repeatability.** The defect also made answers to longer prompts change from run to run. Two serving tests, one request
at a time:

- 60 prompts of random tokens, 1 to 20,000 long, 48 tokens out, greedy and sampled with a seed. In two starts of
  2026.12.28, 47 gave the same tokens and log probabilities, bit for bit; every prompt of 2,831 tokens or more, and one
  of 2,661, did not. In three starts of `daf9907ec`, which has the fix, all 60 did.
- 100 prompts, ten of real text and ten of random tokens at each length, five times each on one GPU, comparing the 20
  most likely first tokens. "Before" is build `9754d72ce`, which has 2026.12.28's selection kernel; "after" is
  `a30e4dcce`, which adds the fix:

| Prompt tokens | Same all five times, before | Same all five times, after |
|---:|---:|---:|
| 2,000 | 20 of 20 | 20 of 20 |
| 2,400 | 20 of 20 | 20 of 20 |
| 2,700 | 4 of 20 | 20 of 20 |
| 4,000 | 0 of 20 | 20 of 20 |
| 8,000 | 0 of 20 | 20 of 20 |

After a restart, `a30e4dcce` gave the same values for all 100. Before the fix, the probabilities of the first token on
real text of 2,700 tokens or more differed between two of the five runs by a total variation distance of 0.01 to 0.07
on average, taking the largest for each prompt; the worst was 0.26. Requests computed together with others can still
differ in the last bits, before and after the fix.

## 3. Accuracy and speed after the fix

**Accuracy and checks:**

| Check | 2026.12.28 | With the fixes |
|---|---|---|
| LongBench v2, 178 questions | 0.6517; 15 answers cut off | 0.6854; 12 answers cut off |
| MMMU, 512 questions | not published | 0.6133; 7 answers cut off |
| `correctness` suite | 13 pass, 3 fail, 1 skipped | 14 pass, **2 fail**, 1 skipped (batch invariance) |
| `correctness.greedy_agreement` | **FAIL**, p = 0.0012, the gate is 0.01 | **FAIL**, p = 0.000055 |
| `correctness.sampling.reference` | **FAIL**, p = 3e-26, the gate is 0.001 | **FAIL**, p = 1e-31 |
| `correctness.spec_decode_equiv` | **FAIL** on sampled first tokens, p = 4e-13; greedy 496 of 504 the same | PASS; greedy 498 of 504 the same |
| smoke suite | 6 of 6 | 6 of 6 |
| `api` suite | 41 pass, 2 skipped | 41 pass, 2 skipped (no API key was set; the model has no reasoning switch) |

**Greedy agreement with vLLM does not pass, and the fixes did not visibly change it.** Our greedy answers part from
vLLM's a little sooner than two vLLM runs at different concurrency part from each other: at character 147 against 168,
by the median. The check looks at one pass over the 510 prompts, and p changes a lot from pass to pass of one build: with
the fixes it is 0.000055 on the pass that counts and 0.0032 to 0.0056 on the other three. We therefore computed p for all
the passes stored of the eight builds measured since 2026-12-22. Of these 32 passes, 2 reach the gate of 0.01:

| Build | Pass that counts | Second | Third | Speculative decoding off, after a restart |
|---|---:|---:|---:|---:|
| of 2026-12-22 | 0.00012 | 0.00052 | 0.000012 | 0.0031 |
| `bfae2b81b` | 0.00070 | 0.0034 | 0.00083 | 0.00056 |
| `c23cd8903` | 0.0027 | 0.0019 | 0.0026 | 0.0030 |
| `81cfe158a` | 0.0040 | 0.0017 | **0.0171** | 0.00022 |
| `fd8bee731` | **0.0146** | 0.00098 | 0.00036 | 0.00047 |
| `b609489d3` | 0.0022 | 0.00079 | 0.0013 | 0.0022 |
| `e9ec34176`, 2026.12.28 | 0.0012 | 0.0014 | 0.00063 | 0.00022 |
| `daf9907ec`, with the fixes | 0.000055 | 0.0044 | 0.0056 | 0.0032 |

For the first build the check itself had no result, because its reference was not ready; its values are computed
afterwards against the same reference as the others.

So the difference from vLLM is real and has been there since the first of these builds. We have not found what causes it.
The prompts and answers have at most 943 tokens together, so the attention defect and its fix are not involved.

**Sampling against vLLM does not pass** for the same one of its four prompts as in
[2026.12.28](PERFORMANCE-v2026.12.28.md#6-accuracy-and-correctness), "My favourite colour is". **Sampling with
speculative decoding on and off passes** this time.

**LongBench v2** has prompts of 10,094 to 93,181 tokens here, so the attention defect could affect every one of them.
Answers were sampled at temperature 1.0 and top-p 0.95. vLLM 0.35.0 got 0.6910, with 13 answers cut off. The test takes
texts of at most 500,000 characters, which leaves out two questions. We measured no significant difference: between the
two builds, 15 questions were right only with the fixes and 9 only without (p = 0.31, exact sign test), and both builds
pass our check against vLLM, which allows two standard errors (0.11 with the fixes, 0.79 without). Each build ran once.

**MMMU** ran on the new image encoder, greedy, with at most 8,192 output tokens. vLLM 0.35.0 got 0.6191, with 11
answers cut off; the difference is within our gate (0.19 standard errors; it allows 2). In the 21
questions with several images, both engines got only the first.

**Official throughput** ([method](PERFORMANCE-v2026.12.28.md#2-official-throughput-c256)), one pass per server start,
2026-12-28:

| Order | Build | Output tokens/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---:|---:|---:|
| 1 | `daf9907ec`, with the fixes | 14,605.4 | 1.62 / 9.81 s | 14.7 / 15.0 ms |
| 2 | `e9ec34176`, 2026.12.28 | 14,837.5 | 1.61 / 9.77 s | 14.7 / 15.0 ms |
| 3 | `e9ec34176`, 2026.12.28 | 14,918.3 | 1.63 / 9.78 s | 14.7 / 15.0 ms |
| 4 | `daf9907ec`, with the fixes | 14,812.9 | 1.63 / 9.81 s | 14.7 / 15.0 ms |

The mean is 14,709 with the fixes and 14,878 without, 1.1% lower. The two runs with the fixes differ by 1.4% between
themselves, so two runs each do not show whether the fixes cost speed. Other work, a build, ran on the machine during the
measurements of both.

**Low concurrency**, the mean of the same starts:

| Concurrency | Output tokens/s, with the fixes | 2026.12.28 |
|---:|---:|---:|
| 1 | 236.9 | 237.3 |
| 16 | 2,571.0 | 2,560.0 |
| 64 | 7,516.0 | 7,616.5 |

Long agent conversations and the mixed load were not measured again.

**Which results of 2026.12.28 the attention defect could affect.** We counted the tokens of every recorded request,
prompt and answer together:

| Result on the [page of 2026.12.28](PERFORMANCE-v2026.12.28.md) | Longest request, tokens | Over 2,048 |
|---|---:|---|
| GSM8K, completions | 1,258 | None of 1,319 |
| GSM8K through the chat API | 1,343 | None of 1,319 |
| The three failed checks: sampling against vLLM, sampling with speculative decoding on and off, greedy agreement | 943 | None |
| `correctness.greedy_raw`, and the greedy part of `correctness.spec_decode_equiv` | 9,216 | All |
| `correctness.cache_equiv.generated` | about 2,580 | Some of 16 |
| The other recorded `correctness` checks | 1,918 | None |
| `api` suite, long context | 1,048,560 | All 7 |
| `api` suite, prompt lengths | 8,207 | 1 of 8 |
| Official throughput | 9,216 | All |
| Long agent conversations and the mixed load | not counted | Yes, those with long prompts |

So both GSM8K results stand, and the defect is not why the three checks failed.

## 4. Images

Time to the first token of a request with one image, nothing else running, three requests each. The two builds have the
same image code as this release:

| Image, pixels | Prompt tokens | 2026.12.28 | `9754d72ce` | `daf9907ec` |
|---|---:|---:|---:|---:|
| 896x896 | 1,045 | 0.5 to 0.8 s | 0.10 to 0.12 s | 0.12 to 0.13 s |
| 1344x1344 | 2,325 | 2.3 s | 0.20 to 0.24 s | 0.21 to 0.22 s |
| 2016x2016 | 5,205 | 10.9 s | 0.43 to 0.45 s | 0.43 to 0.46 s |
| 2800x2240 | 8,021 | 25.1 s | 0.68 to 0.69 s | 0.64 to 0.70 s |

With 240 text requests running, the longest time any of them waited between two tokens, in the 5 s before the image
request and from it on:

| Request sent beside them | `9754d72ce`, before / from the images on | `daf9907ec`, before / from the images on |
|---|---:|---:|
| 1 image of 896x896 | 1.36 / 1.44 s | 1.88 / 1.97 s |
| 1 image of 2800x2240 | 1.53 / 1.62 s | 2.13 / 2.05 s |
| 5 images of 2800x2240 | 1.48 / 1.94 s | 1.78 / 2.30 s |
| 8 images of 2800x2240 | 1.63 / 1.97 s | 2.21 / 3.12 s |
| 6 images of mixed sizes | 1.62 / 1.66 s | 2.35 / 4.25 s |
| 7 images of mixed sizes | 1.26 / 1.44 s | 2.00 / 2.56 s |
| 8 images of mixed sizes | 1.81 / 2.70 s | 2.11 / 2.47 s |

In 2026.12.28 one image of 2800x2240 paused all of them for about 24.5 s, and several in one request stopped the
server. Now no text request failed and the server went on. The first token of the request with eight images of
2800x2240 came after 6.8 s and 7.8 s.
