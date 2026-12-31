# InferGround

[English](README.md) | **简体中文**

**探索推理的物理极限。**

[官网](https://inferground.cn/) | [博客](https://inferground.org/zh/blog/)

InferGround 是一个用 Rust 和 CUDA 编写的大模型推理引擎，面向单机 NVIDIA Blackwell 服务器。模型和硬件在构建时选定：一次构建只产出一个 `inferground` 二进制，专门服务一个模型在一种硬件配置上运行，官方服务配置也一并编译进去。构建完成后，`inferground serve` 启动一个兼容 OpenAI 和 Anthropic 协议的服务，不需要任何环境变量或调优参数。

> **安全提示：** 2026.12.7 到 2026.12.28 的版本，一条请求就能让服务退出，涉及 GLM-5.3、GLM-5.3-Flash、DeepSeek-V4.1-Flash、Hy4 和 Hy4-Flash。请升级到 2026.12.29，详见[安全公告](https://github.com/InferGround/inferground/security/advisories)。

> 状态：2026.12.29 版，即 2026.12.28 加上这项修复和 GLM-5.3-Flash 注意力的一处修复（首个公开版本为 2026.12.7）。改动见 [CHANGELOG.md](CHANGELOG.md)。下文的性能数字沿用 2026.12.28 发布时的，和 2026.12.21 比。经过验证的范围见[验证范围](#验证范围)，范围之外的用法均属实验性质。

## 使命

一块芯片每秒能读写多少字节、做多少次乘加、和相邻的芯片交换多少数据，都是确定的物理量。它们决定了一个模型在一台机器上最多能以多快的速度产出 token。

**InferGround 的使命，是探索推理的物理极限。**

我们关心的不只是"比上一版快多少"，而是"离极限还有多远，卡在哪一项资源上"。每一次优化都从硬件出发：先测清楚各项资源用了多少，再算出上限，然后从差距最大的地方动手。

我们给每个数字标两种距离：

- **可达上界**：把今天已经看清、已经排进计划的每一项具体工作都做完，能到哪里；
- **理论上界**：只受芯片的算力、带宽和功耗约束时，能到哪里。

前者是我们下一步要走到的地方；后者是远方，其中相当一部分今天还没有人知道怎么走过去。把这段路一点点变成可以排期的工作，就是 InferGround 要做的事。

## 面向谁

InferGround 面向的是数据中心里运行的主流模型和主流设备。它不是一个试图在所有硬件上都能跑的通用框架，而是**为设备定制的推理引擎**：针对某一款设备、某一个模型，把这块硬件的能力尽可能用满。

首版支持 8×NVIDIA B200 单机上的四个模型：GLM-5.3、DeepSeek-V4-Pro、DeepSeek-V4.1-Flash、Hy4。2026.12.14 版新增 MiniMax-H3，一个生成有声视频的模型。2026.12.21 版新增 MiMo-V2.6-Flash。2026.12.28 版新增 Hy4-Flash 和 GLM-5.3-Flash。

## 设计选择：一个模型、一种设备、一套代码

为了追求极致性能，我们做了一个不太常见的选择：**每一版模型在每一种设备上，都是一套独立的代码。**

- **编译时紧耦合，运行时不耦合。** 模型和设备在编译时选定，一次构建只产出一个专门服务"这个模型 × 这台设备"的二进制，官方服务配置也一并编译进去。运行时没有模型切换，也没有为了兼容多种硬件而加的抽象层。
- **与模型和设备相关的代码完全不共用。** 每个组合有自己的内核、自己的调度、自己的内存布局。只有与模型、设备都无关的服务层（HTTP 接口、分词、跨请求缓存框架等）是共用的。

这样做的直接好处是：优化时不需要在"多个模型共用一个模块"之间做权衡，也不需要在改动共享模块后去给一长串关联方做回归测试。注意力可以完全集中在当前这个组合的优化上，集中在这块硬件的物理极限上。

### 为什么每次优化的复杂度是 O(1)

在共享模块的架构里，一个内核、一个调度策略往往同时服务很多模型和很多设备。项目越大，改一处要照顾的对象就越多：要证明它对其他 N 个组合没有负面影响，要跑 N 个组合的回归。每次优化的代价随项目规模增长，是 O(N)。

InferGround 的独立结构里，一次优化只影响一个"模型 × 设备"组合，回归范围就是这一个组合，不随项目规模增长，是 O(1)。优化的代价降下来，我们就能在每一个组合上持续逼近它的物理极限，而不是在规模扩大后被迫放慢。

这种做法也有代价：同样的思路要在每个组合里各实现一遍，代码总量更大。我们认为在追求极限性能这件事上，这个代价是值得的；共用的服务层之所以压到最小，也正是因为对它的每一次修改仍然是 O(N)。

## 离极限还有多远

我们同等看待两类负载，都在 8×B200 上测；除非表中另有说明，都用各模型的发布版默认配置：

- **[官方测法](#基准原则)**：256 路并发，提示词固定 8,192 token，闭环，看每秒输出 token。
- **[长 agent 对话](#长-agent-对话)**：回放录下的 coding-agent 会话，256 路并发，提示词逐轮变长、大部分前缀可复用，前缀缓存打开，看每秒总 token。

这一版的新内容：

- **两个新模型**：官方测法下，Hy4-Flash 12,747 tok/s，GLM-5.3-Flash 14,781 tok/s，分别是同一台机器上 vLLM 的 1.52 倍和 1.24 倍。
- **MiMo-V2.6-Flash 有了主机内存缓存层**，2026.12.21 的长 agent 对话里还没有。
- **其余五个语言模型的官方吞吐没有变化**（±2% 以内）。
- **其他引擎为这一版在同一台机器上重新测过**：七个语言模型都测了官方测法，其中四个还测了长 agent 对话。

InferGround 并不是处处领先。GLM-5.3-Flash 有两种混合负载落后于 vLLM（0.86 倍和 0.83 倍）。长 agent 对话里，DeepSeek-V4.1-Flash 的每用户速度只有 SGLang 的 0.65 倍，GLM-5.3 用默认配置时是 0.81 倍，虽然两者的总吞吐更高。

### 官方测法

单位都是 tok/s。"变化"比较的是两个版本两天内在 A 机上的读数，不含机器和日期的差别。2026.12.21 一列是这次重测的数，括号里是 2026.12.21 的 README 公布的数。

| 模型 | 2026.12.21 重测（已公布） | 2026.12.28 | 变化 | 可达上界 | 达到可达上界 | 理论上界（仅参考） |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3 | 8,838（8,749，B 机） | 8,851 | 持平 | 未重算 | 不给出 | 18,100 |
| DeepSeek-V4-Pro | 8,468（8,531） | 8,478 | 持平 | 8,560–8,890（沿用 2026.12.14） | 95%–99% | 16,700 |
| DeepSeek-V4.1-Flash | 24,567（24,482） | 24,799 | 持平 | 24,460–25,750（沿用 2026.12.7） | 未重算 | 81,000 |
| Hy4 | 4,272（4,281） | 4,268 | 持平 | 中性 5,060–5,200 | 82%–84% | 15,859 |
| MiMo-V2.6-Flash | 12,010（12,542，B 机） | 12,117 | 持平 | 未计算 | 未计算 | 未计算 |
| Hy4-Flash | - | 12,747 | 新模型 | 未计算 | 未计算 | 未计算 |
| GLM-5.3-Flash | - | 14,781 | 新模型 | 未计算 | 未计算 | 未计算 |

- "持平"指变化在 ±2% 以内。
- 每个数是两次启动的均值，GLM-5.3 是三次，GLM-5.3-Flash 是六次。DeepSeek-V4.1-Flash 两个版本都取每次启动后的第二遍。GLM-5.3 另有一次启动（8,791）已换掉，因为它的计时窗口内机器上有别的作业在跑。
- DeepSeek-V4.1-Flash 这一行是 1017 权重。这一版开始支持的 1214 权重为 26,787 tok/s（一次启动）。

两种上界怎么估，见各模型的性能页；理论上界今天为什么够不着，见[测试说明](docs/zh-CN/benchmark-notes-v2026.12.21.md#官方测法)。

### 长 agent 对话

testkit 的 `perf.agent` 回放 AgentX 语料里录下的 coding-agent 会话：每个请求都重发整个会话的历史，提示词逐轮变长，最长约一百万 token，同时有 256 个会话在跑。每个引擎都打开前缀缓存和主机内存缓存层。各行都在 A 机上测。

总 tok/s =（输入 + 输出 token）÷ 窗口秒数。输入包括命中前缀缓存的部分（AgentX 的定义），所以大部分是命中缓存的输入。"每用户"是一个会话看到的输出速度的中位数。

| 模型 | 总 tok/s | 输出 tok/s | 每用户 tok/s | 同机其他引擎：总 tok/s | 其他引擎：每用户 tok/s | 比值，总 tok/s | 比值，每用户 |
|---|---:|---:|---:|---|---:|---:|---:|
| GLM-5.3，默认 | 174,217 | 1,366 | 28.4 | SGLang 152,837 | 35.2 | 1.14x | 0.81x |
| GLM-5.3，调优 | 214,219 | 1,688 | 40.2 | SGLang 152,837 | 35.2 | 1.40x | 1.14x |
| DeepSeek-V4.1-Flash | 1,201,232 | 9,183 | 128.5 | SGLang 1,030,359 | 196.4 | 1.17x | **0.65x** |
| GLM-5.3-Flash | 387,947 | 3,235 | 23.0 | vLLM 379,111 | 25.1 | 相当（1.02x） | 0.92x |
| MiMo-V2.6-Flash，调优 | 257,428（270,752 / 250,797 / 250,734） | 1,870 | 38.6 | SGLang（开 MTP）255,114 | 20.4 | 相当（1.01x） | 1.89x |
| DeepSeek-V4-Pro | 254,485 | 1,870 | 35.9 | 未重测 | - | 不给出 | - |
| Hy4-Flash | 224,535（211,719 / 232,441 / 229,445） | 1,490 | 30.6 | 未测 | - | 不给出 | - |
| Hy4 | 65,768 | 761 | 8.8 | 未重测 | - | 不给出 | - |

- InferGround 的数是两次的均值，MiMo-V2.6-Flash 和 Hy4-Flash 是三次。这两个模型最慢和最快的一次分别相差 8.0% 和 9.8%，所以每次都列出。
- **"调优"不是默认配置。** [GLM-5.3](docs/en/quickstart-glm53.md#4-serve) 是四个 `[scheduler]` 配置项，让没命中缓存的长提示多等一会儿；首 token 时间的中位数从 4.4 秒变为 6.6 秒。[MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md#recommended-for-long-agent-sessions) 是为这类负载推荐的配置，代价是官方吞吐少 13%。
- 其余各行是发布版默认配置，再打开前缀缓存和主机内存层；这两项默认都关闭，只有 Hy4 的前缀缓存默认打开。
- **GLM-5.3 默认配置**：两次为 172,208 和 176,225 tok/s。第二次的计时窗口结束后，压测端在写汇总时卡住，数字是事后用同一算法从请求记录算出的；这个算法在第一次上得到的数与原汇总完全一致。两次窗口内主机都在整理内存，第二次更多。
- **GLM-5.3 对 SGLang**：这个数 SGLang 只跑了一次，计时窗口内编译了一个内核。更早的一次窗口内编译了 21 个内核，读数为 152,466。
- **DeepSeek-V4.1-Flash 对 SGLang**：SGLang 只跑了一次，它的主机缓存约为每卡 140 GB，我们是每卡 64 GiB。
- **GLM-5.3-Flash 对 vLLM**：首 token 时间的中位数更短（0.6 秒对 3.9 秒），但最慢的那些请求等得更久（p99 为 71 秒对 31 秒）。
- **MiMo-V2.6-Flash 对 SGLang**：总吞吐相当。我们的三次分别是 SGLang 的 1.06、0.98 和 0.98 倍，1.01 倍是三次均值的比值，这个差距比我们自己各次之间的差还小。每用户速度是 1.89 倍，首 token 时间的中位数更短（1.3 秒对 5.4 秒），但 p90 长 25%（47.5 秒对 38.1 秒）。SGLang 只跑了一次。
- 各行的窗口长度不同（15 到 45 分钟），行与行之间不比较。

**为什么不写相对 2026.12.21 的变化。** 那一版的 README 写的总 tok/s 是：GLM-5.3 188,174、DeepSeek-V4-Pro 208,066、DeepSeek-V4.1-Flash 1,187,931、Hy4 64,039、MiMo-V2.6-Flash 53,026。那些数在 B 机上用发布前构建测得，GLM-5.3 的窗口是 13 分钟而不是 30 分钟，MiMo-V2.6-Flash 当时没有主机内存层，所以它们和上表的差别不代表变快或变慢。那里写过的三个对 SGLang 的倍数，GLM-5.3 的 1.37 倍、DeepSeek-V4-Pro 的 1.26 倍和 DeepSeek-V4.1-Flash 的 1.31 倍，不要再引用，见[更正](CHANGELOG.md#corrections)。

## 路上的同行者

在追求物理极限的路上，SGLang、vLLM、TensorRT-LLM、DeepInfer 都是我们的同行者，我们从它们的实现里学到了很多。为了让读者在同一台机器上有个参照，我们用官方测法测了每个模型在我们以前的测量里最快的那个引擎，用我们找到的最好配置和同样的并行方式（DP8 + EP8）。两个新模型测的是 vLLM，也是我们唯一测过的其他引擎：

| 模型 | InferGround 2026.12.28 (tok/s) | 其他引擎 (tok/s) | 比值，2026.12.21 → 2026.12.28 |
|---|---:|---|---|
| GLM-5.3 | 8,851 | TensorRT-LLM 5,927 | 1.42x → 1.49x |
| DeepSeek-V4-Pro | 8,478 | SGLang 7,191 | 1.14x → 1.18x |
| DeepSeek-V4.1-Flash | 24,799 | DeepInfer 22,120 | 1.10x → 1.12x |
| Hy4 | 4,268 | vLLM 2,622 | 1.64x → 1.63x |
| MiMo-V2.6-Flash | 12,117 | SGLang（开 MTP）9,191 | 1.38x → 1.32x |
| Hy4-Flash | 12,747 | vLLM 8,394 | 新 → 1.52x |
| GLM-5.3-Flash | 14,781 | vLLM 11,932 | 新 → 1.24x |

- **比值变了，是因为两边都重新测过，不是 InferGround 变快或变慢。** 我们自己的吞吐持平（见上表）。这次两边都在两天内、在 A 机上测；以前的比值用的是较早的读数，GLM-5.3 的还来自 B 机。
- 其他引擎的数都是两次启动的均值。TensorRT-LLM 各次的波动比别的引擎大，从 5,746 到 6,331。
- Hy4：一部分注意力层 InferGround 用 FP8 跑，vLLM 用权重原本的精度 BF16 跑，领先的一部分可能来自这里。
- 这一版没有重测的引擎见 [2026.12.21 的测试说明](docs/zh-CN/benchmark-notes-v2026.12.21.md#路上的同行者)。

用这个测法，表中每一行 InferGround 都快于所测的引擎。但不是所有负载都这样：

- **五种混合负载里，GLM-5.3-Flash 有两种落后于 vLLM**：温度 0.7 采样为 0.86 倍，长文档、工具调用和结构化输出的混合为 0.83 倍。另外三种相当（0.98 到 1.00 倍）。我们计划在下一版改进这两种。
- **GLM-5.3 在同样五种混合负载上**是 SGLang 的 1.63 到 1.93 倍；SGLang 只跑了一次，只试了一种配置。
- 长 agent 对话各有高低，见[上表](#长-agent-对话)。

以前几版公布的混合负载和长 agent 对话倍数已撤下或更正，见[更正](CHANGELOG.md#corrections)。各性能页也列出其他引擎更好的地方，这些都在我们的待办清单上。

MiniMax-H3 生成视频，测法不同，见它的[性能页](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md)。

放在物理极限的尺度上看，那台机器上所有的引擎，包括我们，离理论上界都还很远。大家都还在半路上。

## 支持的模型与硬件

| 模型 | 特性 | 硬件 | 特性 | 状态 |
|---|---|---|---|---|
| GLM-5.3 | `model-glm53` | 8×B200 | `hw-b200x8` | 维护中 |
| DeepSeek-V4-Pro | `model-dsv4pro` | 8×B200 | `hw-b200x8` | 维护中 |
| DeepSeek-V4.1-Flash（1017 和 1214 两个权重） | `model-dsv41f` | 8×B200 | `hw-b200x8` | 维护中 |
| Hy4 | `model-hy4` | 8×B200 | `hw-b200x8` | 维护中 |
| MiniMax-H3（视频） | 无，用 `./build.sh --model mxh3` | 8×B200 | 无，用 `--hw b200x8` | 维护中 |
| MiMo-V2.6-Flash | `model-mimo26f` | 8×B200 | `hw-b200x8` | 维护中 |
| Hy4-Flash | `model-hy4f` | 8×B200 | `hw-b200x8` | 维护中 |
| GLM-5.3-Flash | `model-glm53f` | 8×B200 | `hw-b200x8` | 维护中 |

各模型的状态和最近一次改动它的版本见 [MODELS.md](MODELS.md)。

## 性能

每个模型的性能页给出：8×B200 上的输出吞吐（512 条请求，每条输入 8K、输出 1K token，256 路并发）、低并发和混合负载下的延迟、与参考引擎在同一份权重上的精度对比、与同一台机器上按同样布局（DP8 + EP8）测得的其他引擎的对比、离硬件极限的距离和后续工作，以及复现每个数字的命令（性能页为英文）：

| 模型 | 2026.12.28 | 上一版 |
|---|---|---|
| GLM-5.3 | [PERFORMANCE-v2026.12.28.md](models/glm53/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/glm53/b200x8/PERFORMANCE-v2026.12.21.md) |
| DeepSeek-V4-Pro | [PERFORMANCE-v2026.12.28.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.21.md) |
| DeepSeek-V4.1-Flash | [PERFORMANCE-v2026.12.28.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.21.md) |
| Hy4 | [PERFORMANCE-v2026.12.28.md](models/hy4/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/hy4/b200x8/PERFORMANCE-v2026.12.21.md) |
| MiMo-V2.6-Flash | [PERFORMANCE-v2026.12.28.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md) |
| Hy4-Flash | [PERFORMANCE-v2026.12.28.md](models/hy4f/b200x8/PERFORMANCE-v2026.12.28.md) | 2026.12.28 新增 |
| GLM-5.3-Flash | [PERFORMANCE-v2026.12.28.md](models/glm53f/b200x8/PERFORMANCE-v2026.12.28.md)；修复后：[PERFORMANCE-v2026.12.29.md](models/glm53f/b200x8/PERFORMANCE-v2026.12.29.md) | 2026.12.28 新增 |

每个版本发布后，它的性能页就冻结不再改动；各模型目录下的 `PERFORMANCE.md` 列出所有版本。各页也给出该模型最近一次 6 小时长稳的结果，多数在较早的构建上跑。这一版的构建只跑了 DeepSeek-V4-Pro：20,100 条请求没有失败，负载后的吞吐是负载前的 0.992；有一张卡的显存占用涨了 1,586 MiB，超过测试的上限 768，所以测试判为未通过。增长几乎都在第一个小时，之后每张卡最多再涨 156 MiB。这一版按有界增长接受，但 6 小时还不能证明上限在哪里。[docs/en/performance.md](docs/en/performance.md) 说明各页共用的测法、引擎对比规则，以及如何准备官方语料。

MiniMax-H3 生成视频，它的性能页用自己的测法（在延迟限制下每小时完成的请求数，与同一台机器上的 SGLang 和 vLLM-Omni 对比）：[models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md)。

## 快速开始

```bash
# 1. 为一个模型和一种硬件配置构建：32 线程主机上编译约 5-10 分钟，
#    首次另需下载 2.7-4.7 GB。
./build.sh --model glm53 --hw b200x8

# 2. 启动服务。首次启动时由官方权重准备运行时产物，并缓存在
#    ~/.cache/inferground 下（GLM-5.3 不到 1 秒；DeepSeek-V4.1-Flash 约 2 分钟）。
./target/release/inferground serve --model-path /path/to/GLM-5.3 --port 30000

# 3. 发送请求。
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "glm-5.3", "messages": [{"role": "user", "content": "Hello"}]}'
```

各模型指南（英文）：
[GLM-5.3](docs/en/quickstart-glm53.md) ·
[DeepSeek-V4-Pro](docs/en/quickstart-dsv4pro.md) ·
[DeepSeek-V4.1-Flash](docs/en/quickstart-dsv41f.md) ·
[Hy4](docs/en/quickstart-hy4.md) ·
[MiniMax-H3](docs/en/quickstart-mxh3.md) ·
[MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md) ·
[Hy4-Flash](docs/en/quickstart-hy4f.md) ·
[GLM-5.3-Flash](docs/en/quickstart-glm53f.md)。
从源码和在 Docker 中构建：[docs/en/build.md](docs/en/build.md)。

## 功能

以下是语言模型的功能。MiniMax-H3 有自己的 HTTP 接口，沿用 SGLang 视频服务的接口（`/v1/videos`），见 [docs/en/api-mxh3.md](docs/en/api-mxh3.md)。

- **API**：`/v1/chat/completions`、`/v1/completions`、`/v1/models`、Anthropic `/v1/messages`、`/tokenize`、`/detokenize`、`/health`、`/health_generate`、`/metrics`（Prometheus）、`/get_server_info`、中止请求。健康检查和指标见 [docs/en/metrics.md](docs/en/metrics.md)。
- **请求参数**：带用量统计的流式输出；temperature、top-p、top-k、min-p、seed；presence、frequency 和 repetition 惩罚；logit bias；停止字符串和停止 token id；最小和最大 token 数；logprobs 和 top logprobs；结构化输出（JSON schema、JSON object、正则）；工具调用（auto、required、指定函数）；单独返回的推理内容，可通过 `chat_template_kwargs` 开关。结束一次回答的 EOS 或停止 token 不出现在文本里，但计入 `usage`，logprobs 里也有它的一项，与 SGLang 和 vLLM 一致。
- **引擎**：8 卡注意力数据并行加 MoE 专家并行、连续批处理、分块预填、可与采样和结构化输出同时使用的多 token 预测投机解码、CUDA Graph、FP8。
- **跨请求缓存**：GPU 前缀缓存（基于页哈希的基数树）、主机内存层和硬盘层，以及在各数据并行 rank 之间感知缓存的路由。三层默认都关闭（只有 Hy4 的 GPU 前缀缓存默认打开），各用一个选项打开，适合共享系统提示、多轮对话和智能体场景。与 SGLang 和 vLLM 不同，前缀缓存默认关闭（Hy4 除外）：高并发下显存紧张、命中率低，而且实现本身仍有开销。选项及其代价见 [docs/en/cache.md](docs/en/cache.md) 和各模型的 quickstart。
- **运维**：过载时返回 503 并限制排队长度、预热、优雅停机、请求日志、Docker 镜像。

## 架构：为任何一种设备而设计

InferGround 用 **Rust** 编写。服务端是单个二进制：前端进程为每张卡各拉起一个工作进程，用的是同一个二进制，所以前端和工作进程总是来自同一次构建。服务进程不启动 Python 解释器，也不依赖任何其他推理框架。

首版只支持 NVIDIA B200，但 InferGround 从一开始就不是为某一家厂商设计的。它的结构允许**只用硬件厂商自己的软件库**完成一种设备的适配和优化。

### 两层结构：共用的服务层，独立的设备层

| 层 | 包含什么 | 与设备的关系 |
|---|---|---|
| 服务层（所有模型、所有设备共用） | HTTP 接口（OpenAI / Anthropic 协议、流式输出、过载控制）、分词与对话模板、工具调用与推理内容解析、结构化输出约束、跨请求缓存框架（前缀索引、主机内存层、硬盘层）、进程管理 | 与设备无关，不含任何设备代码 |
| 设备层（每个"模型 × 设备"一套） | 批处理与调度、prefill 与 decode 步、投机解码、设备上采样、显存与权重布局、多卡并行与通信、全部设备内核 | 只为这一种设备编写 |

两层之间的接口只描述"模型做什么"（收一批请求、跑一步、交出 token），不描述"在什么设备上做"。设备在编译时选定：每种设备是一个硬件特性，代码放在各模型自己目录下的独立子目录里。增加一种设备，就是新增这样一个目录，服务层一行不用改。

没有为了兼容多种硬件而设计的公共抽象层，也就没有"最大公约数"的限制。新设备的专用指令、存储层级、互联拓扑，都可以在自己的设备层里直接、完整地用上。

### 一种设备需要提供什么

设备层的主体是 Rust 写的主机侧编排：调度、批处理、内存管理、投机解码的控制流、多卡协同。它通过 C 接口调用设备软件栈，对设备的要求只有几类基础能力：

- **运行时**：显存分配、流与事件、内核加载与启动；
- **内核编译器**：把内核编译成设备镜像，在构建时完成，服务运行时不再编译；
- **集合通信库**：多卡之间的 all-to-all、all-reduce 等；
- **数学库（可选）**：矩阵乘等基础算子，也可以用自写内核替代。

这些能力，主流加速器厂商的软件栈都会提供。权重布局也是按设备生成的：首次启动时，官方权重被转换成这台设备的内核最适合的布局并缓存下来，所以不同设备可以有完全不同的数据排布，不必迁就其他设备。

### 首版复用了哪些现成实现

为了赶上首版进度，B200 上的一部分设备内核复用了成熟的开源实现（注意力、MoE、矩阵乘、通信等），并按每个模型的实际形状重新生成。它们以预编译内核或独立库的形式，被设备层通过 C 接口调用。

它们都封装在各自的"模型 × 设备"目录内部，服务层和其他组合都看不到。主机侧的调度、批处理、缓存、投机解码和采样编排，都是 InferGround 自己用 Rust 写的，不依赖这些内核来自哪里。所以它们是首版的选择，不是架构上的依赖：在 B200 上，我们会按收益逐步换成更贴近物理极限的实现；在其他设备上，同样的位置可以直接放上厂商自己的内核库，或者为这块硬件专门写的内核。

### 对硬件厂商意味着什么

- **只做设备层，其余现成可用。** 适配一种新设备，工作量集中在设备层：内核、显存管理、多卡通信。服务层的 API 兼容、对话模板与解析、结构化输出、跨请求缓存都可以直接使用，用户看到的服务行为和 B200 上一致。
- **只依赖厂商自己的软件栈。** 不需要先移植某个第三方推理框架或某个第三方编程语言的运行时，也不必等上游项目接受补丁。
- **优化不受其他设备牵制。** 你在自己设备上的每一次优化，回归范围只是这一个组合（即上文的 O(1)），不需要证明它对其他厂商的设备没有影响，也不会被别人的改动拖累。
- **同一把尺子。** 同一套黑盒测试系统（正确性、精度、稳定性、性能），同一个官方测法，同一套"离上界还有多远"的报告方式。不同设备上的结果可以直接放在一起看，比较的是各自离物理极限的距离。

## 基准原则

InferGround 选定基准测试的原则只有一句话：

> **在不影响用户体验的前提下，把指定设备每秒产出的 token 数最大化。**

具体做法：

- **工作负载**：每条请求输入 8,192 个 token、输出 1,024 个 token，256 路并发闭环，共 512 条请求；设备为 8×B200 单机。
- **吞吐**：报告整个测试窗口内平均每秒输出的 token 数。
- **用户体验门槛**：每条请求从第一个 token 之后、平均每个 token 的生成时间（TPOT）不超过 100 ms，即每一路的输出速度不低于约 10 token/s，与人阅读的速度相当。
- **首 token 时间（TTFT）**：不设门槛，报告分布。测试一开始会同时放出 256 条请求，约 200 万个输入 token 要排队预填，所以 TTFT 的高分位主要反映这种突发到达，而不是稳态下的等待。
- **精度不打折**：每个模型都要和参考引擎在同一批题目上比较精度，差异须在统计噪声以内。

完整测法和公平性规则（所有引擎用同一台机器、同一份权重、同一个测试客户端和同一批请求；都用 DP8 + EP8；每个引擎都调过配置、至少两次独立启动；窗口内主机停顿的运行作废重测）见 [docs/en/performance.md](docs/en/performance.md) 和各性能页。

## 环境要求与已知限制

- 单机 8×NVIDIA B200、CUDA 13.0、Rust 1.98.1；完整清单见 [docs/en/build.md](docs/en/build.md#dependency-matrix)。
- **GLM-5.3 主机前置条件：** NVIDIA 驱动（`libcuda.so.1`）和系统的 `libpython3.12`；运行时不需要 CUDA 工具包（构建需要，见依赖矩阵）。
- **DeepSeek-V4.1-Flash 主机前置条件：** NVIDIA 驱动、系统的 `libpython3.12`（构建编译的 Engram 库会链接它）和 `g++`（GCC 13）。DeepGEMM 在准备阶段和服务启动时会用构建下载的固定版本 CUDA 编译器调用它；主机上不需要 CUDA 工具包。构建会停下来，直到你选择打开或关闭 FA4 视觉注意力（`--fa4 on` 或 `--fa4 off`，见下文许可说明）。
- **MiniMax-H3 主机前置条件：** NVIDIA 驱动，以及 `PATH` 上 6.0 或更新版本的 `ffprobe` 和 `ffmpeg`（默认服务启动时就需要）；运行时不需要 CUDA 工具包。

## 验证范围

各语言模型的发布测试覆盖的范围，来自其性能页（默认配置见 "Version and setup"，结果见 "Results of this release"）：

| | GPU 与并行方式 | 这一版测过的并发 | 默认上下文上限（token） | 输入 | 投机解码 |
|---|---|---|---:|---|---|
| GLM-5.3 | 8×B200，DP8 + EP8 | 256 | 1,048,576 | 文本 | 开（MTP） |
| DeepSeek-V4-Pro | 8×B200，DP8 + EP8 | 256 | 1,048,576 | 文本 | 开（MTP） |
| DeepSeek-V4.1-Flash | 8×B200，DP8 + EP8 | 256 | 1,048,576 | 文本和图像 | 开（DSpark） |
| Hy4 | 8×B200，DP8 + EP8 | 256 | 900,086 | 文本和图像 | 开（DFly2） |
| MiMo-V2.6-Flash | 8×B200，DP8 + EP8 | 256 | 1,048,576 | 文本 | 开（MTP） |
| Hy4-Flash | 8×B200，DP8 + EP8 | 1、16、64 和 256 | 1,048,566 | 文本和图像 | 开（DFly2） |
| GLM-5.3-Flash | 8×B200，DP8 + EP8 | 1、16、64 和 256 | 1,048,576 | 文本和图像 | 开（MTP） |

每个模型每卡最多同时运行 32 条请求，单机 256 条，更多的在队列中等待。前缀缓存默认关闭，只有 Hy4 默认打开。Hy4 的上下文上限随一些选项变化，见它的 [quickstart](docs/en/quickstart-hy4.md)。

每个语言模型都通过兼容 OpenAI 的 HTTP 接口提供服务，并用 `testkit/` 中的测试套件测试；各性能页报告与参考引擎对比的正确性、精度和性能结果，包括没有通过的项。只支持单机 8×B200。超过上下文上限的请求会被拒绝并返回错误。

MiniMax-H3 在单机 8 张卡上一次运行一个任务。测过什么、没测什么，见它的[性能页](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md)。

## 下一步

**官方测法：剩余空间不到 5% 的模型不再专门优化。** 官方吞吐保留为回归门，任何改动都不许让它退步。空间按可达上界算，口径见各模型性能页。
- DeepSeek-V4-Pro 达到可达上界的 95%–99%，DeepSeek-V4.1-Flash 在 2026.12.7 时达到其上界的 93%–98%，都不再为官方测法排优化。
- GLM-5.3 的实测高于不开 Mega MoE 时算出的上界；上界还没有重算。
- Hy4 的默认配置达到中性情景的 82%–84%。我们原计划在这一版默认打开 Mega MoE 和融合 iHC 内核，现在仍默认关闭：新选项 `bf16_attention_inputs` 让注意力的输入用 BF16，三项一起打开比默认配置快 18%，但有一项精度检查（补全格式的 GSM8K）和 vLLM 的差仍超出限度，而且上下文上限更短。
- MiMo-V2.6-Flash、Hy4-Flash 和 GLM-5.3-Flash 先算出可达上界，再按同一条判断。

各模型性能页 "Next optimizations" 一节的清单保留，供参考。

**重点是长 agent 对话和混合负载**，它们和官方测法同等重要：
- GLM-5.3-Flash：在落后的两种混合负载上追上 vLLM，计划在下一版完成；并缩短长 agent 对话里最慢的首 token 等待。
- DeepSeek-V4.1-Flash：长 agent 对话的总吞吐高于 SGLang，但每用户速度只有 0.65 倍。
- MiMo-V2.6-Flash：2026.12.21 计划的主机内存层已进这一版。有了它，长 agent 对话的总吞吐与 SGLang 相当（1.01 倍，SGLang 只跑了一次），每用户速度是 1.89 倍；首 token 时间的 p90 仍比 SGLang 长 25%。
- GLM-5.3 和 DeepSeek-V4-Pro：打开前缀缓存时，在持续的极端过载下，有些请求可能一直等不到处理（已知限制，见[更新日志](CHANGELOG.md)）。
- DeepSeek-V4-Pro、Hy4 和 Hy4-Flash：按我们的对比规则测一个其他引擎，再判断差距。

官方测法离理论上界还有一段今天说不出具体做法的距离：在功耗上限内重新分配张量核和显存的工作，让专家并行少等，让少行数的步不再被固定延迟主导。把这些问题一个个变成可以排期的工作，可达上界才会继续向理论上界推进。这是一条长路，也是 InferGround 存在的理由。

## 一起探索

**以 InferGround 为基线。** InferGround 以 Apache-2.0 许可开源。欢迎任何人以它为基线，继续探索推理的物理极限：换一种并行方式、写一个更好的内核、试一种新的调度。每个组合的代码都是独立的，你改动一个组合，不需要顾虑会影响其他组合。参见下文的[参与贡献](#参与贡献)。

**征集设备。** 如果你手里有 InferGround 还不支持的数据中心设备，欢迎告诉我们。InferGround 团队会和你一起，在这台设备上把推理做到极限，并按上文的方法给出离上界还有多远的报告。请在 [InferGround/inferground](https://github.com/InferGround/inferground/issues) 提交 issue，并提供：

- 设备型号、单机卡数和互联方式；
- 厂商软件栈及版本；
- 希望运行的模型；
- 可以提供的访问方式。

## 参与贡献

**欢迎提交 pull request，但本仓库不直接合并 pull request。**

InferGround 是系统软件。内核或调度器里的一个错误，可能让回答出错、让服务在高负载下崩溃，或者让吞吐下降；其中很多问题只有在目标硬件上、跑完整套测试才会暴露。所以本仓库 `main` 上的每个提交都是一次发布：先在我们的私有仓库里开发，在 8x B200 上通过完整的发布测试，再在发布日（通常每周一次）提交到这里。我们自己的改动也走完全相同的路径，任何人都不直接向本仓库提交。

一个 pull request 会经过四步：

1. **在这里评审。** 你向 `main` 提交 pull request，CI 跑 CPU 检查，维护者在 pull request 里评审，并和你讨论。比修 bug 更大的改动，请先开 issue，在写代码之前把设计谈定。
2. **合入私有仓库。** 改动被接受后，由维护者把你的提交合入我们的私有仓库。如果需要适配私有仓库里新的改动，适配会放在单独的提交里，并在 pull request 里说明。
3. **完整测试。** 你的改动和其他所有改动一样，在 8x B200 上跑完整的发布测试：
   - 正确性和精度，与参照引擎对比；
   - 高负载下的稳定性和鲁棒性；
   - 官方性能测法。

   某项测试没通过时，我们会把结果贴在 pull request 里，pull request 保持打开，等你修复。
4. **随版本发布。** 改动随它通过测试后的第一个版本发布。之后我们关闭 pull request，附上这个版本的链接。因为每个版本在本仓库只有一个提交，GitHub 上 pull request 会显示为"已关闭"而不是"已合并"。你会以共同作者（`Co-authored-by`）出现在这个版本的提交上，并在[更新日志](CHANGELOG.md)里署名。

**提交 pull request 之前，请先测试。** 我们跑的测试全部在 [`testkit/`](testkit/README.md) 里。你事先跑得越多，改动进得越快：

| 你的改动 | 先跑什么 |
|---|---|
| 任何改动 | CPU 检查，不需要 GPU：`IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo` |
| testkit 本身 | 它的自测，只用 CPU：`pytest -q testkit/tests` |
| 在 GPU 上运行的部分（如果你有 8x B200） | 对每个改到的模型跑 testkit 的 `smoke,api,correctness`；改了数值计算再加 `accuracy`；改了速度就用官方性能测法测改动前后两次。把 `result.json` 附在 pull request 里 |

没有 8x B200 也可以提交，在 pull request 里说明即可，GPU 测试由我们来跑。具体命令见 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按 [SECURITY.md](SECURITY.md) 的方式报告，不要用 pull request。

## 文档

以下文档为英文：

- [架构概览](docs/en/architecture.md)
- [性能：测法、对比规则与语料](docs/en/performance.md)
- [跨请求 KV 缓存：分层、选项、路由与代价](docs/en/cache.md)
- [健康检查与 Prometheus 指标](docs/en/metrics.md)
- [多台服务器之间的负载均衡](docs/en/load-balancing.md)
- [测试（正确性、精度、稳定性）](testkit/README.md)
- [贡献指南](CONTRIBUTING.md) · [安全](SECURITY.md) ·
  [行为准则](CODE_OF_CONDUCT.md) · [更新日志](CHANGELOG.md)

## 第三方运行时组件

构建过程会直接从 NVIDIA 下载一些非开源组件；构建 InferGround 即表示你接受它们的许可条款：

- CuTe DSL 运行时（`libcute_dsl_runtime.so`，来自 `nvidia-cutlass-dsl` 包），适用 NVIDIA Software License Agreement；
- NVSHMEM（`nvidia-nvshmem-cu13`）和 CUDA 运行时库，适用 NVIDIA 的最终用户许可协议；
- 仅 DeepSeek-V4.1-Flash：CUDA 13.2.86 编译器（`nvidia-cuda-nvcc`、`nvidia-nvvm`、`nvidia-cuda-crt`、`nvidia-cuda-cccl`），适用 NVIDIA CUDA EULA，用于在你的机器上编译内核；
- 仅 DeepSeek-V4.1-Flash，且仅在打开 FA4 视觉注意力构建时（`./build.sh --model dsv41f --hw b200x8 --fa4 on`；构建会停下来，直到你选择 `--fa4 on` 或 `--fa4 off`）：CuTe DSL（`nvidia-cutlass-dsl` 及其 `nvidia-cutlass-dsl-libs-*` wheel，从 PyPI 下载），适用 NVIDIA Software License Agreement，而不是 Apache-2.0；使用 `--fa4 on` 构建即表示接受这些条款。它与开源的 FA4 源码（`flash-attn-4`，BSD-3-Clause）及其 Python 依赖一起，在你的机器上生成 FA4 库。生成的库、CuTe DSL 运行时和下载的 wheel（`inferground-kernels/fa4/`、`inferground-sources/fa4-wheels/`）不得再分发：转交构建目录或镜像前请删除它们。`--fa4 off` 构建不含这些组件，视觉塔改用内置注意力，每张图像约慢 12 倍（图文混合吞吐约为 `--fa4 on` 的 0.43；纯文本请求不受影响）。

MiniMax-H3 的构建还会从 PyPI 下载 `imageio-ffmpeg` wheel。其中的 `ffmpeg` 程序是开源的，适用 GPL-3.0-or-later；服务把它作为单独的进程运行，用来写 MP4 文件。

InferGround 不再分发这些组件。全部构建输入及其版本、来源和许可见 [docs/en/build.md](docs/en/build.md#third-party-build-inputs) 和 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。

## 许可

InferGround 以 [Apache License 2.0](LICENSE) 许可发布。其中包含从其他开源项目移植或派生的代码，它们的声明见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。模型权重不属于本仓库，适用各自的许可。

Hy4 和 Hy4-Flash 权重由腾讯以 Tencent Hy License 1.0 授权。该许可派生自 Apache License 2.0，但增加了商业条款（第 10 条，大规模模型即服务使用），因此不是 Apache License。权重需你自行从 Hugging Face（`tencent/Hy4`、`tencent/Hy4-FP8`；Hy4-Flash 为 `tencent/Hy4-flash-FP8`）下载，Hy4 也可从 ModelScope（`Tencent-Hunyuan/Hy4`）或 GitCode 下载，其使用受腾讯许可约束。InferGround 不分发这些权重。

MiniMax-H3 权重由 MiniMax 以 MiniMax H3 Community License Agreement 授权，它不是开源许可。该许可不适用于欧盟、英国、韩国和美国，并增加了商业条款（第 IV 条）和使用限制（第 V 条和附件 A）。权重需你自行从 Hugging Face（`MiniMaxAI/MiniMax-H3`）下载，其使用受 MiniMax 许可约束。InferGround 不分发这些权重。详见 [quickstart](docs/en/quickstart-mxh3.md#1-requirements)。

MiMo-V2.6-Flash 权重由小米以 MIT 许可授权。其模型卡另附一份使用须知，小米说明它不修改许可。权重需你自行从 Hugging Face（`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`）下载，InferGround 不分发这些权重。

GLM-5.3-Flash 权重由智谱（Z.ai）以 MIT 许可发布。权重需你自行从 Hugging Face（`zai-org/GLM-5.3-Flash`）下载，InferGround 不分发这些权重。

> 本文件是 [README.md](README.md) 的中文版；两者内容不一致时，以英文版为准。
