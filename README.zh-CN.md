# InferGround

[English](README.md) | **简体中文**

**探索推理的物理极限。**

InferGround 是一个用 Rust 和 CUDA 编写的大模型推理引擎，面向单机 NVIDIA Blackwell 服务器。模型和硬件在构建时选定：一次构建只产出一个 `inferground` 二进制，专门服务一个模型在一种硬件配置上运行，官方服务配置也一并编译进去。构建完成后，`inferground serve` 启动一个兼容 OpenAI 和 Anthropic 协议的服务，不需要任何环境变量或调优参数。

> **安全提示：** 2026.12.7 到 2026.12.21 的版本，构造的 JSON 请求能让服务退出。请升级到 2026.12.24，详见[安全公告](https://github.com/InferGround/inferground/security/advisories)。

> 状态：2026.12.24 版，即 2026.12.21 加上这项修复（首个公开版本为 2026.12.7）；下文的性能数字沿用 2026.12.21 发布时的。改动见 [CHANGELOG.md](CHANGELOG.md)。经过验证的范围见[验证范围](#验证范围)，范围之外的用法均属实验性质。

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

首版支持 8×NVIDIA B200 单机上的四个模型：GLM-5.3、DeepSeek-V4-Pro、DeepSeek-V4.1-Flash、Hy4。2026.12.14 版新增 MiniMax-H3，一个生成有声视频的模型。2026.12.21 版新增 MiMo-V2.6-Flash。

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

我们同等看待两类负载，都在 8×B200 上、用各模型的发布版默认配置测：

- **[官方测法](#基准原则)**：256 路并发，提示词固定 8,192 token，闭环，看每秒输出 token。
- **[长 agent 对话](#长-agent-对话)**：回放录下的 coding-agent 会话，256 路并发，提示词逐轮变长、大部分前缀可复用，前缀缓存打开，看每秒总 token。

这一版的主要工作在后一类：两种设置都测过的三个模型，长 agent 对话的吞吐用 2026.12.21 默认设置是用 2026.12.14 默认设置的 2.0 到 3.8 倍（同机、同测法，发布前构建）；官方吞吐保持住了（GLM-5.3 +2.2%，其余三个在 ±2% 以内）。

### 官方测法

2026.12.14 一列是上一版，数取自它的 README。每一行的两个数都在同一台机器上、用同一测法测得，是哪台机器、测了几次见注。两种上界的估算方法和其中的每一项工作，见各模型的性能页。

| 模型 | 2026.12.14 (tok/s) | 2026.12.21 (tok/s) | 变化 | 可达上界 (tok/s) | 达到可达上界 | 理论上界 (tok/s，仅参考) |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3[¹](docs/zh-CN/benchmark-notes-v2026.12.21.md#o1) | 8,558 | 8,749 | +2.2% | 未重算[¹](docs/zh-CN/benchmark-notes-v2026.12.21.md#o1) | 暂不给出[¹](docs/zh-CN/benchmark-notes-v2026.12.21.md#o1) | 18,100 |
| DeepSeek-V4-Pro[³](docs/zh-CN/benchmark-notes-v2026.12.21.md#o3) | 8,494 | 8,531 | 持平（±2% 内）[³](docs/zh-CN/benchmark-notes-v2026.12.21.md#o3) | 8,560–8,890（沿用 2026.12.14） | 95%–99% | 16,700 |
| DeepSeek-V4.1-Flash[⁴](docs/zh-CN/benchmark-notes-v2026.12.21.md#o4) | 24,255 | 24,482 | 持平（±2% 内）[⁴](docs/zh-CN/benchmark-notes-v2026.12.21.md#o4) | 24,460–25,750（沿用 2026.12.7）[⁴](docs/zh-CN/benchmark-notes-v2026.12.21.md#o4) | 未重算[⁴](docs/zh-CN/benchmark-notes-v2026.12.21.md#o4) | 81,000 |
| Hy4[⁷](docs/zh-CN/benchmark-notes-v2026.12.21.md#o7) | 4,285 | 4,281 | 持平（±2% 内）[⁷](docs/zh-CN/benchmark-notes-v2026.12.21.md#o7) | 中性 5,060–5,200；乐观暂不给出[²](docs/zh-CN/benchmark-notes-v2026.12.21.md#o2) | 中性 82%–85%；乐观暂不给出[²](docs/zh-CN/benchmark-notes-v2026.12.21.md#o2) | 15,859 |
| MiMo-V2.6-Flash[⁸](docs/zh-CN/benchmark-notes-v2026.12.21.md#o8) | - | 12,542 | 新模型[⁸](docs/zh-CN/benchmark-notes-v2026.12.21.md#o8) | 未计算 | 未计算 | 未计算 |

每一行都是两个版本在同一台机器上、用同一测法比较；±2% 以内的变化写"持平"。每个上标链到对应的注：哪台机器、测了几次、什么构建、上界怎么估。理论上界为什么今天还够不着，以及这张表的全部注，见[测试说明](docs/zh-CN/benchmark-notes-v2026.12.21.md#官方测法)。

### 长 agent 对话

testkit 的 `perf.agent` 回放 AgentX 语料里录下的 coding-agent 会话：每个请求都重发整个会话的历史，提示词逐轮变长，最长约一百万 token，同时有 256 个会话在跑。每个引擎都打开前缀缓存。表中是计时窗口内每秒总 token（提示词加输出）。各行都在 B 机上测。

| 模型 | 2026.12.14 默认设置（总 tok/s） | 2026.12.21 默认设置（总 tok/s） | 变化 | 2026.12.21 默认设置（输出 tok/s） | 同机其他引擎，长对话配置（总 tok/s） | 其他引擎（输出 tok/s） | InferGround 的比值（按总 tok/s） |
|---|---:|---:|---:|---:|---|---:|---:|
| GLM-5.3[ᵃ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-a) | 85,671 | 188,174 | +120% | 1,281 | SGLang 2544c9a 137,599 | 975 | 1.37x[ᵃ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-a) |
| DeepSeek-V4-Pro[ᵇ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-b) | 104,844 | 208,066 | +98% | 1,432 | SGLang 0.5.23 165,105 | 1,356 | 1.26x[ᵇ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-b) |
| DeepSeek-V4.1-Flash[ᶜ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-c) | 309,297 / 320,923 | 1,187,931 | +284% / +270% | 9,075 | SGLang nightly e45e1d0c 908,286 | 6,210 | 1.31x[ᶜ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-c) |
| Hy4[ᵈ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-d) | 未测 | 64,039 | - | 722 | 没有健康的运行 | - | 不给出 |
| MiMo-V2.6-Flash[ᵉ](docs/zh-CN/benchmark-notes-v2026.12.21.md#ag-e) | -（新增） | 53,026 | - | 390 | SGLang 0.5.23 97,806 | 822 | 0.54x |

总 tok/s =（输入 + 输出 token）÷ 窗口秒数，输入包括命中前缀缓存的部分（AgentX 的定义），所以大部分是命中缓存的输入。比值按总 tok/s 算。各行用的是发布前构建、窗口长度不同，行与行之间不比较。各行的构建、次数和其他引擎的测量条件见[测试说明](docs/zh-CN/benchmark-notes-v2026.12.21.md#长-agent-对话)。

## 路上的同行者

在追求物理极限的路上，SGLang、vLLM、TensorRT-LLM、DeepInfer 都是我们的同行者，我们从它们的实现里学到了很多。为了让读者在同一台机器上有个参照，我们按同一测法、同样的并行方式（DP8 + EP8），把它们各自调到我们找到的最好配置来测：

| 模型 | 机器 | InferGround 2026.12.21 (tok/s) | 同机测过的其他开源引擎，各自最佳配置 (tok/s) | InferGround 对各引擎的比值，2026.12.14 → 2026.12.21 |
|---|---|---:|---|---|
| GLM-5.3 | B | 8,749 | TensorRT-LLM 6,176；SGLang 4,892；vLLM 4,820 | 1.39x → 1.42x；1.75x → 1.79x；1.78x → 1.81x |
| DeepSeek-V4-Pro | A | 8,531 | SGLang 7,474[⁵](docs/zh-CN/benchmark-notes-v2026.12.21.md#f5) | 1.137x → 1.141x |
| DeepSeek-V4.1-Flash | A | 24,482 | DeepInfer 22,348[⁹](docs/zh-CN/benchmark-notes-v2026.12.21.md#f9) | 1.09x → 1.10x |
| Hy4[⁶](docs/zh-CN/benchmark-notes-v2026.12.21.md#f6) | A | 4,281 | vLLM 2,613；SGLang 2,231 | 1.64x → 1.64x；1.92x → 1.92x |

其他引擎各自用我们找到的最好配置，只在同一台机器内比较（A 机和 B 机是两台同型的 8×B200 机器）。MiMo-V2.6-Flash 和 MiniMax-H3 与其他引擎的对比、较早的读数和各行的测量条件，见[测试说明](docs/zh-CN/benchmark-notes-v2026.12.21.md#路上的同行者)。

在这个测法下，四个语言模型的吞吐都高于同一台机器上测过的任何开源引擎。2026.12.14 和 2026.12.21 的这一比较用的是其他引擎为 2026.12.7 测的读数，只有 DeepInfer 为 2026.12.14 重新测过。这不是我们设定的目标，而是沿着"逼近物理极限"这条路自然走到的地方。同行者在一些场景和指标上做得比我们好，各性能页的"其他引擎更好的地方"如实列出，也都在我们的待办清单上。

放在物理极限的尺度上看，同一台机器上所有的引擎，包括我们，离理论上界都还很远。大家都还在半路上。

## 支持的模型与硬件

| 模型 | 特性 | 硬件 | 特性 | 状态 |
|---|---|---|---|---|
| GLM-5.3 | `model-glm53` | 8×B200 | `hw-b200x8` | 维护中 |
| DeepSeek-V4-Pro | `model-dsv4pro` | 8×B200 | `hw-b200x8` | 维护中 |
| DeepSeek-V4.1-Flash | `model-dsv41f` | 8×B200 | `hw-b200x8` | 维护中 |
| Hy4 | `model-hy4` | 8×B200 | `hw-b200x8` | 维护中 |
| MiniMax-H3（视频） | 无，用 `./build.sh --model mxh3` | 8×B200 | 无，用 `--hw b200x8` | 维护中 |
| MiMo-V2.6-Flash | `model-mimo26f` | 8×B200 | `hw-b200x8` | 维护中 |

各模型的状态和最近一次改动它的版本见 [MODELS.md](MODELS.md)。

## 性能

每个模型的性能页给出：8×B200 上的输出吞吐（512 条请求，每条输入 8K、输出 1K token，256 路并发）、低并发和混合负载下的延迟、与参考引擎在同一份权重上的精度对比、与同一台机器上按同样布局（DP8 + EP8）测得的其他引擎的对比、离硬件极限的距离和后续工作，以及复现每个数字的命令（性能页为英文）：

| 模型 | 2026.12.21 | 上一版 |
|---|---|---|
| GLM-5.3 | [PERFORMANCE-v2026.12.21.md](models/glm53/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md) |
| DeepSeek-V4-Pro | [PERFORMANCE-v2026.12.21.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.14.md) |
| DeepSeek-V4.1-Flash | [PERFORMANCE-v2026.12.21.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.14.md) |
| Hy4 | [PERFORMANCE-v2026.12.21.md](models/hy4/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md) |
| MiMo-V2.6-Flash | [PERFORMANCE-v2026.12.21.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md) | 2026.12.21 新增 |

每个版本发布后，它的性能页就冻结不再改动；各模型目录下的 `PERFORMANCE.md` 列出所有版本。每个语言模型的 2026.12.21 性能页都有一节写明相对 2026.12.14 的变化，包括变差的地方。2026.12.21 构建的 6 小时长稳：Hy4 已完成（通过），其余语言模型仍在进行，结果写进下一版的性能页。[docs/en/performance.md](docs/en/performance.md) 说明各页共用的测法、引擎对比规则，以及如何准备官方语料。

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
[MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md)。
从源码和在 Docker 中构建：[docs/en/build.md](docs/en/build.md)。

## 功能

以下是语言模型的功能。MiniMax-H3 有自己的 HTTP 接口，沿用 SGLang 视频服务的接口（`/v1/videos`），见 [docs/en/api-mxh3.md](docs/en/api-mxh3.md)。

- **API**：`/v1/chat/completions`、`/v1/completions`、`/v1/models`、Anthropic `/v1/messages`、`/tokenize`、`/detokenize`、`/health`、`/health_generate`、`/metrics`（Prometheus）、`/get_server_info`、中止请求。健康检查和指标见 [docs/en/metrics.md](docs/en/metrics.md)。
- **请求参数**：带用量统计的流式输出；temperature、top-p、top-k、min-p、seed；presence、frequency 和 repetition 惩罚；logit bias；停止字符串和停止 token id；最小和最大 token 数；logprobs 和 top logprobs；结构化输出（JSON schema、JSON object、正则）；工具调用（auto、required、指定函数）；单独返回的推理内容，可通过 `chat_template_kwargs` 开关。结束一次回答的 EOS 或停止 token 不出现在文本里，但计入 `usage`，logprobs 里也有它的一项，与 SGLang 和 vLLM 一致。
- **引擎**：8 卡注意力数据并行加 MoE 专家并行、连续批处理、分块预填、可与采样和结构化输出同时使用的多 token 预测投机解码、CUDA Graph、FP8。
- **跨请求缓存**：GPU 前缀缓存（基于页哈希的基数树）、主机内存层和硬盘层，以及在各数据并行 rank 之间感知缓存的路由。三层默认都关闭，各用一个选项打开，适合共享系统提示、多轮对话和智能体场景。与 SGLang 和 vLLM 不同，前缀缓存默认关闭：高并发下显存紧张、命中率低，而且实现本身仍有开销。选项及其代价见 [docs/en/cache.md](docs/en/cache.md) 和各模型的 quickstart。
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

| | GLM-5.3 | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash | Hy4 |
|---|---|---|---|---|
| GPU | 8×B200，单机 | 8×B200，单机 | 8×B200，单机 | 8×B200，单机 |
| 并行方式 | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 |
| 同时运行的请求 | 每卡最多 32 条，单机 256 条；更多的在队列中等待 | 同左 | 同左 | 同左 |
| 测过的并发 | 256（1、16、64 沿用 2026.12.7） | 256（本版未测 1、16、64） | 1、16、64 和 256 | 256（1、16、64 沿用 2026.12.7） |
| 默认上下文上限 | 1,048,576 token | 1,048,576 token | 1,048,576 token | 900,086 token（关掉 pooled prefill 或关掉投机解码时为 917,110；打开 Mega MoE 时为 804,086，打开 Mega MoE 并关掉 pooled prefill 时为 822,390） |
| 输入 | 文本 | 文本 | 文本和图像 | 文本和图像 |
| 投机解码 | 开（MTP） | 开（MTP） | 开（DSpark） | 开（DFly2） |
| 前缀缓存默认 | 关 | 关 | 关 | 关 |

每个语言模型都通过兼容 OpenAI 的 HTTP 接口提供服务，并用 `testkit/` 中的测试套件测试；各性能页报告与参考引擎对比的正确性、精度和性能结果，包括没有通过的项。只支持单机 8×B200。超过上下文上限的请求会被拒绝并返回错误。

MiniMax-H3 在单机 8 张卡上一次运行一个任务。测过什么、没测什么，见它的[性能页](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md)。

## 下一步

**官方测法：剩余空间不到 5% 的模型不再专门优化。** 官方吞吐保留为回归门，任何改动都不许让它退步。空间按可达上界算，口径见各模型性能页。
- DeepSeek-V4-Pro 已达到可达上界的 95%–99%，不再为官方测法排优化。
- DeepSeek-V4.1-Flash 在 2026.12.7 时达到其上界的 93%–98%，同样不再排。
- GLM-5.3 的实测已高于不开 Mega MoE 时算出的上界。在本版上重算可达上界后，按同一条判断。
- Hy4 的默认配置达到中性情景的 82%–85%。剩余空间主要在默认打开 Mega MoE 和融合 iHC 内核：本版因精度检查没过仍默认关闭，正在修，目标 2026.12.28。
- MiMo-V2.6-Flash 先算出可达上界，再按同一条判断。

各模型性能页 "Next optimizations" 一节的清单保留，供参考。

**优化重点转向长 agent 对话负载。** 本版这类负载已是上一版默认设置的 2.0–3.8 倍，接下来它和官方测法同等重要：
- MiMo-V2.6-Flash：总吞吐只有 SGLang 的 0.54 倍，原因是还没有主机内存缓存层，前缀缓存命中率 33%，SGLang 是 94%。下一步引入主机层，目标是不落后。
- DeepSeek-V4-Pro：按总吞吐是 1.26 倍，按输出只有 1.06 倍。先查清这个差别来自两边窗口内的提示长度不同，还是每个输出 token 的成本更高。
- Hy4：先测出健康的竞品参照，再判断差距。
- GLM-5.3、DeepSeek-V4.1-Flash：其他引擎按正式版、最好配置，在与我们相同的时段重测，比值以重测为准。
- 测法：agent 数据用发布构建测、每项至少两次，并列入每个版本的发布测试，与官方测法同等对待。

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

Hy4 权重由腾讯以 Tencent Hy License 1.0 授权。该许可派生自 Apache License 2.0，但增加了商业条款（第 10 条，大规模模型即服务使用），因此不是 Apache License。权重需你自行从 Hugging Face（`tencent/Hy4`、`tencent/Hy4-FP8`）、ModelScope（`Tencent-Hunyuan/Hy4`）或 GitCode 下载，其使用受腾讯许可约束。InferGround 不分发这些权重。

MiniMax-H3 权重由 MiniMax 以 MiniMax H3 Community License Agreement 授权，它不是开源许可。该许可不适用于欧盟、英国、韩国和美国，并增加了商业条款（第 IV 条）和使用限制（第 V 条和附件 A）。权重需你自行从 Hugging Face（`MiniMaxAI/MiniMax-H3`）下载，其使用受 MiniMax 许可约束。InferGround 不分发这些权重。详见 [quickstart](docs/en/quickstart-mxh3.md#1-requirements)。

MiMo-V2.6-Flash 权重由小米以 MIT 许可授权。其模型卡另附一份使用须知，小米说明它不修改许可。权重需你自行从 Hugging Face（`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`）下载，InferGround 不分发这些权重。

> 本文件是 [README.md](README.md) 的中文版；两者内容不一致时，以英文版为准。
