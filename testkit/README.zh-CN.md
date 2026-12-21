# InferGround testkit

[English](README.md) | **简体中文**

testkit 从外部测试大模型推理服务：只通过 OpenAI 和 Anthropic 的 HTTP 接口，回答关于这个服务的三个问题——输出**对不对**，运行**稳不稳**，速度**快不快**。

- [目的](#目的)
- [测试执行过程](#测试执行过程)
- [使用方法](#使用方法)
- [评估方法](#评估方法)
- [参考手册](REFERENCE.md)（英文）：每个套件、门槛、配置项和数据集的细节

## 目的

testkit 有两个目的。

**一、保证 InferGround 在每种硬件上的每个模型都没有问题。** InferGround 一次只针对一个模型和一种硬件构建，testkit 也按这个粒度验收：每个"模型 × 硬件"组合单独测试，有自己的预期和参照数据，只有通过的组合才能发布。一个组合通过，不代表另一个组合也没问题。

**二、作为测试工具，测试其他推理引擎。** 所有套件只使用公开的 HTTP 接口，所以同样的用例、同样的负载、同样的统计方法，可以直接用在 SGLang、vLLM 或其他兼容的服务上。既能单独检查某个引擎，也能在引擎之间做同口径对比。

两个目的问的是同样三个问题：

| 问题 | 可能出什么错 | 负责检查的套件 |
|---|---|---|
| **正确性** | 回答错误或格式损坏；量化、缓存、投机解码造成质量下降；接口返回客户端解析不了的内容 | `smoke`、`api`、`correctness`、`accuracy`、`cache`、`video` |
| **稳定性** | 崩溃、卡死、泄漏、过载时丢请求、跑几个小时才出现的故障 | `stability`、`robust`、`video` |
| **性能** | 新版本比上一版慢，或在同一台机器上比其他引擎慢 | `perf` |

`video` 用于生成视频的模型，其余套件用于语言模型。

一套工具能同时服务两个目的，靠三条设计原则：

- **黑盒。** testkit 只看 HTTP 回复、`/metrics`、服务日志和进程，不链接任何引擎的代码。
- **代码里不写模型和硬件。** 这些信息放在两个 TOML 配置里，一个描述模型，一个描述硬件。新增模型或机器只需新增配置，不用改测试代码。
- **每个参照数字都有出处。** 基线记录了测量时的引擎、版本、启动命令、权重和日期，对比结果可以核查、可以重做。

## 测试执行过程

测试一个"模型 × 硬件"组合分六步。第 1、2 步每个组合只做一次，第 3 到 6 步每个待测版本都做一遍。

```text
 1 描述对象  -->  2 录制参照  -->  3 预检  -->  4 运行套件  -->  5 逐项判定  -->  6 得出结论
   模型配置         参照引擎        只用 CPU      逐个套件运行      对照门槛         round-summary 发布结论
   硬件配置         的基线                        同时监控机器      result.json      或 compare 两次对比
```

1. **描述对象。** [模型配置](profiles/models/)写明模型和服务承诺了什么：上下文长度、工具和推理格式、支持的功能、通过门槛。[硬件配置](profiles/hw/)写明机器情况：GPU、内存、缓存大小、时间预算。
2. **录制参照。** 用可信的引擎、同一份权重跑同样的用例（`testkit baseline`），把输出、得分和比率存到 [`baselines/<模型>/<硬件>/`](baselines/)。已发布语言模型的基线已经在仓库里。
3. **先预检，再用 GPU。** `testkit preflight` 只用 CPU，几秒内确认数据、基线、权重和二进制都齐全且正确。
4. **运行套件。** testkit 启动服务或连接已有服务，等它就绪，发送负载，最后关闭服务。期间持续记录客户端 CPU、系统 CPU 和 GPU 利用率，用来证明测到的是服务本身，而不是客户端的瓶颈。
5. **逐项判定。** 每个用例把测量值与门槛比较，每个套件写出一份 `result.json`。
6. **得出结论。** 发布验收用 `testkit round-summary` 把所有套件汇成一个结论；对比测试用 `testkit compare` 逐用例列出两次运行的差异。

### 套件与运行顺序

便宜的套件排在前面，有问题的版本几分钟内就能发现，不必等几个小时。最后一列是 8×B200 上的时间预算，即上限（`stability` 的预算为更长的长稳留了余量）。

| 顺序 | 套件 | 做什么 | 时间预算 |
|---|---|---|---|
| 1 | `smoke` | 启动服务、健康检查、一次对话、一次流式对话、正常关闭 | 15 分钟 |
| 2 | `api` | OpenAI 和 Anthropic 接口的每个字段、错误码和流式规则；工具调用；结构化输出；推理内容；官方 SDK | 45 分钟 |
| 3 | `correctness` | 与参照使用相同的输入：贪心输出、对数概率、采样分布；投机解码开与关；缓存命中与未命中 | 90 分钟 |
| 4 | `accuracy` | GSM8K、MMLU-Pro、GPQA-Diamond、LongBench-v2；视觉模型另测 MMMU | 4 小时 |
| 5 | `cache` | 跨请求复用前缀、压力下的淘汰、重启后从硬盘恢复 | 2 小时 |
| 6 | `perf` | 官方吞吐（256 并发，输入 8K / 输出 1K）、1 / 16 / 64 并发时延、混合负载、agent 负载 | 4 小时 |
| 7 | `stability` | 2 小时混合负载长稳、加压到两倍容量、大量断连、模糊测试、最大上下文、优雅退出和杀进程 | 13 小时 |
| 8 | `robust` | 过载下在每个阶段取消请求、内存压力、6 小时 agent 负载并持续注入取消 | 见下 |
| - | `video` | 视频模型：输出逐字节一致、接口、取消、重启、长稳 | 8 小时 |

`robust` 分几次运行：每次生命周期测试约 30 分钟；长稳测试是 6 小时加负载预热，预热时间视模型而定，从几分钟到几小时。时间预算随设定的长稳时长自动增加。

## 使用方法

### 安装，并在没有 GPU 的机器上试跑

需要 Python 3.10 或更高版本。

```bash
pip install -e 'testkit[fetch,corpus]'     # 在仓库根目录执行
testkit data import --allow-network        # 只需一次：下载测试数据

# 用 CPU 假服务试跑，最后应显示 "suite smoke verdict PASS"
testkit run --model fake --hw cpu --suite smoke --launch fake --out /tmp/testkit-demo
```

请使用 `testkit` 命令。`python -m testkit` 也可以，但不能在仓库根目录执行：那里的 `testkit/` 目录会先于已安装的包被 Python 找到。

### 目的一：验收一个 InferGround 版本

以 GLM-5.3 在 8×B200 上为例。换其他组合只需改 `--model` 和 `--hw`，可用的名字就是 `profiles/models/` 和 `profiles/hw/` 下的文件名。

```bash
BIN=./target/release/inferground
WEIGHTS=/path/to/GLM-5.3
ROUND=runs/glm53-round1              # 每个待测版本一个目录
AGENTX=/path/to/agentx               # agent 负载的测试工具，用下面这条命令安装一次
bash testkit/jobs/agentx-setup.sh "$AGENTX"

tk() { testkit run --model glm53 --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" "$@"; }
AGENT=(--set perf.agent_home="$AGENTX" --set perf.agent_tokenizer="$WEIGHTS")

# 先预检，只用 CPU
testkit preflight --model glm53 --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" \
    --suite smoke,api,correctness,accuracy,cache,perf

# 正确性
tk --suite smoke,api   --out $ROUND/smoke-api
tk --suite correctness --out $ROUND/correctness
tk --suite accuracy    --out $ROUND/accuracy
tk --suite cache       --out $ROUND/cache

# 性能
tk --suite perf --only perf.official --only perf.latency --only perf.cache_hit --out $ROUND/perf
tk --suite perf --only perf.mix           --out $ROUND/perf-mix
tk --suite perf --only perf.agent "${AGENT[@]}" --out $ROUND/perf-agent

# 稳定性
tk --suite stability                                               --out $ROUND/stability
tk --suite robust --only robust.lifecycle                          --out $ROUND/lifecycle
tk --suite robust --only robust.lifecycle --set robust.launch=agent --out $ROUND/lifecycle-agent
tk --suite robust --only robust.soak "${AGENT[@]}"            --out $ROUND/soak
# 仅当模型配置里有 [lifecycle.pressure] 时才需要：
#   tk --suite robust --only robust.pressure --set robust.launch=pressure --out $ROUND/pressure

# 得出这个版本的结论
testkit round-summary $ROUND
```

每条命令都会按用例需要的配置单独启动服务，所以 `perf`、`stability`、`robust` 要像上面那样与其他套件分开跑；如果混在一起会测错配置，testkit 会直接拒绝。

小改动不必全跑，可以只选几个套件或用例（`--suite api --only api.tools`）。这时用 `testkit round-summary --partial`，它只列出跑了什么、还缺什么，不给发布结论。

### 目的二：测试其他引擎

**测试已在运行的服务。** 自己启动引擎，把地址告诉 testkit：

```bash
testkit run --model glm53 --hw b200x8 --base-url http://127.0.0.1:30000 --dialect vllm \
    --suite smoke,api,correctness,accuracy --out runs/vllm
```

`--dialect`（`sglang`、`vllm`、`deepinfer` 或 `inferground`）说明该引擎如何接收 OpenAI 接口以外的参数；其他引擎选最接近的一个。

**由 testkit 启动和停止服务。** 需要重启或停止服务的用例必须用这种方式，`{port}` 由 testkit 填入：

```bash
testkit run --model glm53 --hw b200x8 --dialect sglang --suite smoke,stability --out runs/sglang \
    --launch-cmd "python -m sglang.launch_server --model-path /path/to/GLM-5.3 --port {port}"
```

**与 InferGround 比速度。** `testkit baseline` 只测量，不套用 InferGround 自己的性能回退门槛，所以测其他引擎的性能要用它：

```bash
testkit baseline --engine vllm --engine-version 0.33.0 --engine-config "<完整的启动命令>" \
    --model glm53 --hw b200x8 --base-url http://127.0.0.1:30000 --dialect vllm \
    --suite perf --only perf.official --out runs/vllm-perf
testkit compare runs/glm53-round1/perf runs/vllm-perf
```

如果想让这个引擎成为以后 InferGround 测试的参照，先检查再入库：`testkit baseline-merge runs/vllm-perf/baselines` 列出改动，加 `--apply` 才真正写入。

测试其他引擎时要注意：

- 引擎没有的功能，或 InferGround 自有的接口（例如 `/health_generate`），对应用例会失败或被跳过。这是接口差异，不一定是缺陷，请逐条看原因。
- `robust` 套件和路径覆盖要读 InferGround 的指标和日志，只用于验收 InferGround；其他引擎的稳定性用 `stability`。
- 不要用某个引擎自己录制的参照来评判它自己。

### 新增模型或硬件

1. 参照最接近的现有配置，新增 `profiles/models/<模型>.toml` 或 `profiles/hw/<硬件>.toml`（[各配置项说明](REFERENCE.md#profiles)，英文）。
2. 用 `testkit weights-id /path/to/weights` 得到 `weights_sha256` 并填入。
3. 用 `testkit baseline` 录制至少一个参照引擎的基线；`perf.official` 还需要一份 InferGround 自己的基线。
4. 反复运行 `testkit preflight` 直到通过，然后按上面的流程跑完整一轮。

### 命令一览

| 命令 | 用途 |
|---|---|
| `testkit run` | 对一个服务运行套件 |
| `testkit preflight` | 使用 GPU 前检查数据、基线、权重和二进制 |
| `testkit baseline` / `baseline-merge` | 录制参照 / 检查后写入仓库 |
| `testkit round-summary` | 把一个版本的所有结果汇成一个结论 |
| `testkit path-coverage` | 检查测试是否走到了所有必经的代码路径 |
| `testkit compare` | 逐用例对比两次运行 |
| `testkit data` | 列出、校验或下载测试数据 |
| `testkit weights-id` | 计算权重目录的标识 |

| `run` 的选项 | 含义 |
|---|---|
| `--model`、`--hw` | 使用哪个模型配置和硬件配置 |
| `--suite`、`--only` | 运行哪些套件，以及其中的哪些用例 |
| `--launch` / `--launch-cmd` / `--base-url` | InferGround 二进制 / 任意启动命令 / 已在运行的服务 |
| `--model-path`、`--serve-args` | 权重目录，以及 `inferground serve` 的额外参数 |
| `--set KEY=VALUE` | 只对本次运行修改一项设置，例如 `stability.soak_hours=4` |
| `--quick` | 小样本，用来试命令，不能作为结论 |

## 评估方法

### 四个层级

| 层级 | 什么情况算通过 | 在哪里看 |
|---|---|---|
| **门槛** | 一项测量值在门槛以内 | `result.json` 的 `cases[].gates` |
| **用例** | 它的所有门槛都满足 | `result.json` 的 `cases[]` |
| **套件** | 所有用例通过，或有理由地跳过，且机器监控状态为 `ok` | `result.json` 的 `verdict` |
| **一轮** | 所有套件都跑了且都通过，并走到了所有必经的代码路径 | `round.json` |

| 结论 | 含义 | 怎么处理 |
|---|---|---|
| `PASS` | 所有判定项都在门槛以内 | 无需处理 |
| `FAIL` | 服务没有达到某个门槛 | 是缺陷：看该用例的 `reason` 和 `gates` |
| `ERROR` | 无法判定：缺数据或基线、发生崩溃，或者客户端、主机自身成了瓶颈 | 找出原因后重跑，绝不能算通过 |
| `TEST_BOUND` | 超出时间预算 | 给更多时间重跑 |
| `SKIP`（仅用例） | 配置里没有声明这项功能，或当前方式下跑不了 | 确认跳过的原因合理 |

只有所有套件都通过时，`testkit run` 的退出码才是 0，可以直接用在脚本里。

### 正确性怎么判

有唯一正确答案的，按绝对标准判；没有的，按统计方法判。

| 检查项 | 通过标准 |
|---|---|
| 接口行为 | 每条协议规则逐项满足 |
| 结构化输出、强制工具调用 | 有效率不低于 98%，没有违反语法约束的输出，且不显著低于参照（Fisher 检验，p ≥ 0.01） |
| 贪心输出（整段比较） | 与参照一致的比例不低于 96%，同一版本两次运行一致的比例不低于 90%；模型配置可以另设数值（[原因](#门槛从哪里来)） |
| 对数概率 | 与参照的平均绝对误差不超过 0.05，首选 token 相同的比例不低于 98% |
| 采样 | token 分布符合模型给出的概率（卡方检验，p ≥ 0.001） |
| 投机解码、各级缓存 | 开或关、命中或未命中，输出一致的程度不低于同一版本自己与自己比 |
| 精度评测 | 得分与参照的差距在 2 倍合并标准误以内 |
| 缓存 | 命中率不低于 80%，没有错误 |

GPU 上的推理引擎大多无法每次得到逐位相同的结果，所以出现差异本身不算失败：先让同一版本与自己比，以它自身的波动作为衡量标准。

### 稳定性怎么判

| 检查项 | 通过标准 |
|---|---|
| 混合负载长稳（`stability`，2 小时） | 不崩溃，没有意外错误；内存、显存、打开的文件数不持续增长（每小时不超过 64 MiB、16 MiB、10 个） |
| 过载、断连、模糊测试、最大上下文 | 服务一直健康，错误只出现在预期的地方 |
| 优雅退出、杀进程 | 60 秒内停止；工作进程死亡能被发现 |
| 各阶段取消请求（`robust`） | 全程健康、不重启，其他请求的输出不受影响，所有计数回到零 |
| agent 长稳，最长的一项测试（`robust`，6 小时，其中 2% 的请求被取消） | 失败请求不超过 0.1%；最后一小时的吞吐不低于第一小时的 95%；没有泄漏 |
| 路径覆盖 | 模型配置列出的每条代码路径，在这一轮里都真正走到过 |

路径覆盖用来防止测试"假通过"：全部通过，只是因为有风险的代码根本没有被执行。

### 性能怎么判

| 检查项 | 和谁比 | 通过标准 |
|---|---|---|
| `perf.official` | InferGround 自己的基线 | 最多慢 2%；与其他引擎的对比只报告、不判定 |
| `perf.mix`：采样、结构化输出、断连、长输入请求混在一起 | 每个有基线的竞品 | 每个阶段的吞吐和首 token 时延都不显著落后（单侧 Welch 检验，Bonferroni 校正后 p ≥ 0.001） |
| `perf.agent`：重放编程 agent 的真实会话 | 每个有基线的竞品 | 同样的检验，且失败请求不超过 10% |
| `perf.latency`、`perf.cache_hit` | - | 只报告，不判定 |

速度对比要公平，双方必须使用相同的机器、权重、并行方式和负载，并且各自用已知最好的设置。能自动检查的由 testkit 检查：`perf.mix` 双方都关闭前缀缓存，`perf.agent` 双方都打开。同一版本启动两次，结果也会相差约 1% 到 1.5%，小于这个幅度的差距应视为波动。

### 门槛从哪里来

上面列的是通用门槛（[`testkit/core.py`](testkit/core.py) 里的 `GENERIC_GATES`）。模型配置可以在 `[gates]` 里另设门槛，并在旁边写明依据。最主要的例子是贪心输出一致率：有些模型上，两个成熟引擎之间、甚至同一引擎两次运行之间，一致率都远低于 96%，所以门槛以参照引擎自身能达到的水平为准。每个门槛实际用的数值都记录在 `result.json` 里。

### 怎么读结果

```bash
python3 - runs/glm53-round1/correctness/result.json <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(r["suite"], r["verdict"], r["counts"], "guard:", r["guard"]["guard"])
for c in r["cases"]:
    if c["verdict"] != "PASS":
        print(c["verdict"], c["id"], c.get("reason", ""))
EOF
```

**目的一达成的标准：** 对某个"模型 × 硬件"组合，发布版本的 `round-summary` 结论是 `PASS`，并且没有改动任何发布承诺对应的设置。**目的二没有单一结论：** 报告每个套件的结果、失败的用例和原因、测得的速度，并附上双方的启动命令。

通过意味着这些套件没有发现问题，不能证明问题不存在。一旦有缺陷漏过，就把能抓住它的用例补进来。

## 更多

- [REFERENCE.md](REFERENCE.md)（英文）：套件、门槛、配置、`result.json`、数据集
- [docs/en/performance.md](../docs/en/performance.md)（英文）：公布的性能数字是怎么测的
- testkit 的自测：`pip install -e 'testkit[dev]' && pytest -q testkit/tests`（只用 CPU，约 20 分钟）

## 许可

`testkit/evals/simple_evals.py` 和负载生成器的测量方法沿用 SGLang（Apache-2.0，移植自提交 `20a491d1d311553bbab3f22e19bbafb86ef3c0cc`），SGLang 的这部分又改编自 openai/simple-evals（MIT）。`testkit/evals/mmmu.py` 移植自 SGLang 的 `benchmark/mmmu`（Apache-2.0，同一提交），它改编自 MMMU 官方评测。各评测数据集保留自己的许可（见 `data/MANIFEST`），本仓库不再分发。
