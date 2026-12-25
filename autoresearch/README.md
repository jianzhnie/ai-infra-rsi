# Skill 工具与性能分析

从仓库根目录运行以下命令，`python3` 需指向 Python 3.10 或更高版本。Skill 正文与模板位于 `.agents/skills/<name>/`，来源与许可见[技能清单](../docs/skill-catalog.md#上游参考)。

| 目录 | 用途 | 入口与说明 |
| --- | --- | --- |
| `ascend/` | 迁移检查、HCCL 验证、MoE 前向和采集分析 | [17 个子命令](#ascend-migration)与[采集说明](#双节点-16-rank-尾延迟) |
| `workflow/` | 场景路由、预算、实验账本与任务证据 | [场景路由](../docs/skills.md#场景路由) |
| `performance/` | 训练、推理、Kernel 和 RL 指标 | `python3 -m autoresearch.performance --help` |
| `profile_analyzer/` | 按 rank 分析计算、通信、内存和流水线 | `python3 -m autoresearch.profile_analyzer --help` |
| `profile_analyzer/triage/` | Kernel 归因、重叠与融合 | `python3 -m autoresearch.profile_analyzer triage --help` · [分析流程](../.agents/skills/llm-torch-profiler-analysis/SKILL.md) |
| `profile_analyzer/triage/` | 汇总 Markdown 报告 | `python3 -m autoresearch.profile_analyzer bundle --help` · [汇总流程](../.agents/skills/llm-torch-profiler-analysis/references/offline-analysis-workflow.md) |
| `profile_analyzer/` | 整理 CUDA Graph 显示副本 | `python3 -m autoresearch.profile_analyzer compact --help` · [显示副本](../.agents/skills/llm-torch-profiler-analysis/references/cuda-graph-trace.md) |
| `numerics/` | 逐算子对比两次运行的数值日志 | `python3 -m autoresearch.numerics --help` · [输入格式](../.agents/skills/training-inference-change/references/offline-numerics.md) |
| `benchmarks/` | CUPTI、Graph Replay、多卡 GEMM 微基准模板 | [设备和框架要求](../.agents/skills/kernel-microbenchmark/SKILL.md) |
| `skill_installer/` | 从 GitHub 安装完整 Skill 到 `.agents/skills/` | `python3 -m autoresearch.skill_installer.install --help` · [安装说明](../.agents/skills/install-skill-from-github/SKILL.md) |
| `tools/` | Shell 检查 | `bash autoresearch/tools/check-shell-scripts.sh` · [检查范围](../.agents/skills/shell-check/SKILL.md) |
| `tools/` | 读取 vLLM 配方 | `bash autoresearch/tools/read-vllm-recipe.sh recipe.json` · [查询流程](../.agents/skills/vllm-model-recipes/SKILL.md) |

## 公共模块

`common/` 仅依赖 Python 标准库。直接从对应模块导入，例如 `from autoresearch.common.stats import ratio`。命令行入口与内部模块路径分开维护。

| 模块 | 维护内容 |
| --- | --- |
| [json_io.py](common/json_io.py) | 工作流与离线指标的 JSON、JSONL 读写 |
| [validation.py](common/validation.py) | 数值范围、文本、字段集合、记录数量和唯一性 |
| [stats.py](common/stats.py) | 比率、百分比、线性分位数与样本摘要 |
| [decisions.py](common/decisions.py) | 候选比较与输出一致性判定 |

## 离线数值诊断

```bash
python3 -m autoresearch.numerics baseline.log candidate.log -o comparison.html
```

[logs.py](numerics/logs.py) 读取逐算子日志，[matching.py](numerics/matching.py) 按人工指定、精确键、模糊键、统计签名依次配对并计算误差，[report.py](numerics/report.py) 生成自包含 HTML。Python 调用方可从 `autoresearch.numerics` 导入 `parse_log`、`match_entries` 和 `generate_html`。

CLI 按行写入 HTML，配对仍需保留两组算子记录。`generate_html` 继续返回完整字符串。消费 `match_entries` 的代码应将新增的 `unverified` 归入待核查项，只有 `match` 表示已比较的统计量在显示阈值内一致。缺测和相同的非有限值都不能证明数值一致。

逐算子比较使用对称相对误差。交换两次运行的顺序不改变同一对数值的误差。Benchmark 的相对改善率以基线为分母，保留方向。两者分别计算。

## GPU 微基准

离线复算只用标准库。以下合成数据中，计时器每轮经过 2 组权重、每图 2 遍、共 3 次回放。基线第二轮 `2.4 ms / 12 = 200 µs`。候选中位数为 100 µs，P99 从 298 µs 增至 394 µs。三个样本仅用于手算核对。

```bash
cases=.agents/skills/kernel-microbenchmark/templates
python3 -m autoresearch.performance gemm "$cases/baseline.json" --candidate "$cases/candidate.json"
```

[原始记录校验](benchmarks/evidence.py)逐工作区核查数值证据，重算逐轮最慢 rank、波动、分位数及理论速率。省略 `--candidate` 可单独读取一个记录。成对比较保留每个形状和变体的结果，同一文件不能同时充当基线和候选。用 [`--microbenchmark`](../docs/validation.md#关联算子微基准与调用方) 将局部记录和指定原始 GPU 事件附到调用方报告。

以下三条命令会使用设备，第三条以单节点 8 卡为例。添加 `--output raw.json` 可保存完整记录，目标文件须尚不存在。默认打印表格，只有表格需要 pandas。查看 `--help` 无需设备或第三方库。

```bash
python3 -m autoresearch.benchmarks.cupti_microbenchmark
python3 -m autoresearch.benchmarks.graph_replay_benchmark
torchrun --standalone --nproc-per-node=8 --module autoresearch.benchmarks.multi_gpu_gemm_rs
```

- [single_gpu.py](benchmarks/single_gpu.py) 管理 BF16 用例、权重和计时前自检。CUPTI 使用单组权重，Graph Replay 轮换权重，每轮按调用次数折算平均耗时。自检只检查模板执行路径，缓存命中率需在目标设备确认。
- [gemm.py](benchmarks/gemm.py) 将毫秒样本的中位数换算为微秒。TFLOPS 按 `2 × M × N × K` 计算，多卡使用全局 K 和未填充的 M。单卡 GB/s 按两个输入各读一次、输出写一次估算。
- 多卡每次回放先取各 rank 耗时的最大值，再跨样本取中位数。多卡耗时含 reduce-scatter，TFLOPS 只统计矩阵乘的工作量。按轮次从工作区 0 开始轮换，检查 `timed_slots` 是否覆盖所有准备的工作区。
- 微基准与 [workflow/benchmark.py](workflow/benchmark.py) 共用 [stats.py](common/stats.py) 的样本汇总。计时器至少返回 1 个正样本，离线 v1 至少需要 2 个样本，v2 至少需要 3 个且数量须符合声明。默认表格不能代替原始证据。CUPTI 模板保留 FlashInfer 返回的每调用毫秒值，实际计时后端需另查运行日志。Graph 模板保存整轮事件毫秒数。
- 多卡先用 FP32 矩阵乘与 AllReduce 切片核对每个工作区的图回放，包括末尾补零。默认表格保留 `ring_ll`、`ldmc` 列名，分别对应普通和对称内存，底层均调用 `reduce_scatter_single`。算法和实际通信路径需要独立 trace 确认。
- [设备记录](benchmarks/recording.py)在定时区间之外核对 BF16 输入上转后的 FP32 参考。每个工作区只保存容差余量最差位置的下标、参考值和实际值。离线能复核这些值，完整输出仍须在设备上验证。额外参考张量会增加峰值显存。

## 场景与实验流程

`workflow/` 负责场景路由、实验账本和证据校验。仓库根目录的 `scripts/` 只负责检查和同步。旧脚本入口已移除，以下命令从仓库根目录运行。

```bash
python3 -m autoresearch.workflow.scenario scenario.json
python3 -m autoresearch.workflow.experiments experiments.jsonl --budget budget.json
python3 -m autoresearch.workflow.benchmark report.json
python3 -m autoresearch.workflow.task_results validate result.json --contract contract.json
python3 -m autoresearch.workflow.task_results compare contract.json baseline.json candidate.json
```

可按[原始窗口协议](../docs/validation.md#从原始窗口复算)提供训练、服务或昇腾 MoE 前向日志。[evidence.py](performance/evidence.py) 从逐 rank 或逐请求记录复算样本，复用正式对照、回放和留出任务预检时的同一口径。[MoE 适配](performance/moe_windows.py) 仅供 Benchmark v2 的 `moe_forward` 前向筛选。

RL 回放可按[完整迭代样例](../docs/validation.md#从原始窗口复算)在临时目录生成输入。固定策略、奖励语义和训练量，逐窗复算接受样本吞吐、过期率与峰值显存，保留失败试验的预算。

[benchmark_arms.py](workflow/benchmark_arms.py) 校验环境指纹、版本与配置标识、配对样本和单位，基准判定、回放和留出任务共用配置标识与证据索引。环境快照只供环境核对，同内容的独立窗口需复核 `same_log_as`。旧记录中的额外根字段和拼错的门槛按[兼容说明](../docs/validation.md#性能与环境)处理。[trials.py](workflow/trials.py) 统一复核训练吞吐、服务达标吞吐和算子回接后的完整延迟。回放和跨任务对照共用检查项、证据 ID 与候选去重规则。[kernel_cases.py](workflow/kernel_cases.py) 复核代表性形状，原始窗口模式由 [kernel_observations.py](performance/kernel_observations.py) 逐次核对执行路径和两组数值误差。[transfer_plan.py](workflow/transfer_plan.py) 校验开发集、计划与搜索记录，[transfer_results.py](workflow/transfer_results.py) 按重复编号配对。

场景、账本和回放共用 [budget.py](workflow/budget.py)。实验次数上限必须是正整数。设备时长和墙钟时间在规划时必须为正，检查账本时可以为零，表示预算耗尽。串行预测和回放允许任务恰好用完预算。账本按十进制累计已启动项的成本，达到上限后禁止再启动。工作流与性能分析共用 [validation.py](common/validation.py) 校验数值、非空文本和字段集合。

[decisions.py](common/decisions.py) 汇总离线比较的判定规则。Benchmark v2、Kernel 融合和量化在已知失败时优先判为 `rejected`。Graph Replay 和推测解码缺少输出一致性证据时返回 `inconclusive`。任务报告比较始终保留人工审核。

## 模型接入与配置筛选

在仓库根目录运行，示例均为合成记录。把模板复制到独立工作目录再填写真实证据。

```bash
skills=.agents/skills
model="$skills/onboard-model/templates"
python3 -m autoresearch.performance model-preflight "$model/model-preflight.json" \
  --config "$model/config.json" --index "$model/model.safetensors.index.json"
python3 -m autoresearch.performance parallel-search "$skills/choose-parallel-layout/templates/parallel-search.json"
python3 -m autoresearch.performance parallel-plan "$skills/choose-parallel-layout/templates/parallel-plan.json"
python3 -m autoresearch.performance training-log "$skills/compute-model-mfu/templates/training-log.json"
python3 -m autoresearch.performance serving-log "$skills/optimize-serving-scheduler/templates/serving-log.json"
python3 -m autoresearch.performance training-sweep "$skills/compute-model-mfu/templates/training-sweep.json"
python3 -m autoresearch.performance serving-sweep "$skills/optimize-serving-scheduler/templates/serving-sweep.json"
```

| 输入与规则 | 结果如何使用 |
| --- | --- |
| [模型清单](../.agents/skills/onboard-model/SKILL.md) | 检查 `status` 与 `gaps`，键覆盖后验证运行时 |
| [并行组合](../.agents/skills/choose-parallel-layout/references/search.md) | 对照 `rejected_by_first_reason` 与样例，按实际进程组验证候选。EP=1 时专家轴为空，按段保留完整专家状态预算 |
| [训练更新](../.agents/skills/compute-model-mfu/references/sweep.md) | 逐步取最慢 rank，汇总有效吞吐与 MFU，按 `blocked_by` 排查 |
| [推理回放](../.agents/skills/optimize-serving-scheduler/references/sweep.md) | 全曲线过关后按目标点 goodput 排复测顺序 |

退出码非零表示参数、输入或计算出错。有效报告仍可能是 `blocked`、`no_candidate` 或空 `retest_order`，调用方要读取 JSON 后决定下一步。复测排序仅用于分配验证预算。

### 目标解析与预算回放

| 命令 | 输入和边界 |
| --- | --- |
| [hp-parser](../.agents/skills/choose-parallel-layout/references/search.md) | 并行计划、可信 YAML、固定版本 HyperParallel checkout，支持核对已有组成员 |
| [hp-progress](../.agents/skills/compute-model-mfu/references/sweep.md) | 逐步文本日志，复算窗口吞吐与预留显存峰值 |
| [vllm-details](../.agents/skills/optimize-serving-scheduler/references/sweep.md) | 详细结果 JSON，交叉核对失败数、token 与首 token 延迟 |
| [python3 -m autoresearch.workflow.transfer](../docs/validation.md#留出任务对照) | 只传计划时校验留出任务与计量口径，另传结果数组时按任务比较规则、原流程及常规扫参。第二版绑定计划摘要并排除受污染的配对 |
| [python3 -m autoresearch.workflow.replay](../.agents/skills/run-bounded-optimization-loop/SKILL.md) | 仅用预测建议候选，或按相同预算回放两种次序。运行方法和模板见 Skill |

## 离线性能分析

工作流与性能分析命令通过 [json_io.py](common/json_io.py) 读写 UTF-8 JSON。输入拒绝重复键和非有限数值，JSONL 解析错误包含文件路径与行号。计算结果含非有限数值时，命令返回失败，避免输出无效 JSON。

Serving 分析按职责拆分为[请求统计](performance/serving/requests.py)、[负载曲线校验与选点](performance/serving/curve.py)、[调度回放](performance/serving/sweep.py)、[容量与成本](performance/serving/capacity.py)、[KV 缓存与推测解码](performance/serving/decoding.py)。原有 `autoresearch.performance.serving` 函数导入路径保持可用。

[stats.py](common/stats.py) 为离线记录和 PyTorch trace 提供纯 Python 的比例、百分比与线性分位数计算。空样本的分位数为 `None`。分母为零时，离线记录中的未知比率保留为 `None`，Profiler 的空窗口占比显示为 0。

| 维护内容 | 代码位置 |
| --- | --- |
| 模型键与形状预检 | [model_preflight.py](performance/model_preflight.py) |
| 物理节点映射与显存分项估算 | [topology.py](performance/layouts/topology.py)、[memory.py](performance/layouts/memory.py) |
| 布局搜索、框架约束和目标解析器 | [search.py](performance/layouts/search.py)、[hyperparallel_plan.py](performance/layouts/hyperparallel_plan.py)、[parser_check.py](performance/layouts/parser_check.py) |
| 日志转换和完整训练更新比较 | [log_adapters.py](performance/log_adapters.py)、[training_sweep.py](performance/training_sweep.py) |
| CP 与 MoE 负载分布、时间区间并集 | [training.py](performance/training.py)、[stats.py](common/stats.py) |
| 训练与并行、推理、Kernel、RL 记录 | [training.py](performance/training.py)、[serving/](performance/serving/__init__.py)、[kernels.py](performance/kernels.py)、[rl.py](performance/rl.py) |
| 诊断结果与集合通信时间 | [findings.py](performance/findings.py) |

离线记录用标准库合并时间区间。Profiler 的 [intervals.py](profile_analyzer/intervals.py) 在 NumPy 数组上计算并集、交集与补集。两个实现都只计算一次重叠区间的占用时间。

```bash
python3 -m autoresearch.performance --help
python3 -m autoresearch.performance mfu mfu-ledger.json
python3 -m autoresearch.performance serving requests.json --window-seconds 60 --slo slo.json
python3 -m autoresearch.performance rl-iteration iterations.json
```

输入与输出契约见[任务与证据规范](../docs/validation.md)。这些工具只处理已有 JSON，不连接服务或执行训练。

## PyTorch trace 分析

逐 rank 解析缓存会核对源文件状态、解析版本、元数据和各列内容。分析缓存还核对由文件名推断的 rank、分析选项和报告内容。旧缓存、损坏的压缩缓存和摘要校验失败的缓存会按需从原始 trace 重建。带有显示标记的 `compact` 输出仅供可视化，请与原始输入分目录保存。校验用于发现损坏，不能认证来源。复查原始数据用 `--no-cache`，正式关联用[原始 trace 诊断](../docs/validation.md#从原始-trace-复核瓶颈)。诊断逐事件生成 `events_sha256`，保留原文件摘要，跳过两级缓存。

| 维护内容 | 代码位置 |
| --- | --- |
| 命令参数和 rank 分析 | [cli.py](profile_analyzer/cli.py) 解析参数，[rank_analysis.py](profile_analyzer/rank_analysis.py) 在运行时加载 NumPy，管理并行解析、缓存和报告 |
| 逐 rank 步时分解 | [decompose.py](profile_analyzer/decompose.py) 组织窗口，[gpu_activity.py](profile_analyzer/gpu_activity.py) 核算 GPU 重叠与独占时间，[step_phases.py](profile_analyzer/step_phases.py) 统一阶段优先级，[host_idle.py](profile_analyzer/host_idle.py) 归因主机空闲 |
| 跨 rank 汇总与兼容指标 | [run_metrics.py](profile_analyzer/run_metrics.py) 统计覆盖、通信和 rank 配对，[legacy_metrics.py](profile_analyzer/legacy_metrics.py) 保留 v1 指标口径 |
| 输出格式 | [overview.py](profile_analyzer/overview.py) 构建摘要，[report.py](profile_analyzer/report.py) 和 [rank_report.py](profile_analyzer/rank_report.py) 渲染跨 rank 和单 rank 文本，[json_report.py](profile_analyzer/json_report.py) 管理 JSON 层级和序列化 |
| CUDA Graph 显示副本 | [compact.py](profile_analyzer/compact.py) 负责文件与 rank 合并，[lane_packing.py](profile_analyzer/lane_packing.py) 分配泳道，[replay_annotations.py](profile_analyzer/replay_annotations.py) 合并标注，[replay_lanes.py](profile_analyzer/replay_lanes.py) 重映射事件并校验切片，[pipeline_flows.py](profile_analyzer/pipeline_flows.py) 关联流水线依赖 |
| Trace 文件识别、流式 JSON 解析与事件列表校验 | [trace_io.py](profile_analyzer/trace_io.py) |
| Trace 文件、TP rank、阶段和服务配置发现 | [triage/discovery.py](profile_analyzer/triage/discovery.py) |
| 服务框架识别与名称、源码路径归一化 | [triage/frameworks.py](profile_analyzer/triage/frameworks.py)、[triage/normalization.py](profile_analyzer/triage/normalization.py) |
| 阶段识别、CUDA 启动事件、Kernel 名称归一化与采样 | [triage/events.py](profile_analyzer/triage/events.py) |
| Kernel 符号匹配 | [kernel_matching.py](profile_analyzer/triage/kernel_matching.py) 统一名称匹配和别名评分。调用位置与重叠报告仍分别使用耗时和映射覆盖率排序 |
| Kernel 调用位置与重叠分析 | [triage/kernels.py](profile_analyzer/triage/kernels.py)、[triage/overlap.py](profile_analyzer/triage/overlap.py) |
| 融合规则及其匹配、排序 | [triage/fusion_patterns.py](profile_analyzer/triage/fusion_patterns.py)、[triage/fusion.py](profile_analyzer/triage/fusion.py) |
| 报告标签与文本截断 | [formatting.py](profile_analyzer/formatting.py) |

`python3 -m autoresearch.profile_analyzer --help` 可在标准库环境中查看。实际运行 rank 分析需安装 `.[profiler]`。生成数值报告、显示副本或 Markdown 汇总时，输出不能与输入指向同一文件，包括符号链接和硬链接。汇总命令可以替换已有的独立报告。

Trace 分析和 CUDA Graph 整理共用 `profile_analyzer/trace_io.py` 读取 JSON 和 gzip。自动识别框架时优先使用服务配置和路径提示，再检查选中的 trace。`server_args.json` 使用公共 JSON 读取器，要求为没有重复键和非有限数值的对象。Triage 支持裸事件列表。文件含重复键或非有限 JSON 数字时拒绝解析，事件筛选会跳过非法时间戳或非正时长。

- 查看 Kernel 的调用位置、重叠与融合机会时，使用 `triage`。它只依赖 Python 标准库，默认按阶段选择 trace。双文件模式用 mapping 还原调用位置，用 formal 计算重叠。
- 查看完整 step 中的计算、通信、空闲和跨 rank 差异时，使用默认的 overview 或 rank 子命令。这里按时间区间归并，多个并发 Kernel 的耗时之和可能超过实际经过时间。

兼容性提示见[显存和通信口径](../docs/validation.md#本仓离线工具)。旧脚本如果依赖默认每节点 8 卡的假设，需要先确认 rank 连续布局并显式传 `--gpus-per-node`。逐 rank 报告新增 PP 未估算时长，空显存桶的峰值为 `null`。`--bins`、`--peak-tflops` 和带宽参数必须为正值。

`overview --json` 保留 `profile_analyzer/v2.2` schema，先输出 `summary`，默认每个 rank 最多显示 5 个空闲间隔和 10 个 Kernel。`--json-full` 包含保留的完整明细，`--quick --json` 仅含摘要及版本、路径和明细级别。更改 Kernel 或空闲间隔的保留上限会重新计算分析结果，可复用解析缓存。逐步核对方法见[离线工作流](../.agents/skills/llm-torch-profiler-analysis/references/offline-analysis-workflow.md)。

```bash
python3 -m autoresearch.profile_analyzer triage --input trace.json.gz > analysis.txt
python3 -m autoresearch.profile_analyzer bundle --analysis-file analysis.txt -o report.md
python3 -m autoresearch.profile_analyzer compact trace.json.gz -o view.json.gz
python3 -m autoresearch.profile_analyzer triage --mapping-input mapping.json --formal-input formal.json
```

使用 `diagnose` 从[原始清单](../.agents/skills/llm-torch-profiler-analysis/templates/trace-manifest.json)复核依赖与瓶颈。[critical_path.py](profile_analyzer/critical_path.py) 计算单步 GPU 依赖链，[bottlenecks.py](profile_analyzer/bottlenecks.py) 根据墙钟分项提出可反驳的假设。[profile_review.py](workflow/profile_review.py) 仅在 `workflow.benchmark --profile` 下把原始诊断附到已判定的对照上。输入、命令及手算见[验证指南](../docs/validation.md#从原始-trace-复核瓶颈)。

多 rank 分析需要 NumPy。默认使用标准库流式解析，确保即使安装了 orjson 也会检查重复字段和非有限值。

```bash
python3 -m autoresearch.profile_analyzer --help
python3 -m autoresearch.profile_analyzer --profile-dir <trace-dir> --json --no-cache
python3 -m autoresearch.profile_analyzer rank 0 --profile-dir <trace-dir>
```

默认缓存写入 trace 附近，无法写入时尝试用户缓存目录；可用 `--cache-dir <dir>` 指定位置，或用 `--no-cache` 禁止读写缓存。缓存按文件系统与文件标识、大小、修改与状态变更时间、解析版本和分析选项校验。缓存只用于加速，复核原始文件时用 `--no-cache`。JSON 写入 stdout，运行日志写入 stderr。

时间字段沿用既有输出协议：`_us` 为微秒，`_ms` 为毫秒；显存字段 `_gib` 为 GiB。结果描述 trace 中观察到的事件，不能替代完整训练 benchmark 或数值验证。

`performance.findings` 提供无 numpy 依赖的 backend-neutral findings 校验和单实例集合通信区间分析：`validate_findings(report)` 检查统一诊断字段，`analyze_collective_intervals(events)` 计算 rank 到达偏差、实际区间并集与共同覆盖。输入事件必须来自同一 collective 且每 rank 恰好一条；缺事件不能填零。该模块不是 Ascend DB parser，后端能力边界见 [Ascend 910C](../docs/backends.md#ascend-910c) 和 [CUDA](../docs/backends.md#cuda) 记录。

多 rank 分析工具的来源和许可见[技能清单](../docs/skill-catalog.md#profile-whole-update)。

## Ascend migration

[迁移 CLI](ascend_migration.py) 维护任务注册、证据汇总与退出码。[MoE 采集 CLI](ascend_moe_profile.py) 分开处理 collect、analyze 与 manifest。两者保留原模块命令。维护具体行为时从下表定位实现。

| 任务 | 模块与边界 |
| --- | --- |
| 源码、设备与输入 | [源码分析](ascend/source_analysis.py) 只解析文件，[环境和探针](ascend/device_probes.py) 按需导入设备库，[输入契约](ascend/inputs.py) 保持证据摘要算法 |
| 数值与内核 | [数值检查](ascend/numerical_checks.py) 处理参考和梯度，[内核规划](ascend/kernel_planning.py) 处理分块与调优，[测量](ascend/measurements.py) 处理区间与退化率 |
| 通信与前向 | [通信计划](ascend/communication.py) 只计算矩阵和守恒条件，[HCCL](ascend/hccl_exchange.py) 在指定模式下执行载荷验证，[MoE 前向](ascend/moe_forward.py) 负责设备执行、计时与长稳，[MoE 证据](ascend/moe_evidence.py) 负责路由计划、原始计时复算及资源核验 |
| 采集与分析 | [MoE trace](ascend/moe_trace.py) 隔离有采集开销的运行，[原始清单](ascend/moe_manifest.py) 只读核对逐 rank 产物 |

从[专项索引](../.agents/skills/port-infra-to-ascend/references/acceptance.md)选择任务。数值基准的四项检查共用 define-accelerator-reference，pytorch-to-ascend 和 performance-regression 分别见 port-framework-to-ascend 和 compare-performance-runs，其余 11 项保留独立入口。使用标准库，只有真实设备探针需要已安装的 torch 与 torch_npu。

在仓库根目录运行以下离线示例。正式任务替换模板中的输入和 revision，并将配置及输出保存在独立任务目录。

```bash
python3 -m autoresearch.ascend_migration --help
python3 -m autoresearch.ascend_migration kernel-correctness .agents/skills/define-accelerator-reference/references/kernel-correctness/templates/config.json > check-result.json
printf '%s\n' '{"revision":"example","required":["kernel-correctness"],"results":{"kernel-correctness":"check-result.json"}}' > report-input.json
python3 -m autoresearch.ascend_migration migration-report report-input.json --markdown > report.md
```

退出 0 只表示所选工具完成且未发现该项失败。退出 1 时检查失败 JSON 或 stderr，退出 2 保留 not_run。失败也应保留证据，不能将错误输出当作成功输入。结果中的 input_sha256 对应规范化配置，外部源码、trace 和原始计时另存快照。只读取可信本地配置，不自动执行待分析代码、提交补丁或启动集群。静态补丁、tiling 规划和样本排名都需要目标仓库另行编译、运行和复测。

### 单机 HCCL 验证与多用例报告

从仓库根目录运行。先执行离线计划，核对行数矩阵、hidden 和元素偏移。下面的清单同时要求离线计划和设备实测，第一份报告应返回 2，显示 pair 缺测。

```bash
out=$(mktemp -d)
templates=.agents/skills/nccl-to-hccl/templates
python3 -m autoresearch.ascend_migration nccl-to-hccl "$templates/config.json" > "$out/plan.json"
jq --arg plan "$out/plan.json" '.results.plan = $plan' \
  .agents/skills/migration-report/templates/cases.json > "$out/required.json"
python3 -m autoresearch.ascend_migration migration-report "$out/required.json" --markdown
```

仅在已获授权、同机至少两个逻辑设备空闲时继续。使用同一解释器环境的 torchrun，进程数与 send 的行数一致。示例使用逻辑设备 0、1。核对宿主机进程、容器可见设备和现场的通信端口策略。以下环境变量取自 CANN 9.1.0 实测，其他环境需确认适用性。

```bash
HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=30 \
  torchrun --standalone --nproc-per-node=2 -m autoresearch.ascend_migration \
  nccl-to-hccl "$templates/hccl.json" > "$out/pair.json" 2> "$out/pair.log"
echo "$?" > "$out/pair.exit"
```

核对启动器退出码和日志。只有有效 JSON 才填入清单，启动失败时保留缺测项及日志。rank 0 输出各 rank 的计数矩阵、载荷校验和回传结果。torchrun 可能重新映射进程退出码，不能仅凭启动器状态判断专项结果。

```bash
jq --arg pair "$out/pair.json" '.results.pair = $pair' "$out/required.json" > "$out/full.json"
python3 -m autoresearch.ascend_migration migration-report "$out/full.json" > "$out/report.json"
python3 -m autoresearch.ascend_migration migration-report "$out/full.json" --markdown > "$out/report.md"
```

正式验收请复制配置，固定 revision 并更新清单路径。每个用例用独立 id 指向 skill、config 和结果文件。汇总时重新计算原始配置摘要，避免用计划冒充实测或混用精度。通过的绑定用例另标 `verification`，区分离线重算、设备观测字段核对、交换实测复核和仅核对身份。旧清单继续支持每个专项一个结果，报告中标记 Pinned=no。详见[报告规则](../.agents/skills/migration-report/references/guide.md)和[通信限制](../.agents/skills/nccl-to-hccl/references/guide.md)。

### 跨节点 HCCL 与 MoE 前向

在已分配的两台机器上各使用 2 个空闲逻辑设备，使用同一共享工作目录。先确认宿主机空闲、各节点的镜像和依赖匹配、容器主机名不同。以下示例需要 Bash、jq 和 GNU timeout。只在主节点创建一次输入，把打印的 OUT 路径提供给两个节点。

```bash
OUT=$(mktemp -d "$PWD/hccl-run.XXXXXXXX")
printf '%s\n' "$OUT"
templates=.agents/skills/nccl-to-hccl/templates
jq --arg rev "$(git rev-parse HEAD)" '.revision = $rev' "$templates/multinode.json" > "$OUT/case.json"
jq 'del(.moe) | .mode = "plan"' "$OUT/case.json" > "$OUT/plan.json"
python3 -m autoresearch.ascend_migration nccl-to-hccl "$OUT/plan.json"
```

先用 `empty-rank.json` 替换 `multinode.json` 单独验证空 rank，每次使用新的输出目录。正式 MoE 用例按模板预热 20 步、测量 300 步，再持续校验 600 秒。自定义时长时为初始化、预热和退出留出时间。未提交的工作区另存源码摘要，不能只靠 HEAD 识别改动。

在每个节点的容器中从仓库根目录同时运行。设置相同的 OUT、MASTER_ADDR 和可用的 MASTER_PORT，分别设置 NODE_RANK 为 0、1。下例的端口与超时选项适用于本次 CANN 9.1.0 环境，按部署条件调整。

```bash
: "${OUT:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=30
export OMP_NUM_THREADS=1
rc=0
timeout -k 30 810 torchrun --nnodes=2 --nproc-per-node=2 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m autoresearch.ascend_migration nccl-to-hccl "$OUT/case.json" \
  > "$OUT/node-$NODE_RANK.json" 2> "$OUT/node-$NODE_RANK.log" || rc=$?
printf '%s\n' "$rc" > "$OUT/node-$NODE_RANK.exit"
test "$rc" -eq 0
```

每个启动器都结束后再汇总。仅全局 rank 0 写 JSON，其他节点的 stdout 可以为空。以下命令只汇总退出成功的作业。失败作业另存可解析的失败结果和日志，无有效 JSON 时在清单中保留缺测。

```bash
test "$(cat "$OUT/node-0.exit")" = 0 && test "$(cat "$OUT/node-1.exit")" = 0 &&
jq --arg config "$OUT/case.json" --arg result "$OUT/node-0.json" \
  '{revision, required:[{id:"multi", skill:"nccl-to-hccl", config:$config}], results:{multi:$result}}' \
  "$OUT/case.json" > "$OUT/manifest.json" &&
python3 -m autoresearch.ascend_migration migration-report "$OUT/manifest.json" --markdown
```

[字段、计时与排障](../.agents/skills/nccl-to-hccl/references/multinode.md)说明按行 split、每步最慢 rank、长稳心跳和内存范围。这里的吞吐只计算固定路由 FP32 前向，不外推整模型训练、服务或物理链路带宽。

### 双节点 16 rank 尾延迟

在上述双机环境中，每节点使用 8 个逻辑设备。先检查两台宿主机的占用和可用存储，再由主节点准备一次共享输入。以下示例需要 jq。revision 要能定位本次代码，包括未提交的改动。模板默认 eager、300 步、不做持续测试。

```bash
OUT=$(mktemp -d "$PWD/hccl-tail.XXXXXXXX")
printf '%s\n' "$OUT"
case16=.agents/skills/nccl-to-hccl/templates/hotspot16.json
for arm in eager graph; do
  jq --arg rev "$(git rev-parse HEAD)" --arg mode "$arm" \
    '.revision=$rev | .moe.execution=$mode' "$case16" > "$OUT/$arm-profile.json"
  jq '.moe.steps=5000' "$OUT/$arm-profile.json" > "$OUT/$arm.json"
done
jq '.moe.steps=1000 | .moe.soak_seconds=3600' "$OUT/graph.json" > "$OUT/hour.json"
```

沿用上节的 HCCL、OMP、共享目录和 rendezvous 设置。两节点各运行下面的 Bash 片段，传入同一个互不复用的任务名和配置名。每次退出后检查两个节点的日志与退出码，再切换任务和端口。

```bash
: "${OUT:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
run_moe_case() {
  local name=$1 config=$2 limit=350 rc=0
  local prefix="$OUT/$1-node-$NODE_RANK"
  local -a task=(autoresearch.ascend_migration nccl-to-hccl "$OUT/$config.json")
  if [[ $config == *-profile ]]; then
    task=(autoresearch.ascend_moe_profile collect "$OUT/$config.json" "$OUT/$name-trace")
  elif [[ $config == hour || $config == opt-hour ]]; then
    limit=4250
  fi
  timeout -k 30 "$limit" torchrun --nnodes=2 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m "${task[@]}" > "$prefix.out" 2> "$prefix.err" || rc=$?
  printf '%s\n' "$rc" > "$prefix.exit"
  return "$rc"
}
run_moe_case trace-a eager-profile
```

- 诊断轮随后运行 `run_moe_case trace-b graph-profile`。两次分别使用 torch_npu.profiler Level1 采集。保留两个启动器的 stdout 日志，profiler 可能在里面写入进度。每次采集使用新目录，支持的设备事件和字段见[采集说明](../.agents/skills/ascend-profiling/references/guide.md#固定路由-moe-采集)。
- 正式轮用 `run_moe_case A1 eager`、`run_moe_case B1 graph` 交错启动至少三对独立任务，每次更换 A1、B1 等名称。只从无采集的全局 rank 0 输出读取 performance。显式 graph 模式不会自动退回 eager。使用[复测口径](../.agents/skills/compare-performance-runs/references/guide.md#如何判断尾延迟改善)比较。
- 小时级验证独立运行 `run_moe_case soak hour`。复用上节报告流程，使用 hour.json、soak-node-0.out 和两个 soak-node-*.exit。关注主节点 stderr 的心跳，但必须等到全组退出后复核结果。不要将长稳步混入 A/B。

[moe_trace.py](ascend/moe_trace.py) 负责采集，[moe_manifest.py](ascend/moe_manifest.py) 负责逐 rank 文件校验，[moe_events.py](ascend/moe_events.py) 负责划分步骤、核对事件顺序和计算本地耗时。原有 `moe_trace.trace_steps` 导入路径保持可用。[分阶段诊断](ascend/moe_diagnosis.py) 在 `analyze` 的 `diagnosis` 里列出逐步最慢 rank、各阶段的 P99、首个峰值步与所有并列 rank。仅比较本地时长，阶段最大值不能相加。

从仓库根目录在一处离线处理两个诊断窗口。只接受与输入摘要匹配的逐 rank 元数据和单份 trace。输出以微秒为单位，保留每个 rank 各步的各阶段时长，解读见[慢步示例](../.agents/skills/ascend-profiler-analysis/SKILL.md#固定路由慢步)。

```bash
python3 -m autoresearch.ascend_moe_profile analyze "$OUT/eager-profile.json" "$OUT/trace-a-trace" > "$OUT/trace-a.json"
python3 -m autoresearch.ascend_moe_profile analyze "$OUT/graph-profile.json" "$OUT/trace-b-trace" > "$OUT/trace-b.json"
```

将 `manifest` 输出保存在对应 trace 根目录，与 `rank0/` 同级。`profile_analyzer diagnose` 根据[昇腾清单与绑定规则](../docs/validation.md#昇腾-moe-原始诊断)逐文件复核，支持单独导出 findings。

```bash
dir="$OUT/trace-a-trace"
python3 -m autoresearch.ascend_moe_profile manifest "$OUT/eager-profile.json" "$dir" > "$dir/manifest.json"
python3 -m autoresearch.profile_analyzer diagnose "$dir/manifest.json" --findings-only
```

离线 `migration-report` 对绑定配置且通过校验的 MoE 结果，在 `checks[].performance` 中展示计时步数 `steps`、`p999_ms`（P99.9）、`max_ms` 和 `slowest_step`。最慢步按窗口顺序拼接计时样本后从 0 编号，不含预热，并列时取首次出现的位置。轮换路由另报告 `slowest_route_index` 和逐路由 `routes`，按每窗预热后重新计算的路由序号分组。这些诊断字段不改变验收状态。

当短窗口的 P99 随运行大幅波动时，可另做预定的长窗口对照。保留原始判定。下面的配置在一次启动中测量 6 个窗口，每个窗口独立预热、计时 10,000 步。继续用 `run_moe_case A7 eager-long` 和 `run_moe_case B7 graph-long` 等不同任务名，各启动至少三次。为运行时长和结果文件预留资源，按环境调整超时。

```bash
for arm in eager graph; do
  jq '.moe.windows=6 | .moe.steps=10000' "$OUT/$arm.json" > "$OUT/$arm-long.json"
done
```

`windows` 的取值为 1–6，默认 1。多个窗口共用通信组，重新执行各自的图捕获与预热。程序按顺序合并原始样本，只给出一次启动的总体分位数。逐窗口开销见 `performance.window_resources`。持续测试和诊断使用单窗口，参考[长窗口判读](../.agents/skills/compare-performance-runs/references/guide.md#慢步比例接近百分之一时)。

### 动态路由和同步对照

使用上节的 `OUT`、`run_moe_case` 与热点配置。以下命令在主节点准备两组输入，其他节点共用。先以独立的 300 步窗口采集，再单独运行正式对照和持续测试。

```bash
jq '.moe += {routing:"rotate", execution:"graph", sync:"device"}' \
  "$OUT/eager-profile.json" > "$OUT/base-profile.json"
jq '.moe += {execution:"graph_counter", sync:"reduce"}' \
  "$OUT/base-profile.json" > "$OUT/opt-profile.json"
for arm in base opt; do
  jq '.moe += {windows:6,steps:10000}' "$OUT/$arm-profile.json" > "$OUT/$arm.json"
done
jq '.moe += {steps:1000,soak_seconds:3600}' "$OUT/opt-profile.json" > "$OUT/opt-hour.json"
```

动态路由的持续配置单独保存在 opt-hour.json。两节点分别执行相同的任务序列。每次先检查空闲设备，分配新端口，确认两边退出成功再继续。

- `run_moe_case baseline base-profile` 与 `run_moe_case candidate opt-profile` 采集两种模式。按上节 analyze 命令传入对应配置和 baseline-trace、candidate-trace。
- `run_moe_case A1 base` 与 `run_moe_case B1 opt` 做非采集对照，换名称独立交错启动至少三对。
- `run_moe_case continuous opt-hour` 以一小时为目标。上次组合方案按指令中止，详见[实测复盘](../docs/hccl-dynamic-routing.md#长稳与中止)。reduce 持续阶段保留步前对齐和末端流同步。其他同步模式的持续阶段沿用每步 CPU 回读完成校验，未测每步屏障。

默认 routing 为 fixed，sync 为 device。rotate 在两个预建布局间逐步切换，每个布局独立分配缓冲、图及 CPU 参考。sync 的 stream 选项采用异步 barrier、wait 和当前流同步，reduce 选项采用持久 int32 零张量的 AllReduce 和当前流同步。计时从组对齐完成后开始，包含末端同步。graph_counter 适用于这里的周期输入。详见[动态路由、计时与限制](../.agents/skills/nccl-to-hccl/references/multinode.md#动态路由与同步对照)。
