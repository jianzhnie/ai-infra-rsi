# Skill 工具与性能分析

从仓库根目录运行以下命令，`python3` 需指向 Python 3.10 或更高版本。Skill 正文、来源记录和许可保存在对应的 `.agents/skills/<name>/`，部署时一并保留。

| 目录 | 用途 | 入口与说明 |
| --- | --- | --- |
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

`common/` 仅依赖 Python 标准库。直接从对应模块导入，例如 `from autoresearch.common.stats import ratio`。原来位于 `autoresearch/` 根目录的四个模块已迁移，命令行入口不变。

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

逐算子比较使用对称相对误差。交换两次运行的顺序不改变同一对数值的误差。Benchmark 的相对改善率以基线为分母，保留方向。两者分别计算。

## GPU 微基准

从仓库根目录按设备和依赖选择命令。第三条以单节点 8 卡为例。

```bash
python3 -m autoresearch.benchmarks.cupti_microbenchmark
python3 -m autoresearch.benchmarks.graph_replay_benchmark
torchrun --standalone --nproc-per-node=8 --module autoresearch.benchmarks.multi_gpu_gemm_rs
```

- [single_gpu.py](benchmarks/single_gpu.py) 管理 BF16 用例、权重和计时前自检。CUPTI 使用单组权重，Graph Replay 轮换权重，每轮按调用次数折算平均耗时。自检只检查模板执行路径，缓存命中率需在目标设备确认。
- [gemm.py](benchmarks/gemm.py) 将毫秒样本的中位数换算为微秒。TFLOPS 按 `2 × M × N × K` 计算，多卡使用全局 K 和未填充的 M。单卡 GB/s 按两个输入各读一次、输出写一次估算。
- 多卡每次回放先取各 rank 耗时的最大值，再跨样本取中位数。多卡耗时含 reduce-scatter，TFLOPS 只统计矩阵乘的工作量。
- 微基准与 [workflow/benchmark.py](workflow/benchmark.py) 共用 [stats.py](common/stats.py) 的样本汇总。计时器至少返回 1 个正样本，离线 v1 至少需要 2 个样本，v2 至少需要 3 个且数量须符合声明。微基准表格未包含离线验收所需的全部原始样本和环境信息。

## 场景与实验流程

`workflow/` 负责场景路由、实验账本和证据校验。仓库根目录的 `scripts/` 只负责检查和同步。旧脚本入口已移除，以下命令从仓库根目录运行。

```bash
python3 -m autoresearch.workflow.scenario scenario.json
python3 -m autoresearch.workflow.experiments experiments.jsonl --budget budget.json
python3 -m autoresearch.workflow.benchmark report.json
python3 -m autoresearch.workflow.task_results validate result.json --contract contract.json
python3 -m autoresearch.workflow.task_results compare contract.json baseline.json candidate.json
```

场景和账本共用 [budget.py](workflow/budget.py)。实验次数上限必须是正整数。设备时长和墙钟时间在规划时必须为正，检查账本时可以为零，表示预算耗尽。工作流与性能分析共用 [validation.py](common/validation.py) 校验数值、非空文本和字段集合。

[decisions.py](common/decisions.py) 汇总离线比较的判定规则。Benchmark v2、Kernel 融合和量化在已知失败时优先判为 `rejected`。Graph Replay 和推测解码缺少输出一致性证据时返回 `inconclusive`。任务报告比较始终保留人工审核。

## 离线性能分析

工作流与性能分析命令通过 [json_io.py](common/json_io.py) 读写 UTF-8 JSON。输入拒绝重复键和非有限数值，JSONL 解析错误包含文件路径与行号。计算结果含非有限数值时，命令返回失败，避免输出无效 JSON。

Serving 分析按职责拆分为[请求与负载曲线](performance/serving/requests.py)、[容量与成本](performance/serving/capacity.py)、[KV 缓存与推测解码](performance/serving/decoding.py)。原有 `autoresearch.performance.serving` 函数导入路径保持可用。

[stats.py](common/stats.py) 为离线记录和 PyTorch trace 提供纯 Python 的比例、百分比与线性分位数计算。空样本的分位数为 `None`。分母为零时，离线记录中的未知比率保留为 `None`，Profiler 的空窗口占比显示为 0。

| 维护内容 | 代码位置 |
| --- | --- |
| CP 与 MoE 负载分布、时间区间并集 | [metrics.py](performance/metrics.py) |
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

| 维护内容 | 代码位置 |
| --- | --- |
| Trace 读取、事件列表校验 | [trace_io.py](profile_analyzer/trace_io.py) |
| Trace 文件、TP rank、阶段和服务配置发现 | [triage/discovery.py](profile_analyzer/triage/discovery.py) |
| 服务框架识别与名称、源码路径归一化 | [triage/frameworks.py](profile_analyzer/triage/frameworks.py)、[triage/normalization.py](profile_analyzer/triage/normalization.py) |
| 阶段识别、CUDA 启动事件、Kernel 名称归一化与采样 | [triage/events.py](profile_analyzer/triage/events.py) |
| Kernel 调用位置与重叠分析 | [triage/kernels.py](profile_analyzer/triage/kernels.py)、[triage/overlap.py](profile_analyzer/triage/overlap.py) |
| 融合规则及其匹配、排序 | [triage/fusion_patterns.py](profile_analyzer/triage/fusion_patterns.py)、[triage/fusion.py](profile_analyzer/triage/fusion.py) |
| 报告标签与文本截断 | [formatting.py](profile_analyzer/formatting.py) |

Trace 分析和 CUDA Graph 整理共用 `profile_analyzer/trace_io.py` 读取 JSON 和 gzip。自动识别框架时优先使用服务配置和路径提示，再检查选中的 trace。`server_args.json` 使用公共 JSON 读取器，要求为没有重复键和非有限数值的对象。Triage 支持裸事件列表，跳过时间戳无效或时长非正、非有限的事件。

- 查看 Kernel 的调用位置、重叠与融合机会时，使用 `triage`。它只依赖 Python 标准库，默认按阶段选择 trace。双文件模式用 mapping 还原调用位置，用 formal 计算重叠。
- 查看完整 step 中的计算、通信、空闲和跨 rank 差异时，使用默认的 overview 或 rank 子命令。这里按时间区间归并，多个并发 Kernel 的耗时之和可能超过实际经过时间。

```bash
python3 -m autoresearch.profile_analyzer triage --input trace.json.gz > analysis.txt
python3 -m autoresearch.profile_analyzer bundle --analysis-file analysis.txt -o report.md
python3 -m autoresearch.profile_analyzer compact trace.json.gz -o view.json.gz
python3 -m autoresearch.profile_analyzer triage --mapping-input mapping.json --formal-input formal.json
```

多 rank 分析需安装 numpy；orjson 为可选解析加速依赖：

```bash
python3 -m autoresearch.profile_analyzer --help
python3 -m autoresearch.profile_analyzer --profile-dir <trace-dir> --json --no-cache
python3 -m autoresearch.profile_analyzer rank 0 --profile-dir <trace-dir>
```

默认缓存写入 trace 附近，无法写入时尝试用户缓存目录；可用 `--cache-dir <dir>` 指定位置，或用 `--no-cache` 禁止读写缓存。缓存按源文件大小、纳秒修改时间和分析选项校验。JSON 写入 stdout，运行日志写入 stderr。

时间字段沿用既有输出协议：`_us` 为微秒，`_ms` 为毫秒；显存字段 `_gib` 为 GiB。结果描述 trace 中观察到的事件，不能替代完整训练 benchmark 或数值验证。

`performance.findings` 提供无 numpy 依赖的 backend-neutral findings 校验和单实例集合通信区间分析：`validate_findings(report)` 检查统一诊断字段，`analyze_collective_intervals(events)` 计算 rank 到达偏差、实际区间并集与共同覆盖。输入事件必须来自同一 collective 且每 rank 恰好一条；缺事件不能填零。该模块不是 Ascend DB parser，后端能力边界见 [Ascend 910C](../docs/backends.md#ascend-910c) 和 [CUDA](../docs/backends.md#cuda) 记录。

多 rank 分析代码源自 [amazon-science/attune](https://github.com/amazon-science/attune/tree/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/skill/scripts/profile_analyzer)，保留源码版权声明。本地未保留独立许可与声明文件；固定版本原文见上游 [LICENSE](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/LICENSE)、[NOTICE](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/NOTICE) 和 [THIRD_PARTY_NOTICES](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/THIRD_PARTY_NOTICES)。

## Ascend migration

从[专项索引](../.agents/skills/port-infra-to-ascend/references/acceptance.md)选择任务。每项有独立 SKILL.md、参考、JSON 输入和验收单。使用标准库，只有真实设备探针需要已安装的 torch 与 torch_npu。

在仓库根目录运行以下离线示例。正式任务替换模板中的输入和 revision，并将配置及输出保存在独立任务目录。

```bash
python3 -m autoresearch.ascend_migration --help
python3 -m autoresearch.ascend_migration kernel-correctness .agents/skills/kernel-correctness/templates/config.json > check-result.json
printf '%s\n' '{"revision":"example","required":["kernel-correctness"],"results":{"kernel-correctness":"check-result.json"}}' > report-input.json
python3 -m autoresearch.ascend_migration migration-report report-input.json --markdown > report.md
```

退出 0 只表示所选工具完成且未发现该项失败。退出 1 时检查失败 JSON 或 stderr，退出 2 保留 not_run。失败也应保留证据，不能将错误输出当作成功输入。结果中的 input_sha256 对应规范化配置，外部源码、trace 和原始计时另存快照。只读取可信本地配置，不自动执行待分析代码、提交补丁或启动集群。静态补丁、tiling 规划和样本排名都需要目标仓库另行编译、运行和复测。
