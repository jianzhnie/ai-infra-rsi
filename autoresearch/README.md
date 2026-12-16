# Skill 工具与性能分析

从仓库根目录运行以下命令，`python3` 需指向 Python 3.10 或更高版本。Skill 正文、来源记录和许可保存在对应的 `.agents/skills/<name>/`，部署时一并保留。

| 目录 | 用途 | 入口与说明 |
| --- | --- | --- |
| `performance/` | 训练、推理、Kernel 和 RL 指标 | `python3 scripts/analyze_performance.py --help` |
| `profile_analyzer/` | 按 rank 分析计算、通信、内存和流水线 | `python3 -m autoresearch.profile_analyzer --help` |
| `profile_analyzer/triage/` | Kernel 归因、重叠与融合 | `python3 -m autoresearch.profile_analyzer triage --help` · [分析流程](../.agents/skills/llm-torch-profiler-analysis/SKILL.md) |
| `profile_analyzer/triage/` | 汇总 Markdown 报告 | `python3 -m autoresearch.profile_analyzer bundle --help` · [汇总流程](../.agents/skills/llm-torch-profiler-analysis/references/offline-analysis-workflow.md) |
| `profile_analyzer/` | 整理 CUDA Graph 显示副本 | `python3 -m autoresearch.profile_analyzer compact --help` · [显示副本](../.agents/skills/llm-torch-profiler-analysis/references/cuda-graph-trace.md) |
| `numerics/` | 逐算子对比两次运行的数值日志 | `python3 autoresearch/numerics/compare_numerics.py --help` · [输入格式](../.agents/skills/training-inference-change/references/offline-numerics.md) |
| `benchmarks/` | CUPTI、Graph Replay、多卡 GEMM 微基准模板 | [设备和框架要求](../.agents/skills/kernel-microbenchmark/SKILL.md) |
| `skill_installer/` | 从 GitHub 安装完整 Skill 到 `.agents/skills/` | `python3 -m autoresearch.skill_installer.install --help` · [安装说明](../.agents/skills/install-skill-from-github/SKILL.md) |
| `tools/` | Shell 检查 | `bash autoresearch/tools/check-shell-scripts.sh` · [检查范围](../.agents/skills/shell-check/SKILL.md) |
| `tools/` | 读取 vLLM 配方 | `bash autoresearch/tools/read-vllm-recipe.sh recipe.json` · [查询流程](../.agents/skills/vllm-model-recipes/SKILL.md) |

## 离线性能分析

`performance/` 提供无 numpy 依赖的记录汇总：`training.py`、`serving.py`、`kernels.py` 和 `rl.py` 按领域组织计算，`metrics.py` 统一数值、分位数和区间运算，`findings.py` 校验诊断结构。统一命令入口为：

```bash
python3 scripts/analyze_performance.py --help
python3 scripts/analyze_performance.py mfu mfu-ledger.json
python3 scripts/analyze_performance.py serving requests.json --window-seconds 60 --slo slo.json
python3 scripts/analyze_performance.py rl-iteration iterations.json
```

输入与输出契约见[任务与证据规范](../docs/validation.md)。这些工具只处理已有 JSON，不连接服务或执行训练。

## PyTorch trace 分析

| 维护内容 | 代码位置 |
| --- | --- |
| Trace 读取、事件列表校验 | [trace_io.py](profile_analyzer/trace_io.py) |
| 阶段识别、CUDA 启动事件、Kernel 名称归一化与采样 | [triage/events.py](profile_analyzer/triage/events.py) |
| Kernel 调用位置与重叠分析 | [triage/kernels.py](profile_analyzer/triage/kernels.py)、[triage/overlap.py](profile_analyzer/triage/overlap.py) |
| 融合规则及其匹配、排序 | [triage/fusion_patterns.py](profile_analyzer/triage/fusion_patterns.py)、[triage/fusion.py](profile_analyzer/triage/fusion.py) |
| 报告标签、百分比与文本截断 | [formatting.py](profile_analyzer/formatting.py) |

Trace 分析和 CUDA Graph 整理共用 `profile_analyzer/trace_io.py` 读取 JSON 和 gzip。按问题选择入口。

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
