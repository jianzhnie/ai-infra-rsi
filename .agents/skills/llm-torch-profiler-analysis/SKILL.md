---
name: llm-torch-profiler-analysis
description: 离线分析 LLM 的 PyTorch profiler trace，汇总 Kernel 耗时、潜在重叠与融合模式，支持 SGLang、vLLM、TensorRT-LLM 和 TokenSpeed。用于已有 trace 或 profile 目录诊断，不提供在线采集。
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：离线分析已有 LLM trace；不提供 URL 采集、服务探测或容器启动。
- **输入与前置条件**：读取目标代码 revision、任务输入与项目指令；依赖、设备和允许操作以该 Skill 正文为准，缺失时报告而非自动安装。
- **工作流程**：先读取 skills/llm-torch-profiler-analysis/SKILL.md，只加载其与当前任务相关的附属参考，遵守本地适配和用户授权。
- **验证**：离线 trace 解析及单位核对；融合与重叠仅作线索，不启动在线采集或宣称实测优化收益。
- **交付证据**：交付准确命令、结果、代码版本、日志/产物位置、适用设备及未执行项和原因；纯分析报告证据来源与覆盖范围。
<!-- END LOCAL CONTRACT -->

# LLM Torch Profiler 分析

默认读取本地已有 trace，不连接服务。先确认框架、版本、采集配置、rank、负载及是否启用 graph/compile。工具需要 Python 3.10+；从本仓根目录运行[分析入口](../../../autoresearch/profile_analyzer/triage/cli.py)。

## 离线使用

```bash
python3 -m autoresearch.profile_analyzer triage \
  --framework sglang --input /path/to/trace.json.gz
```

也接受 profile 目录；有逐 rank 与合并 trace 时，优先分析逐 rank 产物。

已有两份 trace 时可分别传入 `--mapping-input` 和 `--formal-input`。mapping 用于恢复调用映射，formal 用于观察真实优化配置；两者配置不同，不能直接比较耗时或据 mapping 宣称性能收益。

## 解读结果

报告 Kernel、重叠机会、融合模式三张表和主要瓶颈，注明过滤阈值及未覆盖部分。图中的重叠空隙或模式匹配只是调查线索，不证明操作可并行、融合一定有效或端到端会加速。核对数据依赖、stream、通信与源代码，再做受控验证。

按需读取 [重叠归因准则](references/overlap-heuristics.md)、[融合与重叠目录](references/fuse-overlap-catalog.md)及 [source map](references/upstream-source-map.md)。目录中的 mainline、开放 PR 和历史性能数据都需核对目标版本。

## CUDA Graph 时间线

Graph replay 泳道过多或需要合并 PP rank trace 时，读取 [trace 可视化参考](references/cuda-graph-trace.md)。它生成显示副本，不恢复真实 stream，也不替代原始 trace 的分析。

## 工作流与验证边界

完整输入和结果解读见 [离线工作流](references/offline-analysis-workflow.md)。在线采集由目标框架工具负责，本 Skill 无 URL、服务探测或容器启动入口。

采集开销与正式计时的区分见 [性能诊断参考](../../../docs/validation.md#性能诊断)。来源、许可与本地改动见 [UPSTREAM.md](UPSTREAM.md)。
