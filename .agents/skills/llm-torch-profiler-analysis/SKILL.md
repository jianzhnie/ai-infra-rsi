---
name: llm-torch-profiler-analysis
description: 离线读取 PyTorch trace，定位算子、融合、重叠和 CUDA Graph 线索。
---

<!-- BEGIN LOCAL CONTRACT -->
# llm-torch-profiler-analysis

## 职责边界

只处理本地已有 trace。昇腾专用产物走 ascend-profiler-analysis，采样数据不代替正式测速。

## 输入条件

本地 trace、采集选项、rank、步号、时间单位和工作负载。

## 执行步骤

先确认采样边界与事件完整性，再比较热点与重叠。
<!-- END LOCAL CONTRACT -->

默认读取本地已有 trace，不连接服务。先确认框架、版本、采集配置、rank、负载及是否启用 graph/compile。工具需要 Python 3.10+；从仓库根目录运行 `python3 -m autoresearch.profile_analyzer --help` 查看入口。归因、显示整理和汇总只依赖标准库，按 rank 分解步时需要 NumPy。

### 离线使用

```bash
python3 -m autoresearch.profile_analyzer triage \
  --framework sglang --input /path/to/trace.json.gz
```

也接受 profile 目录；有逐 rank 与合并 trace 时，优先分析逐 rank 产物。逐 rank 流式读取要求顶层对象包含一个 traceEvents 数组。先用 `--no-cache` 核对原始文件。两种读取方式都会拒绝重复 JSON 键和非有限数。逐 rank 分析还拒绝缺字段或负耗时的完整事件、重复及重叠的 ProfilerStep 和越界的 rank。遇到错误先核对导出，不填零或删掉慢步。

分析步时时，先用 `overview --json` 核对 `coverage.errors`、步号和 rank 覆盖，再对同一步运行 `phases` 和 `gaps`。使用 `diff` 时检查首行后的配对依据。若多个 rank 的角色坐标相同，工具按全局 rank 配对，需另行核对两次运行的分组是否一致。

按[显存与通信口径](../../../docs/validation.md#本仓离线工具)解读 `memory` 和 `comm`。只用同设备、同步号的原始样本。没有经核实的布局时保留 `placement=unknown`，不能将未分解的 PP 时间归给慢 rank。

`triage` 优先找输入目录直属的 trace，递归发现时只取最近修改的 trace 所在采集目录，允许其中的 `prefill`、`extend`、`decode` 子目录配对。同名 Kernel 在不同阶段可以来自不同调用位置。文件名中的阶段优先于上级目录，无法确认阶段时先人工核对。核查旧运行时直接指定文件或采集目录。

已有两份 trace 时可分别传入 `--mapping-input` 和 `--formal-input`。mapping 用于恢复调用映射，formal 用于观察真实优化配置；两者配置不同，不能直接比较耗时或据 mapping 宣称性能收益。

### 复核原始依赖

运行 `python3 -m autoresearch.profile_analyzer diagnose .agents/skills/llm-torch-profiler-analysis/templates/trace-manifest.json` 核对[合成样例](templates/trace-manifest.json)。对照时检查文件和事件摘要，按[独立采集规则](../../../docs/validation.md#从原始-trace-复核瓶颈)排除跨臂复用。换成真实清单前固定完整 rank 集合、步号与原文件 SHA-256。拒绝显示副本，保留输出里的原始事件下标和未配对 flow 数。链上工作量是本地可观察的下界，不能用来推断跨 rank 因果或端到端提速。

关联微基准时，按[事件清单](../kernel-microbenchmark/templates/trace-manifest.json)记录原始数组下标、完整 kernel 名、rank 和步号。对照 `on_observed_chain` 检查同名不同流的调用。形状和实现需要从调用方核验，缺少依赖时保留未知。

### 解读结果

报告 Kernel、重叠机会、融合模式三张表和主要瓶颈，注明过滤阈值及未覆盖部分。图中的重叠空隙或模式匹配只是调查线索，不证明操作可并行、融合一定有效或端到端会加速。核对数据依赖、stream、通信与源代码，再做受控验证。

按需读取 [重叠归因准则](references/overlap-heuristics.md)、[融合与重叠目录](references/fuse-overlap-catalog.md)及 [source map](references/upstream-source-map.md)。目录中的 mainline、开放 PR 和历史性能数据都需核对目标版本。

### CUDA Graph 时间线

Graph replay 泳道过多或需要合并 PP rank trace 时，读取 [trace 可视化参考](references/cuda-graph-trace.md)。显示副本的泳道会改变 stream 身份，请分目录保存。分析入口拒绝带显示标记的副本。

### 工作流与验证边界

完整输入和结果解读见 [离线工作流](references/offline-analysis-workflow.md)。在线采集由目标框架工具负责，本 Skill 无 URL、服务探测或容器启动入口。

采集开销与正式计时的区分见 [性能诊断参考](../../../docs/validation.md#性能诊断)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

离线 trace 解析及单位核对。融合与重叠仅作线索，不启动在线采集或宣称实测优化收益。

## 交付内容

热点表、时间区间、关联调用、可验证假设和缺失的证据。
<!-- END ACCEPTANCE -->
