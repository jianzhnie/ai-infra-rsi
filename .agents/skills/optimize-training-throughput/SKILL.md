---
name: optimize-training-throughput
description: 组织训练环境核对、完整更新分析、单变量优化与独立复测。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-training-throughput

## 职责边界

协调训练全流程。只需利用率核算时用 compute-model-mfu，单次更新分析用 profile-whole-update。

按需组合 [`define-performance-contract`](../define-performance-contract/SKILL.md)、[`discover-training-system`](../discover-training-system/SKILL.md)、[`compute-model-mfu`](../compute-model-mfu/SKILL.md)、[`profile-whole-update`](../profile-whole-update/SKILL.md)、[`diagnose-performance-bottleneck`](../diagnose-performance-bottleneck/SKILL.md)、[`run-bounded-optimization-loop`](../run-bounded-optimization-loop/SKILL.md)、[`verify-training-semantics`](../verify-training-semantics/SKILL.md)、[`validate-training-lifecycle`](../validate-training-lifecycle/SKILL.md)、[`compare-performance-runs`](../compare-performance-runs/SKILL.md)。

## 输入条件

需要目标 checkout、已验证启动入口、模型/数据/config revisions、设备授权、允许修改、预算和固定验收。先读取目标任务指令。缺少 baseline 或关键能力时停止受影响实验。

新模型先用 `onboard-model` 核对加载器。并行搜索时按 `choose-parallel-layout` 预筛，复测时用 `compute-model-mfu` 对齐各布局的完整更新。

## 执行步骤

沿完整更新逐层归因，每轮只验证一个能被观测结果推翻的假设。
<!-- END LOCAL CONTRACT -->

新模型先用 [`onboard-model`](../onboard-model/SKILL.md) 核对映射，搜索并行配置时用 [`choose-parallel-layout`](../choose-parallel-layout/SKILL.md) 筛选候选。

1. 用 `define-performance-contract` 固定有效 token、完整 optimizer update、主指标、数值/内存门禁和噪声带。
2. 用 `discover-training-system` 核对实际设备、拓扑、版本、rank 和执行路径。启动完整训练前，先用目标 checkout 的配置解析器检查历史配置/API 是否兼容，并确认模型原生模块路径可用；schema 通过不等于模型构建通过。
3. 用 `compute-model-mfu` 与 `profile-whole-update` 建立非 profiler baseline；诊断 trace 单独采集。
4. 用 `diagnose-performance-bottleneck` 形成 findings，只选择一到两个相关专项：并行、[显存生命周期](../manage-memory-lifetimes/SKILL.md)（激活主导时再查[重计算](../recompute-policy/SKILL.md)）、MoE/集合通信、Kernel/data；Pipeline 调度使用 [`optimize-pipeline-schedule`](../optimize-pipeline-schedule/SKILL.md)，长上下文 CP 使用 [`optimize-context-parallel`](../optimize-context-parallel/SKILL.md)，Graph 执行使用 [`optimize-graph-execution`](../optimize-graph-execution/SKILL.md)，精度/量化使用 [`optimize-precision-and-quantization`](../optimize-precision-and-quantization/SKILL.md)。
5. 用 `run-bounded-optimization-loop` 记录单变量假设、candidate diff/config、成本、预期效果和 rollback。
6. 性能验收前运行 `verify-training-semantics`；涉及驻留、启动、通信或 allocator 时运行 `validate-training-lifecycle`。
7. 在相同 workload 下关闭 profiler，用 `compare-performance-runs` 判定 accepted/rejected/inconclusive。最后独立复测并交由人工审查。

冻结训练量时要包括辅助预测采样、掩码、有效 token 统计和梯度更新频率。改变这些条件后重建基线，避免把少做的计算记成系统加速。迁移旧硬件经验时，在新设备上用相同预算分别验证启用与关闭规则的搜索结果。相同负载只换硬件时单列跨设备复测，不能算成[未见工作负载](../../../docs/validation.md#留出任务对照)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

预算耗尽、权限/能力缺失、baseline 无效、正确性失败无法隔离或证据不足以决策时停止。Kernel 局部收益不能代替完整 update。不得事后修改验收契约。

## 交付内容

交付 `contract.json`、逐 arm environment、baseline/candidate Benchmark v2、findings、`experiments.jsonl`、Validation Report 和 rollback。最终至少报告有效 tokens/s/device、MFU 或 unknown、step time、peak memory、loss/grad 和原始样本。未运行项明确标注。
<!-- END ACCEPTANCE -->
