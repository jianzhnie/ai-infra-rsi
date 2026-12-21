---
name: optimize-training-throughput
description: Optimize end-to-end LLM training throughput or MFU under fixed workload, semantics, and resource budget. Use for slow complete optimizer updates; not for model-quality tuning, serving-only work, or unmeasured hardware speedup claims.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：固定训练语义与预算下优化完整 update 吞吐/MFU；不用于 Serving-only 或模型质量调优。
- **输入与前置条件**：目标 checkout、可运行 baseline、模型/数据/配置版本、设备授权、允许修改和固定验收完整。
- **工作流程**：contract→discovery/配置 schema 与模型原生路径预检→MFU/whole-update baseline→finding→专项候选→语义/生命周期→matched A/B→独立复测。
- **验证**：正确性先于性能，报告有效 token、MFU、step、内存和 loss/grad；真实 T01 未执行时标 not_run。
- **交付证据**：契约、环境、Benchmark v2、findings、实验账本、Validation Report 和 rollback；人工审查后采用。
- **组合依赖**：`define-performance-contract`, `onboard-model`, `discover-training-system`, `choose-parallel-layout`, `compute-model-mfu`, `profile-whole-update`, `diagnose-performance-bottleneck`, `run-bounded-optimization-loop`, `verify-training-semantics`, `validate-training-lifecycle`, `optimize-pipeline-schedule`, `optimize-context-parallel`, `optimize-graph-execution`, `optimize-precision-and-quantization`, `compare-performance-runs`
<!-- END LOCAL CONTRACT -->

# Optimize training throughput

## 输入与前置条件

需要目标 checkout、已验证启动入口、模型/数据/config revisions、设备授权、允许修改、预算和固定验收。先读取目标任务指令；缺少 baseline 或关键能力时停止受影响实验。

新模型先用 `onboard-model` 核对加载器。并行搜索时按 `choose-parallel-layout` 预筛，复测时用 `compute-model-mfu` 对齐各布局的完整更新。

## 组合工作流

1. 用 `define-performance-contract` 固定有效 token、完整 optimizer update、主指标、数值/内存门禁和噪声带。
2. 用 `discover-training-system` 核对实际设备、拓扑、版本、rank 和执行路径。启动完整训练前，先用目标 checkout 的配置解析器检查历史配置/API 是否兼容，并确认模型原生模块路径可用；schema 通过不等于模型构建通过。
3. 用 `compute-model-mfu` 与 `profile-whole-update` 建立非 profiler baseline；诊断 trace 单独采集。
4. 用 `diagnose-performance-bottleneck` 形成 findings，只选择一到两个相关专项：并行、内存/recompute、MoE/集合通信、Kernel/data；Pipeline 调度使用 `optimize-pipeline-schedule`，长上下文 CP 使用 `optimize-context-parallel`，Graph 执行使用 `optimize-graph-execution`，精度/量化使用 `optimize-precision-and-quantization`。
5. 用 `run-bounded-optimization-loop` 记录单变量假设、candidate diff/config、成本、预期效果和 rollback。
6. 性能验收前运行 `verify-training-semantics`；涉及驻留、启动、通信或 allocator 时运行 `validate-training-lifecycle`。
7. 在相同 workload 下关闭 profiler，用 `compare-performance-runs` 判定 accepted/rejected/inconclusive。最后独立复测并交由人工审查。

## 验证与停止条件

预算耗尽、权限/能力缺失、baseline 无效、正确性失败无法隔离或证据不足以决策时停止。Kernel 局部收益不能代替完整 update；不得事后修改验收契约。

## 交付证据

交付 `contract.json`、逐 arm environment、baseline/candidate Benchmark v2、findings、`experiments.jsonl`、Validation Report 和 rollback。最终至少报告有效 tokens/s/device、MFU 或 unknown、step time、peak memory、loss/grad 和原始样本；未运行项明确标注。
