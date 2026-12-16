---
name: define-performance-contract
description: Define a reproducible training, inference, RL, or kernel performance contract before optimization. Use to fix workload, metric direction, resource budget, invariants, measurement protocol, and acceptance gates; not for changing the contract after seeing results.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：在训练、推理、RL 或 Kernel 性能实验前固定 workload、指标方向、预算和验收；不用于事后修改口径让候选通过。
- **输入与前置条件**：目标代码/模型/数据版本、资源与授权、有效工作量、主指标、硬约束、测量边界和噪声门限必须明确。
- **工作流程**：先定义契约再运行 baseline；逐 arm 区分代码与配置并采集实际环境，契约变化后重建基线。
- **验证**：用 Benchmark v2 和固定任务验收检查；格式通过不证明测量真实性，不以后见结果放宽门禁。
- **交付证据**：契约、原始配置、预算、验收条目、测量协议及未决项，供独立复测和人工审查。
<!-- END LOCAL CONTRACT -->

# Define performance contract

## 适用范围

在任何性能实验前固定比较口径。适用于训练、Serving、RL 和 Kernel；模型质量调优不能只写吞吐目标，还须单独定义质量门禁。

## 输入与前置条件

- 目标 checkout、启动入口、模型/数据/tokenizer revision 与配置。
- 设备数量、拓扑、精度、允许修改和执行范围、设备时长及费用预算。
- 主指标、方向、单位、硬约束、语义不变量和预先约定的噪声带。

缺少关键口径时标记 blocked，不用常见默认值补齐事实。

## 工作流程

1. 固定有效工作量和边界：训练用完整 optimizer update 与有效 token；Serving 固定请求分布、到达模型、缓存冷热和 SLO；RL 固定完整 iteration、rollout n、policy version 和奖励语义。
2. 从注册表选择主指标：`effective_tokens_per_second`（tokens/s）、`mfu`（ratio）、`goodput`（requests/s）、`latency`（ns/us/ms/s）或 `peak_memory_bytes`（bytes）。明确 maximize/minimize，禁止把吞吐量倒数当延迟加速比。
3. 写出内存、SLO、loss/grad、数值、质量及生命周期门禁。goodput 和 acceptance rate 的零值合法；latency 样本必须为正。
4. 预先固定 warmup、至少三次独立重复、正式测量关闭 profiler、缓存/graph 状态、最小相对改善和最大相对波动。阈值不得在结果出来后放宽。
5. 为每个 arm 分配唯一 `(code_revision, config_hash)`；同 commit 不同配置是合法实验。逐 arm 保存实际环境，不以共享环境描述代替采集。
6. 将契约交给 Benchmark v2 和验证报告使用；契约变化视为新实验并重新跑 baseline。

## 验证

使用 `python3 -m autoresearch.workflow.benchmark` 检查结构和算术，使用 `python3 -m autoresearch.workflow.task_results validate` 绑定固定验收项。格式通过不证明环境真实、实验执行或性能提升。

## 交付证据

交付 `contract.json`、原始配置、预算、固定验收条目及未决项。候选结束后保留原契约、失败实验和变更原因，供人工审查。
