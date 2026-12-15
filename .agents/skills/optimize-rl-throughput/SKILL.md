---
name: optimize-rl-throughput
description: Optimize complete RL accepted-sample throughput under fixed rollout, reward, policy freshness, and training semantics. Use for joint rollout/update/weight-sync bottlenecks; not for optimizing rollout alone or assuming async policies are equivalent.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：固定 rollout/reward/freshness/训练语义下优化完整 RL accepted samples/s；不默认异步等价。
- **输入与前置条件**：有效完整 iteration baseline、生成预算、质量门禁、资源授权与回滚明确。
- **工作流程**：RL profile→训练/Serving 子诊断→候选→训推/语义验证→完整 iteration A/B。
- **验证**：样本守恒、reward/KL、policy lag、完整吞吐和内存；R01 未执行标 not_run。
- **交付证据**：契约、原始 iteration、样本版本、训推一致性、完整 A/B、账本和 rollback。
- **组合依赖**：`define-performance-contract`, `profile-rl-iteration`, `optimize-rl-rollout`, `benchmark-serving`, `diagnose-serving-bottleneck`, `optimize-training-throughput`, `validate-train-infer-consistency`, `verify-training-semantics`, `run-bounded-optimization-loop`
<!-- END LOCAL CONTRACT -->

# Optimize RL throughput

## 组合工作流

1. `define-performance-contract`：固定 prompt、rollout n、生成预算、有效训练 token、reward/KL、policy lag 和资源。
2. `profile-rl-iteration`：建立完整 iteration baseline，保留 accepted/stale 样本和长尾。
3. rollout 资源分配使用 `optimize-rl-rollout`，Serving 子阶段使用 `benchmark-serving`/`diagnose-serving-bottleneck`，actor update 使用训练 Workflow；局部结论回到完整 iteration。
4. 按证据调整资源分配、动态 batching、offload/reshard 或权重同步；异步/同步策略改变属于语义候选，不能默认等价。
5. 用 `validate-train-infer-consistency` 检查 token/logprob/KL/权重版本，用 `verify-training-semantics` 检查奖励和训练更新。
6. 用 `run-bounded-optimization-loop` 管理候选，最后比较完整 iteration accepted samples/s 和全部质量门禁。

## 停止条件

预算耗尽、样本守恒或奖励失败、policy freshness 超界、训推不一致、完整 iteration 无提升时停止或拒绝。不能通过减少 rollout n、丢弃困难样本或放宽奖励获得伪加速。

## 交付证据

交付契约、原始 iteration、样本/policy 版本、训推一致性、完整 A/B、峰值内存、实验账本和 rollback。R01 未执行时标 not_run。
