---
name: optimize-rl-throughput
description: 联合优化强化学习采样、奖励、训练和权重同步的整轮吞吐。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-rl-throughput

## 职责边界

以实际接受的样本和策略时效为准。单独定位阶段等待先用 profile-rl-iteration。

按需组合 [`define-performance-contract`](../define-performance-contract/SKILL.md)、[`profile-rl-iteration`](../profile-rl-iteration/SKILL.md)、[`optimize-rl-rollout`](../optimize-rl-rollout/SKILL.md)、[`benchmark-serving`](../benchmark-serving/SKILL.md)、[`diagnose-serving-bottleneck`](../diagnose-serving-bottleneck/SKILL.md)、[`optimize-training-throughput`](../optimize-training-throughput/SKILL.md)、[`validate-train-infer-consistency`](../validate-train-infer-consistency/SKILL.md)、[`verify-training-semantics`](../verify-training-semantics/SKILL.md)、[`run-bounded-optimization-loop`](../run-bounded-optimization-loop/SKILL.md)。

## 输入条件

有效完整 iteration baseline、生成预算、质量门禁、资源授权与回滚明确。

## 执行步骤

以策略版本为线索串起生成、奖励和训练，找出交接等待。
<!-- END LOCAL CONTRACT -->

1. `define-performance-contract`：固定 prompt、rollout n、生成预算、有效训练 token、reward/KL、policy lag 和资源。
2. `profile-rl-iteration`：建立完整 iteration baseline，保留 accepted/stale 样本和长尾。
3. rollout 资源分配使用 `optimize-rl-rollout`，Serving 子阶段使用 `benchmark-serving`/`diagnose-serving-bottleneck`，actor update 使用训练 Workflow；局部结论回到完整 iteration。
4. 按证据调整资源分配、动态 batching、offload/reshard 或权重同步；异步/同步策略改变属于语义候选，不能默认等价。
5. 用 `validate-train-infer-consistency` 检查 token/logprob/KL/权重版本，用 `verify-training-semantics` 检查奖励和训练更新。
6. 用 `run-bounded-optimization-loop` 管理候选，最后比较完整 iteration accepted samples/s 和全部质量门禁。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

预算耗尽、样本守恒或奖励失败、policy freshness 超界、训推不一致、完整 iteration 无提升时停止或拒绝。不能通过减少 rollout n、丢弃困难样本或放宽奖励获得伪加速。

## 交付内容

交付契约、原始 iteration、样本/policy 版本、训推一致性、完整 A/B、峰值内存、实验账本和 rollback。未执行时标 not_run。
<!-- END ACCEPTANCE -->
