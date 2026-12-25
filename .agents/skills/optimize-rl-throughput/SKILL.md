---
name: optimize-rl-throughput
description: 联合优化强化学习采样、奖励、训练和权重同步的整轮吞吐。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-rl-throughput

## 职责边界

调整 rollout 队列与资源分配，以整轮接受样本和策略时效验收。单独定位阶段等待用 profile-rl-iteration。

按需组合 [`define-performance-contract`](../define-performance-contract/SKILL.md)、[`profile-rl-iteration`](../profile-rl-iteration/SKILL.md)、[`validate-train-infer-consistency`](../validate-train-infer-consistency/SKILL.md)、[`verify-training-semantics`](../verify-training-semantics/SKILL.md)、[`run-bounded-optimization-loop`](../run-bounded-optimization-loop/SKILL.md)。

## 输入条件

有效完整 iteration baseline、生成预算、质量门禁、资源授权与回滚明确。

## 执行步骤

以策略版本为线索串起生成、奖励和训练，找出交接等待。
<!-- END LOCAL CONTRACT -->

1. `define-performance-contract`：固定 prompt、rollout n、生成预算、有效训练 token、reward/KL、policy lag 和资源。
2. `profile-rl-iteration`：建立完整 iteration baseline，保留 accepted/stale 样本和长尾。
3. 采样受限时按[Rollout 调优](#rollout-调优)核对样本去向，Serving 子阶段使用 [`benchmark-serving`](../benchmark-serving/SKILL.md)/[`diagnose-serving-bottleneck`](../diagnose-serving-bottleneck/SKILL.md)，actor update 受限时使用 [`optimize-training-throughput`](../optimize-training-throughput/SKILL.md)；局部结论回到完整 iteration。
4. 按证据调整资源分配、动态 batching、offload/reshard 或权重同步；异步/同步策略改变属于语义候选，不能默认等价。
5. 用 `validate-train-infer-consistency` 检查 token/logprob/KL/权重版本，用 `verify-training-semantics` 检查奖励和训练更新。
6. 用 `run-bounded-optimization-loop` 管理候选，最后比较完整 iteration accepted samples/s 和全部质量门禁。

### Rollout 调优

仅在采样处于关键路径时调整队列、batching 和 actor/rollout 资源。固定 prompt、rollout n、生成预算、奖励语义哈希、policy freshness 和总设备预算。按版本记录设备数、wall time、生成、接受、过期与拒绝原因。

运行 `python3 -m autoresearch.performance rl-rollout rollout.json`，报告 accepted samples/s、accepted/device-hour 和 stale ratio。零接受合法，核对样本守恒。异步方案检查 policy lag、背压与队列增长。保留原始样本和资源配置，最终用相同预算下的整轮 A/B 判断收益。

按[完整迭代回放](../../../docs/validation.md#从原始窗口复算)比较相同策略与工作量下的接受样本吞吐。每窗先检查过期率、接受率和显存上限，再独立验证奖励质量、策略新鲜度、训推一致性、训练语义与恢复。保留 OOM 和超时成本。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

预算耗尽、样本守恒或奖励失败、policy freshness 超界、训推不一致、完整 iteration 无提升时停止或拒绝。不能通过减少 rollout n、丢弃困难样本或放宽奖励获得伪加速。

## 交付内容

交付契约、原始 iteration、样本/policy 版本、训推一致性、完整 A/B、峰值内存、实验账本和 rollback。未执行时标 not_run。
<!-- END ACCEPTANCE -->
