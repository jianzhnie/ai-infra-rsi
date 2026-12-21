---
name: optimize-rl-rollout
description: 调整采样队列、动态批量和资源分配以提高合格样本产率。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-rl-rollout

## 职责边界

固定奖励规则与策略新鲜度。整轮优化及训练侧资源争用归 optimize-rl-throughput。

## 输入条件

需要固定 prompt、rollout n、生成预算、奖励语义 hash、actor/rollout 设备数、wall time、生成/接受/过期样本和 policy version。先由 `profile-rl-iteration` 确认 rollout 是关键路径。

## 执行步骤

沿采样、过滤和消费过程核对样本去向，再调整资源分配。
<!-- END LOCAL CONTRACT -->

1. 固定采样、reward、policy freshness 和资源总量，记录拒绝/丢弃原因。
2. 用 `python3 -m autoresearch.performance rl-rollout rollout.json` 比较生成速率、accepted samples/s、accepted/device-hour 和 stale ratio；accepted=0 合法。
3. 按证据调整 rollout/actor 资源、动态 batching、队列和 offload，不能只最大化 generated samples。
4. 用 `validate-train-infer-consistency` 核对 token/logprob/KL 和权重版本，异步候选另查 policy lag、背压与队列增长。
5. 回到完整 RL iteration 比较 accepted samples/s 和总成本，局部 rollout accepted 不代表整轮通过。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖设备成本、零接受和样本守恒。真实需同 prompt/奖励/版本和资源 A/B，未执行标 not_run。

## 交付内容

交付 actor/rollout 配置、原始样本、accepted/device-hour、stale/policy 版本、训推一致性和完整 iteration 结果。
<!-- END ACCEPTANCE -->
