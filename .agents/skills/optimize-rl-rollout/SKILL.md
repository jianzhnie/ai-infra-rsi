---
name: optimize-rl-rollout
description: Optimize RL rollout and actor resource allocation using accepted samples per device-hour, policy freshness, and complete-iteration validation. Use for rollout bottlenecks; not for maximizing generated samples by discarding difficult or stale work.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按 accepted/device-hour 和 freshness 优化 rollout/actor 资源；不最大化生成量或丢弃困难样本换取收益。
- **输入与前置条件**：固定 prompt/rollout n/奖励、设备、wall、生成/接受/过期样本和 policy version，rollout 位于关键路径。
- **工作流程**：资源与有效样本分析→动态 batch/队列/offload→训推一致性→完整 iteration A/B。
- **验证**：合成零接受和样本守恒；真实 R01 同奖励/版本/资源验证。
- **交付证据**：资源配置、原始样本、accepted/device-hour、stale/policy、训推一致性和整轮结果。
<!-- END LOCAL CONTRACT -->

# Optimize RL rollout

## 输入与前置条件

需要固定 prompt、rollout n、生成预算、奖励语义 hash、actor/rollout 设备数、wall time、生成/接受/过期样本和 policy version。先由 `profile-rl-iteration` 确认 rollout 是关键路径。

## 工作流程

1. 固定采样、reward、policy freshness 和资源总量，记录拒绝/丢弃原因。
2. 用 `python3 -m autoresearch.performance rl-rollout rollout.json` 比较生成速率、accepted samples/s、accepted/device-hour 和 stale ratio；accepted=0 合法。
3. 按证据调整 rollout/actor 资源、动态 batching、队列和 offload，不能只最大化 generated samples。
4. 用 `validate-train-infer-consistency` 核对 token/logprob/KL 和权重版本，异步候选另查 policy lag、背压与队列增长。
5. 回到完整 RL iteration 比较 accepted samples/s 和总成本，局部 rollout accepted 不代表整轮通过。

## 验证

合成覆盖设备成本、零接受和样本守恒。真实 R01 需同 prompt/奖励/版本和资源 A/B，未执行标 not_run。

## 交付证据

交付 actor/rollout 配置、原始样本、accepted/device-hour、stale/policy 版本、训推一致性和完整 iteration 结果。
