---
name: profile-rl-iteration
description: Profile the complete RL iteration across rollout, reward, logprob, actor update, and weight sync with sample freshness and overlapping intervals. Use for RL critical-path diagnosis; not for treating rollout speed as whole-iteration throughput.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：分析 rollout/reward/logprob/update/weight-sync 完整 RL iteration；不以 rollout 局部速度替代整轮吞吐。
- **输入与前置条件**：显式 iteration 边界、五阶段区间、policy version 和生成/接受/过期样本完整。
- **工作流程**：固定生成与奖励语义，计算 wall/union/idle、accepted samples/s 和 stale ratio，再路由子阶段。
- **验证**：合成覆盖重叠、越界、缺阶段和样本守恒；真实 R01 与训推一致性另行验证。
- **交付证据**：逐轮原始区间、阶段与 idle、有效样本、policy 版本、长尾和内存证据。
<!-- END LOCAL CONTRACT -->

# Profile RL iteration

## 输入与前置条件

需要完整 iteration 起止、rollout/reward/logprob/update/weight_sync 阶段区间、policy version、生成/接受/过期样本数及原始日志。异步策略还需队列、policy lag 和背压。

## 工作流程

1. 固定 prompt 分布、rollout n、生成预算、训练 token、reward 语义和资源分配。
2. 显式记录 iteration `start_ms/end_ms`，所有阶段必须位于边界内，避免将工作移出计时。
3. 分阶段保存 duration，并用区间并集计算 occupied time；重叠 rollout/reward 等不能直接相加，保留未解释 idle。
4. 计算 `accepted_samples/s` 和 stale ratio；另报生成 tokens/s、拒绝/丢弃原因，accepted=0 是合法结果。
5. 关联慢 rank、长尾请求、offload、reshard、权重同步及峰值显存，路由训练或 Serving 子工作流。

运行 `python3 scripts/analyze_performance.py rl-iteration iterations.json` 做离线汇总。该工具不采集真实 verl/MindSpeed 数据。

## 验证

合成用例覆盖重叠、边界外工作、缺失阶段、零接受和样本守恒。真实收益必须在相同生成与奖励语义下比较完整 iteration，并执行训推一致性检查。

## 交付证据

交付逐 iteration 原始区间、wall/union/idle、阶段时长、accepted samples/s、stale ratio、policy version、长尾和内存证据。
