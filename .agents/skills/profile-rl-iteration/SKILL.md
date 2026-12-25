---
name: profile-rl-iteration
description: 分解强化学习整轮的采样、奖励、训练和权重同步时间。
---

<!-- BEGIN LOCAL CONTRACT -->
# profile-rl-iteration

## 职责边界

只诊断关键路径及空闲资源。采样队列和资源调优由 optimize-rl-throughput 处理。

## 输入条件

需要完整 iteration 起止、rollout/reward/logprob/update/weight_sync 阶段区间、policy version、生成/接受/过期样本数及原始日志。异步策略还需队列、policy lag 和背压。

## 执行步骤

固定生成与奖励语义，计算 wall/union/idle、accepted samples/s 和 stale ratio，再路由子阶段。
<!-- END LOCAL CONTRACT -->

1. 固定 prompt 分布、rollout n、生成预算、训练 token、reward 语义和资源分配。
2. 显式记录 iteration `start_ms/end_ms`，所有阶段必须位于边界内，避免将工作移出计时。
3. 分阶段保存 duration，并用区间并集计算 occupied time；重叠 rollout/reward 等不能直接相加，保留未解释 idle。
4. 计算 `accepted_samples/s` 和 stale ratio；另报生成 tokens/s、拒绝/丢弃原因，accepted=0 是合法结果。
5. 关联慢 rank、长尾请求、offload、reshard、权重同步及峰值显存，路由训练或 Serving 子工作流。

运行 `python3 -m autoresearch.performance rl-iteration iterations.json` 做离线汇总。该工具不采集真实 verl/MindSpeed 数据。

用于独立 A/B 的每个窗口从固定策略开始，只取一个完整迭代。按[原始窗口规则](../../../docs/validation.md#从原始窗口复算)保存五阶段区间、样本去向、有效 token 数、峰值显存和奖励语义标识。不能用多个阶段时长之和代替墙钟。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成用例覆盖重叠、边界外工作、缺失阶段、零接受和样本守恒。真实收益必须在相同生成与奖励语义下比较完整 iteration，并执行训推一致性检查。

## 交付内容

交付逐 iteration 原始区间、wall/union/idle、阶段时长、accepted samples/s、stale ratio、policy version、长尾和内存证据。
<!-- END ACCEPTANCE -->
