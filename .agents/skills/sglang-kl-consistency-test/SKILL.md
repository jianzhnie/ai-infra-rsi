---
name: sglang-kl-consistency-test
description: 核验 SGLang 预填充与解码路径的对数概率和 KL 一致性。
---

<!-- BEGIN LOCAL CONTRACT -->
# sglang-kl-consistency-test

## 职责边界

限定同模型同 token 的两条执行路径。跨训练与推理实现的一致性走 validate-train-infer-consistency。

## 输入条件

相同权重和 token 序列、对齐位置的两组 logprob、精度、批量与缓存设置。

## 执行步骤

先区分批量引起的数值差异和两条路径计算语义不同。
<!-- END LOCAL CONTRACT -->

1. 用无缓存的 match_helper 建立对照，再分别比较 match_prefill_cache_hit_helper 与 match_decode_cache_hit_helper。仅命中缓存后偏离时先查 KV 恢复与位置。
2. 固定同一 token，在不同批量下检查归约与分块选择。按层捕获首次分歧，排除词表切分和采样位置错位。
3. 按测试实现确认对数比方向与采样分布。k3 估计量为 exp(logr) − 1 − logr，同时报告均值和尾部，不用放宽阈值掩盖异常。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

固定后端、样本和 cache 路径，对比 logprob 与尾部误差，区分批量数值差异和状态错误，不随意放宽阈值。

## 交付内容

测试路径、样本覆盖、误差分布、阈值依据和首个分歧算子。
<!-- END ACCEPTANCE -->
