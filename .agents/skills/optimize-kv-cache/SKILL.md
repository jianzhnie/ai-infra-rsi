---
name: optimize-kv-cache
description: Optimize KV cache block allocation, capacity, prefix reuse, and preemption using measured hit and utilization records. Use for decode/KV bottlenecks; not for treating hit ratio as output correctness or guaranteed service speedup.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：分析并优化 KV block/容量/前缀重用/preemption；不把命中率当作正确性或端到端收益。
- **输入与前置条件**：框架版本、block size、逐请求 KV 记录、缓存冷热和 Serving 曲线明确，KV 位于关键路径。
- **工作流程**：记录校验→命中/利用率→候选→cache 正确性与隔离→长上下文/preemption→完整 goodput A/B。
- **验证**：合成覆盖零前缀和容量错误；真实 I02 与后端 graph/cache 路径按版本验证。
- **交付证据**：原始 KV 记录、命中/利用率、正确性、输出质量、稳定性和完整 Serving A/B。
<!-- END LOCAL CONTRACT -->

# Optimize KV cache

## 输入与前置条件

需要目标框架版本、block size、逐请求 prefix/cached prefix/sequence tokens、allocated blocks、缓存冷热和完整 Serving 曲线。先由 `diagnose-serving-bottleneck` 确认 KV 容量、重用或 preemption 是关键路径。

## 工作流程

1. 固定 cache 隔离、prefix hash/tokenizer、输出质量和请求分布，区分 warm/cold cache。
2. 用 `python3 -m autoresearch.performance kv-cache kv.json` 计算 prefix hit ratio、allocated tokens、未使用 token 和 block utilization；零总前缀时 hit ratio 为 null。
3. 核对 allocated blocks 足以容纳 sequence，cached prefix 不超过 prefix；非法记录拒绝比较。
4. 按证据调整 block/容量、prefix reuse、preemption 或长上下文策略，参数以目标框架版本为准。
5. 独立验证 cache correctness、请求隔离、输出/logprob、preemption 恢复和长上下文稳定性；统计不证明正确性。
6. 用 `benchmark-serving` 和 `optimize-serving-scheduler` 比较完整 SLO goodput 曲线，检查命中提高是否被管理开销抵消。

## 验证

合成记录覆盖命中、block 浪费、零前缀和容量错误。真实 I02/ACLGraph 路径按安装版本探测，不能把 CUDA cache/graph 结论套到 Ascend。

## 交付证据

交付原始 KV 记录、命中与利用率、cache correctness、输出质量、preemption/长上下文测试和完整 Serving A/B。
