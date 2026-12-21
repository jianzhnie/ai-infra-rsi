---
name: optimize-kv-cache
description: 评估 KV 块容量、前缀复用、碎片和淘汰策略。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-kv-cache

## 职责边界

保持缓存隔离和位置语义。批量准入及请求公平性归 optimize-serving-scheduler。

## 输入条件

需要目标框架版本、block size、逐请求 prefix/cached prefix/sequence tokens、allocated blocks、缓存冷热和完整 Serving 曲线。先由 `diagnose-serving-bottleneck` 确认 KV 容量、重用或 preemption 是关键路径。

## 执行步骤

分开比较冷启动、前缀命中和容量压力下的回收行为。
<!-- END LOCAL CONTRACT -->

1. 固定 cache 隔离、prefix hash/tokenizer、输出质量和请求分布，区分 warm/cold cache。
2. 用 `python3 -m autoresearch.performance kv-cache kv.json` 计算 prefix hit ratio、allocated tokens、未使用 token 和 block utilization；零总前缀时 hit ratio 为 null。
3. 核对 allocated blocks 足以容纳 sequence，cached prefix 不超过 prefix；非法记录拒绝比较。
4. 按证据调整 block/容量、prefix reuse、preemption 或长上下文策略，参数以目标框架版本为准。
5. 独立验证 cache correctness、请求隔离、输出/logprob、preemption 恢复和长上下文稳定性；统计不证明正确性。
6. 用 `benchmark-serving` 和 `optimize-serving-scheduler` 比较完整 SLO goodput 曲线，检查命中提高是否被管理开销抵消。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成记录覆盖命中、block 浪费、零前缀和容量错误。真实 ACLGraph 路径按安装版本探测，不能把 CUDA cache/graph 结论套到 Ascend。

## 交付内容

交付原始 KV 记录、命中与利用率、cache correctness、输出质量、preemption/长上下文测试和完整 Serving A/B。
<!-- END ACCEPTANCE -->
