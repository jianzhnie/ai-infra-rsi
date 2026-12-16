---
name: optimize-context-parallel
description: Optimize long-sequence context parallelism using per-rank query/key and causal-work skew, communication, and mask/position verification. Use for long-context attention or OOM; not for assuming token-balanced shards are compute-balanced.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：优化长序列 CP attention/通信/内存；不把 token 均衡当 causal 计算均衡或省略 mask 验证。
- **输入与前置条件**：CP mesh、逐 rank query/key/causal work、mask/position、通信和内存证据完整。
- **工作流程**：query 守恒→work 偏斜→通信归因→CP/attention/recompute 候选→数值/恢复→完整 update。
- **验证**：合成偏斜与缺失 rank；真实 T03 验证变长、forward/backward、loss/grad 和恢复。
- **交付证据**：逐 rank 负载、通信、mask/position、数值、变长/恢复、update 和内存。
<!-- END LOCAL CONTRACT -->

# Optimize context parallel

## 输入与前置条件

需要序列长度、CP mesh、逐 rank query/key tokens 和 causal work units、attention 实现、mask/position 契约、通信区间和峰值内存。先确认长上下文 attention 或内存是关键路径。

## 工作流程

1. 固定全局 token、mask、position、loss mask 和数据顺序，核对 query_tokens 总和等于 sequence。
2. 用 `python3 -m autoresearch.performance context-parallel cp.json` 计算 causal work max/mean 和 CV；token 均衡不代表 causal 计算均衡。
3. 结合 `profile-collective-communication` 区分 CP 通信、rank 到达等待和 attention 负载，不能将长 collective 全归因于链路。
4. 按目标框架支持调整 CP 布局、causal 负载均衡、attention 后端或 recompute；不套用其他框架 mesh 公式。
5. 独立验证 mask/position、forward/backward、loss/grad、变长序列和 checkpoint/resume；统计不证明正确性。
6. 比较完整 update、有效 tokens/s 和峰值内存，检查短序列退化。

## 验证

合成覆盖 work 偏斜、query 不守恒和 rank 缺失。真实 T03 按目标框架和设备验证，未执行标 not_run。

## 交付证据

交付逐 rank query/key/work、通信、mask/position 与数值、变长/恢复、完整 update 和内存结果。
