---
name: optimize-context-parallel
description: 优化长序列上下文并行的注意力切分、通信和负载。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-context-parallel

## 职责边界

保持位置、掩码和有效 query 守恒。流水段偏斜走 optimize-pipeline-schedule。

## 输入条件

需要序列长度、CP mesh、逐 rank query/key tokens 和 causal work units、attention 实现、mask/position 契约、通信区间和峰值内存。先确认长上下文 attention 或内存是关键路径。

## 执行步骤

分开核算各 rank 的有效 query 数、注意力工作量和等待。
<!-- END LOCAL CONTRACT -->

1. 固定全局 token、mask、position、loss mask 和数据顺序，核对 query_tokens 总和等于 sequence。
2. 用 `python3 -m autoresearch.performance context-parallel cp.json` 计算 causal work max/mean 和 CV；token 均衡不代表 causal 计算均衡。
3. 结合 `profile-collective-communication` 区分 CP 通信、rank 到达等待和 attention 负载，不能将长 collective 全归因于链路。
4. 按目标框架支持调整 CP 布局、causal 负载均衡、attention 后端或 recompute；不套用其他框架 mesh 公式。
5. 独立验证 mask/position、forward/backward、loss/grad、变长序列和 checkpoint/resume；统计不证明正确性。
6. 比较完整 update、有效 tokens/s 和峰值内存，检查短序列退化。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖 work 偏斜、query 不守恒和 rank 缺失。真实按目标框架和设备验证，未执行标 not_run。

## 交付内容

交付逐 rank query/key/work、通信、mask/position 与数值、变长/恢复、完整 update 和内存结果。
<!-- END ACCEPTANCE -->
