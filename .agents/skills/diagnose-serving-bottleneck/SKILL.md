---
name: diagnose-serving-bottleneck
description: Attribute serving latency and goodput limits across queueing, prefill, decode, KV cache, Host, and communication using request and trace evidence. Use after a fixed serving benchmark; not for guessing from a single best run.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：根据固定 serving benchmark 归因排队/prefill/decode/KV/Host/通信；不凭单点结果猜测。
- **输入与前置条件**：原始请求、SLO、服务配置、逐 rank trace/指标和实际设备可用。
- **工作流程**：关联请求与阶段事件，区分排队、计算、缓存和通信，生成统一 findings 和专项路由。
- **验证**：离线结论可重复，最终由 matched serving 全曲线、质量和失败率 A/B 验证。
- **交付证据**：负载曲线、阶段证据、findings、备选假设、下一步与未采集项。
<!-- END LOCAL CONTRACT -->

# Diagnose serving bottleneck

## 输入与前置条件

需要固定 workload、原始请求与 SLO 结果、服务配置、逐 rank trace/指标和实际设备。先区分单请求速度、满载吞吐和 SLO goodput。

## 工作流程

1. 检查失败、超时、到达率、排队和负载偏斜，确认测量窗口与缓存冷热。
2. 用 TTFT 与 prefill/queue 事件区分排队和 prefill；用 TPOT/ITL 与 decode 事件定位 decode，注意 speculative 多 token 提交边界。
3. 检查 KV 容量/命中、preemption、chunked prefill、batch、CPU 调度、通信和慢 rank；重叠区间不能直接相加。
4. 用统一 findings 记录 phase、rank、shape、duration、critical path、来源、置信度、假设和 next_skill。
5. 按最大暴露关键路径选择 scheduler、KV、graph、speculative、量化或通信专项；没有证据时先补采。

## 验证

同一离线输入重复生成相同 findings。任何局部结论都需 matched serving A/B 验证整个负载曲线、质量和失败率，不能用 offline forward benchmark 代替。

## 交付证据

交付负载曲线、队列/prefill/decode/KV/Host/通信证据、findings、备选假设和下一步实验。标明未采集及无法归因部分。
