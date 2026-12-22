---
name: diagnose-serving-bottleneck
description: 区分在线请求排队、预填充、解码、缓存和通信瓶颈。
---

<!-- BEGIN LOCAL CONTRACT -->
# diagnose-serving-bottleneck

## 职责边界

要求时间与请求能关联。负载未固定时先做 benchmark-serving，确认主因后再选专项优化。

## 输入条件

需要固定 workload、原始请求与 SLO 结果、服务配置、逐 rank trace/指标和实际设备。先区分单请求速度、满载吞吐和 SLO goodput。

## 执行步骤

关联请求与阶段事件，区分排队、计算、缓存和通信，生成统一 findings 和专项路由。
<!-- END LOCAL CONTRACT -->

1. 检查失败、超时、到达率、排队和负载偏斜，确认测量窗口与缓存冷热。
2. 用 TTFT 与 prefill/queue 事件区分排队和 prefill；用 TPOT/ITL 与 decode 事件定位 decode，对齐 speculative 多 token 提交边界。高 TPOT 本身不足以选择缓存优化或推测解码。
3. 检查 KV 容量/命中、preemption、chunked prefill、batch、CPU 调度、通信和慢 rank；重叠区间不能直接相加。
4. 用统一 findings 记录 phase、rank、shape、duration、critical path、来源、置信度、假设和 next_skill。
5. 按最大暴露关键路径选择 scheduler、KV、graph、speculative、量化或通信专项；没有证据时先补采。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

同一离线输入重复生成相同 findings。任何局部结论都需 matched serving A/B 验证整个负载曲线、质量和失败率，不能用 offline forward benchmark 代替。

## 交付内容

交付负载曲线、队列/prefill/decode/KV/Host/通信证据、findings、备选假设和下一步实验。标明未采集及无法归因部分。
<!-- END ACCEPTANCE -->
