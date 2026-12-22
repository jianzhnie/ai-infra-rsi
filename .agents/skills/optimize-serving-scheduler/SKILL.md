---
name: optimize-serving-scheduler
description: 在同一请求回放下比较在线批处理、准入与调度策略。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-serving-scheduler

## 职责边界

逐负载核对达标率和失败率。缓存容量归 optimize-kv-cache，部署规模归 plan-serving-capacity。

## 输入条件

需要固定模型、请求分布、采样、缓存、资源和 SLO，以及至少两个到达率点的原始请求汇总。先用 `benchmark-serving` 和 `diagnose-serving-bottleneck` 确认排队、prefill/decode 或 preemption 是关键路径。

## 执行步骤

同一到达轨迹逐点复核失败与超时，最后比较目标负载。
<!-- END LOCAL CONTRACT -->

1. 固定候选 scheduler 配置和 SLO，逐点保存 `python3 -m autoresearch.performance serving requests.json --window-seconds N --slo slo.json` 输出和实际 arrival rate。
2. 用 `python3 -m autoresearch.performance serving-curve curve.json` 比较 goodput、goodput/arrival、失败率、输出吞吐和 p99；输出仅为最佳观测点，不是容量估计。直接传入 serving 的原始 JSON，保留未舍入的速率。核对 goodput 对应整数个达标请求，输出吞吐等于输出 token 数除以窗口秒数。
3. 分别评估 continuous batching、chunked prefill、max batch/token、preemption 和 admission；不同框架参数按安装版本核实。
4. 全曲线检查高到达率退化、长尾、失败/超时和质量，不只选择低负载或最佳点。
5. 对最佳观测点做独立重复和 Benchmark v2 A/B；未测到达率标 unknown，不插值宣称容量。

跨配置对比时，按[固定请求回放](references/sweep.md)核对全曲线门槛与目标点排名。可先用 `serving-log` 转换 vLLM-Ascend 逐请求结构化导出。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成曲线覆盖最佳 goodput、全失败、零 goodput 和重复点。真实调度收益必须同负载、同资源、同 SLO 复测，不能用 offline forward 代替。

## 交付内容

交付原始请求、逐点配置与 arrival rate、完整曲线、最佳观测点、失败和质量、独立 A/B 与未测范围。
<!-- END ACCEPTANCE -->
