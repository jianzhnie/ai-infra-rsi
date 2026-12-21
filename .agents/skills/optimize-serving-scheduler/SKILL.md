---
name: optimize-serving-scheduler
description: Optimize batching, chunked prefill, preemption, and admission using measured arrival-rate curves and SLO goodput. Use after fixed serving benchmarks; not for selecting a single lucky concurrency point or fitting unmeasured capacity.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：用多到达率实测曲线优化 batching/chunked prefill/preemption/admission；不选择单点或拟合未测容量。
- **输入与前置条件**：固定负载/SLO/资源，至少两个到达率点的原始请求和汇总，确认调度位于关键路径。
- **工作流程**：逐点测量→曲线比较→单变量调度候选→全曲线质量/失败检查→最佳观测点独立 A/B。用 serving-sweep 排除任一负载点越界的配置。
- **验证**：合成覆盖全失败和零 goodput；真实结果同负载同资源复测，未测容量标 unknown。
- **交付证据**：原始请求、配置、完整曲线、最佳观测点、失败/质量、独立 A/B 和未测范围。
<!-- END LOCAL CONTRACT -->

# Optimize serving scheduler

## 输入与前置条件

需要固定模型、请求分布、采样、缓存、资源和 SLO，以及至少两个到达率点的原始请求汇总。先用 `benchmark-serving` 和 `diagnose-serving-bottleneck` 确认排队、prefill/decode 或 preemption 是关键路径。

## 工作流程

1. 固定候选 scheduler 配置和 SLO，逐点保存 `python3 -m autoresearch.performance serving` 输出和实际 arrival rate。
2. 用 `python3 -m autoresearch.performance serving-curve curve.json` 比较 goodput、goodput/arrival、失败率、输出吞吐和 p99；输出仅为最佳观测点，不是容量估计。
3. 分别评估 continuous batching、chunked prefill、max batch/token、preemption 和 admission；不同框架参数按安装版本核实。
4. 全曲线检查高到达率退化、长尾、失败/超时和质量，不只选择低负载或最佳点。
5. 对最佳观测点做独立重复和 Benchmark v2 A/B；未测到达率标 unknown，不插值宣称容量。

跨配置对比时，按[固定请求回放](references/sweep.md)核对全曲线门槛与目标点排名。可先用 `serving-log` 转换 vLLM-Ascend 逐请求结构化导出。

## 验证

合成曲线覆盖最佳 goodput、全失败、零 goodput 和重复点。真实调度收益必须同负载、同资源、同 SLO 复测，不能用 offline forward 代替。

## 交付证据

交付原始请求、逐点配置与 arrival rate、完整曲线、最佳观测点、失败和质量、独立 A/B 与未测范围。
