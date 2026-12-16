---
name: optimize-kernel-fusion
description: Optimize operator fusion using real memory traffic, launch count, forward/backward numerics, and end-to-end validation. Use for elementwise/reduction/epilogue fusion; not for claiming speedup from fewer launches alone.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按真实流量、launch 和 forward/backward 优化融合；不只凭 launch 减少宣称收益。
- **输入与前置条件**：真实 workload、双方延迟/字节/launch、独立数值 reference 和关键路径证据。
- **工作流程**：语义与已有实现→流量分析→局部门禁→边界/backward/执行路径→端到端 A/B。
- **验证**：合成覆盖失败/not_run/退化；真实 K01 与后端按版本验证。
- **交付证据**：workload、字节/launch/延迟、forward/backward、执行路径和端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize kernel fusion

## 输入与前置条件

需要真实 shape/dtype/layout、baseline/fused 延迟和理论内存流量、launch 数、独立 forward/backward reference。先由 trace 确认重复读写或 launch 位于关键路径。

## 工作流程

1. 固定数学语义、累加顺序、边界和容差，核对已有融合实现与目标后端能力。
2. 估计双方真实字节流量，区分读写消除、寄存器/片上压力与 launch 开销。
3. 用 `python3 -m autoresearch.performance kernel-fusion fusion.json` 比较 speedup、bytes saved、launches removed 和数值状态。
4. forward/backward failed 或候选更慢为 rejected，必需验证 not_run 为 inconclusive；仅推理路径 backward 可显式 not_applicable。
5. 验证尾块、stride、极端输入、dgrad/wgrad、梯度累积和实际执行路径，避免静默 eager fallback。
6. 通过 `optimize-kernel-end-to-end` 验证 layer/model/update/service；launch 减少但端到端不变时只记录局部现象。

## 验证

合成覆盖流量、launch、backward 失败和未运行。真实 K01 与目标后端按版本验证，未执行标 not_run。

## 交付证据

交付真实 workload、双方字节/launch/延迟、forward/backward、执行路径、端到端结果和退化。
