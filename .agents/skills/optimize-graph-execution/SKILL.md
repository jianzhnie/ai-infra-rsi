---
name: optimize-graph-execution
description: Optimize CUDA Graph, ACLGraph, or compiler replay using capture, fallback, output, memory, and shape evidence. Use for Host/dispatch bottlenecks; not for assuming graph support, ignoring capture costs, or claiming end-to-end speedup from replay alone.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：评估 CUDA Graph/ACLGraph/编译 replay；不忽略 capture/fallback/显存，不从局部 replay 外推端到端。
- **输入与前置条件**：实际后端版本、shape、eager/replay/capture、双方内存、fallback 和输出证据完整。
- **工作流程**：能力探针→生命周期/动态 shape→局部对比→数值/多 rank/恢复→完整 update/RL/Serving A/B。
- **验证**：合成覆盖 mismatch/unknown/fallback/capture；真实 CUDA/ACLGraph 与 I02 按版本验证。
- **交付证据**：逐 shape 时间、输出、显存、fallback、动态 shape/恢复和端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize graph execution

## 输入与前置条件

需要实际后端/版本、shape/dtype、动态 shape 分布、eager/replay/capture 时间、双方峰值内存、fallback 次数和输出证据。先确认 Host dispatch 位于关键路径，并按目标环境探测 graph 能力。

## 工作流程

1. 固定输入、权重、采样和输出契约，区分 eager warmup、capture 与稳态 replay。
2. 核对指针/缓冲区生命周期、stream 顺序、动态 shape、RNG 和 fallback；CUDA Graph 与 ACLGraph 不互相继承。
3. 用 `python3 -m autoresearch.performance graph-execution graph.json` 比较 replay speedup、capture、显存增量和 fallback；输出 false 或 replay 不慢于 eager 为 rejected，null 为 inconclusive。
4. capture 成本不摊入稳态 speedup，另按生产 capture 频率评估 amortization；shape 局部 accepted 不等于端到端接受。
5. 验证动态 shape、cache 隔离、多 rank collective 顺序、checkpoint/resume 和长时间稳定性。
6. 回到完整 update、RL iteration 或 matched Serving goodput A/B，记录内存和回退退化。

## 验证

合成记录覆盖输出不一致、未知输出、fallback、capture 和显存。真实 I02/ACLGraph、CUDA 多 rank 图重放按目标版本验证，未执行标 not_run。

## 交付证据

交付逐 shape eager/replay/capture、输出、显存、fallback、动态 shape/恢复测试和端到端结果。
