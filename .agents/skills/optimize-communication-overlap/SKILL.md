---
name: optimize-communication-overlap
description: Reduce exposed NCCL or HCCL communication by overlapping legal independent work while preserving dependencies, numerics, and memory limits. Use after collective critical-path measurement; not for hiding rank arrival skew or assuming CUDA flags work on Ascend.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：将合法独立计算与 NCCL/HCCL 暴露通信重叠；不用于掩盖 rank 到达偏斜或照搬 CUDA 参数。
- **输入与前置条件**：逐 rank 区间、依赖、消息、mesh、compute 和峰值内存明确。
- **工作流程**：计算暴露时间，核对依赖和互斥，使用目标框架机制，验证数值/内存/恢复后完整 A/B。
- **验证**：小规模同步与数值压力、多 rank/节点和端到端验证；无设备只报告离线结论。
- **交付证据**：原始区间、依赖、暴露时间、配置、数值/内存/恢复和端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize communication overlap

## 输入与前置条件

需要逐 rank collective 区间、依赖图、消息尺寸、并行 mesh、compute 区间和峰值内存。先用 `profile-collective-communication` 区分到达等待与实际通信。

## 工作流程

1. 计算暴露通信：在关键路径上未被独立计算覆盖的部分，不以 collective 总时长作为可隐藏收益。
2. 检查数据依赖、stream/event、梯度版本、micro-batch 和框架互斥配置，确认候选工作确实独立。
3. 优先使用目标框架已有 overlap/prefetch/bucket 机制；NCCL 参数不能套用到 HCCL，CUDA graph 与 ACLGraph 分开探测。
4. 验证同步顺序、token/梯度守恒、forward/backward、峰值内存和 checkpoint/resume；防止 prefetch 延长内存生命周期导致 OOM。
5. 做完整 update 或 RL iteration A/B，记录暴露通信和计算退化。overlap 后总时间不变或退化时回滚。

## 验证

先运行小规模同步/数值压力，再验证慢 rank 和多节点。真实设备未运行时仅交付离线分析，不宣称通信已隐藏。

## 交付证据

交付原始 compute/communication 区间、依赖依据、暴露时间、候选配置、数值/内存/恢复结果和端到端 A/B。
