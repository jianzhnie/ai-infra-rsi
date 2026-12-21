---
name: optimize-communication-overlap
description: 在依赖允许时重排独立计算与通信以缩短暴露等待。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-communication-overlap

## 职责边界

先证明流、事件和缓冲区生命周期合法。若等待源于慢 rank，先定位上游偏斜。

## 输入条件

需要逐 rank collective 区间、依赖图、消息尺寸、并行 mesh、compute 区间和峰值内存。先用 `profile-collective-communication` 区分到达等待与实际通信。

## 执行步骤

计算暴露时间，核对依赖和互斥，使用目标框架机制，验证数值/内存/恢复后完整 A/B。
<!-- END LOCAL CONTRACT -->

1. 计算暴露通信：在关键路径上未被独立计算覆盖的部分，不以 collective 总时长作为可隐藏收益。
2. 检查数据依赖、stream/event、梯度版本、micro-batch 和框架互斥配置，确认候选工作确实独立。
3. 优先使用目标框架已有 overlap/prefetch/bucket 机制；NCCL 参数不能套用到 HCCL，CUDA graph 与 ACLGraph 分开探测。
4. 验证同步顺序、token/梯度守恒、forward/backward、峰值内存和 checkpoint/resume；防止 prefetch 延长内存生命周期导致 OOM。
5. 做完整 update 或 RL iteration A/B，记录暴露通信和计算退化。overlap 后总时间不变或退化时回滚。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

先运行小规模同步/数值压力，再验证慢 rank 和多节点。真实设备未运行时仅交付离线分析，不宣称通信已隐藏。

## 交付内容

交付原始 compute/communication 区间、依赖依据、暴露时间、候选配置、数值/内存/恢复结果和端到端 A/B。
<!-- END ACCEPTANCE -->
