---
name: optimize-kernel-fusion
description: 按中间张量流量、启动次数及反向成本评估融合边界。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-kernel-fusion

## 职责边界

只合并语义等价且依赖可满足的区域。跨流重排另查 optimize-communication-overlap。

## 输入条件

需要真实 shape/dtype/layout、baseline/fused 延迟和理论内存流量、launch 数、独立 forward/backward reference。先由 trace 确认重复读写或 launch 位于关键路径。

## 执行步骤

将省去的中间读写与新增的寄存器、重算和布局成本同时计入。
<!-- END LOCAL CONTRACT -->

1. 固定数学语义、累加顺序、边界和容差，核对已有融合实现与目标后端能力。
2. 估计双方真实字节流量，区分读写消除、寄存器/片上压力与 launch 开销。
3. 用 `python3 -m autoresearch.performance kernel-fusion fusion.json` 比较 speedup、bytes saved、launches removed 和数值状态。
4. 建议输入 `{"mode":"inference","records":[…]}` 或将 mode 设为 `training`。前向或反向失败、训练跳过反向、候选耗时大于等于基线均为 rejected。必需验证 not_run 为 inconclusive。只有明确的推理模式可将 backward 标为 not_applicable，旧数组缺少模式时该状态为 inconclusive。
5. 验证尾块、stride、极端输入、dgrad/wgrad、梯度累积和实际执行路径，避免静默 eager fallback。
6. 通过 `optimize-kernel-end-to-end` 验证 layer/model/update/service；launch 减少但端到端不变时只记录局部现象。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖流量、launch、backward 失败和未运行。真实与目标后端按版本验证，未执行标 not_run。

## 交付内容

交付真实 workload、双方字节/launch/延迟、forward/backward、执行路径、端到端结果和退化。
<!-- END ACCEPTANCE -->
