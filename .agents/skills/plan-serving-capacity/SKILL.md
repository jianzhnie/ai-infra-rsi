---
name: plan-serving-capacity
description: 在已有负载曲线中按 SLO、成本和余量筛选部署规模。
---

<!-- BEGIN LOCAL CONTRACT -->
# plan-serving-capacity

## 职责边界

只对实测负载区间负责。没有可行点时报告缺口，不外推为可承诺容量。

## 输入条件

需要目标 goodput、固定 workload/SLO、每个实测配置的设备数、每设备小时成本、goodput 和输出 tokens/s。先用 `benchmark-serving` 和 `optimize-serving-scheduler` 获得完整曲线。

## 执行步骤

先过滤不达标的观测点，再比较成本和突发余量。
<!-- END LOCAL CONTRACT -->

1. 固定模型、资源类型、成本边界、到达模型和质量门禁，区分估计与实测。
2. 用 `python3 -m autoresearch.performance serving-capacity capacity.json` 计算小时成本、goodput/device 和 cost/1M output tokens。
3. 仅筛选满足目标 goodput 的实测点，选择最低小时成本；没有可行点时返回 no_measured_point_meets_target，不外推设备数。
4. 检查候选在高到达率、长尾、失败率、缓存冷热和质量上的稳定性，保留冗余与故障余量作为独立约束。
5. 对选定配置独立复测；未测负载和故障场景标 unknown，不把最佳观测点当 SLA 承诺。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖最低成本、无满足点和成本口径。真实容量需同资源账单边界和生产代表负载验证。

## 交付内容

交付目标、实测点、成本模型、可行性、选择结果、余量假设、独立复测和未测范围。
<!-- END ACCEPTANCE -->
