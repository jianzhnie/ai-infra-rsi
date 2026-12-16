---
name: plan-serving-capacity
description: Plan serving devices, concurrency, and cost from measured SLO-goodput configurations. Use for capacity selection under an explicit target and cost model; not for extrapolating unmeasured throughput or treating estimates as measurements.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按实测 SLO goodput 与成本选择 Serving 配置；不外推未测吞吐或把估计当实测。
- **输入与前置条件**：目标 goodput、固定负载/SLO、实测设备/成本/goodput/output 吞吐和计费边界明确。
- **工作流程**：实测曲线→成本与可行性→最低成本点→余量/故障约束→独立复测。
- **验证**：合成最低成本与无满足点；真实容量按生产代表负载和成本验证。
- **交付证据**：目标、实测点、成本模型、选择、余量假设、复测和未测范围。
<!-- END LOCAL CONTRACT -->

# Plan serving capacity

## 输入与前置条件

需要目标 goodput、固定 workload/SLO、每个实测配置的设备数、每设备小时成本、goodput 和输出 tokens/s。先用 `benchmark-serving` 和 `optimize-serving-scheduler` 获得完整曲线。

## 工作流程

1. 固定模型、资源类型、成本边界、到达模型和质量门禁，区分估计与实测。
2. 用 `python3 -m autoresearch.performance serving-capacity capacity.json` 计算小时成本、goodput/device 和 cost/1M output tokens。
3. 仅筛选满足目标 goodput 的实测点，选择最低小时成本；没有可行点时返回 no_measured_point_meets_target，不外推设备数。
4. 检查候选在高到达率、长尾、失败率、缓存冷热和质量上的稳定性，保留冗余与故障余量作为独立约束。
5. 对选定配置独立复测；未测负载和故障场景标 unknown，不把最佳观测点当 SLA 承诺。

## 验证

合成覆盖最低成本、无满足点和成本口径。真实容量需同资源账单边界和生产代表负载验证。

## 交付证据

交付目标、实测点、成本模型、可行性、选择结果、余量假设、独立复测和未测范围。
