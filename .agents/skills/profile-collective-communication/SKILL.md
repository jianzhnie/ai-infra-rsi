---
name: profile-collective-communication
description: Profile collective message sizes, per-rank arrival skew, occupied intervals, and effective bandwidth on NCCL or HCCL. Use for exposed communication or slow ranks; not for treating every long collective as a slow interconnect.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：分析 NCCL/HCCL 消息、逐 rank 到达偏差、区间与有效带宽；不把所有长 collective 归因于链路。
- **输入与前置条件**：同一 collective 实例完整逐 rank 时间、消息尺寸、进程组、拓扑和可比时钟。
- **工作流程**：计算 arrival skew、区间并集和共同覆盖，区分等待、通信和重叠后再路由优化。
- **验证**：合成区间覆盖重叠/空隙/慢 rank/缺失字段；真实 NCCL/HCCL 采集单独报告。
- **交付证据**：逐 rank 区间、消息尺寸、skew、union/overlap、带宽口径、慢 rank 与 findings。
<!-- END LOCAL CONTRACT -->

# Profile collective communication

## 输入与前置条件

需要同一 collective 实例的逐 rank 开始/结束时间、消息尺寸、dtype、进程组、拓扑和原始产物。缺 rank 或时钟不可比时标 unknown，不用零时长补齐。

## 工作流程

1. 按 collective 类型、消息尺寸、进程组和调用实例分组，核对 NCCL/HCCL 与 dense/EP mesh。
2. 计算 `arrival_skew = max(start)-min(start)`、事件区间并集和全 rank 共同覆盖区间；分散区间之间的空隙不能计入 occupied union。
3. 区分到达等待、实际通信和计算重叠。长 all-reduce/alltoall 可能由慢 rank、负载不均或依赖造成。
4. 有效带宽注明算法带宽或总线带宽口径、消息字节、时间和拓扑； NIC/NVLink 标称速率不能直接当实测带宽。
5. 只有暴露通信位于关键路径时才路由 overlap、并行布局或 MoE；优化前固定同步顺序、数值和峰值内存门禁。

## 验证

可调用 `autoresearch.performance.findings.analyze_collective_intervals` 处理同一实例的完整事件。覆盖区间重叠、分离空隙、rank 到达偏差、重复/缺失字段；真实 NCCL/HCCL 采集另行记录。

## 交付证据

交付逐 rank 原始区间、消息尺寸、arrival skew、union/overlap、慢 rank、有效带宽口径和 findings。不能从 collective 总时长直接推出通信优化收益。
