---
name: profile-collective-communication
description: 分解集合通信中的到达偏斜、排队、设备执行与暴露时间。
---

<!-- BEGIN LOCAL CONTRACT -->
# profile-collective-communication

## 职责边界

要求同一步和同一通信组可关联。不能用主机 API 耗时直接代表链路传输。

## 输入条件

需要同一 collective 实例的逐 rank 开始/结束时间、消息尺寸、dtype、进程组、拓扑和原始产物。缺 rank 或时钟不可比时标 unknown，不用零时长补齐。

## 执行步骤

计算 arrival skew、区间并集和共同覆盖，区分等待、通信和重叠后再路由优化。
<!-- END LOCAL CONTRACT -->

1. 按 collective 类型、消息尺寸、进程组和调用实例分组，核对 NCCL/HCCL 与 dense/EP mesh。
2. 计算 `arrival_skew = max(start)-min(start)`、事件区间并集和全 rank 共同覆盖区间；分散区间之间的空隙不能计入 occupied union。
3. 区分到达等待、实际通信和计算重叠。长 all-reduce/alltoall 可能由慢 rank、负载不均或依赖造成。
4. 有效带宽注明算法带宽或总线带宽口径、消息字节、时间和拓扑； NIC/NVLink 标称速率不能直接当实测带宽。复核 `comm_bw` 的 `clipped_kernels`。跨步截断的通信只计入窗内占用，不能用完整消息字节除以截断时间。
5. 只有暴露通信位于关键路径时才路由 overlap、并行布局或 MoE；优化前固定同步顺序、数值和峰值内存门禁。

使用 [PyTorch trace 分析](../llm-torch-profiler-analysis/SKILL.md)时，先核实全局 rank 连续按节点分配，再指定 `--gpus-per-node`。按[分解口径](../../../docs/validation.md#本仓离线工具)检查 `unestimated_kernel_us` 和未知拓扑。PP 暴露时间包含传输和其他延迟，剩余时间需要对端事件证实。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

可调用 `autoresearch.performance.findings.analyze_collective_intervals` 处理同一实例的完整事件。覆盖区间重叠、分离空隙、rank 到达偏差、重复/缺失字段。真实 NCCL/HCCL 采集另行记录。

## 交付内容

交付逐 rank 原始区间、消息尺寸、arrival skew、union/overlap、慢 rank、有效带宽口径和 findings。不能从 collective 总时长直接推出通信优化收益。
<!-- END ACCEPTANCE -->
