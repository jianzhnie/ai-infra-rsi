---
name: ascend-profiler-analysis
description: Analyze existing Ascend msprof, torch_npu, or msagent offline artifacts with explicit schema and capability checks. Use for phase, HCCL, rank, Host/Device, and memory attribution; not for live collection or assuming Ascend 910C support from another chip.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：只读分析已有 Ascend/msagent 产物；不用于在线采集，不将其他 Ascend 型号能力套用到 910C。
- **输入与前置条件**：芯片/软件/采集版本、原始 DB 或结构化产物、rank 映射与单位明确；未知 schema 标 blocked。
- **工作流程**：验证输入，优先复用已安装 msagent 只读输出，适配统一 findings，再按关键路径路由。
- **验证**：CI 只覆盖合成 findings 和区间；真实 DB、msprof 与 910C 能力逐项标 not_run 或实测状态。
- **交付证据**：产物索引、工具版本、适配命令、findings、缺失字段与未验证边界。
<!-- END LOCAL CONTRACT -->

# Ascend profiler analysis

## 适用范围

只读分析已采集的 Ascend DB、trace 或 msagent 结构化产物。当前仓库提供统一 findings 和集合通信区间辅助，不内置 msagent，也不宣称能直接解析所有 msprof/torch_npu schema。

## 输入与前置条件

- 芯片完整标识、逻辑 device/die、CANN、驱动/固件、torch/torch_npu 和采集命令。
- 原始只读产物、schema/工具版本、rank 映射、workload 与计时单位。
- 先阅读 [Ascend 910C 能力矩阵](../../../docs/backends.md#ascend-910c)；未探测功能保持 unknown。

## 工作流程

1. 先验证输入可读、版本和必需字段，损坏或未知 schema 标记 blocked，不把缺失事件当零耗时。
2. 优先使用已安装且版本匹配的 msagent 只读分析入口产生结构化结果；固定其 revision、许可和命令。本仓不自动下载或执行上游脚本。
3. 将观察转换为 version 1 findings：`phase`、`rank`、`shape`、`duration_us`、`critical_path`、`source_artifact`、`confidence`、`hypothesis`、`next_skill`。
4. 区分 Host 调度、Device 计算、HCCL 执行与 rank 到达等待；使用区间并集，不能直接相加重叠阶段。
5. 用 `diagnose-performance-bottleneck` 路由后续专项。profiler 开销不进入正式 benchmark。

## 验证

无 NPU 的 CI 只验证合成 findings 和区间算法。真实 DB adapter、msprof 采集和 910C 结果必须分别记录 `supported_and_tested`、`declared_not_tested` 或 `not_run`，不得由合成测试推定。

## 交付证据

交付原始产物索引、工具版本、适配命令、findings、缺失字段及未验证项。禁止把 910B/950 的峰值、dtype 或 graph 能力套用到 910C。
