---
name: ascend-profiling
description: Ascend 时间线分析。采集并检查固定或双热点交替路由 MoE 的 torch_npu.profiler Level1 时间线，或从归一化区间计算各 rank 的重叠及暴露时间。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：采集固定或双热点交替路由 MoE 的 torch_npu Level1 时间线，或从归一化区间计算逐 rank 重叠和暴露时间。
- **输入与前置条件**：区间分析提供 revision、ranks、unit。MoE 采集提供独立目录、hccl 配置、零持续时间与各节点设备。
- **工作流程**：按任务选取区间分析或单独采集。对齐步号，拆分屏障、两次通信、矩阵乘和主机等待。
- **验证**：通信未覆盖时间不等于关键路径损失。正式基准另跑，排除采集扰动。
- **交付证据**：交付逐 rank 的 overlap 和 exposed，或带配置摘要的原始 trace、分段分析和节点退出码。
<!-- END LOCAL CONTRACT -->

# Ascend 时间线分析

HCCL 前向按[逐 rank 采集流程](references/guide.md#固定路由-moe-采集)操作。已有归一化区间时使用下面的步骤。

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-profiling case.json > ascend-profiling.json`。路径按当前工作目录解析。
3. 从 msprof 或 torch_npu.profiler 提取同一步区间，统一单位、时间原点和 rank。先做区间并集再求交集。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [ascend-profiler-analysis](../ascend-profiler-analysis/SKILL.md)。
