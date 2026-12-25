---
name: ascend-profiling
description: 采集 Ascend MoE 时间线或从标准化区间计算暴露时间。
---

<!-- BEGIN LOCAL CONTRACT -->
# ascend-profiling

## 职责边界

负责采集范围和时间区间质量。跨阶段归因转 ascend-profiler-analysis，正式计时关闭 profiler。

## 输入条件

区间分析提供 revision、ranks、unit。MoE 采集提供独立目录、hccl 配置、零持续时间与各节点设备。

## 执行步骤

按任务选取区间分析或单独采集。对齐步号，拆分屏障、两次通信、矩阵乘和主机等待。
<!-- END LOCAL CONTRACT -->

HCCL 前向按[逐 rank 采集流程](references/guide.md#固定路由-moe-采集)操作。采集结束后保存原始文件及[校验清单](../../../docs/validation.md#昇腾-moe-原始诊断)。已有归一化区间时使用下面的步骤。

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-profiling case.json > ascend-profiling.json`。路径按当前工作目录解析。
3. 从 msprof 或 torch_npu.profiler 提取同一步区间，统一单位、时间原点和 rank。先做区间并集再求交集。
4. 用[验收单](templates/acceptance.md)记录结果。

关联流程见 [ascend-profiler-analysis](../ascend-profiler-analysis/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

通信未覆盖时间不等于关键路径损失。正式基准另跑，排除采集扰动。

## 交付内容

交付逐 rank 的 overlap 和 exposed，或带配置摘要的原始 trace、分段分析和节点退出码。
<!-- END ACCEPTANCE -->
