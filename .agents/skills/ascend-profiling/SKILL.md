---
name: ascend-profiling
description: Ascend 时间线分析。从归一化时间区间计算各 rank 的计算、通信、重叠及暴露时间。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：从归一化时间区间计算各 rank 的计算、通信、重叠及暴露时间。
- **输入与前置条件**：目标 revision 与ranks、unit。
- **工作流程**：按模板准备输入，运行 ascend-profiling，复查原始时间线和瓶颈。
- **验证**：通信未覆盖时间不等于关键路径损失。正式基准另跑，排除采集扰动。
- **交付证据**：ranks，逐 rank 的 overlap 和 exposed。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# Ascend 时间线分析

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-profiling case.json > ascend-profiling.json`。路径按当前工作目录解析。
3. 从 msprof 或 torch_npu.profiler 提取同一步区间，统一单位、时间原点和 rank。先做区间并集再求交集。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [ascend-profiler-analysis](../ascend-profiler-analysis/SKILL.md)。
