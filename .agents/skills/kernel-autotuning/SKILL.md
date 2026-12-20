---
name: kernel-autotuning
description: Kernel 有界调优。从实际采样中筛选正确且未超显存的配置，以中位时延排序。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：从实际采样中筛选正确且未超显存的配置，以中位时延排序。
- **输入与前置条件**：目标 revision 与budget、max_bytes、candidates。
- **工作流程**：按模板准备输入，运行 kernel-autotuning，复查候选、预算、淘汰原因。
- **验证**：不要把候选自报的单次最快值当作收益。最优配置必须在独立重复实验和端到端负载复测。
- **交付证据**：ranking、rejected，时延单位 ms，每项至少三次。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# Kernel 有界调优

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration kernel-autotuning case.json > kernel-autotuning.json`。路径按当前工作目录解析。
3. 固定形状与输入，枚举 tile、核数、缓冲份数。每轮只改一项，先验精度再预热采样，按预算停止。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [ascend-kernel-optimization](../ascend-kernel-optimization/SKILL.md)。
