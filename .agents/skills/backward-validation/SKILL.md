---
name: backward-validation
description: 分别检查输入、权重和路由梯度的数值偏差。
---

<!-- BEGIN LOCAL CONTRACT -->
# backward-validation

## 职责边界

逐个检查已命名的梯度。前向误差由 kernel-correctness 检查，训练更新还需核对优化器状态。

## 输入条件

目标 revision 和 expected、actual、atol、rtol。

## 执行步骤

将每个梯度和对应参考按名称配对，遗漏与超差分别记录。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration backward-validation case.json > backward-validation.json`。路径按当前工作目录解析。
3. 在相同输入和上游梯度下分别导出基线和候选梯度。固定随机掩码，检查重计算和累积前后的值。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

漏梯度与零梯度不同。离散 Top-K 切换点不能直接用中心差分。

## 交付内容

gradients，逐个梯度的误差与失败位置。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
