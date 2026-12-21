---
name: kernel-correctness
description: 按绝对和相对容差检查算子前向结果并定位首个偏差。
---

<!-- BEGIN LOCAL CONTRACT -->
# kernel-correctness

## 职责边界

检查给定输出与独立参考。反向按命名梯度交给 backward-validation。

## 输入条件

目标 revision 和 expected、actual、atol、rtol。

## 执行步骤

分开检查参考有效性、形状、特殊值与有限元素误差。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration kernel-correctness case.json > kernel-correctness.json`。路径按当前工作目录解析。
3. 先核对 shape、布局、dtype、空输入和特殊值语义，再以相同顺序展开。固定独立参考与 atol、rtol。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

余弦相似度可能掩盖缩放错误。离散索引使用精确比较，不转浮点。

## 交付内容

max_abs、violations、first，下标从 0 起。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
