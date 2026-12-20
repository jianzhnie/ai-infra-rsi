---
name: backward-validation
description: 反向梯度验证。对一组已命名的 dX、dW 或路由梯度分别进行数值判定。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：对一组已命名的 dX、dW 或路由梯度分别进行数值判定。
- **输入与前置条件**：目标 revision 与expected、actual、atol、rtol。
- **工作流程**：按模板准备输入，运行 backward-validation，复查dX、dW、路由梯度。
- **验证**：漏梯度与零梯度不同。离散 Top-K 切换点不能直接用中心差分。
- **交付证据**：gradients，逐个梯度的误差与失败位置。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# 反向梯度验证

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration backward-validation case.json > backward-validation.json`。路径按当前工作目录解析。
3. 在相同输入和上游梯度下分别导出基线和候选梯度。固定随机掩码，检查重计算和累积前后的值。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。
