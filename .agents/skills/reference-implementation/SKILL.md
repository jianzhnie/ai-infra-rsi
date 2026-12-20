---
name: reference-implementation
description: 独立数学参考。用标准库高精度标量运算生成小规模 RMSNorm 或注意力参考。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：用标准库高精度标量运算生成小规模 RMSNorm 或注意力参考。
- **输入与前置条件**：目标 revision 与op、logits、values、keep。
- **工作流程**：按模板准备输入，运行 reference-implementation，复查独立输入输出、哈希。
- **验证**：全遮蔽行需要单独约定。不要在高精度参考中调用候选融合算子。
- **交付证据**：output，单行标量注意力或 RMSNorm 向量。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# 独立数学参考

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration reference-implementation case.json > reference-implementation.json`。路径按当前工作目录解析。
3. RMSNorm 在末维先求平方均值再加 eps。attention 输入已缩放 logits，True 表示可见，减最大值后归一化。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。
