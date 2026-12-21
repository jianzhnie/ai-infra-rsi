---
name: reference-implementation
description: 用高精度标量运算生成小规模 RMSNorm 或注意力参考输出。
---

<!-- BEGIN LOCAL CONTRACT -->
# reference-implementation

## 职责边界

只生成指定输入的基准。数学定义先由 define-accelerator-reference 固定，误差判定交给 kernel-correctness。

## 输入条件

目标 revision 和 op、logits、values、keep。

## 执行步骤

将输入固定为可手工复核的小样本，确保参考与候选不共享实现错误。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration reference-implementation case.json > reference-implementation.json`。路径按当前工作目录解析。
3. RMSNorm 在末维先求平方均值再加 eps。attention 输入已缩放 logits，True 表示可见，减最大值后归一化。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

全遮蔽行需要单独约定。不要在高精度参考中调用候选融合算子。

## 交付内容

output，单行标量注意力或 RMSNorm 向量。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
