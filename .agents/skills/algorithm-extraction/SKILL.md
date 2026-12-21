---
name: algorithm-extraction
description: 从指定 Python 函数提取签名、调用、返回表达式和源码摘要。
---

<!-- BEGIN LOCAL CONTRACT -->
# algorithm-extraction

## 职责边界

只描述源码中能静态确定的算法。运行时派发需沿实际调用栈确认，数学基准交给 define-accelerator-reference。

## 输入条件

目标 revision 和 path、function。

## 执行步骤

先定位唯一的函数定义，保留静态提取结果与人工补充语义的区别。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration algorithm-extraction case.json > algorithm-extraction.json`。路径按当前工作目录解析。
3. 对照调用点补齐维度、广播、mask、舍入和梯度定义。把重排与数学公式分开。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [define-accelerator-reference](../define-accelerator-reference/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

静态 AST 无法解析运行时派发。遇到同名函数先缩小源码范围。

## 交付内容

signature、calls、returns、sha256。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
