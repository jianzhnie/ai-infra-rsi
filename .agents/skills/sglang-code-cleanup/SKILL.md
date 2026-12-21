---
name: sglang-code-cleanup
description: 在 SGLang 中识别并清理冗余逻辑、死代码和迁移残留。
---

<!-- BEGIN LOCAL CONTRACT -->
# sglang-code-cleanup

## 职责边界

先排除动态注册、外部接口与兼容入口。只要求评审时交给 code-reviewer。

## 输入条件

限定目录或符号、比较基准、公开接口清单与实际注册表。

## 执行步骤

按[清理模式](references/code-cleanup-patterns.md)列出候选，逐个给出可证伪的删除理由。
<!-- END LOCAL CONTRACT -->

1. 同时搜索定义、字符串引用、配置键、插件入口、导入副作用和下游调用。仅有一个文本匹配不足以删除符号。
2. 对迁移中的新旧路径核对默认值、兼容期、目标后端和回退行为。不能证明等价时保留，标明需要的证据。涉及内核搬迁时，先查[内核归属](../sglang-kernel-organization/SKILL.md)。
3. 按同一行为边界做最小变更，比较导入、注册、分派和受影响 API 的结果。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

证明候选非动态注册或公共依赖，执行受影响行为回归。无法证明的删除保留并报告。

## 交付内容

按符号列出保留或删除理由、引用证据与回归范围。
<!-- END ACCEPTANCE -->
