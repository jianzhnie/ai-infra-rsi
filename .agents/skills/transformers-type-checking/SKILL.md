---
name: transformers-type-checking
description: 在 Transformers 仓库定位并修复类型检查错误。
---

<!-- BEGIN LOCAL CONTRACT -->
# transformers-type-checking

## 职责边界

按目标版本的检查器与忽略规则收敛问题。不能通过扩大忽略范围掩盖运行时接口错误。

## 输入条件

目标 Transformers 版本、失败文件、类型检查器版本及 CI 诊断。

## 执行步骤

从首个失败的模块复现，确认生成文件、可选依赖与当前类型配置。
<!-- END LOCAL CONTRACT -->

1. 先检查目标项目的 make typing 入口。支持 ty 时可用 `ty check --respect-ignore-files --exclude '**/*_pb*' <target>` 缩小范围。
2. 沿调用者核对可空值、返回联合类型、泛型和重载实现。优先显式收窄真实值域，生成代码应改源模板。
3. 重新检查模块及全局入口，涉及运行分支时补行为测试。无法安装的可选依赖单列。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

运行目标 Transformers 的类型检查和受影响测试，报告残余类型错误。不套用到其他类型工具。

## 交付内容

诊断编号、修改的类型契约、局部和全局检查结果。
<!-- END ACCEPTANCE -->
