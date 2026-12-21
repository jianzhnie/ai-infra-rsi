---
name: sglang-kernel-organization
description: 为 SGLang 内核选择实现目录、命名空间和注册方式。
---

<!-- BEGIN LOCAL CONTRACT -->
# sglang-kernel-organization

## 职责边界

解决代码归属与分派问题。算法开发和速度验证交给对应算子技能。

## 输入条件

目标 SGLang 版本、内核调用者、支持设备、构建与注册位置。

## 执行步骤

从公共调用点向下追踪默认实现、后端选择和不支持时的回退路径。
<!-- END LOCAL CONTRACT -->

1. 区分模型专用算子、共享运行时算子和外部库封装，先核对目标版本的 `python/sglang/kernels/README.md` 和 `test/README.md`。使用 `sglang.kernels.ops.<group>` 的版本按计算语义归类，含跨 rank 集合通信或对端内存访问的融合算子先查 communication 组。独立的 `sgl_kernel` wheel 另查其打包和 API 测试。
2. 复用唯一的分派入口，分别处理设备能力、形状、dtype 与可选依赖。核对导入副作用和重复注册。
3. 验证目标路径实际命中，缺少可选扩展时仍能走约定回退。清除副本前对照[兼容性清单](../sglang-code-cleanup/references/code-cleanup-patterns.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

核对目标 SGLang namespace、registry、调用/打包引用与受影响数值测试，其他框架不复制其路径。

## 交付内容

调用与注册关系、实现归属、分派矩阵和回退测试。
<!-- END ACCEPTANCE -->
