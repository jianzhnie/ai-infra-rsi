---
name: triton-kernel-writing
description: 编写或修改 Triton 内核，检查索引、掩码、特化和精度。
---

<!-- BEGIN LOCAL CONTRACT -->
# triton-kernel-writing

## 职责边界

针对内核实现与数值契约。昇腾后端兼容性另用 triton-to-ascend 核对。

## 输入条件

张量形状、stride、别名与连续性、dtype、目标后端和参考实现。

## 执行步骤

为每个 program 定义输出所有权，列出尾块、空输入、非连续布局与归约范围。
<!-- END LOCAL CONTRACT -->

1. 按实际 stride 推导地址，核对大张量索引是否溢出。读写分别设置 mask，归约填充值取对应运算的单位元。
2. 控制 constexpr 维度和特化数量，区分首次编译与稳态。遇到多版本预热参考[JIT 预热](references/jit-kernel-warmup.md)。
3. 按[三方数值检查](references/kernel-numerics.md)比较独立参考、原实现和候选。覆盖边界尺寸、累加精度及反向，再做[算子微基准](../kernel-microbenchmark/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

验证边界索引、dtype、布局和特化变体，性能对照覆盖代表形状，缺设备时不宣称已验证。

## 交付内容

支持矩阵、启动网格、特化参数、误差与逐形状计时。
<!-- END ACCEPTANCE -->
