---
name: optimize-training-kernels
description: 选择训练更新中的热点内核并验证前反向替换路径。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-training-kernels

## 职责边界

先证明目标算子占用关键路径。若瓶颈在输入、同步或显存，先处理对应环节。

## 输入条件

模型调用栈、热点算子形状及频次、精度与布局、独立参考和完整更新基线。

## 执行步骤

按每步暴露耗时排序，先查现有算子是否真正命中优化路径。
<!-- END LOCAL CONTRACT -->

1. 覆盖常见形状、尾块、非连续输入和重计算路径。对照输入别名、累加精度和保存给反向的中间值。
2. 用独立参考检查前向及每个梯度，再在相同缓存和同步条件下做 kernel-microbenchmark。
3. 复查更新中布局转换、临时缓冲、重复量化和编译开销。局部收益消失时标出抵消收益的阶段。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

独立 reference、forward/backward 逐行与边界验证、精度和模型级对照。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

热点分布、命中证据、误差、算子计时及完整更新变化。
<!-- END ACCEPTANCE -->
