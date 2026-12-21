---
name: verify-training-semantics
description: 核对训练改动前后的样本、损失归一化、梯度与参数更新。
---

<!-- BEGIN LOCAL CONTRACT -->
# verify-training-semantics

## 职责边界

覆盖同一更新的数学语义。跨检查点连续性另用 validate-training-lifecycle 检查。

## 输入条件

相同的起始权重、样本、随机数、并行布局、精度、损失定义和一次更新前后的状态。

## 执行步骤

先对齐样本所有权及有效 token 分母，再沿前向、反向和优化器定位首个不一致。
<!-- END LOCAL CONTRACT -->

1. 检查 padding、因果位置、忽略标签、梯度累积和各通信组的归约系数，避免按 rank 平均替代按有效 token 加权。
2. 比较相同位置 logits、未归约损失、关键参数梯度及裁剪前后范数。为不同精度预先固定容差。
3. 对比同一步的参数增量和优化器状态。若平均 loss 接近但梯度方向不同，保留失败样本并向前追溯。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

固定数据/工作量/loss/优化器/精度/参数与计时边界，按目标契约验证。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

样本标识、归一化公式、首处分歧与更新等价性结论。
<!-- END ACCEPTANCE -->
