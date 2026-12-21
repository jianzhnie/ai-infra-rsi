---
name: validate-training-lifecycle
description: 验证训练初始化、保存、恢复、继续更新和导出行为。
---

<!-- BEGIN LOCAL CONTRACT -->
# validate-training-lifecycle

## 职责边界

覆盖跨阶段状态连续性。单次更新的数学等价性归 verify-training-semantics。

## 输入条件

保存点、分片布局、数据游标、精度、优化器与调度器状态，以及可对照的连续训练片段。

## 执行步骤

比较连续执行与保存后重启的两条路径，固定恢复前的状态和下一批输入。
<!-- END LOCAL CONTRACT -->

1. 记录恢复前最后一次成功更新。检查分片齐全、步号、随机数、梯度缩放器和数据状态，避免重复消费边界样本。
2. 对齐恢复后的首次更新，检查参数、优化器槽位、学习率、loss 与梯度。需要改变并行规模时另测重分片。
3. 按交付范围检查导出后能否重新加载及执行参考输入。恢复和导出各自判定，不用一个状态覆盖另一个。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

连续与新进程恢复轨迹、状态/RNG、内存峰值。支持导出时 reload/forward。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

分阶段结果、检查点标识、首个偏差及恢复或回滚方法。
<!-- END ACCEPTANCE -->
