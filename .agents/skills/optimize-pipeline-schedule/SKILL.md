---
name: optimize-pipeline-schedule
description: Optimize pipeline micro-batch count, fill/drain, and stage balance using measured update and critical-path bounds. Use for PP bottlenecks; not for treating simple bubble formulas as exact or changing gradient semantics.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：分析 PP micro-batch/fill-drain/stage 偏斜；不把简化公式当精确 bubble 或改变梯度语义。
- **输入与前置条件**：固定 GBS/MBS/GA、PP mesh、micro-batch、逐 stage 与完整 update，PP 位于关键路径。
- **工作流程**：下界与偏斜→逐 rank 归因→调度候选→梯度/通信/恢复→完整 update A/B。
- **验证**：合成下界和非法记录；真实结果同 GBS 同语义同资源验证。
- **交付证据**：stage/micro-batch 记录、下界、未分解开销、配置、数值/恢复、内存和 A/B。
<!-- END LOCAL CONTRACT -->

# Optimize pipeline schedule

## 输入与前置条件

需要固定 GBS/MBS/grad accumulation、PP mesh、micro-batch 数、逐 stage 完整 update 时间、实测 update 和调度类型。先由 `profile-whole-update` 确认 PP 是关键路径。

## 工作流程

1. 固定全局 batch、数据顺序、梯度版本和数值契约，核对每次 update 的 micro-batch 数。
2. 用 `python3 -m autoresearch.performance pipeline-schedule pipeline.json` 计算 `max(stage) × micro_batches` 下界、未分解开销和 stage max/mean；实测低于下界说明记录不一致。
3. 下界不是精确 bubble，fill/drain、通信、stage imbalance 和其他等待需逐 rank 区间继续归因。
4. 按框架支持调整 micro-batch、交错调度或 stage 划分；小 micro-batch 数只是风险提示，不能代替实测。
5. 验证梯度累积、loss/grad、optimizer 顺序、通信和 checkpoint/resume，再比较完整 update 和峰值内存。

## 验证

合成覆盖下界、stage 偏斜和非法记录。真实调度收益必须同 GBS、同语义、同资源 A/B，不用局部 stage 最大值相加。

## 交付证据

交付逐 stage/micro-batch 记录、下界与未分解开销、调度配置、数值/恢复、内存和完整 update A/B。
