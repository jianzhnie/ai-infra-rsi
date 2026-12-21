---
name: optimize-pipeline-schedule
description: 区分流水线填排空、微批调度和阶段负载不均。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-pipeline-schedule

## 职责边界

理想下界只用于校验记录。真实空泡需逐段时间线，不能改变梯度版本来消除等待。

## 输入条件

需要固定 GBS/MBS/grad accumulation、PP mesh、micro-batch 数、逐 stage 完整 update 时间、实测 update 和调度类型。先由 `profile-whole-update` 确认 PP 是关键路径。

## 执行步骤

用阶段下界筛查异常，再沿时间线定位空闲区间。
<!-- END LOCAL CONTRACT -->

1. 固定全局 batch、数据顺序、梯度版本和数值契约，核对每次 update 的 micro-batch 数。
2. 用 `python3 -m autoresearch.performance pipeline-schedule pipeline.json` 计算 `max(stage) × micro_batches` 下界、未分解开销和 stage max/mean；实测低于下界说明记录不一致。
3. 下界不是精确 bubble，fill/drain、通信、stage imbalance 和其他等待需逐 rank 区间继续归因。
4. 按框架支持调整 micro-batch、交错调度或 stage 划分；小 micro-batch 数只是风险提示，不能代替实测。
5. 验证梯度累积、loss/grad、optimizer 顺序、通信和 checkpoint/resume，再比较完整 update 和峰值内存。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖下界、stage 偏斜和非法记录。真实调度收益必须同 GBS、同语义、同资源 A/B，不用局部 stage 最大值相加。

## 交付内容

交付逐 stage/micro-batch 记录、下界与未分解开销、调度配置、数值/恢复、内存和完整 update A/B。
<!-- END ACCEPTANCE -->
