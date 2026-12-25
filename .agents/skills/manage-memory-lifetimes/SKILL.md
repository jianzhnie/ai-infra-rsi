---
name: manage-memory-lifetimes
description: 按分配和释放时点诊断训练、初始化或恢复阶段的显存峰值。
---

<!-- BEGIN LOCAL CONTRACT -->
# manage-memory-lifetimes

## 职责边界

先判定峰值由哪类对象造成。仅在激活主导时评估 recompute-policy，持久状态分片归 choose-parallel-layout。

## 输入条件

最坏 rank 的分阶段内存曲线、分配事件、模型状态分片和恢复流程。

## 执行步骤

按初始化、首步、稳态、保存及恢复分别找峰值，记录峰值前后存活的张量。
<!-- END LOCAL CONTRACT -->

1. 同时看 allocated、reserved 与设备占用，确认临时聚合、缓存和通信工作区是否计入。分配失败点未必是持有者。
2. 检查 Python 引用、异步流的最后一次使用和延后释放。只在最后一个消费者完成后缩短生命周期。
3. 对照冷启动、长窗口与恢复后的相同阶段，检查内存是否随步数增长，记录节省带来的同步或重计算成本。

用 `python3 -m autoresearch.profile_analyzer memory 0 --step 5 --profile-dir traces --bins 40 --json` 检查目标 rank 和步号。按[离线工具口径](../../../docs/validation.md#本仓离线工具)区分窗口峰值和整份 trace 峰值。空桶、其他设备的事件和未被分配器跟踪的内存都不能用来证明显存余量。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

逐 rank/时点 allocated/reserved/free、allocator 外内存、第二步与恢复压力。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

最大占用 rank、对象生存区间、峰值变化和复现条件。
<!-- END ACCEPTANCE -->
