---
name: profile-whole-update
description: 对齐各 rank 的完整训练更新并识别慢步所在阶段。
---

<!-- BEGIN LOCAL CONTRACT -->
# profile-whole-update

## 职责边界

全局步时取同一步最慢 rank。分阶段最大值不能直接相加，利用率核算转 compute-model-mfu。

## 输入条件

更新边界、梯度累积次数、全 rank 逐步记录、预热规则及预先固定的测量窗口。

## 执行步骤

逐步包含所有微批的前反向、梯度同步、优化器更新及必需的状态迁移。
<!-- END LOCAL CONTRACT -->

1. 每步取各 rank 完整时长的最大值，再对窗口统计。保留最慢 rank 的变化，分别报告编译、启动、保存和导出。
2. 在同一慢步、同一 rank 上对齐输入、计算、通信与优化器区间。检查未归属墙钟时间，避免重叠区间重复计费。按 `coverage.aligned_steps` 复核同一标记下的最慢 rank 和并列情况。缺 rank、重复文件、解析失败或缺 world_size 时全局列表为空。`outside_window_us` 只统计全部标记窗口外的 GPU 活动并集。使用逐 rank 报告时先核对 `primary.window.source`。缺少 ProfilerStep 时工具会使用 GPU 活动跨度，不能据此推断包含主机等待的完整更新时长。
3. 用关闭 profiler 的独立窗口复核。已有详细训练日志可用 hp-progress 对照回调耗时，不能从单份汇总恢复逐 rank 样本。

固定基线、数据/模型版本、工作负载、精度、设备与预算，通过目标项目入口运行实验，按同一协议重复对比候选。任务输入与证据使用 [训练优化模板](../../../docs/templates/training-optimization-task.md) 和 [验证报告](../../../docs/validation.md)。

按需阅读 [吞吐测量](references/throughput-measurement.md)、[实验记录](references/experiment-records.md)、[拓扑](references/topology.md) 与 [术语](references/glossary.md)。已有 trace 可从本仓根目录运行 python3 -m autoresearch.profile_analyzer；依赖和边界见 [工具说明](../../../autoresearch/README.md)。这套参考不提供任务运行器、集群调度或自动晋级。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

完整计时边界、墙钟、同 rank/step 对照、独立运行与噪声。阶段最大值不可相加。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

窗口定义、每步最大值与慢 rank、阶段时间线和无法解释的差额。
<!-- END ACCEPTANCE -->
