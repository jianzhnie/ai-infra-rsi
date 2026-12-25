---
name: ascend-profiler-analysis
description: 离线分析已有 msprof、torch_npu 或 msagent 产物中的慢步与资源占用。
---

<!-- BEGIN LOCAL CONTRACT -->
# ascend-profiler-analysis

## 职责边界

只解释已有数据。缺少时间线时说明需补的事件和 rank，采集过程归 ascend-profiling。

## 输入条件

- 芯片完整标识、逻辑 device/die、CANN、驱动/固件、torch/torch_npu 和采集命令。
- 原始只读产物、schema/工具版本、rank 映射、workload 与计时单位。
- 先阅读 [Ascend 910C 能力矩阵](../../../docs/backends.md#ascend-910c)。未探测功能保持 unknown。

## 执行步骤

验证输入，优先复用已安装 msagent 只读输出，适配统一 findings，再按关键路径路由。
<!-- END LOCAL CONTRACT -->

只读分析已采集的 Ascend DB、trace 或 msagent 结构化产物。当前仓库提供统一 findings 和集合通信区间辅助，不内置 msagent，也不宣称能直接解析所有 msprof/torch_npu schema。

1. 先验证输入可读、版本和必需字段，损坏或未知 schema 标记 blocked，不把缺失事件当零耗时。
2. 优先使用已安装且版本匹配的 msagent 只读分析入口产生结构化结果；固定其 revision、许可和命令。本仓不自动下载或执行上游脚本。
3. 将观察转换为 version 1 findings：`phase`、`rank`、`shape`、`duration_us`、`critical_path`、`source_artifact`、`confidence`、`hypothesis`、`next_skill`。
4. 区分 Host 调度、Device 计算、HCCL 执行与 rank 到达等待；使用区间并集，不能直接相加重叠阶段。
5. 用 `diagnose-performance-bottleneck` 路由后续专项。profiler 开销不进入正式 benchmark。

### 固定路由慢步

先确认输入来自[固定路由 MoE 采集](../ascend-profiling/references/guide.md#固定路由-moe-采集)。离线运行 `python3 -m autoresearch.ascend_moe_profile analyze case.json trace-dir`。需要绑定正式对照时，按[昇腾 MoE 原始诊断](../../../docs/validation.md#昇腾-moe-原始诊断)从原文件生成 manifest，运行 `profile_analyzer diagnose`，再核对输出的 `manifest_sha256`。按[对照规则](../../../docs/validation.md#从原始-trace-复核瓶颈)检查各 rank 的 `events_sha256` 和采集批次 `capture_id`。旧记录缺批次时单独核实采集来源。仅支持已核对的 torch_npu 2.14 Level1 事件名和微秒单位。按步号对齐，保留同一步全部 rank。当算子与 moe_step 同时开始时，先建立步骤窗口，再归入算子。仍需检查事件完整性和设备执行顺序。使用各 rank 本地的时间差，避免直接相减跨机时间戳。

| 观察 | 同步复核 | 可能的解释 |
| --- | --- | --- |
| 某 rank 的 dispatch_us 很长 | 找同一步 barrier_to_step_us 或 before_dispatch_us 大、dispatch_us 短的 rank | 其他参与者晚到，已到达的设备在通信内等待 |
| return_us 很长 | 看其他 rank 的 between_us、matmul_us 和 max_host_alltoall_us | 若矩阵乘短而主机调用长，检查第二次下发的延迟 |
| host_after_add_us 很长 | 看末次 Add 结束、end_sync 及运行时同步 API 的起止点 | 设备计算完成后主机仍未返回，需继续检查运行时或主机调度 |
| combine_us 很长 | 查回传结束至最终 Add 之间的主机调用和设备空隙 | 分离合并阶段与回传等待，避免重复计时 |

`span_us` 是步标记持续时间。按顺序相加 before_dispatch、dispatch、between、return、combine 和 host_after_add 可还原该时间。barrier_to_step 在标记之外，matmul 包含在 between 中，sync 和主机调用可与设备区间重叠。图回放没有逐次 c10d 调用时 max_host_alltoall_us 为 null。

双机 16 rank 的一次实测中，步 165 的 rank 12 在设备屏障结束后 5.734 ms 才开始前向，自身分发只花 15.68 µs。rank 9 的屏障后间隔仅 84.74 µs，分发却耗时 5.825 ms。步 189 的 rank 14 先后两次通信间隔为 5.561 ms，矩阵乘只占 4.2 µs，主机侧最长 AllToAll 调用为 5.286 ms。同一步 rank 1 的回传耗时 5.572 ms。这些现象支持晚到和下发间隙引起集体等待。单凭这些事件无法确定是操作系统抢占、驱动还是网络造成全部抖动。

在同一对节点各采 300 步，图回放将两次通信之间的最大间隔从 5,561 µs 缩短至约 10 µs，回传最长从 5,572 µs 降至约 29 µs。图回放的分发和最终 Add 后间隔仍分别出现过 13.13 和 14.96 ms。用[无采集对照](../compare-performance-runs/references/guide.md#如何判断尾延迟改善)判定收益。

### 同步长尾拆分

按同一步找出 barrier_to_step_us 与 before_dispatch_us 之和最大的参与者，核对其短分发和其他 rank 的长分发。一次动态路由采集中，步 70 的 rank 5 在首次通信前耗时 9.252 ms，其中 aten::fill_ 为 8.901 ms，自身分发仅 40.64 µs。rank 10 的分发为 9.168 ms。另一轮步 161 的 rank 14 在屏障后耗时 16.519 ms，分发仅 38.12 µs。需要分别核对主机提交和屏障返回。

把最后一个 Add 后的主机间隔分成四段。before_sync_us 为进入 end_sync 前的部分，runtime_after_add_us 为 end_sync 内运行时同步 API 与 Add 后区间相交的并集，sync_outside_runtime_us 为同步标记内剩余部分，after_sync_us 为退出标记后的部分。缺少 API 时两个涉及 API 的字段均为 null。重叠区间只计一次。

先看 `diagnosis.phases` 里分发、回传、末次 Add 后间隔的 `peak_step`，用 `ranks[].steps[]` 核对同一步的其他参与者。`pre_dispatch_us` 包含屏障结束至步标记的间隔。`complete_steps` 少于总步数的阶段不输出 P99 或最大值。检查跨标记的 API，区间先与 end_sync 和 Add 后部分求交，再求并集。

同一步的最慢分发和最大屏障后间隔可能来自不同 rank。分别对每个阶段按步取 rank 最大值，再算阶段 P99。不可将这些最大值相加，也不能将不同轮次的相同步号当作同一事件。参见[同步拆分与逐阶段复盘](../../../docs/hccl-dynamic-routing.md#剩余瓶颈)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

无 NPU 的 CI 覆盖合成 findings、区间算法和裁剪后的 Level1 事件。真实 DB adapter、msprof 采集和 910C 结果必须分别记录 `supported_and_tested`、`declared_not_tested` 或 `not_run`，不得由合成测试推定。

## 交付内容

交付原始产物索引、工具版本、适配命令、findings、缺失字段及未验证项。禁止把 910B/950 的峰值、dtype 或 graph 能力套用到 910C。
<!-- END ACCEPTANCE -->
