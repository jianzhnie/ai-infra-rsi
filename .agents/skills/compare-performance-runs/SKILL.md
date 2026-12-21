---
name: compare-performance-runs
description: 依据 Benchmark v2 对同一工作负载的基线与候选做配对判定。
---

<!-- BEGIN LOCAL CONTRACT -->
# compare-performance-runs

## 职责边界

处理一对独立测量。多候选预算回放用 run-bounded-optimization-loop，迁移结果按 performance-regression 的格式处理。

## 输入条件

- 同一契约下的 baseline/candidate Benchmark v2 记录及原始样本。
- 每 arm 的 code revision、配置 SHA-256、环境产物和非 profiler 测量。
- 预先固定的改善阈值、波动门限和硬约束。

本仓校验器要求每 arm 至少三个与 `measurement.repeats` 一致的样本，环境字段完全一致。不同 revision 或配置至少一项不同。

## 执行步骤

校验环境和单位，计算 median、相对改善和波动，检查双方硬约束并保留失败及不确定结果。
<!-- END LOCAL CONTRACT -->

比较固定 workload 下的训练、Serving、RL 或 Kernel 结果。先读取 `define-performance-contract`；语义或质量验证失败时，性能结果不能使候选通过。

1. 核对 workload、计时边界、设备/拓扑/软件、样本数和单位。环境不同、字段缺失或样本非法时拒绝比较，不把缺失事件视为零。
2. 主指标使用 median；maximize 的改善为 `(candidate-baseline)/baseline`，minimize 为 `(baseline-candidate)/baseline`。baseline 为零时不伪造相对改善。
3. 硬约束同时检查 baseline 和 candidate。主指标之外的约束在 `raw_metrics.constraint_metrics` 提供同单位实测汇总值；不得从主指标样本推导另一种指标。
4. 相对波动为 `(max-min)/median`。改善未超过最小阈值或任一 arm 超过波动门限时为 `inconclusive`；约束失败或无正向改善为 `rejected`，其余为 `accepted`。
5. 保留所有失败和不确定实验。accepted 只表示通过预声明的数据门禁，独立复测和人工审查仍是采用前提。

运行：

```bash
python3 -m autoresearch.workflow.benchmark benchmark-v2.json
```

### 独立复核与失败留档

使用[同预算回放模板](../run-bounded-optimization-loop/templates/replay.json)记录筛选和独立复核的不同产物 ID。以关闭 profiler 的交错 A/B 完整窗口填 Benchmark v2。训练主指标选 effective_tokens_per_second，必须有 peak_memory_bytes 上限，同时核验 loss、grad、recovery。推理选 goodput，核验 quality、tail_latency、failure_rate。各检查项只接受 passed、failed、unknown。任一失败优先拒绝，缺证据不能认定通过。保留原始产物，标识不同不能证明样本独立。

同一回放需固定任务、环境、基线、工作负载、测量边界与判定阈值。不同设备规模、自然与热点路由、冷与热缓存分别建账。数值失败、噪声过大和吞吐回退仍计入成本。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成测试须覆盖 NaN/Inf、错误单位、合法零值、缺失 arm、同 commit 不同配置、拓扑不匹配、样本数不符、约束失败及不确定结论。v1 latency 记录继续走原校验路径。

## 交付内容

交付双方统计、环境 SHA-256、相对改善、波动、逐项约束和 decision，并链接原始日志。吞吐跨窗口汇总用 `sum(work)/sum(time)`。请求延迟分位数从原始请求重算，不能平均多个 P99。
<!-- END ACCEPTANCE -->
