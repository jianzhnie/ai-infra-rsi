---
name: compare-performance-runs
description: 比较 Benchmark v2 的基线与候选，或用迁移样本检查性能退化。
---

<!-- BEGIN LOCAL CONTRACT -->
# compare-performance-runs

## 职责边界

比较一对独立测量。迁移回归判断退化是否超限，Benchmark v2 判断候选是否满足采用门槛。多候选回放用 run-bounded-optimization-loop。

## 输入条件

迁移回归只需 revision、两组各至少三个正样本、direction 和非负 max_regression_pct。Benchmark v2 的输入如下。

- 同一契约下的 baseline/candidate Benchmark v2 记录及原始样本。
- 每 arm 的 code revision、配置 SHA-256、环境产物和非 profiler 测量。
- 预先固定的改善阈值、波动门限和硬约束。

本仓校验器要求每 arm 至少三个与 `measurement.repeats` 一致的样本，环境字段完全一致。不同 revision 或配置至少一项不同。

## 执行步骤

Benchmark v2 模式下，校验环境和单位，计算 median、相对改善和波动，检查双方硬约束并保留失败及不确定结果。
<!-- END LOCAL CONTRACT -->

### 迁移回归判定

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration performance-regression case.json > performance-regression.json`。路径按当前工作目录解析。
3. 只比较相同输入、版本条件和采样边界。对 [HCCL 前向](../nccl-to-hccl/references/multinode.md)使用各次报告的 performance.step_ms，逐步最慢 rank 已计入。按[尾延迟对照](references/guide.md#如何判断尾延迟改善)另查 P99、波动、最差步和内存。长稳心跳不作为正式样本。
4. 用[验收单](templates/acceptance.md)记录结果。

时延选 lower，吞吐选 higher。报告两组中位数和 regression_pct，正值代表退化，超过预设上限才失败。通过退化门限不等于 Benchmark v2 接受候选。 保留配置、退出码和原始证据。

### Benchmark v2 判定

比较固定 workload 下的训练、Serving、RL 或 Kernel 结果。先读取 `define-performance-contract`；语义或质量验证失败时，性能结果不能使候选通过。

1. 核对 workload、计时边界、设备/拓扑/软件、样本数和单位。Benchmark v2 两组样本必须使用同一单位，先统一秒和毫秒。相同代码版本下，仅改变配置哈希的字母大小写不能构成新候选。环境不同、字段缺失或样本非法时拒绝比较，不把缺失事件视为零。
2. 主指标使用 median；maximize 的改善为 `(candidate-baseline)/baseline`，minimize 为 `(baseline-candidate)/baseline`。baseline 为零时不伪造相对改善。
3. 硬约束同时检查 baseline 和 candidate。样本模式在 `raw_metrics.constraint_metrics` 提供主指标之外的约束实测值。原始窗口模式从逐 rank 日志取最高显存，从逐请求日志复核服务门限。
4. 把门槛写入 `objective.acceptance`，例如 `minimum_relative_improvement=0.1` 时恰好提升 10% 仍待复核。相对波动为 `(max-min)/median`。改善未超过最小阈值或任一 arm 超过波动门限时为 `inconclusive`；约束失败或无正向改善为 `rejected`，其余为 `accepted`。
5. 保留所有失败和不确定实验。accepted 只表示通过预声明的数据门禁，独立复测和人工审查仍是采用前提。

运行：

```bash
python3 -m autoresearch.workflow.benchmark benchmark-v2.json
```

如需附上独立的逐 rank 诊断，用 `--profile` 指定[绑定记录](templates/profile-binding.json)。先核对任务、工作负载、计时边界、臂、代码、配置、环境与采集清单摘要。正式样本必须关闭 profiler。附加诊断只用于分析原因，不改变门限、样本和判定。

使用 `--microbenchmark` 时按[算子证据关联](../../../docs/validation.md#关联算子微基准与调用方)核对两组文件摘要和形状清单。检查中位数和尾部是否同向，微基准记录仅作判定后的解释。

### 独立复核与失败留档

有逐 rank 或请求日志时按[原始窗口样例](templates/benchmark-windows.json)冻结 `measurement.evidence`。按[复算规则](../../../docs/validation.md#从原始窗口复算)检查各窗耗时、样本、日志摘要和 `blocked_by`。原始窗口模式不得另填样本或约束实测值。看到 `same_log_as` 时，先核查两个 ID 对应的启动记录和采集批次。无法证明独立采集时不晋级。

昇腾 MoE 前向用 `ascend-moe-forward-v1` 和 `moe_forward`。每次无 profiler 的独立启动提供一份配置和一份 rank 0 结果。检查 `config_hash`、预热、路由、主机映射与尾部上限。进程内窗口合并后只计一个样本，前向结果不能用于整步回放。

使用[同预算回放模板](../run-bounded-optimization-loop/templates/replay.json)记录筛选和独立复核的不同产物 ID。以关闭 profiler 的交错 A/B 完整窗口填 Benchmark v2。训练主指标选 effective_tokens_per_second，必须有 peak_memory_bytes 上限，同时核验 loss、grad、recovery。推理选 goodput，核验 quality、tail_latency、failure_rate。各检查项只接受 passed、failed、unknown。任一失败优先拒绝，缺证据不能认定通过。保留原始产物，标识不同不能证明样本独立。

同一回放需固定任务、环境、基线、工作负载、测量边界与判定阈值。不同设备规模、自然与热点路由、冷与热缓存分别建账。数值失败、噪声过大和吞吐回退仍计入成本。

算子回接使用 `latency` 和 `minimize`。训练看 `complete_optimizer_update`，服务看 `end_to_end_request`。沿用调用方全部检查，再加 `numerics`（独立参考数值）、`dispatch`（确实命中新实现）、`representative_shapes`（代表性形状和边界）。不同时间单位不可混入同一轮回放。局部微基准只能作为筛选依据。

回放训练吞吐固定 `complete_optimizer_update`，服务达标吞吐固定 `request_window`。提交[逐形状样本](../../../docs/validation.md#算子回接的逐形状复核)时同时核对总体测量、检查项和每个必测形状，按最严格的结论处理。

RL 仅接受 `rl-iteration-v1` 原始窗口。按完整迭代墙钟复算 `accepted_samples_per_second`。逐窗检查生成量、有效 token、策略版本与奖励语义，任一窗口违反比例门槛或显存上限就拒绝候选。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

Benchmark v2 模式下，合成测试须覆盖 NaN/Inf、错误单位、合法零值、缺失 arm、同 commit 不同配置、拓扑不匹配、样本数不符、约束失败及不确定结论。v1 latency 记录继续走原校验路径。

## 交付内容

Benchmark v2 模式下，交付双方统计、环境 SHA-256、相对改善、波动、逐项约束和 decision，并链接原始日志。吞吐跨窗口汇总用 `sum(work)/sum(time)`。请求延迟分位数从原始请求重算，不能平均多个 P99。
<!-- END ACCEPTANCE -->
