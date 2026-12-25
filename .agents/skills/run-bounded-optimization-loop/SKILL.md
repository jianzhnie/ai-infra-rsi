---
name: run-bounded-optimization-loop
description: 在次数、设备小时和墙钟预算内建议候选、记录失败并回放顺序。
---

<!-- BEGIN LOCAL CONTRACT -->
# run-bounded-optimization-loop

## 职责边界

只管理决策与账本。运行和停止设备任务由授权的外部执行器完成。

## 输入条件

需要固定契约、有效 baseline、独立工作区、回滚点，以及 trial、device-hour 和 wall-time 预算。最终复验资源必须事先保留。

## 执行步骤

将筛选与独立复核分开记账，失败和超时也计入预算。
<!-- END LOCAL CONTRACT -->

1. 排除计量和环境问题，根据暴露时间、收益上限、风险与成本选择候选。
2. 记录 `experiment_id`、`parent_id`、假设、Skills、代码/config/environment/workload 标识、命令产物和 rollback。
3. 在独立工作区执行 preflight、正确性门禁和 matched benchmark；先单变量，联合搜索必须明确交互项。
4. 将状态记为 planned/running/passed/failed/blocked/inconclusive，将 accepted/rejected/not_decided 单独记录。失败、OOM 和噪声实验也保留。
5. 与 incumbent 比较；accepted 仅表示实验门禁通过，不自动提交、晋级或停止他人任务。
6. 每次启动前运行预算检查：

```bash
python3 -m autoresearch.workflow.experiments experiments.jsonl --budget budget.json
```

`can_start=false` 时不启动新实验。已有 running、任一预算达到上限均属于停止原因。只清理由本任务创建且身份已确认的任务。

### 账本字段

每行 JSON 包含 `experiment_id, parent_id, hypothesis, skill_ids, code_revision, config_hash, environment_hash, workload_hash, command_artifact, status, metrics_artifact, correctness_artifact, device_hours, wall_seconds, decision, reason, rollback_ref`。父记录必须先出现；passed 必须有指标和正确性产物。只有 passed 可标记 accepted，planned 和 running 保持 not_decided。planned 只表示计划，实际成本必须为零。发生开销后按实际状态登记，blocked 和失败项也要记录。预算报告用 `cost_by_status` 分列已启动项的次数、墙钟秒和设备小时，按十进制累计，达到任一上限即停止启动新任务。

### 预算建议与离线回放

使用[原始窗口](../../../docs/validation.md#从原始窗口复算)时，筛选、复核、各臂窗口与逐形状产物 ID 分开登记，环境快照 ID 只能复用于同一环境指纹。检查 `same_log_as` 指向的原始记录，换名复制不能作为独立复测。串行试验的总秒数至少包含基线和候选的全部正式窗口，另计编译、预热、筛选及失败成本。

使用[合成示例](templates/replay.json)。forecast 的每个 ID 填入实验前估算的完整秒数和通过全部门槛的概率。只用其他历史任务校准，保留估算版本和证据。固定 device_count，单次候选含筛选和完整独立复核。使用剩余预算，先预留其他必要工作。以下示例只读取文件。

```bash
demo=.agents/skills/run-bounded-optimization-loop/templates/replay.json
dir=$(mktemp -d)
jq 'del(.trials)' "$demo" > "$dir/forecast.json"
python3 -m autoresearch.workflow.replay "$dir/forecast.json" --forecast-only
python3 -m autoresearch.workflow.replay "$demo"
```

- 建议模式拒绝结果字段。优先预算可容纳的候选，按通过概率除以预计秒数降序，同分保持输入顺序。都放不下时 next_candidate 为 null。不要用留出任务结果反填预测。
- 回放模式将 trials 顺序视为冻结的网格顺序，必须与预测覆盖同一候选集合。只适用固定设备数、串行、成本可按候选独立相加的任务。seconds 是含失败、筛选和复核的实际总占用。oom、timeout 和 failed 的 evidence 填 null，completed 按[复核规则](../compare-performance-runs/SKILL.md)填证据。
- 两个顺序都按实际成本逐项累计，遇到首次超出次数、设备小时或墙钟预算即停止，不跳过昂贵项。比较 confirmed_per_device_hour，同时查看 not_run、stop_reason 和每项 decision。没有消耗时比率为 null。检查各顺序的 `cost_by_outcome` 和首次达标成本，未访问候选不计入该顺序。两种回放来自同一批记录，不能相加当成实际账单。示例两组都复核通过一个候选，若墙钟缩至 119 秒则仅能完成首项。这是合成回放，不能证明策略在新任务上更好。

同一批候选的重新排序无法衡量规则迁移。评估一条规则时改用[留出任务对照](../../../docs/validation.md#留出任务对照)，预先固定任务和重复，单独记录每组从第一轮搜索到复核的全部成本。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

JSONL 字段、父记录、passed 证据、失败保留和停止条件回归。不执行真实作业。

## 交付内容

交付完整 JSONL、预算状态、最优候选独立复测、失败原因和回滚说明。预算耗尽或无法验证时如实停止，不循环空跑。
<!-- END ACCEPTANCE -->
