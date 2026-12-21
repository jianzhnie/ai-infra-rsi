---
name: run-bounded-optimization-loop
description: Run a bounded, auditable optimization experiment cycle with explicit hypotheses, ledger, correctness gates, rollback, and stop conditions. Use after a valid performance baseline; not as a job scheduler or automatic promotion service.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：有效 baseline 后管理有预算的候选实验与停止；不提供调度器、作业执行器或自动晋级。
- **输入与前置条件**：固定契约、独立工作区、回滚点、trial/device-hour/wall 预算和最终复验资源明确。
- **工作流程**：记录假设和 lineage，preflight→正确性→benchmark→比较→账本；启动前检查 running 和全部预算。
- **验证**：JSONL 字段、父记录、passed 证据、失败保留和停止条件回归；不执行真实作业。
- **交付证据**：完整 experiments.jsonl、预算状态、独立复测、失败原因与回滚说明。
<!-- END LOCAL CONTRACT -->

# Run bounded optimization loop

## 适用范围

编排训练、Serving、RL 或 Kernel 的受控候选实验。本 Skill 不直接 launch/stop 作业；实际执行由用户授权的 torchrun、shell、Slurm、Ray 等外部环境负责。

## 输入与前置条件

需要固定契约、有效 baseline、独立工作区、回滚点，以及 trial、device-hour 和 wall-time 预算。最终复验资源必须事先保留。

## 实验循环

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

## 账本字段

每行 JSON 包含 `experiment_id, parent_id, hypothesis, skill_ids, code_revision, config_hash, environment_hash, workload_hash, command_artifact, status, metrics_artifact, correctness_artifact, device_hours, wall_seconds, decision, reason, rollback_ref`。父记录必须先出现；passed 必须有指标和正确性产物。

## 交付证据

交付完整 JSONL、预算状态、最优候选独立复测、失败原因和回滚说明。预算耗尽或无法验证时如实停止，不循环空跑。

## 预算建议与离线回放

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
- 两个顺序都按实际成本逐项累计，遇到首次超出次数、设备小时或墙钟预算即停止，不跳过昂贵项。比较 confirmed_per_device_hour，同时查看 not_run、stop_reason 和每项 decision。没有消耗时比率为 null。示例两组都复核通过一个候选，若墙钟缩至 119 秒则仅能完成首项。这是合成回放，不能证明策略在新任务上更好。
