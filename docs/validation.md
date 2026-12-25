# 验证与性能证据

先固定任务目标、目标 revision、允许操作、验收条目和资源预算，再执行并逐项记录结果。报告不授权运行命令，也不代替人工审查。训练任务可使用[任务模板](templates/training-optimization-task.md)。

离线 `workflow` 和 `performance` 命令读取 UTF-8 JSON 或 JSONL。对象内字段名必须唯一，数值须为有限值。实验账本解析错误的行号从 1 开始，包含空行。

## 任务契约与报告

JSON version 1 的根字段为 `task_id`、`objective`、`revision`、`criteria`。每项 criterion 包含唯一 `id`、`expected`、`status`：

- `passed` / `failed`：必须附 `evidence`（`command`、`result`、`artifact`）。
- `not_run` / `not_applicable`：必须附 `reason`，不得省略失败或未执行项。

```bash
python3 -m autoresearch.workflow.task_results validate result.json --contract contract.json
python3 -m autoresearch.workflow.task_results compare contract.json baseline.json candidate.json
```

执行前独立保存 contract，报告不得省略或改写约定条目。比较器要求双方匹配同一契约且 revision 不同，输出退化、失败和未验证项；它不执行证明脚本、核实证据或自动晋级。

## 性能与环境

记录 baseline/candidate、模型与输入 revision、设备数量和拓扑、驱动/runtime/compiler/framework、dtype、shape、并发与并行配置、计时边界、缓存/graph、warmup、重复次数、原始样本和波动。环境指纹只采集明确列出的非敏感字段。

```bash
python3 -m autoresearch.workflow.benchmark report.json
```

Benchmark v1 保持 latency 协议；v2 支持 `effective_tokens_per_second`、`mfu`、`goodput`、`latency`、`peak_memory_bytes`，由 `objective.direction` 明确方向。v2 根字段为 `version`、`task_id`、`objective`、`workload`、`measurement`、`arms`：

- arms 依次包含 baseline 和 candidate；每个 arm 记录 `code_revision`、64 位 `config_hash` 和实际环境，允许同 commit 不同配置。
- 正式测量至少三次，样本数与 repeats 一致且关闭 profiler；常规样本模式的主指标位于 `raw_metrics.samples`。
- `objective.constraints` 约束双方，常规样本模式的约束实测值放在 `raw_metrics.constraint_metrics`。
- `objective.acceptance` 可预设最小相对改善和最大相对波动；输出 accepted/rejected/inconclusive 仍需复测与人工晋级。

环境 hash 只表示字段一致，不证明环境真实。吞吐跨窗口用 `sum(work)/sum(time)`，请求延迟分位数从原始请求计算，不能平均多个 P99。

### 从原始窗口复算

优先使用[原始窗口样例](../.agents/skills/compare-performance-runs/templates/benchmark-windows.json)检查从采集到判定的过程。以下命令只读取合成记录。样例中两组各三次，基线中位数为 100 tokens/s，候选约为 111.11 tokens/s。任一窗口的峰值改为 1001 字节就会超过双方共用的 1000 字节上限。

```bash
python3 -m autoresearch.workflow.benchmark .agents/skills/compare-performance-runs/templates/benchmark-windows.json
```

提前在 `measurement.evidence` 固定采集清单。每组 `raw_metrics` 只填 `unit` 和 `windows`，禁止混入 `samples` 或 `constraint_metrics`。每个窗口提供唯一 `artifact_id` 和完整 `log` 输入对象。每次独立采集贡献一个样本，数量须等于 `repeats`。先排除预热和 profiler 窗口。工作量、单位、计时边界或证据格式不匹配时，工具报错并停止判定。

| 目标 | 计时边界 | 每窗复算一个样本 |
| --- | --- | --- |
| 训练 `effective_tokens_per_second` ↑ | `complete_optimizer_update` | 全局有效 token 总数除以逐步最慢 rank 耗时之和，单位 `tokens/s` |
| 服务 `goodput` ↑ | `request_window` | 同时满足全部已启用 SLO 的成功请求数除以排空窗口秒数，单位 `requests/s` |
| 训练算子 `latency` ↓ | `complete_optimizer_update` | 每窗恰好一个完整更新，取最慢 rank 耗时，单位 `ms` |
| 服务算子 `latency` ↓ | `end_to_end_request` | 每窗成功请求的端到端 P99，单位 `ms`。跨窗取这些 P99 的中位数，不能解读为所有请求的总体 P99 |

**训练**　`format` 取 `hyperparallel-rank-v1`。按步号顺序给出 `updates`，每项包含 `step`、`global_effective_tokens` 和 `global_model_flops`。每窗的 [log](../.agents/skills/compute-model-mfu/templates/training-log.json) 须匹配完整清单和设备数，拒绝首尾截断、跳步、缺 rank 和全局工作量漂移。对齐各步起点，计时区间不能重叠。必须约束 `peak_memory_bytes <= 上限`，每组使用所有步、rank 和窗口的最高字节数。原始模式仅支持主指标约束和训练显存约束。

**服务**　例如预先固定下列 `measurement.evidence`。每个窗口另填同一 `replay_id` 和[请求日志](../.agents/skills/optimize-serving-scheduler/templates/serving-log.json)。日志里的请求 ID 集合必须完整，完成顺序可变。示例日志中有一次超时，按下列策略会被拒绝。

```json
{
  "format": "vllm-ascend-request-v1",
  "replay_id": "trace-1",
  "request_ids": ["a", "b"],
  "slo": {"max_ttft_ms": 80, "max_tpot_ms": null, "max_latency_ms": 300},
  "max_failure_ratio": 0,
  "min_attainment": 0.95,
  "max_p99_ms": 250
}
```

至少启用一项 SLO。达标率与失败率都以全部请求为分母。成功请求的 P99、达标率、失败率按每个窗口分别验收，任一组任一窗口超限均拒绝，手填 `passed` 无法覆盖。整窗全失败时保留零 goodput 和空 P99。延迟目标无成功请求时没有有效样本，按失败或超时试验记账。小样本只能核对计算，不能证明尾延迟稳定。

**审计**　`evidence` 输出逐窗样本、耗时、阻断原因和 `log_sha256`。摘要按原始 `log` 对象的排序键紧凑 UTF-8 JSON 计算。回放和迁移还检查跨试验和搜索组的产物 ID 复用，串行总成本至少覆盖两组正式窗口。留出计划须冻结同一 `measurement`，迁移报告在各轮的 `window_reviews` 中保留逐窗结果。仍需人工核对原始文件、采集独立性、请求内容、到达时间表和实际执行路径。摘要和 ID 无法验证这些事实。


## 从单次改动到跨任务验证

| 要回答的问题 | 离线工具 | 比较对象 |
| --- | --- | --- |
| 补丁或配置有没有达标 | `workflow.benchmark` | 同一工作负载下的基线与候选样本 |
| 先试哪个候选更省预算 | `workflow.replay` | 同一批已有试验的两种顺序，共用试验结果 |
| 经验能否帮到新任务 | `workflow.transfer` | 原流程与增加一条规则的流程，各自独立搜索，可另加常规扫参 |

### 留出任务对照

建议使用[第二版计划](../.agents/skills/improve-optimization-skills/templates/transfer-plan-v2.json)固定输入。单独保存并审查计划，禁止从获胜结果倒推门槛。以下命令从仓库根目录运行，只读 JSON。第一条检查计划，第二条按计划复核结果。

```bash
python3 -m autoresearch.workflow.transfer plan.json
python3 -m autoresearch.workflow.transfer plan.json runs.json
```

**计划**　`version: 2` 的 `source_workloads` 用开发任务 ID 映射到完整 Benchmark v2 工作负载。留出任务不能沿用这些 ID 或整份负载。相同负载、环境、指标和计时边界只记一个任务，避免改名后重复计分。每个任务与每个 `repeat_ids` 组合构成一对独立搜索。每对固定 Agent 版本、评测器、设备环境、基线版本与配置、工作负载、单位、计时和预算。一次搜索包含多次试验，`measurement.repeats` 是每次正式测量的样本数。两种重复分开计数。

| 任务 | 主指标与方向 | `measurement.boundary` | 必查项 |
| --- | --- | --- | --- |
| 训练 | `effective_tokens_per_second` 越高越好 | `complete_optimizer_update` | `loss`、`grad`、`recovery` 和显存上限 |
| 服务 | `goodput` 越高越好 | `request_window` | `quality`、`tail_latency`、`failure_rate` |
| 算子回接 | `latency` 越低越好 | 训练用 `complete_optimizer_update`，服务用 `end_to_end_request` | 继承对应调用方的全部要求，另查 `numerics`、`dispatch`、`representative_shapes` |

训练显存上限写入 `objective.constraints`，约束为 `peak_memory_bytes <= 上限`。所有计划都显式填写最小相对改善与最大波动。把训练采样规则、服务请求轨迹和 SLO、算子布局与精度等纳入各自的工作负载标识。换口径时重建计划和基线。

**固定版本**　预检返回 `plan_sha256`。在每组搜索启动前保存这份摘要，复核时沿用原值。摘要按排序后的紧凑 UTF-8 JSON 计算，换行、缩进和对象键顺序不影响它。修改预算、阈值或任务集合后需要新计划。摘要只能检查记录一致性，不能证明计划在运行前就已冻结。

**结果**　`runs.json` 是数组。每条记录包含 `task_id`、`repeat_id`、`arm`、`agent_revision`、`evaluator_revision`、`rule_revision` 和非空 `trials`。每个任务、重复与组别的组合只能出现一次。所有组共用评测器版本。第二版每条记录另需四个字段。

| 字段 | 采集要求 |
| --- | --- |
| `plan_sha256` | 搜索前记录的计划摘要。即使整轮 OOM 也要核对 |
| `run_id` | 指向独立搜索日志的唯一标识，与筛选、复核、形状证据共用一个去重范围 |
| `rule_observation` | 根据日志填写 `applied`、`absent` 或 `unknown`。只允许规则组实际应用规则 |
| `termination` | 按原计划结束填 `completed`，提前中断填 `interrupted`。单个候选超时不等于整轮中断 |

**分组与预算**

- `control` 使用计划中的 Agent，规则版本为 `null`。`treatment` 使用同一 Agent 和指定规则版本。核对真实加载日志，两组隔离记忆和工作区。
- `include_sweep=true` 时另记 `sweep`，Agent 和规则版本均为 `null`。它作为独立参照，不参与规则开关的配对。
- `trials` 沿用[回放记录](../.agents/skills/run-bounded-optimization-loop/templates/replay.json)格式，按实际顺序记录。筛选与独立复核 ID 在全报告中不可复用。各组可以找到相同配置，但要各自测量。检查项取 `passed`、`failed`、`unknown`，后两者均不能确认为达标。
- 仅适用于固定设备数、串行、全成本记账。每组每次搜索独立受三项预算限制，失败、超时、编译和复核均计入。版本或契约冲突、证据重复会使输入失效。第二版对超预算、中断、规则使用不符或未知的搜索保留账单和原始最优值，在 `exclusions` 列原因，不计为达标。超预算时保留所有超限项，不截尾重算。

**成本**　回放和迁移报告的 `cost_by_outcome` 按试验结果分列次数、墙钟秒和设备小时。OOM、超时、执行失败、复核拒绝和证据不足分别记为 `oom`、`timeout`、`failed`、`rejected`、`inconclusive`。首次达标的 `first_confirmed_seconds` 和 `first_confirmed_device_hours` 包含之前失败的成本，始终未达标时为 `null`。整轮成本还包括达标后继续搜索的开销。

**读结果**　先看 `arms` 的计划数、缺失数、成本，以及 `trial_counts` 中各类试验的次数。达标率分母为全部计划搜索数，缺失项没有可核算成本，总成本仅汇总已记录项。再看 `pairs` 中的首次达标秒数、最佳合格中位数和逐次结果。

- 单组的 `success_rate` 衡量全部计划搜索的达标比例。`excluded` 与 `not_recorded` 分开计数。前者已消耗资源，后者成本未知。读取每轮 `best_id` 前先检查 `exclusions`。
- 单侧或双方缺记录为 `unpaired`，对应组为 `null`。任一侧被排除时为 `excluded`。两侧均合格才区分仅一侧达标、双方达标和双方均未达标。配对不全时先补证据。
- 仅双方均达标且对照值非零时计算 `relative_improvement`。吞吐用 `(B−A)/A`，延迟用 `(A−B)/A`，正值表示观察到改善，不代表差异显著。不同指标不直接求平均。对照常规扫参组，检查付出相同预算是否值得。
- 第二版每个任务指定 `max_baseline_drift`，取值 0 到 1。两组都有基线时，以该对全部完成试验的基线中位数计算 `(最大值−最小值)/最大值`，全零记 0。超限只排除该配对，单组成本与达标统计保留。任一组没有可测基线时漂移为 `null`，例如该组全部 OOM。
- `pairs` 顶层比较规则组与原流程，`vs_sweep` 单独比较规则组与常规扫参。`task_summaries` 按任务和参照组分开汇总。`paired_success_rate_delta` 为（仅规则组达标次数减仅参照组达标次数）除以有效配对数。无有效配对时为 `null`。只有双方达标的配对才进入相对收益与首次达标节省秒数的中位数计算，正数表示规则组更好。结合样本数判读，不能只展示获胜配对。
- 状态始终为 `human_review_required`。工具不能鉴别任务改名、样本泄漏、实际加载、日志真实性或未申报开销。推广前审查原始证据、失败样例、独立重复和适用范围。

**兼容旧记录**　[旧版计划](../.agents/skills/improve-optimization-skills/templates/transfer-plan.json)省略版本或使用版本 1。`source_task_ids` 只检查名称，结果不带第二版四个字段，缺少负载隔离、实际使用和基线漂移检查。超预算仍按无效输入处理。不要给旧结果事后补写规则使用情况。

### 算子回接的逐形状复核

训练吞吐只接受 `complete_optimizer_update`，服务达标吞吐只接受 `request_window`。这两条计时边界在回放与迁移中相同。单独运行 Benchmark v2 可以检查其他计时窗口，不能把结果直接当成整机验收。

第二版迁移计划的延迟任务必须声明 `kernel_cases`。回放和第一版计划的延迟任务在启用原始窗口时同样必须声明，旧样本模式可选。每个 `case_id` 绑定实际形状、布局、精度和适用的前反向路径，并预先给出独立参考 `reference_id`、最大绝对误差 `max_abs_error`、调用方延迟最大相对退化 `max_relative_regression`。例如 `0.05` 允许最多 5% 退化。不同输入下的阈值需分别给出。

启用逐形状复核后，每个完成试验的 `evidence.kernel` 指定目标实现、计时边界、单位和 `cases`。各形状用唯一 `artifact_id` 指向原始产物，记录参考版本、实际实现、最大绝对误差和两组完整调用方样本。计时包含必要的格式转换和回退。单位、计时边界、重复数和波动上限与总体测量一致。

**原始窗口模式**　每个 case 只填 `case_id`、`reference_id`、`artifact_id` 和 `observations`。下例是其中一次观测，需按 `repeats` 提供独立实测记录。两组毫秒数使用相同的完整调用方边界。服务场景在每次重复中使用对应形状的端到端 P99。

```json
{
  "actual_implementation": "fused",
  "baseline_ms": 100,
  "candidate_ms": 90,
  "reference": [0, 1],
  "baseline_output": [0, 1],
  "candidate_output": [0.005, 1]
}
```

三组数值须按同一顺序展平为非空、等长的有限数数组。同一形状的长度保持固定。使用可公开的小型输入，勿写入私有模型输出。工具对每次观测的两组输出分别计算与独立参考的最大绝对误差，取两组所有重复的最大值判定，输出 `case_sha256` 和双方误差，不回显向量。样例只能验证已提交的数据，仍需单独核对覆盖范围与训练梯度。

- 实现不符、精度超限或任一形状的中位延迟退化超限，拒绝该候选。缺形状、实际实现未知（`null`）或噪声超限时结论不确定。已知失败优先。
- 参考版本冲突、额外形状、样本数不符和复用证据 ID 会使输入无效。检查 `trials.<id>.decision` 的最终结论，`comparison.decision` 只代表总体测量。迁移报告在各轮的 `kernel_reviews` 保留明细。
- 原有未声明 `kernel_cases` 的回放仍读取人工检查项，不具备逐形状复算的证据。不能根据汇总时延推断具体形状均合格。

运行[算子回接反例](../.agents/skills/optimize-kernel-end-to-end/templates/caller-replay.json)可见完整更新中位耗时从 100 ms 降至 90 ms，但尾块从 100 ms 升至 110 ms，超过 5% 上限，试验 `b` 被拒绝。全部为合成数据。

```bash
python3 -m autoresearch.workflow.replay .agents/skills/optimize-kernel-end-to-end/templates/caller-replay.json
```

### 复算合成示例

下面用已有模板构造三个搜索记录，依赖 jq。手工定义的样本仅演示数据格式和判断条件。对照组超出显存，规则组先失败再达标，扫参组未达标。

```bash
plan=.agents/skills/improve-optimization-skills/templates/transfer-plan-v2.json
demo=.agents/skills/run-bounded-optimization-loop/templates/replay.json
dir=$(mktemp -d)
python3 -m autoresearch.workflow.transfer "$plan" > "$dir/frozen.json"
jq --slurpfile plan "$plan" --slurpfile frozen "$dir/frozen.json" '
  .trials as $trials | $plan[0] |
  {task_id: .tasks[0].task_id, repeat_id: .repeat_ids[0], agent_revision,
   evaluator_revision, rule_revision, plan_sha256: $frozen[0].plan_sha256,
   termination: "completed", rule_observation: "absent"} as $run |
  [ $run + {arm: "control", run_id: "A", rule_revision: null, trials: [$trials[0]]},
    $run + {arm: "treatment", run_id: "B", rule_observation: "applied", trials: $trials},
    $run + {arm: "sweep", run_id: "grid", agent_revision: null, rule_revision: null,
            trials: [{id: "c", status: "timeout", seconds: 120, evidence: null}]} ]
' "$demo" > "$dir/runs.json"
python3 -m autoresearch.workflow.transfer "$plan" "$dir/runs.json"
```

预期 `treatment_only` 为 1，规则组首次达标耗时 120 秒，最佳值为 111 tokens/s。对照组没有达标值，相对改善为 `null`。这个例子无法证明经验有效。

## 离线分析命令

统一入口只读取已有 JSON，不连接服务或执行任务：

| 领域 | 命令 | 关键契约 |
| --- | --- | --- |
| Serving | `python3 -m autoresearch.performance serving requests.json --window-seconds 60 --slo slo.json` | 以排空窗口计算 SLO goodput，成功延迟不得超过窗口，失败和超时请求测量为 null |
| Serving 曲线 | `... serving-curve curve.json` | 同一 SLO 下使用原始摘要，核对分位数与达标请求数是否矛盾，重算输出吞吐，TPOT 样本数与单 token 排除数之和必须等于成功请求数，不拟合未测容量 |
| Serving 容量 | `... serving-capacity capacity.json` | 仅从满足目标的实测点选择最低成本 |
| KV cache | `... kv-cache kv.json` | prefix hit 与 block utilization；不证明输出正确或请求隔离 |
| Speculative | `... speculative-decoding speculative.json` | 包含 draft、verification 和回退全成本；输出未知为 inconclusive |
| Kernel Fusion | `... kernel-fusion fusion.json` | 检查流量、launch、前反向和延迟。仅显式 `mode=inference` 允许跳过反向，旧记录缺少模式且跳过反向时无法确认 |
| Graph | `... graph-execution graph.json` | 稳态提速单列。`break_even_replays` 是抵消一次 capture 的最少成功回放数，不含回退和重捕获 |
| 量化 | `... quantization quantization.json` | 基线和候选都须达到质量阈值，并核对实际 backend、耗时和峰值字节数 |
| MFU/HFU | `... mfu mfu-ledger.json` | 有效 token 用正整数，按 FLOPs 账本和逐设备峰值核算。未测实际 FLOPs 时保留空 HFU |
| MoE | `... moe-load records.json` | post-routing、drop 前负载；无 source-rank 时跨节点流量未知 |
| CP | `... context-parallel cp.json` | query 守恒和 causal work 偏斜，不证明 mask/position |
| Pipeline | `... pipeline-schedule pipeline.json` | `max(stage) × micro_batches` 是下界而非精确 bubble |
| RL rollout | `... rl-rollout rollout.json` | accepted samples/device-hour 包含 actor 与 rollout 成本 |
| RL iteration | `... rl-iteration iterations.json` | 五阶段区间并集、accepted/s、stale ratio；局部 rollout 不外推 |

表中 `...` 均指 `python3 -m autoresearch.performance`。accepted=0 在 Serving/RL 协议中可以合法；缺失正确性证据不能转为通过。各 JSON 字段示例见对应 `tests/test_*.py`，合成样例不是硬件测量。

## 受控实验账本

每个候选以一行 JSON 写入 `experiments.jsonl`，记录实验/父实验 ID、假设、Skills、代码/config/environment/workload 标识、命令、指标、正确性产物、状态、成本、采用决策、原因和 rollback。状态为 planned/running/passed/failed/blocked/inconclusive，仅 passed 可标记 accepted，planned 和 running 必须保持 not_decided。保留失败记录，已启动项的成本计入预算。

```bash
python3 -m autoresearch.workflow.experiments experiments.jsonl --budget budget.json
```

预算包含 `max_experiments`、`max_device_hours`、`max_wall_seconds`。已有 running 或任一预算达到上限时 `can_start=false`；校验器不启动或停止作业。

## Validation Report 状态与模板

人工报告使用六种状态：

| 状态 | 含义 | JSON v1 映射 |
| --- | --- | --- |
| passed | 已执行且达到预定条件 | passed + evidence |
| failed | 已执行但未达到条件 | failed + evidence |
| skipped | 按预定策略主动跳过 | not_run，reason 说明策略 |
| blocked | 依赖、设备、权限或输入阻塞 | not_run，reason 说明阻塞 |
| not_run | 尚未执行 | not_run + reason |
| not_applicable | 不在本次范围 | not_applicable + 范围依据 |

```markdown
# Validation Report
- 任务：<task_id、契约、允许操作>
- 版本：<代码、Skill、客户端及精确 revision>
- 环境：<OS、依赖、设备、输入版本>

| 验收项 | 预期行为 | 状态 | 实际命令与结果 | 证据位置 / 原因 |
| --- | --- | --- | --- | --- |
| <固定 id> | <执行前约定> | <六种状态之一> | <实际内容> | <日志、样本或原因> |

- 总结：<各状态分别计数>
- 限制与后续：<未覆盖范围、阻塞解除条件>
- 人工审查：<审查人、日期、结论与依据>
```

真实 Skill 对照还需保存脱敏输入、目标 revision、评价方法、时间/资源成本和退化项。结构检查、脚本回归和 Agent 行为评测分别报告；没有真实对照时保持未验证。Kernel 示例见 [Skills 使用样例](skills.md#kernel-优化交付示例)，建设路线见 [RSI 设计](rsi-design.md#9-落地路线图与验收标准)。

<a id="validation"></a>

## 领域验证矩阵

普通文档或无行为影响的配置维护不要求 GPU。行为变更先说明输入输出、状态、执行路径和支持范围，使用目标项目现有测试和独立 reference。

<a id="training"></a>

### 训练与 RL

| 变更 | 主要验证 | 按影响补充 |
| --- | --- | --- |
| 模型结构与注册 | 加载、forward、loss、参数与配置 | 多步训练、模型指标 |
| 数据与 packing | 样本、mask、position、label 对齐 | 分布统计与吞吐 |
| 并行与通信 | rank 映射、进程组、多卡行为 | 多节点、拓扑、超时与故障 |
| 优化器与训练状态 | 更新公式、保存恢复 | 多步数值与长跑稳定性 |
| Checkpoint | 保存、加载、断点恢复 | 版本兼容、重新分片、异常恢复 |
| RL rollout / reward | token、logprob、采样、终止与 verifier | 多轮交互、权重同步、异步流程 |

<a id="inference"></a>

### 推理与服务

| 变更 | 主要验证 | 按影响补充 |
| --- | --- | --- |
| 模型接入 | 权重映射、processor、forward、注册 | 精度、长上下文、在线服务 |
| KV Cache | 分配、回收、页表与状态生命周期 | Prefix Cache、并发、跨进程传输 |
| 调度器 | 队列、状态转换、抢占与批处理 | 混合请求、突发负载、公平性与尾延迟 |
| 量化 | 层级误差、输出与异常输入 | 模型质量、长上下文、性能 |
| 分布式推理 | 多 rank、通信顺序、错误传播 | 多节点、规模与故障恢复 |
| API / 多模态 | Schema、默认值、阶段协议、取消与释放 | 旧客户端、背压、同步和端到端质量 |

模型质量评测固定 harness、数据划分、样本数、计分方式以及实际生效的 sampling 和 chat-template 设置。不同 harness 或生成设置的分数不能直接归因于代码优劣。

<a id="kernels"></a>

### Kernel 与编译器

| 变更 | 主要验证 | 按影响补充 |
| --- | --- | --- |
| CUDA/Triton 等 Kernel | 编译、reference、shape/dtype/stride 边界 | 梯度、内存检查、多架构、性能 |
| Kernel 选择或迁移 | 调用覆盖、选择逻辑、支持范围 | 打包、旧路径、模型级结果 |
| Compiler IR/Pass | IR 与语义回归 | 多 Target、代码生成、执行结果 |
| 公共 C++/Python 接口 | 编译或导入、单元与接口测试 | ABI/API、依赖版本、生成文档 |

Kernel 契约至少明确数学语义、张量约束、边界行为、设备/stream/graph 条件和集成回退。验证依次为编译执行、数值与梯度、模型集成、真实 shape 性能；随机输入通过不能替代模型级验证。

## 性能诊断

- 先保存无 profiler 基线，只采集回答当前问题所需的活动、rank 和代表性请求，区分启动、编译与稳态。
- PyTorch Profiler 用于算子/形状/调用栈，Nsight Systems 用于 CPU/API/GPU/通信时间线，Nsight Compute 用于单 Kernel 细节，Triton Proton 需核对后端与 graph 支持。
- trace 用于解释现象，采集会改变调度、同步、显存和延迟；Kernel 时间之和不等于请求延迟。
- 根据 trace 提出假设，退出采集后用相同负载做受控 A/B，报告原始样本、波动和未覆盖范围。

### 编译优化：先测量再选择区域

固定 eager、当前编译路径和候选策略，确认真实 backend 与精度，区分冷编译、重编译、稳态墙钟和 launch 开销。选择能捕获收益的最小区域，记录 shape/调用点/no_grad 变体，不能只提高编译上限掩盖重编译增长。按影响验证 forward/backward、重计算、TP/EP 和普通 launch/CUDA Graph replay。

### 本仓离线工具

对照逐 rank 报告时先检查 `coverage.errors`、`duplicates_skipped` 和 `primary.window`，再核对 `primary.conservation.ok`。时间守恒仅说明分项与选中窗口一致，不能证明窗口覆盖完整更新。缺少步骤标注时，GPU 活动跨度可能漏掉首尾等待。

- [autoresearch](../autoresearch/README.md)：逐 rank 计算、通信、Host、内存和流水线分析。
- [LLM profiler Skill](../.agents/skills/llm-torch-profiler-analysis/SKILL.md)：Kernel 归属、重叠与融合线索。
- [CUDA Graph trace 整理](../.agents/skills/llm-torch-profiler-analysis/references/cuda-graph-trace.md)：生成显示副本，不改变原始证据。

性能诊断方法参考 [vLLM 固定版本](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/docs/contributing/profiling.md)。编译方法的参考版本见[清单](skill-catalog.md#上游参考)。本仓未据此宣称设备采集或性能收益。

批量评测应为每次运行和每个项目保留稳定 ID、命令、环境、原始结果与失败原因。独立项失败后可以继续，共享环境损坏时停止受影响项并记 blocked；smoke 不能更新完整评测基线，返回 0 不能替代结果完整性检查。
