# 任务契约与验证报告

先约定任务目标、目标 revision、允许修改与执行范围、验收条目和资源预算；执行后逐项补充结果。报告不授权运行命令，也不代替人工审查。

使用 JSON version 1：根字段为 `task_id`、`objective`、`revision` 和 `criteria`。每项 criterion 包含唯一 `id`、`expected` 和 `status`。状态只允许 passed、failed、not_run、not_applicable；执行项必须提供 evidence 对象（command、result、artifact），未执行或不适用项提供 reason。保留失败和未执行项，不从报告中删除。

运行 `python scripts/task_results.py validate <report.json>` 检查结构。验证器不会执行命令、打开产物或证明证据真实性；人工需核对日志与实际代码版本。工作区未提交时记录基准 commit、diff 或源码 hash，不能仅以分支名代表候选。

训练性能任务可从[任务描述模板](templates/training-optimization-task.md)填写输入、授权和预算；模板不替代执行前固定的验收契约。

## 性能与环境

性能证据另行记录 baseline/candidate、模型与输入 revision、硬件数量和拓扑、驱动/runtime/compiler/framework 版本、dtype、shape、并发与并行配置、计时边界、缓存和 graph 模式、warmup、重复次数、原始样本及波动。禁止把 profiler 数据直接代替正式 benchmark。环境指纹只采集明确列出的非敏感字段，不保存全部环境变量或凭证。

性能记录字段的合成示例见 `tests/test_benchmark.py` 的 `sample()` 和 `sample_v2()`，仅用于格式测试，不是硬件测量。运行 `python scripts/validate_benchmark.py <report.json>`。v1 保持原 latency 单位、重复样本、不同 revision 和固定环境字段行为，输出 median、范围和环境 SHA-256。

Benchmark v2 支持 `effective_tokens_per_second`、`mfu`、`goodput`、`latency` 和 `peak_memory_bytes`，由 `objective.direction` 明确 maximize/minimize。根字段为 `version`、`task_id`、`objective`、`workload`、`measurement`、`arms`；arms 依次包含 baseline 和 candidate，每个 arm 记录 `code_revision`、64 位十六进制 `config_hash`、环境产物路径和实际环境，因此允许同 commit 不同配置，但两者标识不能完全相同。正式测量至少三次，样本数与 repeats 一致且关闭 profiler。

v2 的主指标原始样本位于 `raw_metrics.samples`，单位由指标注册表限定；goodput 等允许合法零值，latency 必须为正。`objective.constraints` 同时约束双方，主指标以外的实测约束值放在 `raw_metrics.constraint_metrics`。`objective.acceptance` 可预先设置 `minimum_relative_improvement` 和 `max_relative_spread`。校验器输出双方统计、逐 arm 环境 hash、相对改善、波动、约束结果以及 accepted/rejected/inconclusive；accepted 仍需独立复测与人工晋级，不表示真实设备性能已验证。

环境 hash 表示字段一致性，不证明环境真实或完整；硬件证据仍需实际采集。吞吐跨窗口用 `sum(work)/sum(time)` 聚合，请求延迟分位数从原始请求计算，不能平均多个 P99。

## Serving 原始请求与 SLO goodput

每个请求记录 `request_id`、`status`、`ttft_ms`、`latency_ms`、`output_tokens`。failed/timeout 的测量字段为 null；成功请求至少一个 output token。TPOT 仅对输出 token 数大于一的请求计算，若 SLO 包含 TPOT，单 token 请求不满足该约束。

使用以下命令从原始请求计算 p50/p95/p99、失败数、输出 tokens/s 和满足全部 SLO 的 goodput，不平均多个窗口的 P99：

```bash
python3 scripts/analyze_performance.py serving requests.json --window-seconds 60 --slo slo.json
```

SLO 文件包含可空的 `max_ttft_ms`、`max_tpot_ms`、`max_latency_ms`。固定到达模型、输入/输出分布、采样、缓存和资源后，将多次独立窗口的 goodput 原始值交给 Benchmark v2；格式校验不证明请求或服务日志真实。

多到达率调度比较将每点的 `label`、`arrival_rate_rps` 和上述完整汇总组成数组，运行 `python3 scripts/analyze_performance.py serving-curve curve.json`。输出逐点 goodput/arrival、失败率、吞吐、p99 和最佳观测点；该点不是容量估计，未测到达率不得插值宣称结果。

容量选择另记录目标 goodput，以及每个实测配置的设备数、每设备小时成本、goodput 和输出 tokens/s，运行 `python3 scripts/analyze_performance.py serving-capacity capacity.json`。工具仅从满足目标的实测点选择最低小时成本，并计算 cost/1M output tokens；无满足点时明确返回，不外推设备数。

## Kernel Fusion

逐 workload 记录 baseline/fused 延迟、理论字节流量、launch 数、forward_status 和 backward_status，运行 `python3 scripts/analyze_performance.py kernel-fusion fusion.json`。输出 speedup、bytes saved、launches removed 和门禁。

forward/backward failed 或候选更慢为 rejected，必需验证 not_run 为 inconclusive；仅推理可将 backward 标为 not_applicable。launch 减少和局部 speedup 都不代替实际执行路径及端到端验证。

## 精度与量化

逐 workload 记录 dtype、baseline/candidate 延迟和质量、质量阈值/方向、backend_verified、实际 Kernel 路径及双方峰值字节，运行 `python3 scripts/analyze_performance.py quantization quantization.json`。质量值可为负，maximize/minimize 分别解释阈值。

backend 未验证、质量失败或候选不慢于 baseline 为 rejected；质量证据缺失为 inconclusive。训练另验梯度/master/optimizer、loss 和恢复，推理另验输出与完整 goodput，局部加速不能替代这些门禁。

## Speculative Decoding

逐 workload 记录 baseline/speculative 全耗时、drafted/accepted tokens、target forward calls 和可空 `outputs_match`，运行 `python3 scripts/analyze_performance.py speculative-decoding speculative.json`。speculative 耗时必须包含 draft、target verification、调度、传输和回退。

输出接受率、每 target 调用接受 token、端到端 speedup 和门禁。接受率为零合法；输出 false 或候选不慢于 baseline 为 rejected，未知输出为 inconclusive，不能仅凭高接受率宣称加速。

## Graph capture/replay

逐 shape 记录 `shape_key`、eager/replay/capture 毫秒、fallback 次数、双方峰值字节和可空的 `outputs_match`，运行 `python3 scripts/analyze_performance.py graph-execution graph.json`。输出 speedup、capture、显存增量和 accepted/rejected/inconclusive。

capture 不摊入稳态 speedup；输出 false 或 replay 不慢于 eager 为 rejected，输出证据 null 为 inconclusive。shape 局部 accepted 不代表完整 update、RL iteration 或 Serving goodput 通过。

## KV cache 命中与 block 利用率

以全局 `block_size` 和逐请求 `request_id`、`prefix_tokens`、`cached_prefix_tokens`、`sequence_tokens`、`allocated_blocks` 记录 KV 观察，运行 `python3 scripts/analyze_performance.py kv-cache kv.json`。输出 prefix hit ratio、allocated/unused tokens 和 block utilization；零总前缀的 hit ratio 为 null。

cached prefix 不能超过 prefix，allocated blocks 必须容纳 sequence。统计不证明 cache correctness、请求隔离或输出一致，优化仍需独立数值、preemption/长上下文和完整 Serving A/B。

## 模型 MFU/HFU 账本

MFU 使用完整窗口的理论有效模型 FLOPs，不包含额外重计算；HFU 使用实际执行 FLOPs，包含重计算。输入记录 `effective_tokens`、`wall_seconds`、`theoretical_model_flops`、可空的 `actual_executed_flops`、逐设备 `device_peak_flops_per_second` 和 `peak_source`：

```bash
python3 scripts/analyze_performance.py mfu mfu-ledger.json
```

输出 MFU、HFU 或 unknown、全局/每设备有效 tokens/s 和每有效 token 理论 FLOPs。dense、MoE 与长序列的 FLOPs 账本由调用者根据真实模型建立，工具不使用 `6N` 猜测，也不验证峰值或日志真实性。

## MoE 负载分布

逐 expert 记录 post-routing、capacity drop 前的 `expert`、`rank`、`node`、`tokens`，每个 expert 只能有一条 owning 记录。以下命令汇总 expert/rank 的 mean、p95、max/mean、CV 和热点：

```bash
python3 scripts/analyze_performance.py moe-load moe-load.json
```

全零负载的比值为 null。没有 source-rank 记录时跨节点流量为 unknown，不能从 owning rank 推测。路由策略、top-k、capacity 或辅助损失变化属于算法候选，必须与纯系统优化分开验证；完整 T02 还需 token/weight/grad 守恒和 backward。

## Context Parallel 负载

记录 `sequence_tokens`、`cp_size` 和逐 rank `query_tokens`、`key_tokens`、`causal_work_units`，运行 `python3 scripts/analyze_performance.py context-parallel cp.json`。query token 总和必须等于 sequence，rank 必须完整且从 0 连续编号。

输出 causal work max/mean 和 CV，区分 token 均衡与实际计算均衡。统计不证明 mask/position 正确性；CP 候选还需通信、变长、forward/backward、loss/grad 和恢复验证。

## Pipeline 调度下界

记录 `micro_batches`、逐 stage `stage_times_ms` 和 `measured_update_ms`，运行 `python3 scripts/analyze_performance.py pipeline-schedule pipeline.json`。`max(stage) × micro_batches` 是关键路径下界，不是精确 bubble；输出未分解的 fill/drain、通信、负载不均和其他开销。

实测 update 低于下界表示记录不一致。调度候选必须固定 GBS/GA、验证梯度和恢复，并用逐 rank 区间继续归因。

## RL rollout 资源成本

逐 workload 记录 policy version、actor/rollout 设备数、wall seconds、生成/接受/过期样本和 reward semantics hash，运行 `python3 scripts/analyze_performance.py rl-rollout rollout.json`。输出生成/接受速率、accepted samples/device-hour 和 stale ratio，设备成本包含 actor 与 rollout。

accepted=0 合法，accepted+stale 不得超过 generated。该指标用于资源候选比较，不代替训推一致性或完整 iteration 验收。

## RL 完整 iteration

每轮记录显式 `start_ms/end_ms`、`policy_version`、生成/接受/过期样本数，以及 rollout、reward、logprob、update、weight_sync 五阶段区间。所有阶段必须处于 iteration 边界内，避免把工作移到计时之外；重叠阶段使用区间并集，不能直接相加。

```bash
python3 scripts/analyze_performance.py rl-iteration iterations.json
```

输出逐轮 wall/union/idle、accepted samples/s 和 stale ratio。accepted=0 合法，generated=0 时 stale ratio 为 null。优化须固定 rollout n、生成预算、奖励与 policy freshness，局部 rollout 加速不能代替完整 iteration A/B。

## 受控实验账本

每个候选以一行 JSON 记录在 `experiments.jsonl`，字段包括实验/父实验 ID、假设、Skills、代码/config/environment/workload 标识、命令与指标/正确性产物、状态、成本、采用决策、原因和 rollback。状态为 planned/running/passed/failed/blocked/inconclusive，采用决策独立记录 accepted/rejected/not_decided；passed 必须有指标和正确性产物，失败记录不得删除。

预算文件包含 `max_experiments`、`max_device_hours`、`max_wall_seconds`。以下命令只校验账本并计算停止条件，不启动或停止作业：

```bash
python3 scripts/validate_experiments.py experiments.jsonl --budget budget.json
```

已有 running 或任一预算达到上限时 `can_start=false`，不得开始新实验。账本和预算通过不证明产物真实性，也不替代独立复测与人工晋级。

## Skill 回归与人工晋级

真实任务样例保存原始输入、失败证据、预期行为、允许操作、资源需求与评价方法；不把期望答案直接泄露给执行者。代码检查、脚本回归与 Agent 行为评测分别报告。尚未执行真实 Agent 对照时标记未验证，不以结构测试宣称 Skill 有效。

候选规则或 Skill 改进比较同一任务集的完成情况、正确性、时间/资源成本和退化项；同时记录根因分类，避免把环境或任务定义问题归因于 Skill。人类审查证据及适用范围后决定接受、继续试验、拒绝或回滚。晋级不自动修改规则或发布代码；只有候选量和跨项目汇总需求真实增长后，再考虑自动评估服务。先积累可复现样例，再评估基础设施。

## 建设状态

| 优先级 | 当前落点 | 尚需完成 |
| --- | --- | --- |
| P0 任务与证据格式 | 结构验证器及负例测试 | 真实任务中的格式试用与证据复核 |
| P0 Skill 和适配回归 | YAML 解析、发现名称、资源链接、索引、共享链接及生成一致性测试 | 新客户端版本的实际加载验证 |
| P0 工具边界 | 检查失败聚合、安装路径和 ZIP 边界、回滚、保留元数据冲突与链接拒绝回归 | 随实际缺陷继续增加有效用例，不宣称穷尽 |
| P1 真实任务回归集 | 已定义样例输入、资源与评价要求 | 可复现样例文件与真实 AI Infra 设备失败、Agent 对照仍待采集 |
| P1 性能环境规范 | 已实现 v1 latency 与 v2 多指标校验、逐 arm 环境 hash、配置标识、硬约束和噪声判定 | 在目标硬件上验证与归档报告；真实 Agent 对照尚未执行 |
| P2 人工晋级 | 已定义对照、成本与退化审查原则 | 真实候选的独立评估记录；尚无自动晋级服务 |

元数据解析依赖开发依赖 PyYAML；不对未知客户端字段施加统一白名单，避免误拒绝合法上游元数据。静态资源与客户端适配测试由统一 pytest 入口运行，不能证明 Agent 会正确执行技能。

## 固定验收与候选比较

执行前独立保存 contract：`task_id`、`objective` 和仅含 `id`、`expected` 的 criteria。执行报告不得省略或改写约定条目。契约文件由具体任务提供；当前仓库未提供可用的任务契约样例，真实任务还须记录授权范围、输入、资源和失败依据。

```bash
python scripts/task_results.py validate result.json --contract contract.json
python scripts/task_results.py compare contract.json baseline.json candidate.json
```

比较器要求两个结果分别匹配同一契约且 revision 不同，输出状态变化、原通过项的退化、候选失败及未验证项。合法比较返回成功仅表示格式与契约匹配，不表示候选通过验收。它不检验证据真实性、成本或统计显著性，也不会执行证明脚本、写回规则或晋级。

人工评审记录以下字段后再决定：候选与基准 revision、contract 及输入标识、比较结果与原始日志位置、正确性和性能变化、时间/费用/设备成本、适用范围、残余风险、审查人、日期、结论（接受/拒绝/继续试验）与理由。候选 failed 或 not_run 项不能靠省略或变成 not_applicable 消失；不适用需审查理由，必要时修订契约并重新比较双方。

当前已提供契约绑定与比较工具，尚无真实 Agent 候选晋级记录。结构和状态检查是人工评估的输入，不能伪装成人工批准。

## Validation Report 状态与模板

人工报告使用六种状态，避免把所有未执行情况合并为“跳过”：

| 状态 | 含义 | 当前 JSON v1 映射 |
| --- | --- | --- |
| passed | 已执行且达到预先约定的验收条件 | passed，附 evidence |
| failed | 已执行但未达到验收条件，包括运行失败 | failed，附 evidence |
| skipped | 适用，但按已约定的选择/预算策略主动跳过 | not_run，reason 写明 skipped 及策略依据 |
| blocked | 因依赖、设备、权限或输入缺失而无法执行 | not_run，reason 写明 blocked 及阻塞条件 |
| not_run | 适用但尚未执行，未归入前述两类 | not_run，附原因 |
| not_applicable | 不在本次变更的适用范围内 | not_applicable，附范围依据 |

JSON v1 不接受 skipped/blocked 字面值；检查编排器的结果 JSON 是另一协议，不能直接当作任务报告。映射只保持兼容，原始详细状态和原因必须在人工报告中保留；未执行不计为通过。

```markdown
# Validation Report
- 任务：<task_id、目标、契约位置、允许操作>
- 版本：<目标代码 revision/diff、Skill revision、客户端及精确版本>
- 环境：<OS、依赖、设备、输入版本；无设备任务注明不适用>

| 验收项 | 预期行为 | 状态 | 实际命令与结果 | 证据位置 / 原因 |
| --- | --- | --- | --- | --- |
| <固定 criterion id> | <执行前约定> | <六种状态之一> | <实际执行内容，未执行则注明> | <日志、原始样本，或未执行依据> |

- 总结：<通过、失败、跳过、阻塞、未运行、不适用分别计数>
- 限制与后续：<未覆盖范围、阻塞解除条件、失败处理>
- 人工审查：<审查人、日期、结论与依据；未审查则标记待审查>
```

模板不是执行记录，占位符不构成证据。Kernel 任务的输入与性能交付示例见 [Skill 使用样例](skill-examples.md#kernel-优化交付示例)。阶段交付与完成条件统一见 [RSI 路线图](RSI_DESIGN.md#9-落地路线图与验收标准)，本页建设状态表记录具体实现缺口，不另设一套阶段完成标准。

## 批量评测的结果管理

每次运行建立独立记录，每个评测项使用稳定标识并保存实际命令、代码/模型/输入 revision、环境、执行状态、原始结果位置和失败原因；多轮结果分别保留，注明样本数和汇总方法，不以首轮替代多轮统计。

单项失败后可继续资源与状态均独立的后续项，保留失败项及非成功的整体结论。共享环境损坏、设备故障或前置项失败影响后续可信度时停止受影响项并记为 blocked，不盲目继续。复跑关联原 run/item，保留原失败记录，不覆盖成一次成功。

smoke 与完整评测分别记录模式、数据子集、样本数及参数差异。smoke 仅证明所测范围可运行，不能更新正式完整评测基线或声称完整质量通过。批量执行结束报告成功、失败、阻塞和未运行项，并验证日志、原始结果与汇总一致；命令返回 0 不足以证明所有结果存在或满足验收。

规则提炼自 SGLang-Omni running-eval-suite，固定来源、许可与本地适配见[来源记录](../.agents/skills/code-reviewer/references/sglang-omni/UPSTREAM.md)。只采用结果管理方法，不迁入 runner、自动改表或自动提交；记录规范不授予启动评测、使用设备或发布结果的权限。
