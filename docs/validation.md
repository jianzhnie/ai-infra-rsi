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
- 正式测量至少三次，样本数与 repeats 一致且关闭 profiler；主指标原始样本位于 `raw_metrics.samples`。
- `objective.constraints` 约束双方，约束实测值放在 `raw_metrics.constraint_metrics`。
- `objective.acceptance` 可预设最小相对改善和最大相对波动；输出 accepted/rejected/inconclusive 仍需复测与人工晋级。

环境 hash 只表示字段一致，不证明环境真实。吞吐跨窗口用 `sum(work)/sum(time)`，请求延迟分位数从原始请求计算，不能平均多个 P99。

## 离线分析命令

统一入口只读取已有 JSON，不连接服务或执行任务：

| 领域 | 命令 | 关键契约 |
| --- | --- | --- |
| Serving | `python3 -m autoresearch.performance serving requests.json --window-seconds 60 --slo slo.json` | 原始请求计算 TTFT/TPOT/latency 和 SLO goodput；失败请求测量为 null |
| Serving 曲线 | `... serving-curve curve.json` | 同一 SLO 下使用原始摘要，核对达标请求数和输出吞吐，TPOT 样本数与单 token 排除数之和必须等于成功请求数，不拟合未测容量 |
| Serving 容量 | `... serving-capacity capacity.json` | 仅从满足目标的实测点选择最低成本 |
| KV cache | `... kv-cache kv.json` | prefix hit 与 block utilization；不证明输出正确或请求隔离 |
| Speculative | `... speculative-decoding speculative.json` | 包含 draft、verification 和回退全成本；输出未知为 inconclusive |
| Kernel Fusion | `... kernel-fusion fusion.json` | 联合流量、launch、forward/backward 和候选延迟 |
| Graph | `... graph-execution graph.json` | capture 不摊入稳态 speedup，shape 局部结果不外推 |
| 量化 | `... quantization quantization.json` | 联合质量方向、真实 backend、速度和显存 |
| MFU/HFU | `... mfu mfu-ledger.json` | 使用显式 FLOPs 账本和 sourced peak，不用 `6N` 猜测 |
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
