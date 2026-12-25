# Skills：选择、使用与维护

先读目标仓库指令和实际调用路径，再加载最少量的适用 Skill。读取 Skill 不授权启动训练、服务、GPU、安装依赖或对外操作。完整名称、来源和 Workflow 依赖见[生成的清单](skill-catalog.md)。

## 任务路由

| 任务 | 首选入口 | 关键边界 |
| --- | --- | --- |
| GPU Infra → Ascend、A5 → A3 | [port-infra-to-ascend](../.agents/skills/port-infra-to-ascend/SKILL.md) | 按依赖选分支，见[验收表](../.agents/skills/port-infra-to-ascend/references/acceptance.md) |
| 提取算法语义与梯度参考 | [define-accelerator-reference](../.agents/skills/define-accelerator-reference/SKILL.md) | 固定输入和容差 |
| PyTorch 设备与框架插件迁移 | [port-framework-to-ascend](../.agents/skills/port-framework-to-ascend/SKILL.md) | 隔离后端与回退 |
| NCCL / NVSHMEM 迁移 | [port-communication-to-ascend](../.agents/skills/port-communication-to-ascend/SKILL.md) | 检查计数单位与远端完成 |
| 训练、RL、推理或多模态行为变更 | [training-inference-change](../.agents/skills/training-inference-change/SKILL.md) | 只读取受影响契约和参考 |
| 新模型接入 | [onboard-model](../.agents/skills/onboard-model/SKILL.md) | HF 配置、索引、融合键映射与分模式验收 |
| 完整训练 update / MFU | [optimize-training-throughput](../.agents/skills/optimize-training-throughput/SKILL.md) | 组合入口，按诊断加载专项 |
| 完整 RL iteration | [profile-rl-iteration](../.agents/skills/profile-rl-iteration/SKILL.md)、[optimize-rl-throughput](../.agents/skills/optimize-rl-throughput/SKILL.md) | accepted samples、freshness、训推一致性 |
| MoE 系统 | [optimize-moe-system](../.agents/skills/optimize-moe-system/SKILL.md) | dispatch/GEMM/combine、负载与守恒 |
| Serving benchmark 与优化 | [benchmark-serving](../.agents/skills/benchmark-serving/SKILL.md)、[optimize-inference-serving](../.agents/skills/optimize-inference-serving/SKILL.md) | 固定负载、质量和 SLO goodput |
| Serving 调度与容量 | [optimize-serving-scheduler](../.agents/skills/optimize-serving-scheduler/SKILL.md)、[plan-serving-capacity](../.agents/skills/plan-serving-capacity/SKILL.md) | 多条实测曲线，不外推未测容量 |
| KV、Graph、Speculative、量化 | [optimize-kv-cache](../.agents/skills/optimize-kv-cache/SKILL.md)、[optimize-graph-execution](../.agents/skills/optimize-graph-execution/SKILL.md)、[optimize-speculative-decoding](../.agents/skills/optimize-speculative-decoding/SKILL.md)、[optimize-precision-and-quantization](../.agents/skills/optimize-precision-and-quantization/SKILL.md) | 局部指标不能替代输出与端到端门禁 |
| Kernel 端到端优化 | [optimize-kernel-end-to-end](../.agents/skills/optimize-kernel-end-to-end/SKILL.md)、[kernel-microbenchmark](../.agents/skills/kernel-microbenchmark/SKILL.md) | 真实 shape、独立 reference、micro 到模型验证 |
| Triton / FlashInfer / SGLang Kernel | [triton-kernel-writing](../.agents/skills/triton-kernel-writing/SKILL.md)、[flashinfer-add-cuda-kernel](../.agents/skills/flashinfer-add-cuda-kernel/SKILL.md)、[sglang-kernel-organization](../.agents/skills/sglang-kernel-organization/SKILL.md) | 框架接口按目标 checkout 核实 |
| Ascend 优化与移植 | [ascend-kernel-optimization](../.agents/skills/ascend-kernel-optimization/SKILL.md)、[port-kernel-to-ascend](../.agents/skills/port-kernel-to-ascend/SKILL.md) | 先探测能力，不继承其他芯片结论 |
| 已有 PyTorch trace | [llm-torch-profiler-analysis](../.agents/skills/llm-torch-profiler-analysis/SKILL.md) | 默认离线，trace 不代替 benchmark |
| HCCL 前向尾延迟 | [ascend-profiling](../.agents/skills/ascend-profiling/SKILL.md)、[ascend-profiler-analysis](../.agents/skills/ascend-profiler-analysis/SKILL.md)、[optimize-graph-execution](../.agents/skills/optimize-graph-execution/SKILL.md) | 按步号复核屏障后间隔、分发与回传，另做无采集对照和长稳 |
| Ascend 离线产物 | [ascend-profiler-analysis](../.agents/skills/ascend-profiler-analysis/SKILL.md) | 先核对 schema，本仓无通用 DB parser |
| 通信或统一瓶颈归因 | [profile-collective-communication](../.agents/skills/profile-collective-communication/SKILL.md)、[diagnose-performance-bottleneck](../.agents/skills/diagnose-performance-bottleneck/SKILL.md) | 区分到达等待、通信与重叠区间 |
| 有预算的实验与比较 | [run-bounded-optimization-loop](../.agents/skills/run-bounded-optimization-loop/SKILL.md)、[compare-performance-runs](../.agents/skills/compare-performance-runs/SKILL.md) | 固定契约、原始样本、噪声和回滚 |
| SGLang 专项排障与一致性 | [sglang-distributed-hang-debugging](../.agents/skills/sglang-distributed-hang-debugging/SKILL.md)、[sglang-kl-consistency-test](../.agents/skills/sglang-kl-consistency-test/SKILL.md) | 目标版本和阈值分别核实 |
| 只读审查、安装与 Shell 检查 | [code-reviewer](../.agents/skills/code-reviewer/SKILL.md)、[install-skill-from-github](../.agents/skills/install-skill-from-github/SKILL.md)、[shell-check](../.agents/skills/shell-check/SKILL.md) | 不自动修复、执行下载代码或证明业务正确 |

`pytorch-compiler-debugging`、`transformers-type-checking`、`vllm-model-recipes`、`vllm-model-microbenchmark` 等按明确目标框架调用，不作为通用必读项。

## Ascend 迁移专项路由

[17 个子命令与对应流程](../.agents/skills/port-infra-to-ascend/references/acceptance.md)共用[迁移工具](../autoresearch/README.md#ascend-migration)。先读专项输入，再按版本归档结果。

跨节点通信先用 [nccl-to-hccl](../.agents/skills/nccl-to-hccl/SKILL.md) 检查矩阵、空 rank、载荷往返和 MoE 前向，按[长稳验收说明](../.agents/skills/nccl-to-hccl/references/multinode.md)留存时间与内存证据。业务路由槽另用 [distributed-validation](../.agents/skills/distributed-validation/SKILL.md) 检查，负载匹配后再做 [迁移回归判定](../.agents/skills/compare-performance-runs/SKILL.md#迁移回归判定)。

## 训练优化专项路由

按已有证据选择下列训练技能。处于 experimental 的任务需复核当前框架和设备能力。

| 问题 | Skill | 验证重点 |
| --- | --- | --- |
| 硬件、拓扑、NUMA、开关不生效 | [discover-training-system](../.agents/skills/discover-training-system/SKILL.md) | 实际进程、环境与执行路径 |
| 并行布局、micro-batch、GA | [choose-parallel-layout](../.agents/skills/choose-parallel-layout/SKILL.md) | 合法进程组、逐 rank 内存、完整 update |
| PP 调度与 stage 偏斜 | [optimize-pipeline-schedule](../.agents/skills/optimize-pipeline-schedule/SKILL.md) | 下界非精确 bubble，梯度与恢复 |
| 长上下文 CP | [optimize-context-parallel](../.agents/skills/optimize-context-parallel/SKILL.md) | causal work、mask/position、通信 |
| 慢 rank 与完整 update | [profile-whole-update](../.agents/skills/profile-whole-update/SKILL.md) | 同 rank/step，重叠阶段不相加 |
| OOM 与状态驻留 | [manage-memory-lifetimes](../.agents/skills/manage-memory-lifetimes/SKILL.md) | allocator 外内存、延迟初始化、恢复 |
| 重计算 | [recompute-policy](../.agents/skills/recompute-policy/SKILL.md) | 生命周期、互斥配置、时间/显存 |
| MoE dispatch/combine | [moe-ep-communication](../.agents/skills/moe-ep-communication/SKILL.md) | 路由语义、通信与合并数值 |
| MoE 热点与偏斜 | [optimize-moe-load-balance](../.agents/skills/optimize-moe-load-balance/SKILL.md) | p95、max/mean、CV、拓扑 |
| 通信 overlap | [optimize-communication-overlap](../.agents/skills/optimize-communication-overlap/SKILL.md) | 依赖、暴露通信、内存和数值 |
| 数据路径与 offload | [optimize-data-path](../.agents/skills/optimize-data-path/SKILL.md) | 数据契约、传输依赖、完整窗口 |
| 训练 Kernel | [optimize-training-kernels](../.agents/skills/optimize-training-kernels/SKILL.md) | 真实路径、forward/backward、模型验证 |
| 语义审查 | [verify-training-semantics](../.agents/skills/verify-training-semantics/SKILL.md) | 不变量、容差和禁止捷径 |
| Checkpoint 与恢复 | [validate-training-lifecycle](../.agents/skills/validate-training-lifecycle/SKILL.md) | 新进程恢复、轨迹、导出（适用时） |
| 从任务提炼改进 | [improve-optimization-skills](../.agents/skills/improve-optimization-skills/SKILL.md) | 可复现证据、反例、[留出任务对照](validation.md#留出任务对照)和人工评审 |
| 结构化模型动作 | [model-action-protocol](../.agents/skills/model-action-protocol/SKILL.md) | 协议参考，不提供执行器 |

## 场景路由

复制[场景模板](templates/performance-scenario.json)，填写 `domain`、`objective`、`hardware`、`has_baseline`、`symptoms` 和 `budget`，运行：

```bash
python3 -m autoresearch.workflow.scenario scenario.json
```

| domain | 可用 symptoms |
| --- | --- |
| training | model_onboarding、parallel_search、config_invalid、low_mfu、oom、activation_peak、pp_bubble、long_context、communication_exposed、host_bound、kernel_bound、precision_candidate |
| serving | model_onboarding、serving_sweep、high_ttft、high_tpot、p99、low_goodput、kv_pressure、host_bound、capacity_planning、speculative_candidate、precision_candidate |
| rl | slow_iteration、rollout_bound、actor_bound、weight_sync、policy_staleness、communication_exposed |
| moe | expert_imbalance、dispatch_bound、expert_compute_bound、communication_exposed、precision_candidate |
| kernel | kernel_slow、fusion_candidate、ascend_port、ascend_tuning、memory_bound、precision_candidate |

新模型使用 `model_onboarding`，可与训练 `parallel_search` 或推理 `serving_sweep` 组合。出现 `preflight` 时先检查模型或布局，再采集或复核可比基线。即使 `has_baseline=true`，单独请求 `parallel_search` 的下一步也应是 `screen_parallel_layouts_then_validate_baseline`。同时存在配置错误或新模型接入时，先完成相应预检。示例输入和命令见[模型接入与配置筛选](../autoresearch/README.md#模型接入与配置筛选)。

首次移植昇腾算子用 `kernel + ascend_port`，先核实软件栈、独立参考和目标实现。即使已有源设备基线，下一步仍为 `verify_ascend_port_before_benchmark`。已验证的后端调优使用 `ascend_tuning`。原先依赖 `ascend_port` 同时列出调优步骤的调用方，改为同时传入这两个症状，移植通过后再进入调优。

场景路由支持上表所列的五类性能任务，其余任务直接查领域清单。路由只生成加载顺序，不执行任务。同一 Skill 只在首次使用的阶段出现，后续阶段复用其证据。`specialists` 为空表示主流程或其他阶段已覆盖该症状。

- `config_invalid` 先检查训练系统与配置语义。即使同时接入模型或搜索布局，也要在测基线前完成预检。
- `oom` 先核对分配和释放，确认激活主导后加 `activation_peak`。算子 `memory_bound` 看实际字节、缓存和带宽，有可消除的中间读写再加 `fusion_candidate`。
- `high_tpot` 先定位解码关键路径。证据指向缓存压力时加 `kv_pressure`，已有推测解码候选时加 `speculative_candidate`。
- MoE 先记录专家分布，按业务选择训练更新或服务请求作为基线，不默认推断为训练。
- `host_bound` 在训练中检查数据供应，在服务中检查请求调度。两者都需核对图执行和主机下发。
- `rollout_bound` 由 RL 主流程处理资源分配，服务基准只测生成阶段。策略过期优先核对权重与训推一致性。

## 入口合并与分工

按[领域清单](skill-catalog.md)选取主入口。跨域工作先确定最终验收指标，再按缺失证据调用专项。单个明确问题直接进入专项，无需加载整条工作流。

| 领域 | 首先判断 | 选择与交接 |
| --- | --- | --- |
| Ascend 移植与诊断 | 静态补丁还是运行验证 | `pytorch-to-ascend` 并入[框架迁移](../.agents/skills/port-framework-to-ascend/SKILL.md#pytorch-补丁预览)。环境盘点、设备探针、采集和离线分析按权限分开。 |
| 分布式与 MoE | 路由偏斜还是链路等待 | 先量化 expert 分布，再查通信到达偏差。只有暴露通信占关键路径时才优化重叠。 |
| 工程与技能维护 | 只读审查还是修改源码 | `code-reviewer` 负责报告，SGLang 清理和 Transformers 类型修复按目标仓库分别执行。 |
| 强化学习 | 定位等待还是调资源 | `profile-rl-iteration` 定位阶段，`optimize-rl-rollout` 并入[整轮优化](../.agents/skills/optimize-rl-throughput/SKILL.md#rollout-调优)，以有效样本和策略时效验收。 |
| 性能度量与实验 | 检查退化还是接受候选 | `performance-regression` 并入[性能比较](../.agents/skills/compare-performance-runs/SKILL.md#迁移回归判定)。退化未超限不代表有正收益，多候选另走预算流程。 |
| 推理与服务 | 生成请求记录还是解释瓶颈 | 基准采集原始请求，诊断区分排队、prefill 和 decode，调度与容量按 SLO 单独验收。 |
| 算子与编译 | 数值误差还是性能变化 | 先固定独立参考，分开报告微基准和整步收益。编译器调试仍需显式调用。 |
| 训练与并行 | 峰值来自激活还是其他驻留 | 先查显存生命周期。只有激活主导时才评估重计算，布局搜索还需独立检查并行与拓扑约束。 |

两个迁移子命令仍保留 CLI 名称和报告键，配置和验收单放在新入口的 `templates/`，指南放在 `references/`。旧的独立 Skill 名不再参与发现。

- 旧入口 `algorithm-extraction`、`reference-implementation`、`kernel-correctness`、`backward-validation` 合入 [define-accelerator-reference](../.agents/skills/define-accelerator-reference/SKILL.md#数值基准工具)。原 CLI 名称和报告键保持不变，资源迁至该入口的 `references/<子命令>/`。
- 新增同一目标的输入格式或检查模式时优先扩展现有指南。需要不同授权、独立产物或不同验收标准时再拆分入口。

## Skill 最小契约

每个目录只有一个 `SKILL.md` 入口。Frontmatter 中的 `name` 与目录一致，`description` 说明任务触发条件。显式调用限制等运行设置单独保留。正文依次写职责边界、输入条件、执行步骤、验收标准、交付内容。

在 `.agents/local-skill-contracts.json` 维护主领域 `domain`、分工、输入、流程引导、验收和交付。组合技能用 `kind` 和 `requires_skills` 声明主流程依赖。仅在特定症状或后端使用的专项，在对应步骤链接并说明触发条件。在 SKILL.md 两个生成区块之间写具体步骤，长示例放 references/，命令与模板保持可达。

新增或调整 Skill 时维护侧车和本页路由，并运行：

```bash
python3 scripts/sync_skills.py
python3 scripts/check_skills.py
```

`check_skills.py` 会检查 JSON 模板的键、数值和对象结构，以及 `agents/openai.yaml` 的显式调用策略与默认提示中的 Skill 名。正文和代码块中以 `-m` 或 `--module` 指定的 `autoresearch.*` 模块、用 Python 或 Shell 解释器调用的 `autoresearch/` 与 `scripts/` 字面脚本路径也会检查。此过程不执行示例，不展开变量。`tests/test_skills.py` 另对照 Ascend 迁移、性能评估与 trace 分析的已知子命令。参数和模板的业务含义仍由各 CLI 回归验证。

清单的任务索引和依赖由脚本生成。[上游参考](skill-catalog.md#上游参考)及之后的附录只在清单中编辑。每个引用外部资源的入口用三级标题写本地名称，逐项列出原技能名和可直接访问的完整提交链接。保留所需署名、许可与快照说明，分发时包含根许可、清单和相关 NOTICE。静态检查通过不表示设备已验证。

安装器在暂存目录写入 `INSTALL_SOURCE.json`。下载分支且无法确认提交时保留 `resolved_commit=null`。若本地 Skill 仍带安装记录，`check_skills.py` 要求仓库、上游目录和完整提交同时匹配同一条清单引用。`blob` 取源文件所在目录，`tree` 取目录本身。仓库名与提交号忽略大小写，路径区分大小写。原始安装记录留在本地，共享来源只在清单维护。

## 使用样例

任务输入至少包含目标 checkout/revision、问题范围、已有日志或测试、允许操作、资源预算和验收条件。执行后按[验证与性能证据](validation.md)交付实际命令、结果、产物和未执行原因。

### Kernel 优化交付示例

> 在指定 checkout 和 revision 上优化已有 Triton 算子。保持公开 API，覆盖约定 shape/dtype 与尾块，使用独立 reference 和项目容限；在同一 GPU、相同计时边界下比较 baseline/candidate。设备不可用时保留未执行项，不用模拟数字替代。

```markdown
# Validation Report
- 任务与范围：<task_id、目标、验收契约、允许改动>
- 代码：<baseline/candidate revision 或基准 commit + diff/hash>
- 输入与环境：<shape/dtype、reference、容限、GPU、驱动、框架版本>

| 验收项 | 状态 | 实际命令与结果 | 产物或未执行原因 |
| --- | --- | --- | --- |
| 数值与边界 | <passed/failed/not_run> | <误差、失败输入> | <日志或原因> |
| 性能比较 | <passed/failed/not_run> | <预热、重复、双方统计> | <原始样本或原因> |
| 集成回归 | <passed/failed/not_run> | <调用方测试> | <日志或原因> |

- 限制：<未覆盖版本、输入和失败项>
- 人工审查：<审查人、日期、结论与依据>
```

离线 trace 整理和逐算子数值比较分别见 [CUDA Graph 参考](../.agents/skills/llm-torch-profiler-analysis/references/cuda-graph-trace.md)与[离线数值参考](../.agents/skills/training-inference-change/references/offline-numerics.md)。它们只有合成输入回归，不能替代真实设备验证。

路由方法参考 [SGLang 固定版本](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.claude/rules/modify-component-must-read.md)，已按本仓能力重写，不复制上游组件路径。
