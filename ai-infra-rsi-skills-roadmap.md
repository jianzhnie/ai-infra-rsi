# AI Infra RSI：训练与推理优化 Skills 调研及项目规划

> 调研日期：2026-12-14
> 目标仓库：[jianzhnie/ai-infra-rsi](https://github.com/jianzhnie/ai-infra-rsi)
> 审阅基准：`b47f5d62288b5561173db2512424bac5d608e00f`（main）
> 定位：项目设计与可执行开发计划，不是已实现功能或实测性能报告。

## 1. 摘要与设计决策

AI Infra 优化不是单纯调整参数或编写高性能算子，而是以真实 workload 为约束，通过测量、归因、假设、实验和验证缩短端到端执行时间。建议将 ai-infra-rsi 建设为 **跨训练、推理、RL、Kernel 的组合式性能优化 Skills 基础设施**，优先支持 Ascend 910C，同时兼容 CUDA GPU 生态。

核心决策：

- 保留当前 `.agents/skills/<name>/SKILL.md` 平铺目录和客户端共享适配，不重复维护 Claude/Codex/Gemini 正文。
- 不引入新的 Agent Runtime、集群调度平台、数据库或通用 DAG 引擎。先用组合 Skill、声明式路由、离线验证脚本和 Git 记录实现闭环。
- 先补齐性能测量协议、瓶颈诊断及真实回归任务，再迁入高价值专项 Skills；已有训练 Skill 优先扩展而非重写。
- 优化以训练有效 tokens/s、MFU、推理 SLO goodput、RL 完整 iteration 时间和成本为目标，而非仅 Kernel 耗时。
- GPU 与 NPU 共享问题模型和验证契约，具体工具、硬件能力及参数由版本化 backend 参考负责。
- 不因 GPU、910B、950 的实现存在，就认为 910C 支持；不因推理正确，就认为训练 backward 和优化器语义正确。

```mermaid
flowchart TD
    A[用户任务 / Agent] --> W[组合 Workflow Skill]
    W --> C[任务契约与设备能力探测]
    C --> B[Baseline / Benchmark]
    B --> P[Profiler / Bottleneck diagnosis]
    P --> T[专项 Skills: 并行 / MoE / 内存 / Kernel / Serving / RL]
    T --> E[隔离实验与候选变更]
    E --> V{正确性和性能门禁}
    V -->|不通过| R[回滚候选并记录原因]
    V -->|通过| K[独立复测 / 人工审查]
    R --> P
    K --> L[回归样例和 Skill 改进提案]
    L --> W
```

## 2. 目标仓库现状审计

通过 GitHub API 读取完整递归文件树（未截断）、README、AGENTS.md、组件路由、Skill 契约、任务证据、RSI 设计以及 benchmark 校验脚本。该快照包含 28 个 SKILL.md，不含 AGENTS.md。

### 2.1 已有能力清单

| 分类 | 已有 Skill（实际目录名） | 后续处理 |
|---|---|---|
| 通用工程 | `code-reviewer`, `shell-check`, `install-skill-from-github`, `transformers-type-checking`, `sglang-code-cleanup` | 保留 |
| 训练系统 | `discover-training-system`, `choose-parallel-layout`, `profile-whole-update`, `manage-memory-lifetimes`, `recompute-policy`, `optimize-data-path`, `optimize-training-kernels` | 扩展指标和 backend |
| MoE | `moe-ep-communication` | 补专家负载均衡、通信 overlap 及 MegaMoE |
| Kernel 与编译 | `triton-kernel-writing`, `kernel-microbenchmark`, `flashinfer-add-cuda-kernel`, `sglang-kernel-organization`, `pytorch-compiler-debugging` | 保留 CUDA 契约，补 Ascend 适配和 backward |
| Profiling | `llm-torch-profiler-analysis` | 扩展 NPU DB、跨 rank 和统一 findings |
| 推理 | `vllm-model-microbenchmark`, `vllm-model-recipes`, `sglang-distributed-hang-debugging`, `sglang-kl-consistency-test` | 补 Serving 全链路 |
| 正确性 | `training-inference-change`, `verify-training-semantics`, `validate-training-lifecycle` | 增加 RL 与跨设备验证用例 |
| RSI | `improve-optimization-skills`, `model-action-protocol` | 增加固定实验账本、Skill A/B |

训练专项资源在现有文档中为 experimental；实际设备、上游 harness 和客户端版本的加载能力未被本次调研验证。

### 2.2 现有基础设施

| 文件 / 路径 | 已有能力 | 缺口与建议 |
|---|---|---|
| `AGENTS.md`、`docs/RSI_DESIGN.md` | 规则、架构边界、人工晋级 | 保持约束；补组合工作流说明 |
| `docs/component-skills.md` | 按任务选择 Skill | 从静态单技能选择扩展为条件式组合 |
| `.agents/skill-contracts.json` | 适用性、前置、流程、验证、交付侧车 | 可选扩展 artifacts/requires；不要新建重复事实源 |
| `scripts/check_skills.py` | Skill 名称、资源链接、索引和元数据 | 增加 workflow 引用、依赖环、可达产物检查 |
| `scripts/validate_benchmark.py` | v1 延迟、原始样本、环境指纹、median/min/max | **只支持 latency**；升级为兼容 v1 的 v2 多指标协议 |
| `scripts/task_results.py validate` / `scripts/task_results.py compare` | 固定任务契约及报告比较 | 补按指标方向、预算和门禁比较；保持原有状态兼容 |
| `autoresearch/profile_analyzer/` | 离线 trace 分析工具 | 增加可选输入适配器；不再造第二套 analyzer |
| `.agents/roles/` | debugger、performance-analyzer | 优先复用；必要时再加独立验证角色 |
| `tests/` / CI | 结构、工具行为、客户端生成回归 | 尚需真实设备任务、Agent 行为 A/B、真实加载证据 |

现有 benchmark v1 的 baseline/candidate 要求不同 revision，无法自然表达同 commit 不同配置的搜索。v2 应区分 code_revision 与 config_hash，以 experiment_id 识别实验，不把配置调优伪装为代码改动。共享 environment 记录也不能证明两次运行环境实际一致，需逐实验记录实际采集值。

事实来源：[固定版本 README](https://github.com/jianzhnie/ai-infra-rsi/blob/b47f5d62288b5561173db2512424bac5d608e00f/README.md)、[组件路由](https://github.com/jianzhnie/ai-infra-rsi/blob/b47f5d62288b5561173db2512424bac5d608e00f/docs/component-skills.md)、[任务证据](https://github.com/jianzhnie/ai-infra-rsi/blob/b47f5d62288b5561173db2512424bac5d608e00f/docs/task-evidence.md)、[benchmark 源码](https://github.com/jianzhnie/ai-infra-rsi/blob/b47f5d62288b5561173db2512424bac5d608e00f/scripts/validate_benchmark.py)。

## 3. 外部 Skills 与优化项目调研

调研区分三类证据：A = GitHub 实际目录或文件读取（记录固定 commit 时可复核）；B = 官方仓库 README、官方文档或公开索引（尚需迁入前核实具体文件、版本、许可）；C = 实验框架或算子库，不把它们冒充可直接安装的 Skill。优先级是本项目建议，不是上游评级。

### 3.1 训练优化与自动调优

| 来源 | 核心能力及可借鉴路径 | 对本仓库建议 | 证据 |
|---|---|---|---|
| [TokenRhythm/InfraRSI](https://github.com/TokenRhythm/InfraRSI) | `skills/profile-whole-update/`, `choose-parallel-layout/`, `moe-ep-communication/`, `verify-training-semantics/`, `validate-training-lifecycle/`, `learn-optimization-skills/`；另有 `agent_skill/infrarsi-optimize/` | 已迁入大量原子能力；做上游差异审查，借鉴顶层编排和验证，不重复复制 | A |
| [amazon-science/attune](https://github.com/amazon-science/attune) | `skill/SKILL.md`（`autotune-training-throughput`）：固定 workload、设备预算、实验账本、搜索策略 | 提取配置调优和实验管理方法；Ray/K8s 执行层保持外置 | A |
| [NVIDIA-NeMo/Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/skills) | 并行、FSDP、MoE dispatcher、TP/DP overlap、EP overlap、recompute、packing、CUDA graph、memory snapshot、NSys | 将共性写入已有 Skill，框架特定选项放 references；MoE 优化工作流优先 | A（目录）/B（文档） |
| [pytorch/torchtitan](https://github.com/pytorch/torchtitan) | `.claude/skills/local_compile_perf/`, `kernel_numerics_verifier/`, `fake_distributed_backend/`; `torchtitan/experiments/graph_trainer/.claude/skills/{autokernel,fusion_finder,parallel_autokernel}/` | 编译 A/B、融合发现、数值门禁；注意实验目录不是稳定 API | A |
| [mindspore-ai/hyper-parallel](https://github.com/mindspore-ai/hyper-parallel/blob/master/AGENTS.md) | `.agent/` 分层与 `sapp-parallel-strategy` | Ascend 多维并行策略参考；不要直接套用 Megatron process group 公式 | B |
| [open-infra-skills/infra-skills](https://github.com/open-infra-skills/infra-skills) | `optimize-musa-training`；跨硬件 MFU/HFU、FSDP、编译、通信方法 | 参考分类、索引与硬件差异管理，不将 MUSA 参数搬到 Ascend | B |
| [karpathy/autoresearch](https://github.com/karpathy/autoresearch/blob/master/program.md) | 固定时间预算、限定修改面、实验保留/丢弃 | 简化 RSI 实验循环；其目标为模型验证指标，不等同固定语义吞吐优化 | C |

InfraRSI 论文 [arXiv:2611.11558](https://arxiv.org/abs/2611.11558) 报告了跨四种训练 workload 的平均 MFU 从 17.4% 到 30.0%，最高 2.75 倍加速。此为作者报告、不同设备和任务的结果，不能作为 910C 的承诺。ATTUNE 的收益同理，应在统一预算和 workload 下复现。

Megatron Bridge 重点路径（各项位于 `skills/<name>/`；目录已检查）：

| 上游 Skill 名称 | 建议归属 |
|---|---|
| `nemo-mbridge-perf-parallelism-strategies`, `nemo-mbridge-perf-hierarchical-context-parallel`, `nemo-mbridge-perf-megatron-fsdp` | `choose-parallel-layout` |
| `nemo-mbridge-perf-activation-recompute`, `nemo-mbridge-perf-cpu-offloading`, `nemo-mbridge-perf-memory-tuning` | `recompute-policy`, `manage-memory-lifetimes` |
| `nemo-mbridge-perf-tp-dp-comm-overlap`, `nemo-mbridge-perf-expert-parallel-overlap`, `nemo-mbridge-perf-moe-comm-overlap` | 新 `optimize-communication-overlap` 与现有 `moe-ep-communication` |
| `nemo-mbridge-perf-moe-dispatcher-selection`, `nemo-mbridge-perf-moe-long-context`, `nemo-mbridge-perf-moe-optimization-workflow` | MoE 组合 Workflow 与 backend 参考 |
| `nemo-mbridge-perf-sequence-packing`, `nemo-mbridge-perf-cuda-graphs` | `optimize-data-path`, `optimize-graph-execution` |
| `nemo-mbridge-perf-nsys-analysis`, `nemo-mbridge-memory-snapshot-analysis` | Profiler 和内存诊断 |

技术参考：[Performance Tuning Guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html)、[MoE Training Optimization](https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/moe-optimization.html)、[Communication Overlap](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/communication-overlap.html)。

### 3.2 推理与服务性能

| 来源 | 能力与路径 | 迁入建议 | 证据 |
|---|---|---|---|
| [BBuf/AI-Infra-Auto-Driven-SKILLS](https://github.com/bbuf/ai-infra-auto-driven-skills) | `skills/llm-serving-auto-benchmark/`, `llm-serving-capacity-planner/`, `llm-torch-profiler-analysis/`, `llm-pipeline-analysis/`, `model-compute-simulation/`, `torch-profiler-layer-track/`, `sglang-prod-incident-triage/`；`model-pr-optimization-history/` | 首选 serving benchmark、容量、流水归因和历史优化；现有 profiler 先做差异更新 | A |
| [TorchTitan RL](https://github.com/pytorch/torchtitan/tree/main/torchtitan/rl/.claude/skills/inference_perf_hillclimb) | 固定模型、拓扑、精度与 workload 的推理实现差距分析 | 与参数搜索分离，作为 RL 推理优化参考 | A |
| [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) | 推理服务 hill-climb | 借鉴逐项优化与缓存管理；必须增加 SLO、质量、预算约束 | B |
| [NVIDIA/skills](https://github.com/NVIDIA/skills) | `dynamo-frontend-benchmark`, `dynamo-find-serving-recipe`, `dynamo-interconnect-check`, `trtllm-serve-config-guide`, `modelopt-quant-recipe-search`, `bench-perf-oss` | 参考服务拆分、量化、压测，CUDA 专项放独立参考 | B |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)、[SGLang benchmark](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx) | 官方负载发生器和延迟/吞吐/goodput | 作为 adapter 调用入口，按安装版本检查 `--help` | C |
| [vLLM Ascend 优化指南](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/performance_and_debug/optimization_and_tuning.html) | CPU 调度、ACLGraph、HCCL、环境约束 | Ascend 910C serving 参考；确认实际 graph replay 和互斥选项 | C |

### 3.3 Ascend 专项 Skills（最高优先级）

[Ascend/msagent](https://github.com/Ascend/msagent) 是当前最值得接入的昇腾分析资源之一。实际文件树确认以下路径（根 `skills/`）：

| 路径组 | 上游 Skill | 本项目映射 |
|---|---|---|
| `profiler/` | `ascend-profiler-data-validation`, `ascend-profiler-collect-adaption`, `ascend-msprof-analyze-cli`, `ascend-profiler-db-explorer` | `ascend-profiler-analysis` 输入、采集和解析 |
| `profiler/` | `msagent-profiler-breakdown`, `ascend-computation-analysis`, `ascend-schedule-analysis` | 阶段拆解、Host/Device 归因 |
| `profiler/` | `ascend-communication-analysis`, `ascend-cluster-fast-slow-rank-detector`, `ascend-cluster-compare` | HCCL、慢 rank、跨运行对照 |
| `profiler/` | `op-mfu-calculator`, `op-mfu-profiler` | `compute-model-mfu` 的算子利用率参考（非模型 MFU） |
| `profiler/` | `memory-analysis`, `ascend-npu-snapshot-analyzer`, `ascend-fusion-op-replace`, `mindstudio-cpu-binding` | 内存生命周期、融合和 Host 优化 |
| `operator/` | `ops-performance-tuning`, `msot-msopprof-operator-profiler`, `mssanitizer-basic-usage` | NPU Kernel 优化、边界检查 |
| `accuracy/` | `train-infer-op-diff-scanner`, `rl-consistency-analysis`, `nan-overflow-detection`, `precision-debugger`, `compare-result-analyzer` | 训推一致性与数值回归 |
| `quantizer/` | `msmodelslim-model-analysis`, `msmodelslim-ep-parallel-adaptation`, `quantization-accuracy-tuning-orchestrator` | 量化优化和质量门禁 |
| `benchmark/` | `run-aisbench-evaluation` | Ascend 服务评测入口参考 |

阅读 `msagent-profiler-breakdown/SKILL.md` 可确认它处理 profiling SQLite DB，按框架与任务阶段拆解，生成结构化结果。建议直接消费其结构化产物，不重写完整分析系统；对格式不匹配增加适配器。`op-mfu-calculator` 中的部分参考峰值属于 910B 型号，不能直接用于 910C；其算子 MFU 命名与本项目 Model FLOPs Utilization 区分。

其他重点来源：

- [Ascend/agent-skills](https://github.com/Ascend/agent-skills/blob/master/README.md)：`triton-operator-performance-optim`、CANN 环境安装/推理仓库参考、`skill-auditor`。B 级，按需迁入。
- [CANNBot Skills](https://github.com/hicann/cannbot-skills/blob/master/docs/feature-list.md)：Ascend C、PyPTO、TileLang、Triton 算子开发与迁移，模型推理优化。部分插件已迁往 cannbot 应用仓，**不要按旧路径盲目导入**；以迁入时实际安装包及对应源码确认。B 级。
- [CANN Bench](https://github.com/hicann/cann-bench)：算子 benchmark 生态参考，C 级。
- [verl Ascend Performance Tuning](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/performance/perf_tuning_on_ascend.html)：RL/NPU 配置、训练及 rollout 调优，C 级。
- [vLLM Ascend Service Profiling](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html)：服务 Profiling 采集及其扰动，C 级。

### 3.4 Kernel、编译和高性能库

| 来源 | 借鉴能力 | 使用边界 |
|---|---|---|
| [minho-fan/kernel-opt-agent](https://github.com/minho-fan/kernel-opt-agent) | `kernel-loop`、`kernel-benchmark`：迭代搜索、不同实现基线 | B；CUDA 参考，不直接作为 NPU 实现 |
| [tensormux/kernel-skills](https://github.com/tensormux/kernel-skills) | Triton tiling、寄存器/occupancy 分析 | B；与现有 Triton Skill 去重 |
| [FlashInfer Bench](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/CLAUDE.md) | `extract-kernel-definitions`、`collect-workloads`：真实 shape 与 reference | B；优先用于工作负载抽取方法 |
| [PyTorch KernelAgent](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/) | 多 Agent 基于硬件反馈做 kernel 优化 | C；公开案例面向 forward，不证明 backward |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) / [DeepSeek 开源库](https://github.com/deepseek-ai) | DeepEP、DeepGEMM、TileKernels、DeepSelect、FlashMLA 等工程参考 | C；作为目标仓库与参考实现，不当作 Skill；逐版本核实硬件和训练支持 |
| [NVIDIA Skills](https://github.com/NVIDIA/skills/blob/main/skills.sh.json) | TileGym、NVSHMEM、Compute Sanitizer、CompileIQ | B；CUDA 专属参考 |

### 3.5 RL 训练与推理联合优化

[verl Performance Tuning](https://verl.readthedocs.io/en/latest/perf/perf_tuning.html) 提供全阶段优化参考；结合 TorchTitan RL 的 `inference_perf_hillclimb`、msagent 的 `rl-consistency-analysis` 和本仓库 `training-inference-change`，应新增统一 RL iteration 优化入口。Rollout 单独提速不代表 RL 总吞吐提高，尤其是在权重同步、actor/ref logprob、reward、长尾和显存切换成为瓶颈时。

## 4. 统一性能指标与瓶颈模型

### 4.1 训练

| 指标 | 计算口径 | 注意事项 |
|---|---|---|
| Global effective tokens/s | 稳态窗口内去除重复计算/约定 padding 后的 token 数 ÷ 完整 update 墙钟时间 | 不把 TP/CP/PP/EP 重复 token 计入；DP 按实际样本所有权去重 |
| tokens/s/device | 全局有效 tokens/s ÷ 分配的设备数 | die 与逻辑 device 口径明确 |
| MFU | 理论模型有效 FLOPs ÷ (墙钟时间 × 全部设备对应精度的峰值 FLOPs/s 之和) | 不计 activation recompute 等额外运算；混合精度须注明峰值约定或分项 |
| HFU | 实际执行 FLOPs ÷ 同口径峰值预算 | 包含重计算等实际 FLOPs；需可靠计数，缺失标记 unknown |
| step time | 完整 optimizer update 起止时间 | 梯度累积、通信、optimizer 均纳入；慢 rank 决定关键路径 |
| scaling efficiency | Q(N)/(N/N0 × Q(N0)) | 固定每次试验的 strong/weak scaling 定义 |
| time-to-quality | 达到相同质量目标的实际时间 | 算法/量化等改变训练语义时优先使用 |

Dense Transformer 常见粗估：`FLOPs/token ≈ 6 × N`，假设参数相关矩阵计算占主导、完整 forward/backward，且不含额外重计算等。长上下文 attention、MoE 路由/激活专家、冻结参数、共享权重、稀疏计算等场景须改为模型级或逐层 FLOPs 账本。MoE 不能用总参数数直接代入，也不能把所有计算简单等同于激活参数。训练 MFU 与算子 GEMM peak utilization 是不同指标。

示例（仅合成计算，不代表 910C 硬件规格）：假定 8 个设备每个 300 TFLOPs/s、模型理论 42 GFLOPs/token、全局吞吐 30,000 tokens/s，则 MFU = 52.5%。若吞吐提升至 33,000 tokens/s 且其他口径不变，MFU 为 57.75%，提升 5.25 个百分点；吞吐相对提升 10%。

### 4.2 推理与 RL

| 指标 | 口径 |
|---|---|
| TTFT | 请求发起至首 token，包括排队及网络（客户端边界） |
| TPOT | 单请求 `(E2E latency - TTFT)/(output_tokens - 1)`，仅适用于输出 token 数 >1 |
| ITL | 相邻 token 到达间隔；流式 chunk、多 token speculative 提交时需注明测量边界 |
| Output throughput | 稳态服务窗口中完成的生成 token 数 / 时间，记录失败与超时策略 |
| Goodput | 同时满足既定 SLO 的成功请求数 / 时间；如另算合格 token goodput，显式标注 |
| Cost / 1M output tokens | 含分配资源及约定计费边界的成本 / 输出 token × 1e6 |
| RL iteration time | 采样→reward/advantage→训练→权重同步及必要等待的完整关键路径时间 |
| RL accepted samples/s | 每秒产生并实际被训练消费的约定合格样本数量；另报生成 tokens/s、过期/丢弃比例 |

推理必须固定模型、tokenizer、chat template、输入/输出长度分布、采样配置、请求到达模型、缓存冷热及设备预算；质量变动单独验证。区分单请求速度、满载总吞吐与延迟约束下的最优吞吐。RL 应固定生成预算、rollout n、有效训练 token 口径、policy version 与奖励语义。

### 4.3 性能瓶颈树与决策

```mermaid
flowchart TD
    S[吞吐低 / MFU低 / 延迟高] --> A{有效工作量和基线可信?}
    A -->|否| B[修复计量、输入、warmup、设备分配]
    A -->|是| C{主要关键路径}
    C --> D[计算: GEMM / Attention / Grouped GEMM]
    C --> E[HBM: activation / KV / 重复读写]
    C --> F[通信: TP/DP/EP/PP/CP]
    C --> G[Host: Python / graph / dispatch / dataloader]
    C --> H[负载不均: expert / rank / request / pipeline]
    D --> I[Kernel / Fusion / Roofline]
    E --> J[内存生命周期 / 重计算 / KV 策略]
    F --> K[并行布局 / collective / overlap]
    G --> L[数据路径 / Graph / CPU affinity]
    H --> M[负载均衡 / 调度 / 微批次]
    I --> V[独立 A/B 验证]
    J --> V
    K --> V
    L --> V
    M --> V
```

Roofline: `attainable FLOPs/s <= min(Peak FLOPs/s, BW × arithmetic intensity)`。用真实 shape/dtype 与实际内存流量确定瓶颈，理论峰值和可达带宽必须标注来源。通信/计算时间有重叠时使用事件区间并集和依赖；不能直接相加各阶段最大值，也不能把 all-reduce 长时延全解释为链路慢（可能是 rank 到达时间差）。

## 5. Skills 体系规划

下面命名均为**拟议本地名称**，除明确写为“扩展”者，不表示已存在。新增 Skill 必须可独立调用，组合入口不复制原子正文。P0 表示首轮/MVP；P1 表示基础设施验证后扩展；P2 表示有真实需求再实现。

### 5.1 原子 Skills 清单与验收

| 领域 | Skill 名称 | 优先级/处理 | 核心输出 / 验证 |
|---|---|---|---|
| 基础 | `define-performance-contract` | P0 新增 | workload、指标方向、允许变更、预算、验收条目；拒绝空口径 |
| 基础 | `discover-training-system` | P0 扩展 | 实际设备、rank、软件、拓扑、特性探针；可改用通用描述而不改目录名 |
| 基础 | `compute-model-mfu` | P0 新增 | 模型 FLOPs 账本、有效 token、峰值来源、MFU/HFU；dense/MoE/长序列测试 |
| 基础 | `compare-performance-runs` | P0 新增 | 基线/候选指标差异、波动、门禁、预算、结论 |
| 诊断 | `profile-whole-update` | P0 扩展 | 完整 update、关键路径、rank straggler |
| 诊断 | `llm-torch-profiler-analysis` | P0 扩展 | 统一 findings、overlap/fusion 候选 |
| 诊断 | `ascend-profiler-analysis` | P0 新增 | msprof/torch_npu DB 验证、阶段拆解、HCCL；先离线解析 |
| 诊断 | `diagnose-performance-bottleneck` | P0 新增 | 关键路径、证据、置信度、下一步专项路由 |
| 训练 | `choose-parallel-layout` | P0 扩展 | 合法 mesh、GBS/MBS、内存通信估计、候选表 |
| 训练 | `manage-memory-lifetimes` / `recompute-policy` | P0 扩展 | peak allocated/reserved、生命周期、恢复验证 |
| 训练 | `optimize-data-path` | P1 扩展 | packing、预取、数据等待、样本语义 |
| 训练 | `optimize-training-kernels` | P1 扩展 | forward/backward、融合和完整 update A/B |
| 通信 | `profile-collective-communication` | P0 新增 | 消息尺寸、rank 到达偏差、有效带宽、拓扑 |
| 通信 | `optimize-communication-overlap` | P1 新增 | 可隐藏时间、暴露通信、同步与依赖验证 |
| MoE | `moe-ep-communication` | P0 扩展 | dispatch/combine、token conservation、router 权重和 backward |
| MoE | `optimize-moe-load-balance` | P1 新增 | 每 expert/rank 负载、p95/mean、max/mean、CV、跨节点流量 |
| MoE | `optimize-mega-moe` | P2 新增 | dispatch+GEMM+combine 流水；尾块、异常路由、训练支持与端到端收益 |
| 并行 | `optimize-pipeline-schedule` | P1 新增 | micro-batch 数、bubble、stage imbalance、梯度正确性 |
| 并行 | `optimize-context-parallel` | P1 参考文件优先 | 长序列 attention 与 CP 通信、causal/mask 正确性 |
| 推理 | `benchmark-serving` | P0 新增 | 固定 workload 的 TTFT/TPOT/ITL/goodput/P99、失败明细 |
| 推理 | `diagnose-serving-bottleneck` | P0 新增 | 排队、prefill、decode、KV、CPU/通信阶段归因 |
| 推理 | `optimize-serving-scheduler` | P1 新增 | batching、chunked prefill、preemption、SLO 饱和曲线 |
| 推理 | `optimize-kv-cache` | P1 新增 | block/容量、命中率、cache correctness、长上下文稳定性 |
| 推理 | `optimize-speculative-decoding` | P1 新增 | 接受率、target/draft 成本、分布/输出验证 |
| 推理 | `optimize-disaggregated-serving` | P2 新增 | P/D 比例、KV transfer、路由、同总资源 goodput |
| 推理 | `plan-serving-capacity` | P1 新增 | SLO 下设备数/并发/成本、估计与实测区分 |
| 通用 | `optimize-graph-execution` | P1 新增 | graph capture/replay、fallback、动态 shape、显存成本 |
| 通用 | `optimize-precision-and-quantization` | P1 新增 | dtype 能力、质量/数值、真实 kernel 路径 |
| Kernel | `kernel-microbenchmark` | P0 扩展 | CUDA/NPU 各自正确的计时实现与缓存口径 |
| Kernel | `ascend-kernel-optimization` | P1 新增 | Ascend C/TileLang/Triton-Ascend/PyPTO 适配、编译、数值与性能 |
| Kernel | `optimize-kernel-fusion` | P1 新增 | 算子融合、内存流量与 launch 消减，含 backward |
| Kernel | `port-kernel-to-ascend` | P1 新增 | 功能/硬件特性矩阵、reference、fallback、训练支持 |
| RL | `profile-rl-iteration` | P0 新增 | rollout、reward、logprob、update、reshard/sync、长尾 |
| RL | `optimize-rl-rollout` | P1 新增 | rollout 与 actor 资源平衡、有效样本、拒绝/过期统计 |
| RL | `validate-train-infer-consistency` | P1 新增或扩展现有 | logprob、KL、权重版本、token 对齐、采样语义 |
| 验证 | `verify-training-semantics` / `validate-training-lifecycle` | P0 扩展 | 梯度、loss、optimizer、checkpoint/resume 和恢复 |
| RSI | `run-bounded-optimization-loop` | P0 新增 | 预算内实验 plan、ledger、候选/回滚、终止状态；不自建调度器 |
| RSI | `improve-optimization-skills` | P1 扩展 | 固定任务集 A/B、证据、人工晋级 |

对于 `optimize-context-parallel`、`validate-train-infer-consistency` 等与现有 Skill 接近的功能，先增加参考或章节；只有出现独立触发、独立输入输出和独立测试需求再拆分。不要机械增加 Skill 数量。

### 5.2 关键优化专项的执行要点

| 症状 | 建议组合 | 候选策略 | 不可破坏的约束 |
|---|---|---|---|
| MFU 低、GEMM 很小 | MFU + 并行布局 + Kernel | 减少过度 TP、提高 MBS、GEMM 融合 | GBS/有效 token、梯度累积、显存 |
| PP bubble 大 | pipeline schedule + layout | 微批次、交错、stage 划分 | 框架支持、梯度版本、通信顺序 |
| FSDP 通信暴露 | collective + overlap + memory | shard group、prefetch、bucket、reshard | 峰值显存、参数生命周期 |
| MoE EP 长尾 | MoE 通信 + load balance | 拓扑映射、dispatcher、专家放置、分块 | token 数、路由权重、专家/梯度映射 |
| 长上下文 OOM | memory + recompute + CP | selective recompute、CP、attention 实现 | mask/position、loss、恢复 |
| Decode 慢 | serving + KV + graph | graph replay、批处理、KV、attention kernel | SLO、正确输出、缓存隔离 |
| 高并发 P99 差 | serving scheduler + capacity | chunked prefill、队列、限流、P/D | 同到达率、输入分布、资源预算 |
| RL 更新慢 | RL iteration + rollout + parallel | 调整资源分配、动态 batching、同步路径 | rollout n、reward、policy 版本、训练语义 |
| NPU AICore 空闲 | Ascend profiler + graph + data path | CPU binding、减少同步、图执行、预取 | 功能探针、真实执行路径、数值 |

## 6. 如何组合 Skills：顶层 Workflow

建议把组合工作流也定义为可发现的普通 Skill（同一平铺目录），通过 `docs/component-skills.md` 描述固定入口与条件分支。每个 workflow 不包含所有专项步骤的复制，只声明调用关系、产物和门禁。先使用 Markdown 编排；真实任务证明需要机器校验后再新增轻量 `workflows.json`，不承诺所有客户端都能自动解析或执行。

### 6.1 `optimize-training-throughput`（P0）

```mermaid
flowchart LR
    A[Contract + discovery] --> B[Baseline update + MFU]
    B --> C[Profile + diagnosis]
    C --> D{瓶颈}
    D --> E[Parallel / PP / memory]
    D --> F[MoE / communication]
    D --> G[Kernel / data / graph]
    E --> H[Candidate]
    F --> H
    G --> H
    H --> I[Semantic tests]
    I --> J[Full update benchmark]
    J --> K[Keep or rollback]
```

必需：`define-performance-contract` → `discover-training-system` → `compute-model-mfu` → `profile-whole-update` → `diagnose-performance-bottleneck`。按 evidence 选择 1–2 个专项 Skill；候选通过 `verify-training-semantics`、适用时 `validate-training-lifecycle`，由 `compare-performance-runs` 决策。最终报告必须有有效 tokens/s/device、MFU、step time、peak memory、loss/grad 和原始样本。

### 6.2 `optimize-inference-serving`（P0）

`define-performance-contract` → `benchmark-serving` → `diagnose-serving-bottleneck` → 选择 scheduler/KV/graph/speculative/quantization/communication → 数值和质量门禁 → matched serving A/B → 最优 SLO goodput。分离 warmup、offline microbench 与在线服务；输出整个负载曲线而不是只挑最佳点。

### 6.3 `optimize-rl-throughput`（P1，P0 先提供诊断）

```mermaid
flowchart LR
    P[Prompts] --> R[Rollout]
    R --> E[Reward / Advantage]
    E --> T[Actor / Critic update]
    T --> S[Weight sync / Reshard]
    S --> R
    R -. profile .-> M[Iteration timeline]
    E -. profile .-> M
    T -. profile .-> M
    S -. profile .-> M
```

`profile-rl-iteration` → 训练/推理 workflow 子阶段 → `validate-train-infer-consistency` → 完整 iteration A/B。记录等待长尾、实际 rollout n、policy lag、offload、有效 token、reward 分布、KL 和峰值显存。同步/异步策略变化不能默认语义等价。

### 6.4 `optimize-kernel-end-to-end`（P1）

真实模型 shape 提取 → `kernel-microbenchmark` baseline → roofline → Triton/Ascend 专项 → correctness（forward/grad/尾块）→ matched microbenchmark → layer/model/update/service 验证。仅算子加速但端到端不升则记录局部收益，不宣称训练提速。参考实现独立于待优化代码。

### 6.5 `port-operator-to-ascend910c`（P1）

硬件能力探针 → 固定上游 commit → 功能契约/参考实现 → 选择 Ascend 后端 → 编译执行 → forward/backward → 多 rank 通信语义 → 框架集成 → micro/layer/end-to-end A/B。遇到 950-only、CUDA-only 原语，先语义等价的保守 fallback，再做性能改进；未知支持直接标 blocked。

### 6.6 MoE 组合工作流 `optimize-moe-system`（P1）

```mermaid
flowchart LR
    A[Router] --> B[Permutation / Dispatch]
    B --> C[Grouped GEMM / Expert]
    C --> D[Combine / Unpermute]
    D --> E[Output]
    A -. token histogram .-> F[Load balance]
    B -. HCCL / NCCL .-> G[Overlap]
    C -. shape / roofline .-> H[Kernel tuning]
    D -. conservation .-> I[Correctness]
```

先按实际 expert/rank token 分布和拓扑测量，再调 dispatcher、映射、chunk/stream，最后尝试 MegaMoE。训练负载均衡 loss 或 routing policy 变更属于算法候选，不和只优化数据搬运的候选混为一谈。GPU MegaMoE 的 fused/persistent 设计只能当思路，NPU 具体片上缓冲、矩阵/向量协作和通信能力由目标设备探针决定。

## 7. Backend 适配和 Ascend 910C 优先落地

| 能力 | CUDA backend | Ascend backend（实际版本验证后启用） |
|---|---|---|
| 设备发现 | nvidia-smi / torch.cuda | npu-smi / torch_npu / CANN |
| 全链路 Profiling | PyTorch Profiler, Nsight Systems | torch_npu profiler, msprof, msagent |
| Kernel profiling | Nsight Compute / CUDA events | msprof / msopprof / 支持的 NPU event API |
| 通信 | NCCL / NVSHMEM | HCCL / 可用的 NPU 通信组件 |
| Graph | CUDA Graph / Inductor | ACLGraph / NPU 编译后端（按版本探测） |
| Kernel | CUDA / Triton / CuTe / CUTLASS | Ascend C / Triton-Ascend / TileLang-Ascend / PyPTO（逐项探测） |
| 训练框架 | Megatron / TorchTitan / FSDP2 | MindSpeed / Hyper-Parallel / 支持 NPU 的 PyTorch 框架 |
| 推理框架 | vLLM / SGLang / TensorRT-LLM | vLLM-Ascend 等经实际验证的 backend |

backend 不直接继承同名 API 的能力。例如 CUDA Graph 不等于 ACLGraph；NCCL overlap 参数不等于 HCCL 的可用开关；910C 不默认支持 950 的 FP8 或内核原语。建议首轮提交 `docs/backends/ascend910c.md` 及 `docs/backends/cuda.md`，记录具体芯片标识、逻辑设备/die、CANN、驱动/固件、torch/torch_npu、通信域、支持 dtype、图执行、算子和 backward 探针。

特性状态：`supported_and_tested` / `declared_not_tested` / `unsupported` / `unknown`。性能测试报告不得把未知或只声明能力转换为已验证。

### 7.1 910C 并行约束示例

对常见非 folding dense mesh，若各维独立，`world_size = DP × TP × PP × CP`，其中 DP 含复制与分片时可写 `DP = DP_replicate × DP_shard`。`GBS = MBS × data_parallel_sample_degree × grad_accum` 仅在均匀样本划分、定义一致时成立。EP 不应再无条件乘入 world_size；在 Megatron 的 parallel folding、Hyper-Parallel、TorchTitan 等实现里，要核对专家 mesh 与 dense mesh 的复用关系。

例如 16 节点 × 8 逻辑设备、PP=4、dense DP=32、TP=CP=1、MBS=1、GBS=128，则常见约定下每次 update 的 PP micro-batch 数为 128/(32×1)=4。若 EP=32 与 DP 复用且框架按上述定义配置，则不再乘 EP。实际 FSDP shard、CP、EP mesh 必须从框架配置和 rank group 日志验证；此例不代替真实框架约束。小 micro-batch 数可能产生较大 bubble，但需根据调度、stage 时间和重叠实际测量。

### 7.2 DeepSeek 算子迁移优先路线（候选，非支持结论）

| 工作项 | 第一阶段 | 第二阶段 |
|---|---|---|
| DeepEP / DeepEP-Ascend | dispatch/combine、token conservation、容量/零 token、HCCL fallback | backward、跨节点、通信与 GEMM overlap |
| DeepGEMM / DeepGEMM-Ascend | BF16/目标支持 dtype 的 GEMM/Grouped GEMM，布局/累加契约 | dgrad/wgrad、训练融合、不同 expert 负载 |
| TileKernels | 算子级 reference、尾块/stride/dtype、autograd 需求 | model layer 和 backward，按硬件调优 |
| FlashMLA | attention forward、mask/cache/varlen 语义 | 如用于训练，构建无 cache 的适用路径和 backward 验证 |
| DeepSelect | top-k 索引/权重、tie 策略、边界与确定性约定 | 仅按模型算法需要验证梯度路径；不假设离散索引可微 |

## 8. 目录、Skill 契约与编排示例

保持现有目录；以下 `+` 为建议新增，`~` 为修改，不代表已经存在。

```text
ai-infra-rsi/
├── AGENTS.md
├── .agents/
│   ├── README.md                         ~
│   ├── skill-contracts.json              ~
│   ├── roles/                             # 复用现有
│   └── skills/
│       ├── profile-whole-update/          ~
│       ├── kernel-microbenchmark/         ~
│       ├── define-performance-contract/   +
│       ├── compute-model-mfu/              +
│       ├── ascend-profiler-analysis/       +
│       ├── benchmark-serving/             +
│       ├── optimize-training-throughput/  +
│       ├── optimize-inference-serving/     +
│       ├── run-bounded-optimization-loop/  +
│       └── ...
├── docs/
│   ├── component-skills.md               ~
│   ├── skill-contract.md                 ~
│   ├── task-evidence.md                  ~
│   ├── backends/                         +
│   ├── workflows/                        + # 示例及路由，不复制 skill 正文
│   └── templates/                        ~
├── autoresearch/profile_analyzer/         ~ # 扩展统一输出，不另起 analyzer
├── scripts/
│   ├── validate_benchmark.py              ~ # 保留 v1
│   ├── validate_task_result.py             ~
│   ├── compare_task_results.py            ~
│   └── check_skills.py                    ~
└── tests/
    ├── fixtures/performance/              + # 小型脱敏合成/真实数据，明确区分
    └── ...
```

遵循 [Agent Skills 规范](https://agentskills.io/specification) 的 name/description、按需加载、附属脚本与 references。现有上游 frontmatter 保留，不批量改写；如果上游名称与本地发现规范冲突，在 UPSTREAM.md 记录必要的适配。权限由运行环境决定，不由 YAML 字段授予。

### 8.1 示例：`optimize-training-throughput/SKILL.md`

以下是可直接落地的初版草案，尚未写入仓库：

```markdown
---
name: optimize-training-throughput
description: Optimize end-to-end LLM training throughput or MFU under fixed workload, training semantics and a bounded resource budget. Use for slow training updates, not for model-quality tuning or serving-only tasks.
---
# Optimize training throughput

## Inputs
- Target checkout, launch command, model/data revisions and configuration.
- Device allocation and measured topology, permitted changes, budget and acceptance criteria.
- Existing baseline/trace if available.

## Procedure
1. Load define-performance-contract and discover-training-system. Stop on missing permission or critical capability.
2. Load compute-model-mfu and profile-whole-update. Establish a non-profiled baseline, then collect a separate diagnostic trace.
3. Load diagnose-performance-bottleneck; select only the relevant specialist skill(s).
4. Record one testable hypothesis, candidate diff/config, expected effect and rollback path.
5. Run verify-training-semantics and relevant lifecycle tests before performance acceptance.
6. Re-run matched workload without profiling and compare-performance-runs.
7. Keep, reject or mark inconclusive; record all attempts. Ask for human review before promotion.

## Deliverables
- contract.json, environment.json, baseline/candidate benchmark records, findings.json,
  experiment ledger, Validation Report, and rollback instructions.

## Stop conditions
- Budget spent; unsupported capability; correctness failure that cannot be safely isolated;
  missing baseline; evidence too noisy for a defensible decision.
- Do not claim unmeasured hardware speedups or change the acceptance contract after testing.
```

### 8.2 声明式路由示例（未来可选，非现有 API）

```yaml
workflow: optimize-training-throughput
steps:
  - id: contract
    skill: define-performance-contract
    produces: [contract.json]
  - id: discovery
    skill: discover-training-system
    requires: [contract.json]
    produces: [environment.json]
  - id: baseline
    skills: [compute-model-mfu, profile-whole-update]
    requires: [contract.json, environment.json]
    produces: [baseline.json, findings.json]
  - id: specialize
    requires: [findings.json]
    routes:
      communication: [profile-collective-communication, optimize-communication-overlap]
      memory: [manage-memory-lifetimes, recompute-policy]
      moe: [moe-ep-communication, optimize-moe-load-balance]
      compute: [optimize-training-kernels, kernel-microbenchmark]
  - id: validate
    skills: [verify-training-semantics, compare-performance-runs]
    requires: [baseline.json, candidate.json]
    produces: [validation.json, decision.json]
```

分支中引用的 Skill 尚未实现时不纳入可执行 registry。静态校验能发现缺失依赖或环，不能证明 Agent 运行时实际加载。不要用未经验证的自定义 DSL 替换现有客户端机制。

## 9. Benchmark v2、实验管理与证据

### 9.1 建议数据结构

```yaml
version: 2
task_id: example-train-001  # illustrative only
objective:
  metric: effective_tokens_per_second
  direction: maximize
  constraints:
    - {metric: peak_memory_bytes, op: '<=', value: 1000000000}
workload:
  model_revision: '<pinned-model>'
  dataset_revision: '<pinned-data>'
  tokenizer_revision: '<pinned-tokenizer>'
  semantics_hash: '<sha256>'
  batch_and_sequence: '<explicit contract>'
measurement:
  boundary: complete_optimizer_update
  warmup: '<predeclared>'
  repeats: 3
  profiler_enabled: false
arms:
  - id: baseline
    code_revision: '<commit>'
    config_hash: '<sha256>'
    environment_artifact: baseline/environment.json
    raw_metrics: baseline/metrics.jsonl
  - id: candidate-001
    code_revision: '<commit>'
    config_hash: '<different sha256>'
    environment_artifact: candidate-001/environment.json
    raw_metrics: candidate-001/metrics.jsonl
```

这是设计示意，非当前校验器可用格式；示例数字和路径不代表实测。实现时明确 metric registry（单位、方向、合法值域、聚合方式），允许 goodput=0、acceptance rate=0 等合法零值，latency 则应为正数。保留 v1 和现有测试，不无提示改变字段含义。

实际记录需补充：每次运行的硬件/拓扑/版本、分配设备数、原始请求或 update 指标、计时窗口、有效 token、padding/丢弃、失败数、OOM、命令、代码 diff、配置、产物哈希。全局吞吐用 `sum(tokens)/sum(wall_time)` 对等口径的时间窗口聚合，单次不同窗口分别保留；延迟分位数从原始请求统计，不能将多个 P99 简单平均。

### 9.2 实验循环与预算

```text
bootstrap baseline → choose a bottleneck → hypothesis
→ preflight candidate → correctness gate → benchmark
→ compare with incumbent → accept/reject/inconclusive
→ record ledger → select next candidate or stop
```

实验状态：planned / running / passed / failed / blocked / inconclusive；结果是否被采用单独记录 accepted/rejected/not_decided。每次实验独立工作区或 worktree，保存 baseline/candidate config、日志、设备时长、失败原因、清理方式和 rollback。实际 launch/stop 由用户授权的 torchrun、shell、Slurm、Ray 等外部环境执行。只停止自己创建的任务；预算耗尽、硬件故障、权限缺失或无法验证时终止，不循环空跑。

`experiments.jsonl` 建议字段：`experiment_id, parent_id, hypothesis, skill_ids, code_revision, config_hash, environment_hash, workload_hash, command_artifact, status, metrics_artifact, correctness_artifact, device_hours, wall_seconds, decision, reason, rollback_ref`。

实验策略：先排除数据口径/环境问题，按收益上限、风险和成本排序；先单变量归因，之后允许明确交互项的小范围联合搜索（如 EP + overlap）。搜索失败也记录。最后在独立复测集比较初始 baseline 和最优候选，避免多次选择噪声造成的乐观偏差。

### 9.3 判定门禁

- Gate 0：授权、资源、能力、固定 workload 和版本完整。
- Gate 1：构建、API/shape/dtype、异常输入与边界。
- Gate 2：数值参考；适用时 forward、dgrad/wgrad、grad accumulation、loss、optimizer、MoE 路由/通信守恒、checkpoint/resume、模型/服务质量。
- Gate 3：性能 matched A/B，不启 profiler，记录原始样本、波动、缓存/graph 与分配资源。
- Gate 4：独立复测及不同代表性 shape、并发或序列分布；比较退化。
- Gate 5：人类审查并决定是否保留/提交，工具不得自行晋级规则。

建议初始验收策略（项目可调整，必须事前固定）：至少 3 次独立重复；根据基线波动增加样本；吞吐收益大于预先定义的噪声带（例如 3%，仅初始示例）且满足质量、内存、SLO 硬约束；不确定区间跨越门槛则 inconclusive。条件允许时交错 A/B 次序和配对分析。不要用统一 1e-3 数值容差覆盖全部算子/dtype；用独立参考、任务语义、误差分布确定阈值。性能指标的改善不能替代数值/模型质量验证。

## 10. 真实任务集与 RSI 自我改进

### 10.1 推荐黄金任务（需要设备和真实采集才能完成）

| ID | 场景 | 初始规模建议 | 验收 |
|---|---|---|---|
| T01 | Dense BF16 训练 MFU 诊断 | 1→8 张 910C；选能稳定运行的小模型 | 完整 update、有效 token、loss/grad、MFU 账本 |
| T02 | MoE EP 不均衡与通信优化 | 单节点 8 张→两节点 | token/weight/grad 守恒，慢 rank，吞吐与内存 |
| T03 | 长上下文 CP/recompute | 单/多节点按可用资源 | mask/position、loss、显存、有效吞吐 |
| I01 | vLLM-Ascend serving | 固定模型，短/长输入输出及多并发 | p50/p95/p99、TTFT/TPOT、goodput、质量 |
| I02 | KV cache/ACLGraph | 1–8 张，冷热缓存分别测试 | cache 语义、replay、fallback、SLO goodput |
| K01 | GEMM 或 fused RMSNorm/SwiGLU | 单 NPU，多 shape、边界和 dtype | reference、forward/backward、micro 与 layer/update |
| R01 | RL rollout + actor update | 已可运行的 verl/MindSpeed 环境 | 完整 iteration、logprob/奖励、权重版本、吞吐 |
| M01 | DeepEP/Grouped GEMM 迁移 | 1→8→多节点，依功能需要 | 训练/推理分别通过；记录 fallback 和 unsupported |

先选择 T01、I01、K01 三项构成最小集，T02 与 R01 在具备资源后加入。上述只是任务定义，当前未在 910C 执行。

### 10.2 Skill 效果如何量化

```mermaid
flowchart LR
    A[固定任务集] --> B[Agent + 旧 Skill]
    A --> C[Agent + 新 Skill]
    B --> D[同预算与独立验证]
    C --> D
    D --> E[成功率 / 证据率 / 成本 / 退化]
    E --> F[Human Review]
    F -->|接受| G[Versioned Skill]
    F -->|拒绝| H[回归用例 / 原因]
```

控制模型/客户端版本、工具权限、任务初始代码、资源和预算；隔离不同 Agent 运行，评估者掌握独立契约，不提前泄露期望 patch。比较任务通过率、必需证据完整率、成功任务设备时长、Agent token/耗时、回归率及未运行/阻塞比例。区分代码优化收益和 Skill 带来的任务完成改进。失败归因分为 Skill 遗漏、路由错误、工具缺陷、目标环境、任务定义、测量噪声等。只有可复现、可归因、具有重复价值的问题才晋级为新 Skill/规则。

## 11. 分阶段实施计划（可直接交给 Coding Agent）

### PR 1 — Performance Contract & Benchmark v2（P0）

- [ ] 读 AGENTS.md、现有 benchmark v1 源码、tests、task-evidence 和已有格式。
- [ ] 扩展 v2 schema 支持吞吐、MFU、goodput、latency、内存及每 arm 环境/配置标识；保留 v1。
- [ ] 增加 `define-performance-contract`、`compute-model-mfu`、`compare-performance-runs`；编写纯 CPU 测试。
- [ ] 合成用例覆盖 NaN、错误单位、合法零值、缺失 arm、同 commit 不同配置、拓扑不匹配、非法采样、失败或不确定结论。
- [ ] 更新 `docs/task-evidence.md`、索引、侧车与检查器；运行统一检查。

验收：v1 原有行为不变，v2 合成正负例通过，错误口径明确失败，不能以格式通过声称真实性。

### PR 2 — 统一瓶颈诊断与 Ascend backend（P0）

- [ ] 扩展 `discover-training-system` 和现有 analyzer；新增 `ascend-profiler-analysis`、`diagnose-performance-bottleneck`、`profile-collective-communication`。
- [ ] 评估 msagent 固定 commit 的 profiling schema、许可、附属依赖；优先薄 adapter 读取只读产物。
- [ ] 统一 findings：phase、rank、shape、duration、critical_path、source_artifact、confidence、hypothesis、next_skill。
- [ ] 增加小型脱敏 DB/trace fixtures，测试区间重叠、rank 到达偏差、缺失/损坏字段、未知 schema。
- [ ] 写 910C capability matrix；真实采集未执行则标 not_run。

验收：同一离线输入可重复生成诊断报告；无 NPU 的 CI 仍可运行解析测试；不把缺失事件当作零时间。

### PR 3 — 训练吞吐 Workflow 和受控实验（P0）

- [ ] 复用 12 项训练/RSI 相关资源，不重复导入 InfraRSI 原子 Skills；借鉴 ATTUNE 的实验账本。
- [ ] 新增 `optimize-training-throughput`、`run-bounded-optimization-loop`；保持实际 job executor 外置。
- [ ] 接通 contract→baseline→finding→candidate→验证→decision；失败与预算停止测试。
- [ ] 用 T01 做真实验证（有设备和授权才执行），记录完整 update 和数值门禁。

### PR 4 — Serving Workflow（P0）

- [ ] 审阅 BBuf benchmark、capacity 和 vLLM/SGLang 官方接口；增加 `benchmark-serving`、`diagnose-serving-bottleneck`、`optimize-inference-serving`。
- [ ] 支持短/长 workload、到达率、warm/cold cache、成功/失败统计和 SLO goodput。
- [ ] vLLM-Ascend 路径按实际版本验证；不默认 CUDA 参数可用。
- [ ] 用 I01 做等预算 A/B，固定真实 workload；离线 fixture 和真实设备结果分别报告。

### PR 5 — 训练专项与 Kernel/迁移（P1）

- [ ] 合并 Megatron Bridge 与 Hyper-Parallel 的并行、MoE、内存和 overlap 参考；实现负载均衡与 PP 诊断。
- [ ] 增加 `ascend-kernel-optimization`、`port-kernel-to-ascend`、`optimize-kernel-end-to-end`；接入 CANNBot/msagent 能力，避免复制已迁出的插件路径。
- [ ] 完成 K01，优先 BF16 GEMM/融合算子的 forward/backward。
- [ ] 具备多节点设备和语义 reference 后完成 T02 与 M01。

### PR 6 — RL 联合优化及真实 RSI（P1）

- [ ] 新增 `profile-rl-iteration`（P0 可提前交付）、RL workflow、训推一致性 reference。
- [ ] 用 R01 比较完整 iteration，不只比较 rollout。
- [ ] 形成至少 3 个真实可重放黄金任务与旧/新 Skill 的受控 A/B；人类审查后晋级。
- [ ] 仅在多次真实任务证明价值后设计机器路由或更复杂搜索。MegaMoE、P/D 拆分与跨节点算子融合为后续 P2。

### 所有 PR 的 Definition of Done

```bash
python3 scripts/check.py --check
python3 scripts/check_skills.py
# 若修改角色适配，先按仓库流程生成，再运行：
python3 scripts/sync_agents.py --check
```

具体执行参数、依赖和解释器以 checkout 为准。不得默认测试已通过；报告实际命令、退出码、日志、未运行项及原因。新增/修改 Skill 同步索引、侧车、路由、必要文档、许可/NOTICE 与来源固定 commit。PR 仅在用户授权时创建；不得自动合并或推送 main。

## 12. 外部 Skill 迁入治理

采用三种方式：原样 vendor（强相关且许可允许，保留完整资源）、本地 adapter/reference（平台差异大，优先复用已安装工具输出）、仅引用（框架或库不适合复制）。先去重再迁入；名称相近不代表语义一致。对每项上游资源核查 license/NOTICE、脚本权限、网络/安装行为、路径越界、数据泄露、凭证访问、远程命令，未经审核不执行。

`UPSTREAM.md` 记录上游 URL、path、commit、许可、本地改动、适用版本、验证状态；现有 `INSTALL_SOURCE.json` 按项目规范选择保留。对移动分支不可谎称固定 commit。来源变更不自动晋级；重新运行相关回归与任务 A/B。

## 13. 已核实的源码快照索引

| 项目 | 本次读取的 commit / 方式 | 关键路径 |
|---|---|---|
| ai-infra-rsi | `b47f5d62288b5561173db2512424bac5d608e00f` | 完整树、README、AGENTS、contracts、task-evidence、benchmark 源码 |
| BBuf Skills | `a27c911b3cc855a900bd293f81b3cc86bd66eea8` | [serving benchmark](https://github.com/bbuf/ai-infra-auto-driven-skills/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-serving-auto-benchmark/SKILL.md)，完整树 |
| Ascend msagent | `9ffb1c767b3147cd6e4c5525143ee602dd0438e4` | [MFU calculator](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/op-mfu-calculator/SKILL.md)、[breakdown](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/msagent-profiler-breakdown/SKILL.md)，完整树 |
| ATTUNE | `c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6` | [skill/SKILL.md](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/skill/SKILL.md)，完整树 |
| InfraRSI | `512f8ea784054f4ca3331d03cc6589267a4cbdf5` | [skills](https://github.com/TokenRhythm/InfraRSI/tree/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills)，完整树 |
| TorchTitan | `45d098180d826b72caef013df18439134dcfc4f6` | [RL hillclimb](https://github.com/pytorch/torchtitan/blob/45d098180d826b72caef013df18439134dcfc4f6/torchtitan/rl/.claude/skills/inference_perf_hillclimb/SKILL.md)，完整树 |
| Megatron Bridge | GitHub API 读取 main 的 skills 目录，未固定 commit | [skills](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/skills)，官方性能文档 |

其他来源见各调研表内链接。此次为公开 Web/GitHub 的定向广泛检索，并非全网穷尽；部分来源仅查阅公开索引，未逐个审计所有附属脚本或许可证，迁入前必须复查。未执行设备 benchmark、未运行目标仓库测试、未创建 PR、未修改任何远程文件。所有拟议目录、阈值、实验规模与优先级均为设计建议，可按实际设备及人力调整。

## 14. 最终建议

先完成四件事：统一性能数据契约、Ascend 910C 离线诊断、训练吞吐 Workflow、推理 Serving Workflow。以真实 T01/I01/K01 回归任务证明它们可用，再扩展 MoE、RL、Kernel 迁移和自动优化。项目价值应由 Agent 在同等资源下解决多少真实性能问题、交付多少可复核的正确性与性能证据衡量，而不是 Skill 的目录数量。
