# 按任务读取 Skill

进入目标组件前，先读目标仓库指令，再按本次改动或诊断目的选择下表入口。已有结构化性能场景时，可先用[场景路由](scenario-routing.md)生成组合计划，再只加载输出中当前阶段需要的 Skill。只加载适用的技能和按需参考，不因组件名称相近而加载整组规则。读取 Skill 不授权启动任务、修改分支或执行对外操作。

| 任务 | 先读的 Skill | 适用边界 |
| --- | --- | --- |
| 训练、RL rollout、Serving 或多阶段模型行为变更 | [training-inference-change](../.agents/skills/training-inference-change/SKILL.md) | 只读取相关参考；框架契约在目标 checkout 核实 |
| 完整 RL iteration 诊断 | [profile-rl-iteration](../.agents/skills/profile-rl-iteration/SKILL.md) | 覆盖 rollout 到权重同步、accepted/stale 样本 |
| RL 联合吞吐优化 | [optimize-rl-throughput](../.agents/skills/optimize-rl-throughput/SKILL.md) | 完整 iteration 门禁，不默认异步策略等价 |
| RL rollout/actor 资源分配 | [optimize-rl-rollout](../.agents/skills/optimize-rl-rollout/SKILL.md) | accepted/device-hour、freshness 与整轮验收 |
| RL 训推一致性 | [validate-train-infer-consistency](../.agents/skills/validate-train-infer-consistency/SKILL.md) | token/logprob/KL、采样与权重版本 |
| 训练完整 update 吞吐/MFU 优化 | [optimize-training-throughput](../.agents/skills/optimize-training-throughput/SKILL.md) | 组合入口，按需加载专项；T01 真实设备验证未执行 |
| 有预算的候选实验循环 | [run-bounded-optimization-loop](../.agents/skills/run-bounded-optimization-loop/SKILL.md) | JSONL 账本与停止条件；实际 executor 外置 |
| 性能实验前定义固定契约 | [define-performance-contract](../.agents/skills/define-performance-contract/SKILL.md) | 先固定 workload、指标方向、预算和门禁，事后不得放宽 |
| 计算训练模型 MFU/HFU | [compute-model-mfu](../.agents/skills/compute-model-mfu/SKILL.md) | 需要模型级 FLOPs 账本，不等同算子利用率 |
| 比较 baseline/candidate 性能 | [compare-performance-runs](../.agents/skills/compare-performance-runs/SKILL.md) | 使用 Benchmark v2 原始样本、硬约束和噪声门限 |
| SGLang Kernel API 新增、迁移、注册或去重 | [sglang-kernel-organization](../.agents/skills/sglang-kernel-organization/SKILL.md) | 命名空间与注册要求按目标 SGLang 版本核实 |
| FlashInfer CUDA Kernel 新增或集成 | [flashinfer-add-cuda-kernel](../.agents/skills/flashinfer-add-cuda-kernel/SKILL.md) | FFI、JIT、trace 与打包按目标版本核实 |
| Triton Kernel 实现、特化或预热 | [triton-kernel-writing](../.agents/skills/triton-kernel-writing/SKILL.md) | JIT 预热细节按需读取附属参考 |
| Kernel 性能比较或异常计时 | [kernel-microbenchmark](../.agents/skills/kernel-microbenchmark/SKILL.md) | 明确计时边界与缓存策略 |
| 真实模型 Kernel 端到端优化 | [optimize-kernel-end-to-end](../.agents/skills/optimize-kernel-end-to-end/SKILL.md) | micro 收益必须经过 layer/model/update/service 验证 |
| 算子融合 | [optimize-kernel-fusion](../.agents/skills/optimize-kernel-fusion/SKILL.md) | 联合流量、launch、forward/backward 和端到端门禁 |
| Ascend Kernel 优化 | [ascend-kernel-optimization](../.agents/skills/ascend-kernel-optimization/SKILL.md) | 先探测 CANN/toolkit，不继承其他芯片能力 |
| 算子移植到 Ascend | [port-kernel-to-ascend](../.agents/skills/port-kernel-to-ascend/SKILL.md) | 固定来源、保守 fallback、forward/backward 与多 rank |
| vLLM 模型前向微基准 | [vllm-model-microbenchmark](../.agents/skills/vllm-model-microbenchmark/SKILL.md) | 需对应版本与 CUDA 环境；不等同服务吞吐 |
| 在线 Serving benchmark | [benchmark-serving](../.agents/skills/benchmark-serving/SKILL.md) | 固定到达模型和 SLO，从原始请求计算 goodput |
| Serving 排队/prefill/decode 归因 | [diagnose-serving-bottleneck](../.agents/skills/diagnose-serving-bottleneck/SKILL.md) | 关联请求与 trace，不只看最佳并发点 |
| 端到端 Serving goodput 优化 | [optimize-inference-serving](../.agents/skills/optimize-inference-serving/SKILL.md) | 组合入口；质量与完整负载曲线门禁 |
| Serving batching/调度优化 | [optimize-serving-scheduler](../.agents/skills/optimize-serving-scheduler/SKILL.md) | 多到达率曲线与最佳观测点，不拟合未测容量 |
| Serving 设备与成本规划 | [plan-serving-capacity](../.agents/skills/plan-serving-capacity/SKILL.md) | 只从满足 goodput 的实测点选择最低成本配置 |
| KV block/前缀重用/preemption | [optimize-kv-cache](../.agents/skills/optimize-kv-cache/SKILL.md) | 命中与利用率之外另验正确性、隔离和完整 goodput |
| CUDA Graph/ACLGraph/replay | [optimize-graph-execution](../.agents/skills/optimize-graph-execution/SKILL.md) | capture、动态 shape、fallback、显存和端到端分开验证 |
| Speculative Decoding | [optimize-speculative-decoding](../.agents/skills/optimize-speculative-decoding/SKILL.md) | 接受率之外验证 target/draft 全成本、输出与 goodput |
| 精度与量化 | [optimize-precision-and-quantization](../.agents/skills/optimize-precision-and-quantization/SKILL.md) | 质量、真实 Kernel、训练语义、速度和显存联合门禁 |
| 已有 LLM profiler trace 诊断 | [llm-torch-profiler-analysis](../.agents/skills/llm-torch-profiler-analysis/SKILL.md) | 默认离线分析 |
| Ascend/msagent 离线产物诊断 | [ascend-profiler-analysis](../.agents/skills/ascend-profiler-analysis/SKILL.md) | 先核对 schema 和 910C 能力；本仓未内置 DB parser |
| 统一性能瓶颈归因 | [diagnose-performance-bottleneck](../.agents/skills/diagnose-performance-bottleneck/SKILL.md) | 从有效基线和 findings 路由，不叠加重叠阶段 |
| NCCL/HCCL 集合通信分析 | [profile-collective-communication](../.agents/skills/profile-collective-communication/SKILL.md) | 先区分 rank 到达等待、实际通信和重叠 |
| SGLang 多 rank 挂起或 collective 超时 | [sglang-distributed-hang-debugging](../.agents/skills/sglang-distributed-hang-debugging/SKILL.md) | 先区分状态分歧、进程退出与通信故障 |
| SGLang prefill/decode 或缓存 logprob 一致性 | [sglang-kl-consistency-test](../.agents/skills/sglang-kl-consistency-test/SKILL.md) | 不把 bit-exact 或历史阈值推广为通用门槛 |
| 清理死代码、重复实现或兼容层 | [sglang-code-cleanup](../.agents/skills/sglang-code-cleanup/SKILL.md) | 案例来自 SGLang，先核对目标契约 |

## 训练优化专项路由

以下 InfraRSI 迁入资源均为 experimental，先读各 Skill 的 UPSTREAM.md。它们提供方法，不提供上游 harness 或 GPU 执行授权；只选与当前问题相关的一项。

| 任务 | Skill | 关键边界 |
| --- | --- | --- |
| 硬件、拓扑、NUMA 或开关不生效 | [discover-training-system](../.agents/skills/discover-training-system/SKILL.md) | 从实际进程和执行证据确认 |
| 并行布局、微批次与累积 | [choose-parallel-layout](../.agents/skills/choose-parallel-layout/SKILL.md) | 公式和合法组合按目标框架 |
| PP 调度、fill/drain 与 stage 偏斜 | [optimize-pipeline-schedule](../.agents/skills/optimize-pipeline-schedule/SKILL.md) | 下界不等于精确 bubble，梯度与恢复单独验证 |
| 长上下文 CP 与 causal 负载 | [optimize-context-parallel](../.agents/skills/optimize-context-parallel/SKILL.md) | query/work 偏斜之外另验 mask/position、数值和恢复 |
| 完整 update 计时与慢 rank | [profile-whole-update](../.agents/skills/profile-whole-update/SKILL.md) | 同 rank/step 归因，阶段最大值不相加 |
| OOM、延迟初始化与状态驻留 | [manage-memory-lifetimes](../.agents/skills/manage-memory-lifetimes/SKILL.md) | 第二步、恢复与 allocator 外内存 |
| 重计算范围与开销 | [recompute-policy](../.agents/skills/recompute-policy/SKILL.md) | 目标版本互斥关系与生命周期 |
| MoE 布局、dispatch/combine | [moe-ep-communication](../.agents/skills/moe-ep-communication/SKILL.md) | 路由语义、数值与通信成本 |
| MoE hot expert 与 rank 偏斜 | [optimize-moe-load-balance](../.agents/skills/optimize-moe-load-balance/SKILL.md) | p95/max/mean/CV；路由算法变更单独验收 |
| MoE 全链路优化 | [optimize-moe-system](../.agents/skills/optimize-moe-system/SKILL.md) | 组合入口，不默认 MegaMoE/910C 支持 |
| NCCL/HCCL 通信 overlap | [optimize-communication-overlap](../.agents/skills/optimize-communication-overlap/SKILL.md) | 先测暴露通信并验证依赖、内存与数值 |
| 数据预取、传输和 offload | [optimize-data-path](../.agents/skills/optimize-data-path/SKILL.md) | 保持约定的数据契约并验证依赖 |
| 训练融合和 Kernel 替换 | [optimize-training-kernels](../.agents/skills/optimize-training-kernels/SKILL.md) | 复用现有 Kernel 实现与测量技能 |
| 性能优化的语义审查 | [verify-training-semantics](../.agents/skills/verify-training-semantics/SKILL.md) | 任务定义不变量与容差 |
| 保存、新进程恢复及导出 | [validate-training-lifecycle](../.agents/skills/validate-training-lifecycle/SKILL.md) | 支持导出时才验证导出路径 |
| 从优化任务提炼资源改进 | [improve-optimization-skills](../.agents/skills/improve-optimization-skills/SKILL.md) | 回归与人工审查，不自动写全局规则 |
| 结构化模型动作与预算协议 | [model-action-protocol](../.agents/skills/model-action-protocol/SKILL.md) | 协议参考，不引入执行引擎 |

PT2 编译器排障技能 `pytorch-compiler-debugging` 保持显式调用策略，不作为自动必读项。上游针对 speculative naming、冻结类、环境变量和 Rust processor 的专项规则尚未迁入；修改那些组件时读取目标仓库当前指令，不假设本仓库已提供对应技能。

## 来源

适配自 [modify-component-must-read.md](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.claude/rules/modify-component-must-read.md)，固定 commit `049bf85d931c9633d26094ae5ff9a7dbac6723b4`，许可见[已保留的 Apache-2.0 全文](../.agents/skills/sglang-kernel-organization/LICENSE)。本表按本仓库已提供的能力重新路由，不复制上游组件路径或宣称所有客户端自动加载。
