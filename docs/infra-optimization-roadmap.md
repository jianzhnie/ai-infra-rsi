# ai-infra-rsi 训练与推理优化路线图

调研日期为 2026-12-21。仓库基线为 [jianzhnie/ai-infra-rsi@945b5e7](https://github.com/jianzhnie/ai-infra-rsi/tree/945b5e73a02b366bed2ed921805aae4a822904de)。以下区分公开方法、仓库实现与待验证计划。文中的算例均为合成数据。

## 1. 项目判断

基线已有 79 个 Skill，覆盖训练、服务、MoE、RL、Kernel 和 Ascend 迁移。已有 `mfu` 能算单窗口指标，`serving-curve` 能比较不同到达率，Benchmark v2 能判断一对实验。中间缺了三步。新模型接入时，缺少可复用的装载预检。大规模训练时，手算 mesh 容易混淆数据副本和专家组。拿到多组结果时，挑最快的一次容易漏掉显存、数值或长尾退化。

建议把项目定位在**从原始证据生成下一轮可执行实验**。先让 Agent 能排除错误候选，再投资集群调度。此次增加 1 个模型接入 Skill，增强 5 个已有 Skill。更新后共 73 个专项和 7 个组合工作流。核心交付是 4 个可独立复跑的标准库命令。

| 任务 | 首选目标 | 不可牺牲的条件 | 本次实现 |
| --- | --- | --- | --- |
| 新模型快速接入 | 缩短从拿到权重到首个对齐结果的时间 | 架构、权重覆盖、参考输出和实际执行路径 | `model-preflight` 核对配置与权重名，列出待测项 |
| 并行组合 | 在预算内减少无效试跑 | world、GBS、样本、分组和切分语义 | `parallel-search` 枚举并输出第一项冲突及示例 |
| 训练提速 | 提高完整更新的有效 tokens/s/device | loss、梯度、显存上限、恢复、相同 FLOPs 口径 | `training-sweep` 对齐更新并按吞吐排复测顺序 |
| 在线推理 | 提高目标负载下满足 SLO 的请求数/秒 | 全曲线达标率、失败率、质量和资源 | `serving-sweep` 从逐请求记录复算并筛选 |

## 2. 公开实现中值得采用的做法

下表给出可直接核对的入口。原生 Skill、框架文档、自动调优器和论文承担不同职责。链接指向公开版本，落地时应固定目标 checkout 和接口版本。没有直接安装或复制上游执行器。

| 类别 | 来源 | 可借鉴做法与本仓取舍 |
| --- | --- | --- |
| 训练 Agent | [InfraRSI](https://github.com/TokenRhythm/InfraRSI) · [ATTUNE](https://github.com/amazon-science/attune) | 固定任务与预算，通过短跑、剖析和数值门槛缩小范围。本仓复用实验账本，设备作业由目标项目管理。 |
| 训练原生 Skill | [Megatron Bridge 配方推荐](https://docs.nvidia.com/nemo/megatron-bridge/nightly/skills/nemo-mbridge-recipe-recommender/SKILL.html) · [模型验证卡](https://docs.nvidia.com/nemo/megatron-bridge/latest/skills/create-model-verification-card/SKILL.html) | 区分收敛配方与性能映射。模型、数据、学习率计划改变时另开实验，不把吞吐上限配方直接用于正式训练。 |
| 分布式原生 Skill | [Megatron Bridge 并行策略](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/skills/nemo-mbridge-perf-parallelism-strategies/SKILL.md) | 分开计算 dense DP 和 expert DP。把拓扑偏好留给目标集群验证，不能把 GPU 机内约束复制到 910C。 |
| 并行实现 | [TorchTitan 配置](https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/configs.py) · [HyperParallel EP](https://github.com/mindspore-ai/hyper-parallel/blob/master/docs/guide/expert_parallel.md) | TorchTitan 所引版本将 replica 置于专家池外。HyperParallel 应查实际 recipe、mesh 和 dispatch 接口。离线工具显式选择池范围。 |
| 自动调优器 | [NeMo Auto Configurator](https://docs.nvidia.com/nemo-framework/user-guide/25.04/usingautoconfigurator.html) · [DeepSpeed Autotuning](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/autotuning.md) | 前者先生成候选再限制短跑步数，后者联合考虑 micro-batch 和 ZeRO。建议先筛布局，随后以实测显存选择重计算与状态切分。 |
| 指标定义 | [PaLM，MFU 定义与附录 B](https://arxiv.org/pdf/2204.02311) | MFU 使用有效模型计算，不把重计算当收益。峰值精度、设备计数和实际序列构成应单独留档。 |
| 推理原生 Skill | [vLLM Skills](https://github.com/vllm-project/vllm-skills) · [vllm-bench-serve](https://github.com/vllm-project/vllm-skills/blob/main/plugins/vllm-skills/skills/vllm-bench-serve/SKILL.md) | 部署、合成压测、前缀缓存和在线压测分开。保留完整请求和到达轨迹，再做跨配置比较。 |
| 模型接入 | [vLLM-Ascend model adapter](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/skills/vllm-ascend-model-adapter/SKILL.md) · [vLLM 测试](https://docs.vllm.ai/en/v0.34.0/contributing/model/tests/) · [SGLang 接入](https://github.com/sgl-project/sglang/blob/main/docs/docs/supported-models/support_new_models.mdx) | 优先验证已有注册，区分初始化、装载、prefill logits、生成文本和 logprobs。键匹配仅覆盖装载前的一部分。 |
| 推理优化与复盘 | [InferRSI](https://github.com/InferMatrixLab/InferRSI) · [BBuf Skills](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) | 固定质量评估，分别保留容量、trace 和新模型支持证据。把失败配置与环境写入账本，避免跨版本复用旧结论。 |
| 负载搜索 | [NVIDIA AIPerf Search Recipes](https://docs.nvidia.com/aiperf/latest/sweeping-adaptive-search/search-recipes) | 区分最大 goodput、满足 SLO 的最大负载和退化起点。本次只做已有负载点筛选，不拟合未测容量。 |
| 昇腾专项 | [Triton-Ascend profiling](https://github.com/Ascend/triton-ascend/blob/main/docs/en/debug_guide/profiling.md) · [FLA Ascend 性能 Skill](https://github.com/fla-org/flash-linear-attention/blob/main/.agents/skills/fla-ascend-performance/SKILL.md) | 算子分析与端到端基准分开。分别记录后端、shape、dtype、算子实际命中与回退路径。 |

## 3. 如何把 Skills 组合起来

```mermaid
flowchart TD
    A[固定目标、数据与预算] --> B{新模型或新加载器}
    B -->|是| C[核对映射和运行时输出]
    B -->|否| D{选择工作负载}
    C -->|通过| D
    C -->|失败| J[定位首次偏差并保留证据]
    D -->|训练| E[筛并行布局和进程组]
    E --> F[测完整更新与峰值显存]
    D -->|推理| G[回放同组请求和到达轨迹]
    F --> H[筛出符合约束的配置]
    G --> H
    H -->|有候选| I[独立 A/B 复测与人工审查]
    H -->|无候选| J
```

路由器读取 `docs/templates/performance-scenario.json`。将 `domain` 设为 training 或 serving，根据目标选择以下症状。只在运行时证明所需能力可用后进入对应性能实验。

| 症状 | 推荐顺序 | 下一份证据 |
| --- | --- | --- |
| `model_onboarding` | onboard-model → training-inference-change → 按模式验证 | 同输入参考输出、首个偏离层和加载日志 |
| `parallel_search`、`low_mfu` | choose-parallel-layout → profile-whole-update → compute-model-mfu → diagnose-performance-bottleneck | 每步最慢 rank、有效 token、显存峰值及可解释的变化 |
| `pp_bubble`、`long_context` | optimize-pipeline-schedule → optimize-context-parallel | 实际 stage 时间、每段有效工作量、mask 和位置校验 |
| `expert_imbalance`、`dispatch_bound`（moe 域） | optimize-moe-load-balance → moe-ep-communication → profile-collective-communication | 热点 rank、收发守恒、暴露通信和重叠 |
| `serving_sweep`、`low_goodput` | benchmark-serving → diagnose-serving-bottleneck → optimize-serving-scheduler → plan-serving-capacity | 每个到达率的原始响应、失败、成本与达标请求数 |

最后统一走 `run-bounded-optimization-loop` 和 `compare-performance-runs`。用完整运行窗口作为独立样本，记录不同的代码版本或配置散列，事先约定噪声带与回滚条件。不要把同一轮初筛中选出的最大值同时当作独立复测结论。

## 4. 四个可直接运行的例子

在应用变更后的仓库根目录运行。只需 Python 3.10+ 标准库。真实输入应复制到独立实验目录，保留原模板。

```bash
s=.agents/skills
d="$s/onboard-model/templates"
python3 -m autoresearch.performance model-preflight "$d/model-preflight.json" \
  --config "$d/config.json" --index "$d/model.safetensors.index.json"
python3 -m autoresearch.performance parallel-search "$s/choose-parallel-layout/templates/parallel-search.json"
python3 -m autoresearch.performance training-sweep "$s/compute-model-mfu/templates/training-sweep.json"
python3 -m autoresearch.performance serving-sweep "$s/optimize-serving-scheduler/templates/serving-sweep.json"
```

### 4.1 新模型怎样更快接入

用加载器期望的逻辑键表检查 HF 的 `config.json` 与分片索引。示例自动匹配 embedding，把 Q、K、V 三个源键映射到一个目标键。配置不一致、缺少源键、遗漏目标键都可提前定位。工具不打开权重，不能识别切片顺序错误。运行时需再对照 shape、dtype、RoPE、路由和首个偏差层。

建议记录两个时间点。首个正确结果用固定输入对齐参考 logits，首个可用版本还要通过训练的单步更新与恢复，或推理的增量解码与混批验证。按模型家族比较两段耗时，避免用一次成功启动衡量适配效率。

### 4.2 128 与 256 rank 并行配置

采用普通流水段内专家组，假设每个 rank 对应一个逻辑设备。dense 路径满足 `world = TP × PP × CP × DP`，专家路径满足 `world = PP × EP × ETP × EDP`。两者使用同一批 rank。每次更新的本地微批数为 `GBS / (DP × MBS)`。

| world | TP / PP / CP | EP / ETP | GBS / MBS | DP | 每次更新微批数 | 判断 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 1 / 4 / 1 | 32 / 1 | 128 / 1 | 32 | 4 | EDP 为 1，理想均衡非交错流水填排空占 3/7 |
| 256 | 1 / 4 / 32 | 128 / 1 | 8 / 1 | 2 | 4 | 段内只有 64 个 rank，无法组成 EP128 |
| 256 | 1 / 4 / 32 | 64 / 1 | 8 / 1 | 2 | 4 | 段内整除成立，需核验框架是否允许借用 CP 维度 |

128 rank 模板扫描 144 组，6 组因微批数无法整除被排除，24 组因专家组不匹配被排除。114 组还要经过框架校验和显存评估。若只够跑 3 组，建议保留当前基线，另选一个减少暴露通信的配置和一个减少流水空泡的配置。逐一注明联动变化的 DP、微批数及重计算状态。

### 4.3 如何解释训练与推理结果

**训练。** 示例基线三个同步更新的每步最大耗时是 2、3、2 秒。400 个全局有效 token、2 个逻辑设备得到 28.57 tokens/s/device，理论 FLOPs 为 8000，合成总峰值为 2000 FLOP/s，MFU 为 57.14%。候选为 33.33 tokens/s/device、66.67%。如果把显存上限从 64 GiB 调至 48 GiB，候选峰值 55 GiB，便失去复测资格。真实阈值必须在采集前确定。

**推理。** 每个请求同时满足启用的 TTFT、TPOT、端到端延迟门槛才算达标。达标率以全部请求为分母，goodput 以完整测量时间为分母。示例候选在 2 req/s 到达率下达标 2 req/s，基线只有 1 req/s。但候选在另一负载点出现超时，超过预设失败率上限，因此只保留基线。生产判断还需独立质量评估和足够的尾延迟样本。

## 5. 按优先级推进

| 阶段 | 交付 | 可验收的完成条件 |
| --- | --- | --- |
| P0 · 本次 | 模型、并行、训练、推理四个离线命令，模板、路由和测试 | 合成样例可跑，失败和未知状态可区分，旧命令兼容 |
| P1 · 优先 | HyperParallel 训练日志与 vLLM-Ascend 请求记录转换器 | 从脱敏原始日志复算时间、token、失败数，缺 rank、重复步、单位变化均能报错。以当前人工报告交叉验证 |
| P1 · 同期 | 目标版本 mesh 校验器、候选配置导出 | 保存每 rank 组成员，覆盖 TP、PP、CP、EP、HSDP 和变长输入。目标 parser 接受且组成员与预期一致才进入短跑 |
| P2 · 有设备后 | 910C 端到端基线、短跑与独立复测 | 固定样本和环境，训练报告 loss/grad、吞吐、MFU 与峰值，推理报告质量、达标率、goodput 与尾延迟。保留 OOM、超时和退化点 |
| P3 · 样本积累后 | 按预算选择下一组实验，归档可复用经验 | 与同预算网格或随机搜索比较，在留出任务上评价达到目标的设备小时、有效候选率、重复失败次数和错误推荐次数 |

### 离线开发与实测边界

命令与输入见[目标解析与预算回放](../autoresearch/README.md#目标解析与预算回放)。

- P1 配置。HyperParallel `1cf46869` 的 Trainer 解析器和布局求解器已接受合成计划的两个配置补丁。使用训练示例 train_parallel_offline.yaml，分别覆盖 MBS 1、2。尚无真实组成员与逐 rank 峰值，不能据此认定可运行。
- P1 记录。已有 HyperParallel 基线日志 baseline_8nodes_20layers_12steps.log 的 12 步共 786432 个记录 token，累计步时 28.91999 秒，预留显存峰值 7.21484 GiB。逐字段独立汇总一致。没有证据将这些 token 全部认定为有效 token。vLLM 详细导出只验证合成样例，真实请求及人工报告仍待核对。
- P2 复核。可归档失败成本、数值或质量门槛和独立 Benchmark v2 结果。尚未运行 910C 基线和短跑，不报告收益。
- P3 回放。可按预估合格率与成本建议下一项，按相同限制回放网格和建议顺序。合成数据只验证判定逻辑，预测校准和留出任务比较尚待真实样本。

### 910C 首轮验证建议

1. **单机。** 从 Qwen3-30B-A3B 或已有可复现实验开始，按实际逻辑 rank 计数。固定 BF16、输入顺序、GBS、序列和负载。记录驱动、CANN、torch_npu、框架 SHA、拓扑与实际执行路径。逐个验证模型加载、单步前反向或增量解码。
2. **多机训练。** 从 8 扩至 16、128 rank，每个规模内单独建立基线。先核对 HCCL 组与路由守恒。自然路由及热点路由分开采集，比较普通 All-to-All 与候选通信路径。显存紧张时再引入分块，记录分块引起的额外调用与重排时间。
3. **在线推理。** 用固定长短请求混合与多档到达率，分别观察冷缓存和热缓存。TTFT 退化先核对排队和 prefill，TPOT 退化先核对 decode、KV 和通信。一次只调整调度、缓存、图模式或量化中的一项。
4. **复核。** 先通过数值与资源门槛，再做关闭 profiler 的交错 A/B。实际设备预算由任务契约给出。关键证据缺失时保留 unknown 或 not_run，空候选列表也应作为有效实验结果归档。

首轮项目指标建议同时跟踪新模型首次对齐耗时、无效设备作业占比、每设备小时确认的合格候选数和跨任务回归率。建立首批基线后再设置改善目标。现有命令没有启动训练、部署服务或证明任何硬件提速。
