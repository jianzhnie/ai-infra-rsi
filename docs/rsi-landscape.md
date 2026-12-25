# AI 基础设施 RSI 调研与选型

**训练优化 · 推理服务 · 算子生成**　｜　2026-12-25　｜　25 个项目与研究 · 7 个评测基准　｜　14 份上游 Skill

> **一次优化成功，离证明 Agent 学会了优化还有多远？** 先在同一任务上复测改动，再把经验带到没见过的新任务，比较相同预算下有无这条经验的结果。前者检验代码，后者检验方法。

[快速选型](#start)　·　[理解 RSI](#loops)　·　[训练](#training)　·　[推理](#inference)　·　[GPU 算子](#gpu)　·　[昇腾算子](#npu)　·　[基准](#benchmarks)　·　[Skills](#skills)　·　[落地](#adoption)

<a id="start"></a>

## 1　先按问题选工具

训练提速要防止少做了计算，推理提速要防止更多请求超时，算子提速要检查模型是否真的受益。下面从这三个容易误判的地方入手。

![三条优化路径分别固定训练工作量、请求轨迹和算子输入，再回到完整更新、达标请求和调用方收益验收](figures/rsi-workloads.svg)

| 你手上有什么 | 建议从这里入手 | 第一件要拿到的证据 |
| --- | --- | --- |
| 一份能跑的分布式训练脚本 | [InfraRSI](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/README.md) 或 [ATTUNE](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/README.md) | 相同数据与更新语义下，完整更新耗时与每秒有效 token 数 |
| 一笔固定训练预算，允许改模型结构 | [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/README.md) | 相同时间预算内的验证集质量 |
| 一套 vLLM / SGLang 服务 | [LLM Autotuner](https://github.com/novitalabs/autotuner/blob/7ceb5ef840ca32d5697a77db3f8575e6c2e2d524/README.md) 先扫参，再看 [InferRSI](https://github.com/InferMatrixLab/InferRSI/blob/175ec1e86653202a8ce57b8c745697ba2341a2cc/README.md) | 相同请求轨迹下，调参能达到的最好结果 |
| 一段 PyTorch 热点代码 | [KernelAgent](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/README.md) 生成 Triton，再参考 [KDA](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/README.md) 回接引擎 | 未见输入的数值结果、热点占比、替换后的整机表现 |
| 一份昇腾算子需求或低效实现 | [Ascend Agent Skills](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/README.md) 做开发，[msagent](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/docs/zh/agent_guide/operator.md) 做诊断 | 目标设备上的编译、精度、实际调用路径和耗时 |
| 一堆历史优化日志 | [InferRSI 的知识对照](https://github.com/InferMatrixLab/InferRSI/blob/175ec1e86653202a8ce57b8c745697ba2341a2cc/docs/benchmarks/benchmark-comparison.md) | 给同一个 Agent 看或不看这些经验，新任务结果差多少 |

**阅读范围**　关注能从执行反馈中学习的系统，以及支撑它们的工程技能和独立评测。GitHub 链接定位到审读时的文件和完整提交，arXiv 链接指定论文版本。结论来自公开材料审读，未安装第三方执行器，未复跑设备性能。表中的“建议”“限制”和算例是本次分析。

<a id="loops"></a>

## 2　什么改进才算递归

RSI 是 Recursive Self-Improvement，通常译为递归自我改进。工程实践里最容易混淆两件事。**第一次比较看产物，第二次比较看产生这些产物的方法。** 本文按公开可核对的机制区分下列情况，分类用于选型，不给项目打成熟度分。

| 类型 | 下一轮实际改变什么 | 判别问题 |
| --- | --- | --- |
| 技能或工具 | 提供操作步骤、脚本、硬件知识 | 谁决定下一步？只有文档时，仍由人或外部 Agent 决策 |
| 任务内搜索 | 配置、模型、算子或代码补丁 | 本轮测量是否影响下一轮候选？下一轮可以从最快的合格版本继续 |
| 跨任务改进 | 检索到的经验、操作规则、验证脚本或策略 | 移除这些经验后，留出任务是否变差？有日志只证明记录过 |
| 改写优化器 | Agent 自身代码、提示、策略或模型权重 | 新旧优化器在相同条件下谁更可靠、代价更低？ |
| 独立评测 | 固定任务、验证器和计分条件 | 候选能否改动测试、基线或计时边界？ |

![任务甲筛选并复测候选，把经验带到未参与提炼的任务乙，按等预算比较原流程和新规则](figures/rsi-feedback.svg)

### 哪些证据更接近“方法真的变好了”

- **看经验的增量**。[InfraRSI 作者](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/README.md)报告，Qwen3.5-9B 在 8 张 H100 上的最终加速比为冷启动 1.70×，只引入其他 GPU 型号的经验后为 1.82×。按同一基线的吞吐比换算，两组相对差约为 `1.82 / 1.70 − 1 = 7.1%`。这是用作者公布的舍入值计算的单一案例，不能把 1.82× 全归功于经验，也无法据此估计跨任务的平均收益。
- **看未见任务**。[RSI-Opt](https://arxiv.org/abs/2610.32026v1) 同时报告开发任务和留出任务，并指出跨模型、跨任务的迁移效果存在差异。只在整理规则时用过的任务上复测，会高估泛化能力。
- **看能否关闭某项能力**。[InferRSI 的对照协议](https://github.com/InferMatrixLab/InferRSI/blob/175ec1e86653202a8ce57b8c745697ba2341a2cc/docs/benchmarks/benchmark-comparison.md)支持成对切换知识库。协议提供了验证办法，实际是否受益仍需看具体任务的独立复测。

### 三个通用参照

| 项目 | 反馈怎样生效 | 最适合借鉴什么 |
| --- | --- | --- |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/blob/860deb136900a4b335a2857a90030627cd69304b/README.md) | 用外部评分筛选程序，保留多个方向的候选种群 | 有可靠评分函数时用来做搜索对照。进化目标程序本身无法证明优化器进步 |
| [AReaL-RSI](https://github.com/areal-project/AReaL-RSI/blob/b3d2c0acbbc84b2682ba28e6e4c878309411a1de/README.md) · [论文](https://arxiv.org/abs/2610.18083v1) | 团队长期分配研究任务，整理可编辑经验，保留审核反馈 | [多轮训练示例](https://github.com/areal-project/AReaL-RSI/blob/b3d2c0acbbc84b2682ba28e6e4c878309411a1de/examples/tir/RESEARCH.md)区分验证集选择与测试集评估，不要求更新基础模型 |
| [Darwin Gödel Machine](https://github.com/jennyzzt/dgm/blob/a565fd2d1dca504ef5104a7cc0f3bdc4ab9b4fd2/README.md) | Agent 改写自身代码，以编程基准评估新版本 | 研究“谁在变强”时的参照。迁移到训练与推理还要重新设计硬件和质量评测 |

<a id="training"></a>

## 3　训练先区分模型质量和系统效率

**同样的 5 分钟里把模型训练得更好**，与**用更短时间完成同一批训练工作**，对应两条不同的研究路线。前者允许调整算法，后者必须锁住工作量与语义。

| 项目或研究 | 实际优化对象与反馈 | 复用价值与限制 |
| --- | --- | --- |
| [Karpathy autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) | Agent 改 `train.py`，单卡训练 5 分钟，按验证集每字节比特数 `val_bpb` 决定保留或撤回 | 最小可读循环。启动与编译不计入这 5 分钟，改模型规模后的结果不能直接写成系统提速 |
| [Frontier automated speedrun](https://github.com/PrimeIntellect-ai/frontier-automated-speedrun/blob/38e258afefb1ce206dd7595aa71d7740da405742/README.md) | 在 NanoGPT 优化器任务上减少达到目标损失所需步数，用固定种子复验 | 有轨迹、规则与验证器可读。步数下降仍需核对每步代价 |
| [InfraRSI](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/README.md) · [论文](https://arxiv.org/abs/2611.11558v1) | 固定任务与可改范围，先测噪声和瓶颈，再搜配置与补丁，复验后沉淀跨硬件经验 | 适合已有训练仓库。重点看失败成本如何入账、切换设备时如何重验 |
| [ATTUNE](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/README.md) · [论文](https://arxiv.org/abs/2610.17528v3) | 在 GPU 小时预算内跑短任务，读逐 rank trace，单项调整，按正确性规则筛选 | 开箱路径围绕 Megatron-LM、slime 和 Kubernetes 上的 RayJob。换栈需另接启动、指标与检查 |
| [HyperInfraRSI 论文](https://arxiv.org/abs/2612.05885v1) | 依据 HyperParallel trace 修改代码与配置，验证数值及实现是否生效，用关闭 profiler 的完整更新计时 | 将跨负载经验写成流程和可执行检查。论文明确将辅助预测采样变化划为新负载 |
| [RSI-Opt 论文](https://arxiv.org/abs/2610.32026v1) | 训练期间调整优化器，跨轮由另一个 Agent 更新提示、操作手册、优化器代码库与决策频率 | 适合研究优化策略如何积累。单个模型上的最佳学习率无法证明迁移 |

**值得复用的判断**　[HyperInfraRSI](https://arxiv.org/abs/2612.05885v1) 的一个案例从全部辅助预测锚点切换为每序列采样 1,024 个。论文将其作为新任务处理。若复盘时直接把采样前后的 MFU（模型算力利用率）相除，就会把训练量变化混入系统收益。应在同一采样条件下重新建立基线。

**回到本仓**　先用 [choose-parallel-layout](../.agents/skills/choose-parallel-layout/SKILL.md) 筛掉不可行布局，再按 [profile-whole-update](../.agents/skills/profile-whole-update/SKILL.md) 对齐同一步的所有 rank，最后用 [verify-training-semantics](../.agents/skills/verify-training-semantics/SKILL.md) 核对训练语义。阶段最慢值可能来自不同 rank，不能直接相加。

<a id="inference"></a>

## 4　推理先建调参基线，再决定要不要改引擎

同一个服务可以在长输入时受预填充限制，在长输出时受解码限制，在高并发时受调度和缓存限制。先按负载拆开测，再看混合流量。

| 项目或研究 | 实际优化对象与反馈 | 复用价值与限制 |
| --- | --- | --- |
| [Novita LLM Autotuner](https://github.com/novitalabs/autotuner/blob/7ceb5ef840ca32d5697a77db3f8575e6c2e2d524/README.md) | 在硬件和服务目标约束下搜索 SGLang、vLLM 参数 | 作为等预算扫参基线，防止把默认配置偏弱误读成 Agent 能力 |
| [InferRSI](https://github.com/InferMatrixLab/InferRSI/blob/175ec1e86653202a8ce57b8c745697ba2341a2cc/README.md) | 外层对引擎改动做基线与质量复验，内层做知识开关对照 | [成对比较协议](https://github.com/InferMatrixLab/InferRSI/blob/175ec1e86653202a8ce57b8c745697ba2341a2cc/docs/benchmarks/benchmark-comparison.md)可直接借鉴，尤其是证据不完整时怎样排除配对并记录原因 |
| [RSInfer](https://github.com/open-agent-infra/RSInfer/blob/92223f602f9410be7391f23f64c9001934ff65d2/README.md) · [论文](https://arxiv.org/abs/2612.05815v3) | 将驻留状态与可替换逻辑分开，协调多 rank 版本切换与回滚 | 适合引擎重启成为实测瓶颈的场景。热更新候选仍需冷启动验证 |
| [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve/blob/3fe886c99e183d4bc37497876c088717d0f8f9e3/README.md) | 并行探索引擎补丁，审阅跨轮轨迹，调整 Agent 工作流与带硬件条件的经验 | 已预优化的引擎与原生引擎要分列，先厘清收益来自起始版本还是搜索过程 |
| [FleetRSI 论文](https://arxiv.org/abs/2612.16214v1) | 将 Agent 的方案探索与 GPU 上的评测调度分离，减少决策等待和重复初始化 | 研究单位时间能验证多少候选。优化平台的吞吐和服务本身的吞吐应分列 |
| [AIBuildAI Inference Agent](https://github.com/aibuildai-inc/aibuildai-llm-inference-agent/blob/43cb78dc7ee98ea83f46b3bee12d2875d0a9dc9b/README.md) | 迭代 EAGLE 草稿头架构、训练数据与草稿树配置，由独立程序计分 | 适合投机解码。应把草稿训练成本、接受率与最终服务延迟分别报告 |

**为什么要和简单搜索比？** [InferenceBench](https://arxiv.org/abs/2607.20468v1) 在单张 H100、两小时预算下分开评估预填充、解码、并发吞吐和综合目标。论文报告，测试中的 Agent 即使超过朴素基线，仍可能输给同预算超参数搜索。上线前至少保留默认配置、常规扫参、Agent 三组，统一搜索预算和质量要求。

**算例，非实测**　相同 60 秒内均发出 1,000 个请求，只统计窗口内完成且通过质量检查的响应。A 成功 960 个，其中 900 个满足全部延迟目标。B 成功 990 个，其中 840 个达标。A 的 goodput 为 15 请求/秒，B 为 14 请求/秒。B 的成功率更好，达标吞吐却下降了 6.7%。如果还有失败率上限，必须先判断两组是否有资格入选。

**回到本仓**　[benchmark-serving](../.agents/skills/benchmark-serving/SKILL.md) 固定请求轨迹和计时窗口，[optimize-serving-scheduler](../.agents/skills/optimize-serving-scheduler/SKILL.md) 核对多档负载。首 token 等待时间（TTFT）、后续每 token 时间（TPOT）、端到端尾延迟与失败率都要留存。

<a id="gpu"></a>

## 5　GPU 算子生成要追到调用方

先确定手上有 PyTorch 参考实现、已有高性能算子，还是一条真实引擎路径。三种起点分别适合从生成、改写和回接验证开始。

| 项目或研究 | 从什么开始，如何迭代 | 关键判断 |
| --- | --- | --- |
| [KernelAgent](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/README.md) | 从 PyTorch 程序出发，分解子图、生成和验证 Triton，再组合优化 | 保留子图与最终组合的测试，单段正确无法保证组合正确 |
| [AutoKernel](https://github.com/RightNow-AI/autokernel/blob/48f3ac93c2c3d0595ac342544b0883f2c95d0085/README.md) | 定位模型热点，用固定评测反复修改实现，保留或回退，再核验整体结果 | 适合学习如何限定可编辑文件和搜索范围 |
| [KDA](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/README.md) · [硬件技能](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/skills/README.md) | 任务定义形状、基线和精度要求，多个 Agent 并行提交，隔离评测器判分，再回到服务引擎 | 适合真实业务热点。把评测器与候选代码分开，记录实际选中的实现 |
| [ForgeKernel](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/README.md) · [论文](https://arxiv.org/abs/2611.04998v1) | 以胜出实现作为下一轮参考，把硬件探测验证过的发现写回知识库。覆盖 NVIDIA GPU 和昇腾 NPU | 对照上一轮最优实现，同时保留最初基线，避免只看到逐轮小胜 |
| [CompoundingKernel 论文](https://arxiv.org/abs/2611.19230v2) | 从 PyTorch 定义开始，保存通过检查的实现及其父子关系，控制器选择继续修改或重开方向 | 适合研究搜索分支和评测供给。单题积累与跨题迁移要分别验证 |
| [Kevin 论文](https://arxiv.org/abs/2507.11948v1) | 用编译、执行和正确性反馈训练多轮 CUDA 生成策略 | 更新模型权重。评估时要区分训练投入、推理采样次数和实际编译预算 |

**算例，非实测**　一个算子占原请求串行关键路径的 20%，算子本身提速 2 倍。假设其余耗时不变且没有新开销，端到端加速比为 `1 / (0.8 + 0.2 / 2) ≈ 1.11×`，即耗时从 100 ms 降到 90 ms。若融合额外引入 12 ms 的格式转换，耗时会变成 102 ms。并发流重叠时，还要先确定究竟有多少时间能从关键路径上消失。

**回到本仓**　用 [kernel-microbenchmark](../.agents/skills/kernel-microbenchmark/SKILL.md) 留下局部证据，用 [optimize-kernel-end-to-end](../.agents/skills/optimize-kernel-end-to-end/SKILL.md) 回接调用方。反例至少覆盖尾块、非连续输入和真实形状分布。参与训练的算子还要验反向与梯度。

<a id="npu"></a>

## 6　昇腾算子要把 Host 和设备侧一起看

Ascend C 的 Host 侧会根据输入和硬件决定如何分块、分核及准备参数。只保留设备侧 Kernel 代码，可能丢失决定性能的那部分配置。下面区分方法论文与可直接阅读的工具入口。

| 研究或项目 | 它把反馈用在哪里 | 本仓可借鉴的动作 |
| --- | --- | --- |
| [AgenticCANN](https://arxiv.org/abs/2607.26661v3) | 分阶段提供 Ascend C 知识，候选发现与后续调优采用不同探索方式 | 分开记录首次可编译、首次正确和首次超越基线所需成本 |
| [AscendOptimizer](https://arxiv.org/abs/2603.23566v2) | 对强实现逐项撤销优化，观察性能损失。以硬件反馈搜索 Host 分块与搬运配置 | 用消融验证某个技巧是否必要，保存 Host 与 Kernel 的成对版本 |
| [AscendLLM](https://arxiv.org/abs/2612.09625v1) | 用开发轨迹更新技能与更新技能的方法，并将筛选后的轨迹用于模型后训练 | 分别比较技能版本、模型版本，防止将二者收益混为一谈 |
| [MindStudio msagent Operator](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/docs/zh/agent_guide/operator.md) | 从昇腾算子性能数据定位瓶颈、给出建议并支持调优流程 | 先核对芯片、CANN 版本和采集字段。算子级优化还需完整模型验证 |

**回到本仓**　从 [port-kernel-to-ascend](../.agents/skills/port-kernel-to-ascend/SKILL.md) 确认移植边界，按 [ascend-kernel-optimization](../.agents/skills/ascend-kernel-optimization/SKILL.md) 验证性能。将芯片、工具链、输入分布、分块参数和精度标准放在同一条记录中。Hopper 的访存结论不能直接作为昇腾调优参数。

<a id="benchmarks"></a>

## 7　七种基准分别能回答什么

| 评测入口 | 最适合回答 | 结果不能单独证明 |
| --- | --- | --- |
| [RSIBench-Infra](https://arxiv.org/abs/2611.24395v2) | 20 项训练与推理任务，覆盖 NVIDIA GPU 和昇腾 NPU，独立评测提交的环境改动 | 同一策略能稳定迁到未测集群 |
| [InferenceBench](https://arxiv.org/abs/2607.20468v1) | 在固定单卡时间内，Agent 能否超过同预算配置搜索 | 多节点线上流量稳定性 |
| [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench/blob/1f2cabe7932dbe54725518496e18d18d36005a70/README.md) | 在锁定的 vLLM 或 SGLang 版本上接新模型、提速、修复回归，由独立验证器构建并运行 | 仅通过接入测试就获得性能收益 |
| [KernelBench](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/README.md) | 从 PyTorch 定义生成正确且更快的实现 | 热点在生产模型中的占比与系统收益 |
| [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/README.md) · [Trace 格式](https://github.com/flashinfer-ai/flashinfer-trace/blob/31fbc2eee6cfb9a4164ad9f3bf1e67eb452a9d1c/README.md) | 在部署采集的算子工作负载上比较不同实现 | 调度、排队与服务尾延迟也改善 |
| [NPUKernelBench](https://github.com/weich97/NPUKernelBench/blob/6b842167995b057cdfaa6fc7dddc51e5692f4667/README.md) | Ascend C 生成、编译、数值和性能评估 | 当前目标芯片和框架的集成已通过 |
| [CANN Bench](https://arxiv.org/abs/2607.20518v1) | 拆开看编译、功能和性能，同时参照 PyTorch 基线和硬件性能上界 | 综合高分意味着每个必测输入都数值正确 |

**不要把项目主页的加速倍数排成榜单。** 至少同时公开基线实现、模型与形状、有效工作量、硬件和软件、搜索预算、是否包含编译预热、失败处理与独立复测结果。不同题集上的通过率也不能直接相减。

<a id="skills"></a>

## 8　按场景查找 14 份上游 Skills

以下链接固定至审读时的 Git 提交，已核对文件内容。只读一份时，训练选 ATTUNE，推理选 vLLM 的基准流程，算子选 FLA 的优化循环。使用前先看其依赖、许可和执行权限。部分流程会启动真实作业。

| 场景 | 上游 Skill 源文件 | 建议先读的内容 |
| --- | --- | --- |
| 训练 | [amazon-science / autotune-training-throughput](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/skill/SKILL.md) | 短跑如何排序、何时停止、如何复核正确性和管理 GPU 小时 |
| 训练 | [NVIDIA / nemo-mbridge-perf-moe-optimization-workflow](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md) | Megatron Bridge 的 MoE 显存、通信和计算瓶颈怎样分别取证 |
| 推理 | [NVIDIA / aisim-deployment-search](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/aisim-deployment-search/SKILL.md) | 硬件和预算已定时用 CPU 仿真筛选部署配置，结果需上机复核 |
| 推理 | [NVIDIA / trtllm-serve-config-guide](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/trtllm-serve-config-guide/SKILL.md) | 为单节点 TensorRT-LLM 生成有出处的起始配置，区分延迟与吞吐目标 |
| 推理 | [vllm-project / vllm-bench-serve](https://github.com/vllm-project/vllm-skills/blob/c99623410c1531148ff9b39fe1dcb27efbf4bf23/plugins/vllm-skills/skills/vllm-bench-serve/SKILL.md) | 如何选数据集、控制请求到达率、保存服务端点的测量结果 |
| 推理 | [BBuf / llm-serving-auto-benchmark](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/34c6973416eda9b6b43f82f982f3a03b43b86335/skills/llm-serving-auto-benchmark/SKILL.md) | 同一负载、设备预算和服务目标下如何比较不同引擎 |
| 诊断 | [BBuf / llm-torch-profiler-analysis](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/34c6973416eda9b6b43f82f982f3a03b43b86335/skills/llm-torch-profiler-analysis/SKILL.md) | 利用已有 PyTorch trace 识别调用点、重叠机会与融合候选 |
| GPU | [huggingface / cuda-kernels](https://github.com/huggingface/kernels/blob/0b0efc1de189b94f41b7f47a4d5e46cd05fd056c/kernel-builder/skills/cuda-kernels/SKILL.md) | Hugging Face Kernel Builder 的绑定、打包约束与基准流程 |
| GPU | [NVlabs / kernel-profiling](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/skills/kernel-profiling/SKILL.md) | 先建立资源和指令周期预算，再用计时和剖析检验瓶颈假设 |
| GPU | [NVlabs / sm90-hardware](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/skills/sm90-hardware/SKILL.md) | Hopper 特定的硬件上限与实现陷阱，注意架构限制 |
| 算子 | [fla-org / fla-optimization-loop](https://github.com/fla-org/flash-linear-attention/blob/c898686004183bd44ee31e6f0cd02cea4a109c20/.agents/skills/fla-optimization-loop/SKILL.md) | 固定参考实现、容差、计时逻辑和测试矩阵，防止候选改变判分规则 |
| 昇腾 | [fla-org / fla-ascend-performance](https://github.com/fla-org/flash-linear-attention/blob/c898686004183bd44ee31e6f0cd02cea4a109c20/.agents/skills/fla-ascend-performance/SKILL.md) | 结合 NPU trace 核对片上缓冲容量、数据搬运与启动限制 |
| 昇腾 | [Ascend / ascendc-operator-dev](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascendc-operator-dev/SKILL.md) | 从需求、Host 分块、设备代码到编译验证的编排顺序 |
| 昇腾 | [Ascend / ascendc-operator-precision-eval](https://github.com/Ascend/agent-skills/blob/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascendc-operator-precision-eval/SKILL.md) | 如何针对已编译安装的 Ascend C 算子设计精度测试 |

<a id="adoption"></a>

## 9　本仓怎样把调研变成可验证的改动

**建议先检验一条规则的价值，再扩大自动化范围。** 仓库已有离线分析器、任务账本和复核流程。以下是建议的研究设计，尚未执行。

| 顺序 | 可以从哪里开始 | 何时值得继续 |
| --- | --- | --- |
| 1 · 固定判分 | [定义性能契约](../.agents/skills/define-performance-contract/SKILL.md)，冻结数据、质量、代码范围、设备与预算。单列不可修改的评测器 | 故意少做工作或改写测试的反例拿不到有效分数 |
| 2 · 建立对照 | [训练与服务离线汇总](../autoresearch/README.md)配合[有预算的优化循环](../.agents/skills/run-bounded-optimization-loop/SKILL.md)。先保留人工配方和常规扫参 | 能复算原始指标，失败、编译、超时和最终复验均有成本记录 |
| 3 · 验证经验 | 用[经验改进流程](../.agents/skills/improve-optimization-skills/SKILL.md)写出规则、适用域、反例与撤回条件，比较开启和关闭时的结果 | 在未参与提炼的任务中，等预算获得更好结果，或更少成本达到既定目标 |
| 4 · 独立验收 | 按[性能对照](../.agents/skills/compare-performance-runs/SKILL.md)复测获胜产物，保留基线、原始样本和回滚点 | 硬约束全部通过，收益超过预设噪声门限，再由人工决定是否推广 |

### 一个能区分“补丁有效”和“方法有效”的例子

假设历史上有一条经验，“优化服务调度前，先检查长输入请求的首 token 排队时间”。下面四步能检验它是否值得写进共享 Skill。

1. **划分任务**。从历史任务甲提炼规则，把未参与提炼的模型和请求轨迹留给任务乙、丙。规则可以注明适用条件，不得携带乙、丙的答案或调优结果。
2. **只切换规则**。A 组使用原流程，B 组只增加这条规则。两组固定 Agent 模型版本、工具、搜索时间、设备小时与请求集，隔离工作区和记忆。另设常规扫参参照。
3. **分两次比较**。先让独立评测器在原始基线上复测各组最佳配置，再比较两组首次达标成本、预算内最佳达标吞吐、失败次数和未达标任务数。没找到合法候选也要计入分母。
4. **决定适用域**。若仅在长输入、高负载下受益，就把范围限定到该类请求。若误伤短请求或收益不稳定，保留反例并暂缓推广。多次测同一个候选只能估计测量噪声，验证搜索策略还需要独立重复整轮搜索。

### 本仓已有的离线工具

[回放工具](../.agents/skills/run-bounded-optimization-loop/SKILL.md)用同一批结果比较候选次序。[留出任务对照](validation.md#留出任务对照)则用独立记录比较两套流程，可追加常规扫参。第二版对照会核对计划摘要、开发负载、规则使用记录及基线漂移。超预算或中断的搜索单列成本。[算子反例](validation.md#算子回接的逐形状复核)展示了整体提速却因尾块退化而被拒绝的情况。按[合成示例](validation.md#复算合成示例)复算时，应看到规则组先失败后达标、对照组没有达标值，因此无法计算相对收益。示例只验证工具行为。

### 来源和复核边界

- 检索覆盖中英文 GitHub 项目和原生 Skills、arXiv 论文及作者技术材料。重点检索训练基础设施自优化、服务引擎搜索、CUDA/Triton 与 Ascend C 算子生成、独立验证器和经验迁移。收录有可定位一手资料且机制可区分的代表案例。按主要用途归类，跨平台项目只计一次。
- 第 2 至 6 节的项目表共 25 个系统或研究条目，第 7 节另列 7 个评测条目。一个项目同时列论文和仓库仍按一个条目统计。14 份 Skill 单独统计，与部分项目重叠。
- 版本核对覆盖 28 个 GitHub 仓库的 41 份文件（含 14 份 Skill）与 16 篇 arXiv 论文。核对论文题名、版本与公开研究描述，不推定作者已发布完整代码。仓库与论文描述的效果归上游所有。选型与算例为本文分析，不构成本仓设备性能结论。
- [项目已有来源记录](research.md)说明哪些做法曾被采用。[技能清单](skill-catalog.md)记录本仓实际来源。[RSI 设计](rsi-design.md)描述当前工程边界。调研快照与本仓曾采用的上游版本可能不同，实际来源以清单为准。
