# Skill 清单

<!-- 上半部分由 scripts/sync_skills.py 生成。上游参考及附录由维护者编辑。 -->

按[任务路由](skills.md)选择入口。状态表示维护阶段，设备、客户端与性能结论需另查验证记录。

| Skill | 类型 | 状态 | 适用任务 | 任务边界 | 上游 |
| --- | --- | --- | --- | --- | --- |
| [algorithm-extraction](../.agents/skills/algorithm-extraction/SKILL.md) | atomic | experimental | 从指定 Python 函数提取签名、调用、返回表达式和源码摘要。 | 只描述源码中能静态确定的算法。运行时派发需沿实际调用栈确认，数学基准交给 define-accelerator-reference。 | 本仓 |
| [ascend-capability-check](../.agents/skills/ascend-capability-check/SKILL.md) | atomic | experimental | 验证指定昇腾设备和精度的矩阵运算与反向能力。 | 按设备、dtype 和算子分别判定。包可导入不代表设备可执行，单个探针也不能证明整网兼容。 | 本仓 |
| [ascend-environment-check](../.agents/skills/ascend-environment-check/SKILL.md) | atomic | experimental | 盘点 Ascend 软件栈、环境变量和 CANN 路径。 | 只收集环境线索。设备数值和反向可用性另用 ascend-capability-check 验证。 | 本仓 |
| [ascend-kernel-optimization](../.agents/skills/ascend-kernel-optimization/SKILL.md) | atomic | experimental | 在已验证的昇腾后端优化现有算子的切分、访存与执行。 | 先确认实际执行后端。首次从 CUDA 或 Triton 移植时先进入 port-kernel-to-ascend。 | 本仓 |
| [ascend-profiler-analysis](../.agents/skills/ascend-profiler-analysis/SKILL.md) | atomic | experimental | 离线分析已有 msprof、torch_npu 或 msagent 产物中的慢步与资源占用。 | 只解释已有数据。缺少时间线时说明需补的事件和 rank，采集过程归 ascend-profiling。 | 本仓 |
| [ascend-profiling](../.agents/skills/ascend-profiling/SKILL.md) | atomic | experimental | 采集 Ascend MoE 时间线或从标准化区间计算暴露时间。 | 负责采集范围和时间区间质量。跨阶段归因转 ascend-profiler-analysis，正式计时关闭 profiler。 | 本仓 |
| [backward-validation](../.agents/skills/backward-validation/SKILL.md) | atomic | experimental | 分别检查输入、权重和路由梯度的数值偏差。 | 逐个检查已命名的梯度。前向误差由 kernel-correctness 检查，训练更新还需核对优化器状态。 | 本仓 |
| [benchmark-serving](../.agents/skills/benchmark-serving/SKILL.md) | atomic | experimental | 固定负载测量在线服务的首 token、逐 token、尾延迟与有效吞吐。 | 交付请求级基线和失败分母。根因归类交给 diagnose-serving-bottleneck，容量选型交给 plan-serving-capacity。 | 本仓 |
| [choose-parallel-layout](../.agents/skills/choose-parallel-layout/SKILL.md) | atomic | experimental | 按批量、框架约束、节点拓扑和显存预算生成分布式训练布局。 | 只筛选布局并核对配置与组成员。静态估算不能证明不会 OOM，实际吞吐需完整更新对照。 | [源文件](#choose-parallel-layout) |
| [code-reviewer](../.agents/skills/code-reviewer/SKILL.md) | atomic | active | 只读审查指定分支、PR 或差异中的可复现缺陷。 | 报告触发条件和影响。修复、发布评论、批准或合并均为独立操作。 | [源文件](#code-reviewer) |
| [compare-performance-runs](../.agents/skills/compare-performance-runs/SKILL.md) | atomic | experimental | 依据 Benchmark v2 对同一工作负载的基线与候选做配对判定。 | 处理一对独立测量。多候选预算回放用 run-bounded-optimization-loop，迁移结果按 performance-regression 的格式处理。 | 本仓 |
| [compute-model-mfu](../.agents/skills/compute-model-mfu/SKILL.md) | atomic | experimental | 从有效 token、理论 FLOPs 和设备峰值计算训练利用率。 | 区分模型计算量和实际执行量。缺少峰值来源或计算账本时保留未知，不从利用率直接推断瓶颈。 | 本仓 |
| [cuda-to-ascendc](../.agents/skills/cuda-to-ascendc/SKILL.md) | atomic | experimental | 按 UB、对齐和缓冲预算规划 CUDA 向量算子到 Ascend C 的切分。 | 输出可审查的切分计划。完整内核实现、编译与设备验收归 port-kernel-to-ascend。 | 本仓 |
| [define-accelerator-reference](../.agents/skills/define-accelerator-reference/SKILL.md) | atomic | experimental | 从设备实现中分离数学定义并建立独立数值基准。 | 固定公式、边界条件和误差约定。只有源码结构时先做 algorithm-extraction，执行参考用 reference-implementation。 | 本仓 |
| [define-performance-contract](../.agents/skills/define-performance-contract/SKILL.md) | atomic | experimental | 在测量前固定工作负载、计时边界、指标方向和通过条件。 | 定义比较规则，不依据已观察的候选收益反调阈值。已有两组样本转 compare-performance-runs。 | 本仓 |
| [diagnose-performance-bottleneck](../.agents/skills/diagnose-performance-bottleneck/SKILL.md) | atomic | experimental | 从完整基线和阶段证据识别关键路径并选择下一项验证。 | 输出有反证条件的瓶颈假设。请求排队和服务阶段拆分优先用 diagnose-serving-bottleneck。 | 本仓 |
| [diagnose-serving-bottleneck](../.agents/skills/diagnose-serving-bottleneck/SKILL.md) | atomic | experimental | 区分在线请求排队、预填充、解码、缓存和通信瓶颈。 | 要求时间与请求能关联。负载未固定时先做 benchmark-serving，确认主因后再选专项优化。 | 本仓 |
| [discover-training-system](../.agents/skills/discover-training-system/SKILL.md) | atomic | experimental | 核对训练进程实际使用的设备、拓扑、环境及代码路径。 | 只确认运行事实和缺口。配置文件中的意图需进程证据佐证，布局决策归 choose-parallel-layout。 | [源文件](#discover-training-system) |
| [distributed-validation](../.agents/skills/distributed-validation/SKILL.md) | atomic | experimental | 核对分布式收发计数和展开后的路由槽，定位丢失与重复。 | 验证路由及通信守恒。链路实测用 nccl-to-hccl，等待归因用 profile-collective-communication。 | 本仓 |
| [flashinfer-add-cuda-kernel](../.agents/skills/flashinfer-add-cuda-kernel/SKILL.md) | atomic | experimental | 向 FlashInfer 集成 CUDA 内核并核对绑定、分派和缓存。 | 限定 FlashInfer 的注册、构建和调用路径。通用 Triton 开发归 triton-kernel-writing。 | [源文件](#flashinfer-add-cuda-kernel) |
| [gpu-dependency-audit](../.agents/skills/gpu-dependency-audit/SKILL.md) | atomic | experimental | 静态定位源代码中的设备、编译、算子和通信依赖。 | 记录依赖位置及待核查的动态分支。运行环境盘点和后端替换分别进入对应迁移阶段。 | 本仓 |
| [improve-optimization-skills](../.agents/skills/improve-optimization-skills/SKILL.md) | atomic | experimental | 从可复现的任务失败或反馈中提炼可验证的 Skill 改动。 | 只固化跨任务可复用的判断。一次性参数、未验证提速和用户私有信息不进入共享规则。 | [源文件](#improve-optimization-skills) |
| [install-skill-from-github](../.agents/skills/install-skill-from-github/SKILL.md) | atomic | active | 从明确指定的 GitHub 仓库与路径安装 Skill 并核验来源。 | 负责下载和静态检查。接入共享清单、执行附属程序和授予权限分别处理。 | [源文件](#install-skill-from-github) |
| [kernel-autotuning](../.agents/skills/kernel-autotuning/SKILL.md) | atomic | experimental | 从已有调优样本筛选正确、未超显存且表现稳定的配置。 | 只排名已测配置。没有有效样本就报告空集，候选需独立复测。 | 本仓 |
| [kernel-correctness](../.agents/skills/kernel-correctness/SKILL.md) | atomic | experimental | 按绝对和相对容差检查算子前向结果并定位首个偏差。 | 检查给定输出与独立参考。反向按命名梯度交给 backward-validation。 | 本仓 |
| [kernel-microbenchmark](../.agents/skills/kernel-microbenchmark/SKILL.md) | atomic | experimental | 在相同形状、缓存与同步条件下比较单算子耗时。 | 隔离单算子收益。涉及启动、调度或整网收益时交给 optimize-kernel-end-to-end。 | [源文件](#kernel-microbenchmark) |
| [llm-torch-profiler-analysis](../.agents/skills/llm-torch-profiler-analysis/SKILL.md) | atomic | experimental | 离线读取 PyTorch trace，定位算子、融合、重叠和 CUDA Graph 线索。 | 只处理本地已有 trace。昇腾专用产物走 ascend-profiler-analysis，采样数据不代替正式测速。 | [源文件](#llm-torch-profiler-analysis) |
| [manage-memory-lifetimes](../.agents/skills/manage-memory-lifetimes/SKILL.md) | atomic | experimental | 按分配和释放时点诊断训练、初始化或恢复阶段的显存峰值。 | 先判定峰值由哪类对象造成。仅在激活主导时评估 recompute-policy，持久状态分片归 choose-parallel-layout。 | [源文件](#manage-memory-lifetimes) |
| [migration-report](../.agents/skills/migration-report/SKILL.md) | atomic | experimental | 按预先声明的迁移验收项汇总 JSON 证据并生成报告。 | 只复核已有结果。缺测、配置不匹配与执行失败分别呈现，不启动迁移任务。 | 本仓 |
| [model-action-protocol](../.agents/skills/model-action-protocol/SKILL.md) | atomic | experimental | 设计或审查模型动作请求、权限判定和执行回执的接口。 | 范围限于协议及失败语义。模型调用、权限授予、计费和状态持久化由目标执行器负责。 | [源文件](#model-action-protocol) |
| [moe-ep-communication](../.agents/skills/moe-ep-communication/SKILL.md) | atomic | experimental | 分析专家并行中的派发、交换、合并与分组成本。 | 聚焦 dispatcher 和通信路径。专家热点归 optimize-moe-load-balance，端到端联动归 optimize-moe-system。 | [源文件](#moe-ep-communication) |
| [nccl-to-hccl](../.agents/skills/nccl-to-hccl/SKILL.md) | atomic | experimental | 规划 NCCL 到 HCCL 的变长收发并验证单机与跨节点往返。 | 限定对应 HCCL 用例及其计数、载荷和长稳验证。跨后端方案取舍走 port-communication-to-ascend。 | 本仓 |
| [onboard-model](../.agents/skills/onboard-model/SKILL.md) | atomic | experimental | 在新模型接入前校验配置、权重索引、融合映射和目标键覆盖。 | 静态映射通过只表示可进入装载验证。数值、恢复及缓存行为归 training-inference-change。 | 本仓 |
| [optimize-communication-overlap](../.agents/skills/optimize-communication-overlap/SKILL.md) | atomic | experimental | 在依赖允许时重排独立计算与通信以缩短暴露等待。 | 先证明流、事件和缓冲区生命周期合法。若等待源于慢 rank，先定位上游偏斜。 | 本仓 |
| [optimize-context-parallel](../.agents/skills/optimize-context-parallel/SKILL.md) | atomic | experimental | 优化长序列上下文并行的注意力切分、通信和负载。 | 保持位置、掩码和有效 query 守恒。流水段偏斜走 optimize-pipeline-schedule。 | 本仓 |
| [optimize-data-path](../.agents/skills/optimize-data-path/SKILL.md) | atomic | experimental | 消除数据读取、预处理、预取和主机传输造成的训练停顿。 | 保持样本顺序、随机状态和 loss mask。不能用跳过慢样本或减少有效 token 获得提速。 | [源文件](#optimize-data-path) |
| [optimize-graph-execution](../.agents/skills/optimize-graph-execution/SKILL.md) | atomic | experimental | 评估 CUDA Graph、ACLGraph 或编译回放的捕获条件和摊销。 | 关注地址、形状、流和回放生命周期。编译器自身错误转 pytorch-compiler-debugging。 | 本仓 |
| [optimize-inference-serving](../.agents/skills/optimize-inference-serving/SKILL.md) | workflow | experimental | 组织在线推理从固定负载基线到质量与 SLO 复核的完整优化。 | 负责组合服务专项并决策是否保留候选。单个容量问题直接使用 plan-serving-capacity。 | 本仓 |
| [optimize-kernel-end-to-end](../.agents/skills/optimize-kernel-end-to-end/SKILL.md) | workflow | experimental | 判断局部算子变化能否改善真实训练更新或推理请求。 | 连接代表形状、调用频次和端到端结果。只需隔离计时时用 kernel-microbenchmark。 | 本仓 |
| [optimize-kernel-fusion](../.agents/skills/optimize-kernel-fusion/SKILL.md) | atomic | experimental | 按中间张量流量、启动次数及反向成本评估融合边界。 | 只合并语义等价且依赖可满足的区域。跨流重排另查 optimize-communication-overlap。 | 本仓 |
| [optimize-kv-cache](../.agents/skills/optimize-kv-cache/SKILL.md) | atomic | experimental | 评估 KV 块容量、前缀复用、碎片和淘汰策略。 | 保持缓存隔离和位置语义。批量准入及请求公平性归 optimize-serving-scheduler。 | 本仓 |
| [optimize-moe-load-balance](../.agents/skills/optimize-moe-load-balance/SKILL.md) | atomic | experimental | 量化专家、rank 和节点间的路由热点与负载偏斜。 | 分开报告 token 分布与耗时。只看到热点不能断定链路受限，通信归 moe-ep-communication。 | 本仓 |
| [optimize-moe-system](../.agents/skills/optimize-moe-system/SKILL.md) | workflow | experimental | 联合诊断路由、专家计算、派发和合并的整体成本。 | 负责跨环节取舍。单项守恒检查走 distributed-validation，热点分布走 optimize-moe-load-balance。 | 本仓 |
| [optimize-pipeline-schedule](../.agents/skills/optimize-pipeline-schedule/SKILL.md) | atomic | experimental | 区分流水线填排空、微批调度和阶段负载不均。 | 理想下界只用于校验记录。真实空泡需逐段时间线，不能改变梯度版本来消除等待。 | 本仓 |
| [optimize-precision-and-quantization](../.agents/skills/optimize-precision-and-quantization/SKILL.md) | atomic | experimental | 联合验证混合精度或量化路径的质量、速度和显存变化。 | 先证明实际算子与精度路径，再比较任务质量。仅更改配置名不能证明发生加速。 | 本仓 |
| [optimize-rl-rollout](../.agents/skills/optimize-rl-rollout/SKILL.md) | atomic | experimental | 调整采样队列、动态批量和资源分配以提高合格样本产率。 | 固定奖励规则与策略新鲜度。整轮优化及训练侧资源争用归 optimize-rl-throughput。 | 本仓 |
| [optimize-rl-throughput](../.agents/skills/optimize-rl-throughput/SKILL.md) | workflow | experimental | 联合优化强化学习采样、奖励、训练和权重同步的整轮吞吐。 | 以实际接受的样本和策略时效为准。单独定位阶段等待先用 profile-rl-iteration。 | 本仓 |
| [optimize-serving-scheduler](../.agents/skills/optimize-serving-scheduler/SKILL.md) | atomic | experimental | 在同一请求回放下比较在线批处理、准入与调度策略。 | 逐负载核对达标率和失败率。缓存容量归 optimize-kv-cache，部署规模归 plan-serving-capacity。 | 本仓 |
| [optimize-speculative-decoding](../.agents/skills/optimize-speculative-decoding/SKILL.md) | atomic | experimental | 核算草稿生成、目标验证、拒绝和回滚后的净解码收益。 | 保持采样分布与输出质量。高接受率本身不能证明低延迟或高吞吐。 | 本仓 |
| [optimize-training-kernels](../.agents/skills/optimize-training-kernels/SKILL.md) | atomic | experimental | 选择训练更新中的热点内核并验证前反向替换路径。 | 先证明目标算子占用关键路径。若瓶颈在输入、同步或显存，先处理对应环节。 | [源文件](#optimize-training-kernels) |
| [optimize-training-throughput](../.agents/skills/optimize-training-throughput/SKILL.md) | workflow | experimental | 组织训练环境核对、完整更新分析、单变量优化与独立复测。 | 协调训练全流程。只需利用率核算时用 compute-model-mfu，单次更新分析用 profile-whole-update。 | 本仓 |
| [performance-regression](../.agents/skills/performance-regression/SKILL.md) | atomic | experimental | 按指标方向和退化预算比较迁移前后的独立性能样本。 | 遵守原迁移配置的门槛，额外分位数独立列示。通用 Benchmark v2 比较转 compare-performance-runs。 | 本仓 |
| [plan-serving-capacity](../.agents/skills/plan-serving-capacity/SKILL.md) | atomic | experimental | 在已有负载曲线中按 SLO、成本和余量筛选部署规模。 | 只对实测负载区间负责。没有可行点时报告缺口，不外推为可承诺容量。 | 本仓 |
| [port-communication-to-ascend](../.agents/skills/port-communication-to-ascend/SKILL.md) | atomic | experimental | 选择昇腾集合通信、变长交换或共享内存迁移方案。 | 处理通信原语和同步语义。HCCL 往返走 nccl-to-hccl，共享内存可见性走 shmem-migration。 | 本仓 |
| [port-framework-to-ascend](../.agents/skills/port-framework-to-ascend/SKILL.md) | atomic | experimental | 迁移框架的设备抽象、后端注册、构建与算子分派。 | 核对框架集成与实际调用。单个算子实现交给 port-kernel-to-ascend。 | 本仓 |
| [port-infra-to-ascend](../.agents/skills/port-infra-to-ascend/SKILL.md) | workflow | experimental | 统筹 GPU 工程向昇腾迁移的依赖、环境、语义和验收。 | 按依赖选择框架、通信或算子专项。仅需汇总已有证据时直接使用 migration-report。 | 本仓 |
| [port-kernel-to-ascend](../.agents/skills/port-kernel-to-ascend/SKILL.md) | atomic | experimental | 选择昇腾算子实现路径并组织移植和数值验收。 | 先判断可复用算子、Ascend C 或 Triton 后端是否可用。已移植算子的性能调优转 ascend-kernel-optimization。 | 本仓 |
| [profile-collective-communication](../.agents/skills/profile-collective-communication/SKILL.md) | atomic | experimental | 分解集合通信中的到达偏斜、排队、设备执行与暴露时间。 | 要求同一步和同一通信组可关联。不能用主机 API 耗时直接代表链路传输。 | 本仓 |
| [profile-rl-iteration](../.agents/skills/profile-rl-iteration/SKILL.md) | atomic | experimental | 分解强化学习整轮的采样、奖励、训练和权重同步时间。 | 只诊断关键路径及空闲资源。采样策略调整转 optimize-rl-rollout。 | 本仓 |
| [profile-whole-update](../.agents/skills/profile-whole-update/SKILL.md) | atomic | experimental | 对齐各 rank 的完整训练更新并识别慢步所在阶段。 | 全局步时取同一步最慢 rank。分阶段最大值不能直接相加，利用率核算转 compute-model-mfu。 | [源文件](#profile-whole-update) |
| [pytorch-compiler-debugging](../.agents/skills/pytorch-compiler-debugging/SKILL.md) | atomic | experimental | 显式请求时定位 torch.compile 的断图、重编译、降级失败和数值偏差。 | 只诊断 PyTorch 编译链。已有图的回放性能交给 optimize-graph-execution。 | [源文件](#pytorch-compiler-debugging) |
| [pytorch-to-ascend](../.agents/skills/pytorch-to-ascend/SKILL.md) | atomic | experimental | 对 torch.cuda 调用和显式设备常量生成可审查的迁移补丁。 | 处理代码级设备迁移线索。后端注册和自定义算子分别转框架、算子迁移。 | 本仓 |
| [recompute-policy](../.agents/skills/recompute-policy/SKILL.md) | atomic | experimental | 按激活峰值和额外计算成本选择训练重计算范围。 | 仅针对可重放的前向区域。持久状态或恢复阶段 OOM 先用 manage-memory-lifetimes。 | [源文件](#recompute-policy) |
| [reference-implementation](../.agents/skills/reference-implementation/SKILL.md) | atomic | experimental | 用高精度标量运算生成小规模 RMSNorm 或注意力参考输出。 | 只生成指定输入的基准。数学定义先由 define-accelerator-reference 固定，误差判定交给 kernel-correctness。 | 本仓 |
| [run-bounded-optimization-loop](../.agents/skills/run-bounded-optimization-loop/SKILL.md) | workflow | experimental | 在次数、设备小时和墙钟预算内建议候选、记录失败并回放顺序。 | 只管理决策与账本。运行和停止设备任务由授权的外部执行器完成。 | 本仓 |
| [sglang-code-cleanup](../.agents/skills/sglang-code-cleanup/SKILL.md) | atomic | experimental | 在 SGLang 中识别并清理冗余逻辑、死代码和迁移残留。 | 先排除动态注册、外部接口与兼容入口。只要求评审时交给 code-reviewer。 | [源文件](#sglang-code-cleanup) |
| [sglang-distributed-hang-debugging](../.agents/skills/sglang-distributed-hang-debugging/SKILL.md) | atomic | experimental | 定位 SGLang 多进程卡住时最早停止推进的 rank 和执行阶段。 | 只根据现场证据缩小范围。超时延长或重启不能替代定位，破坏性操作需单独授权。 | [源文件](#sglang-distributed-hang-debugging) |
| [sglang-kernel-organization](../.agents/skills/sglang-kernel-organization/SKILL.md) | atomic | experimental | 为 SGLang 内核选择实现目录、命名空间和注册方式。 | 解决代码归属与分派问题。算法开发和速度验证交给对应算子技能。 | [源文件](#sglang-kernel-organization) |
| [sglang-kl-consistency-test](../.agents/skills/sglang-kl-consistency-test/SKILL.md) | atomic | experimental | 核验 SGLang 预填充与解码路径的对数概率和 KL 一致性。 | 限定同模型同 token 的两条执行路径。跨训练与推理实现的一致性走 validate-train-infer-consistency。 | [源文件](#sglang-kl-consistency-test) |
| [shell-check](../.agents/skills/shell-check/SKILL.md) | atomic | active | 检查指定 Shell 文件、目录或 Git 工作区的语法与静态问题。 | 只做语法和 ShellCheck 检查。网络、桌面、通知等运行行为需隔离测试。 | 本仓 |
| [shmem-migration](../.agents/skills/shmem-migration/SKILL.md) | atomic | experimental | 按缓冲区和代际核对 PUSH 或 PULL 通知及单边通信的复用时序。 | 区分发起、完成与对端可见。集合通信的收发矩阵验证交给 nccl-to-hccl。 | 本仓 |
| [training-inference-change](../.agents/skills/training-inference-change/SKILL.md) | atomic | experimental | 按训练、强化学习或推理的状态生命周期审查行为改动。 | 选择受影响的验证路径。新模型键表检查先用 onboard-model，性能结论需单独对照。 | [源文件](#training-inference-change) |
| [transformers-type-checking](../.agents/skills/transformers-type-checking/SKILL.md) | atomic | experimental | 在 Transformers 仓库定位并修复类型检查错误。 | 按目标版本的检查器与忽略规则收敛问题。不能通过扩大忽略范围掩盖运行时接口错误。 | [源文件](#transformers-type-checking) |
| [triton-kernel-writing](../.agents/skills/triton-kernel-writing/SKILL.md) | atomic | experimental | 编写或修改 Triton 内核，检查索引、掩码、特化和精度。 | 针对内核实现与数值契约。昇腾后端兼容性另用 triton-to-ascend 核对。 | [源文件](#triton-kernel-writing) |
| [triton-to-ascend](../.agents/skills/triton-to-ascend/SKILL.md) | atomic | experimental | 为独立 Triton program 规划昇腾分核、循环步长和尾块有效元素。 | 只做分块算术检查。跨 program 依赖、编译和设备正确性由 port-kernel-to-ascend 核验。 | 本仓 |
| [validate-train-infer-consistency](../.agents/skills/validate-train-infer-consistency/SKILL.md) | atomic | experimental | 在同一输入下定位训练与推理路径的首个数值分歧。 | 先对齐 tokenizer、位置、掩码和权重版本。服务自身的预填充与解码比较用 sglang-kl-consistency-test。 | 本仓 |
| [validate-training-lifecycle](../.agents/skills/validate-training-lifecycle/SKILL.md) | atomic | experimental | 验证训练初始化、保存、恢复、继续更新和导出行为。 | 覆盖跨阶段状态连续性。单次更新的数学等价性归 verify-training-semantics。 | [源文件](#validate-training-lifecycle) |
| [verify-training-semantics](../.agents/skills/verify-training-semantics/SKILL.md) | atomic | experimental | 核对训练改动前后的样本、损失归一化、梯度与参数更新。 | 覆盖同一更新的数学语义。跨检查点连续性另用 validate-training-lifecycle 检查。 | [源文件](#verify-training-semantics) |
| [vllm-model-microbenchmark](../.agents/skills/vllm-model-microbenchmark/SKILL.md) | atomic | experimental | 用代表性形状隔离 vLLM 模型执行和分层耗时。 | 只解释模型执行路径。在线请求的排队、调度和 SLO 测量走 benchmark-serving。 | [源文件](#vllm-model-microbenchmark) |
| [vllm-model-recipes](../.agents/skills/vllm-model-recipes/SKILL.md) | atomic | experimental | 检索、核对或更新适用于目标版本的 vLLM 模型配方。 | 交付候选配置和适用条件。配方不代表设备能力、实测结果或服务启动授权。 | [源文件](#vllm-model-recipes) |

## Workflow 依赖

- `optimize-inference-serving`：`define-performance-contract`, `onboard-model`, `benchmark-serving`, `diagnose-serving-bottleneck`, `optimize-serving-scheduler`, `plan-serving-capacity`, `optimize-kv-cache`, `optimize-graph-execution`, `optimize-speculative-decoding`, `optimize-precision-and-quantization`, `run-bounded-optimization-loop`, `compare-performance-runs`
- `optimize-kernel-end-to-end`：`kernel-microbenchmark`, `triton-kernel-writing`, `ascend-kernel-optimization`, `optimize-kernel-fusion`, `run-bounded-optimization-loop`
- `optimize-moe-system`：`optimize-moe-load-balance`, `moe-ep-communication`, `profile-collective-communication`, `optimize-communication-overlap`, `kernel-microbenchmark`
- `optimize-rl-throughput`：`define-performance-contract`, `profile-rl-iteration`, `optimize-rl-rollout`, `benchmark-serving`, `diagnose-serving-bottleneck`, `optimize-training-throughput`, `validate-train-infer-consistency`, `verify-training-semantics`, `run-bounded-optimization-loop`
- `optimize-training-throughput`：`define-performance-contract`, `onboard-model`, `discover-training-system`, `choose-parallel-layout`, `compute-model-mfu`, `profile-whole-update`, `diagnose-performance-bottleneck`, `run-bounded-optimization-loop`, `verify-training-semantics`, `validate-training-lifecycle`, `optimize-pipeline-schedule`, `optimize-context-parallel`, `optimize-graph-execution`, `optimize-precision-and-quantization`, `compare-performance-runs`
- `port-infra-to-ascend`：`define-accelerator-reference`, `port-framework-to-ascend`, `port-kernel-to-ascend`, `port-communication-to-ascend`, `ascend-profiler-analysis`, `compare-performance-runs`

## 上游参考

<!-- 此处以下为人工维护区。每条记录使用完整提交链接。 -->

本仓对下列入口做了中文改写、任务拆分或局部方法与工具适配。短版本号链接指向完整提交。未列出的入口由本仓维护。

### choose-parallel-layout

- TokenRhythm/InfraRSI · choose-parallel-layout · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/choose-parallel-layout/SKILL.md)

### code-reviewer

- NVIDIA/Megatron-LM · pr-review · [`22f07ae9cebe`](https://github.com/NVIDIA/Megatron-LM/blob/22f07ae9cebe0b974cfaa34615ba0e6932e996d6/skills/pr-review/SKILL.md)
- deepspeedai/DeepSpeed · pr-checklist · [`039bfc9f3f49`](https://github.com/deepspeedai/DeepSpeed/blob/039bfc9f3f493ae5bf3f99582b4e4e593660d98d/.agents/skills/pr-checklist/SKILL.md)
- flashinfer-ai/flashinfer · self-review · [`4d5a6ce32258`](https://github.com/flashinfer-ai/flashinfer/blob/4d5a6ce322587d247fb192f97a0d23eeba9e3412/.claude/skills/self-review/SKILL.md)
- pytorch/torchtitan · pr-review · [`72e5566782bb`](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/pr-review/SKILL.md)
- sgl-project/sglang-omni · code-review · [`8214c5784005`](https://github.com/sgl-project/sglang-omni/blob/8214c57840051924ffb6da4e0315a44e6f69dc9d/.claude/skills/code-review/coding-style.md)
- sgl-project/sglang-omni · running-eval-suite · [`8214c5784005`](https://github.com/sgl-project/sglang-omni/blob/8214c57840051924ffb6da4e0315a44e6f69dc9d/.claude/skills/running-eval-suite/SKILL.md)

### discover-training-system

- TokenRhythm/InfraRSI · discover-training-system · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/discover-training-system/SKILL.md)

### flashinfer-add-cuda-kernel

- flashinfer-ai/flashinfer · add-cuda-kernel · [`4d5a6ce32258`](https://github.com/flashinfer-ai/flashinfer/blob/4d5a6ce322587d247fb192f97a0d23eeba9e3412/.claude/skills/add-cuda-kernel/SKILL.md)

### improve-optimization-skills

- TokenRhythm/InfraRSI · learn-optimization-skills · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/learn-optimization-skills/SKILL.md)

### install-skill-from-github

- openai/skills · skill-installer · [`49f948faa925`](https://github.com/openai/skills/blob/49f948faa9258a0c61caceaf225e179651397431/skills/.system/skill-installer/SKILL.md) 为可定位的公开参考。2026-11-24 本机快照中 github_utils.py 校验值一致，安装脚本有差异，精确上游提交未知。[仓内实现快照](https://github.com/jianzhnie/ai-infra-rsi/tree/409edaca15a1327ee6dee63b5ba341870b5e29a5/autoresearch/skill_installer)。
- `install-skill-from-github.py` 原始 SHA-256：`38f311b75664bb063808f982c600271ebc4b560830f491705190f88a94e3e781`。
- `github_utils.py` 原始 SHA-256：`61c1bbe2ae217433b4b6f9f09f21aca4df52c12598068343ade719f706e4859b`。

### kernel-microbenchmark

- vllm-project/vllm · kernel-microbenchmark · [`3f86db3b2df8`](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/.agents/skills/kernel-microbenchmark/SKILL.md)
- flashinfer-ai/flashinfer · benchmark-kernel · [`4d5a6ce32258`](https://github.com/flashinfer-ai/flashinfer/blob/4d5a6ce322587d247fb192f97a0d23eeba9e3412/.claude/skills/benchmark-kernel/SKILL.md)

### llm-torch-profiler-analysis

- sgl-project/sglang · llm-torch-profiler-analysis · [`049bf85d931c`](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/llm-torch-profiler-analysis/SKILL.md)
- pytorch/torchtitan · cuda_graph_trace_compaction · [`72e5566782bb`](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/cuda_graph_trace_compaction/SKILL.md)

### manage-memory-lifetimes

- TokenRhythm/InfraRSI · manage-memory-lifetimes · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/manage-memory-lifetimes/SKILL.md)

### model-action-protocol

- TokenRhythm/InfraRSI · weak-model-protocol · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/weak-model-protocol/SKILL.md)

### moe-ep-communication

- TokenRhythm/InfraRSI · moe-ep-communication · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/moe-ep-communication/SKILL.md)

### optimize-data-path

- TokenRhythm/InfraRSI · optimize-data-path · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/optimize-data-path/SKILL.md)

### optimize-training-kernels

- TokenRhythm/InfraRSI · optimize-training-kernels · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/optimize-training-kernels/SKILL.md)

### profile-whole-update

- TokenRhythm/InfraRSI · profile-whole-update · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/profile-whole-update/SKILL.md)
- amazon-science/attune · autotune-training-throughput · [`c07fe30dcf2e`](https://github.com/amazon-science/attune/blob/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/skill/SKILL.md)

### pytorch-compiler-debugging

- pytorch/pytorch · pt2-bug-basher · [`1d28e3a704d1`](https://github.com/pytorch/pytorch/blob/1d28e3a704d1d634d240e8fe0566c0c6df975458/.agents/skills/pt2-bug-basher/SKILL.md)

### recompute-policy

- TokenRhythm/InfraRSI · recompute-policy · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/recompute-policy/SKILL.md)

### sglang-code-cleanup

- sgl-project/sglang · code-cleanup · [`049bf85d931c`](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/code-cleanup/SKILL.md)

### sglang-distributed-hang-debugging

- sgl-project/sglang · debug-distributed-hang · [`049bf85d931c`](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/debug-distributed-hang/SKILL.md)

### sglang-kernel-organization

- sgl-project/sglang · kernel-organization · [`049bf85d931c`](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/kernel-organization/SKILL.md)

### sglang-kl-consistency-test

- sgl-project/sglang · kl-consistency-test · [`049bf85d931c`](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/kl-consistency-test/SKILL.md)

### training-inference-change

- THUDM/slime · slime-code-review-preferences · [`79aa41a884ab`](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/.claude/skills/slime-code-review-preferences/SKILL.md)
- THUDM/slime · add-tests-and-ci · [`79aa41a884ab`](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/.claude/skills/add-tests-and-ci/SKILL.md)
- pytorch/torchtitan · numerics_debugging · [`72e5566782bb`](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/numerics_debugging/SKILL.md)

### transformers-type-checking

- huggingface/transformers · add-or-fix-type-checking · [`2cd52c267ce4`](https://github.com/huggingface/transformers/blob/2cd52c267ce4d0212eaa40c0ec7192a11654336f/.ai/skills/add-or-fix-type-checking/SKILL.md)

### triton-kernel-writing

- vllm-project/vllm · triton-kernel-writing · [`3f86db3b2df8`](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/.agents/skills/triton-kernel-writing/SKILL.md)
- pytorch/torchtitan · kernel-numerics-verifier · [`72e5566782bb`](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/kernel-numerics-verifier/SKILL.md)

### validate-training-lifecycle

- TokenRhythm/InfraRSI · validate-training-lifecycle · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/validate-training-lifecycle/SKILL.md)

### verify-training-semantics

- TokenRhythm/InfraRSI · verify-training-semantics · [`512f8ea78405`](https://github.com/TokenRhythm/InfraRSI/blob/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills/verify-training-semantics/SKILL.md)

### vllm-model-microbenchmark

- vllm-project/vllm · model-microbenchmark · [`3f86db3b2df8`](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/.agents/skills/model-microbenchmark/SKILL.md)

### vllm-model-recipes

- vllm-project/vllm · model-recipes · [`3f86db3b2df8`](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/.agents/skills/model-recipes/SKILL.md)

## 专项文档参考

- [CUDA 故障定位](cuda-crash-debugging.md) · FlashInfer [debug-cuda-crash](https://github.com/flashinfer-ai/flashinfer/blob/4d5a6ce322587d247fb192f97a0d23eeba9e3412/.claude/skills/debug-cuda-crash/SKILL.md)
- [编译性能检查](validation.md) · TorchTitan [local_compile_perf](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/local_compile_perf/SKILL.md)
- [检查与修复](../CONTRIBUTING.md) · Megatron-LM [mcore-linting-and-formatting](https://github.com/NVIDIA/Megatron-LM/blob/591c3ee3ae06a556748669482f70ebf29d2b5bd7/skills/mcore-linting-and-formatting/SKILL.md)
- [评审与描述](../CONTRIBUTING.md) · TorchTitan [pr-description](https://github.com/pytorch/torchtitan/blob/72e5566782bbdafaa9bafd422733a307319213c5/.claude/skills/pr-description/SKILL.md)

## 署名与许可

TokenRhythm/InfraRSI 的原始署名为 InfraRSI A0 (human-authored)。Apache-2.0 项目沿用[许可全文](../LICENSE)。保留的项目声明如下。

- Copyright 2018- The Hugging Face team. All rights reserved.
- Copyright 2023-2024 SGLang Team
- Copyright 2025 Zhipu AI
- Copyright 2025-2026 SGLang-Omni Team

FlashInfer 的附加声明见 [NOTICE](../.agents/skills/flashinfer-add-cuda-kernel/NOTICE)。

<details>
<summary>TorchTitan · BSD</summary>

```text
BSD 3-Clause License

(c) Meta Platforms, Inc. and affiliates.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,this list
of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this
list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may
be used to endorse or promote products derived from this software without specific
prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
```

</details>

<details>
<summary>PyTorch · BSD</summary>

```text
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

</details>
