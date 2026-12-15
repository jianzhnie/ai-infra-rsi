# 调研与来源

本页保留调研结论和可复核入口，不复制完整上游规范、历史性能数字或未实现设计。具体适配以各 Skill 的 `UPSTREAM.md` 为准；调研不证明当前版本、客户端或设备已验证。

## 已采用的工程结论

- **统一事实来源**：通用约束放根指令，领域流程放 Skills，客户端只做薄适配。
- **证据分层**：静态检查、CPU 行为、设备数值、模型集成和性能测量分别报告。
- **受控优化**：固定 workload、环境、指标方向、预算和正确性门禁；失败与未运行项保留。
- **人工晋级**：候选规则必须来自可复现问题，经回归和代表性任务对照后人工决定。
- **后端隔离**：NCCL/HCCL、CUDA Graph/ACLGraph 及不同芯片能力不互相继承。

## 训练与 RL

- [InfraRSI 固定快照](https://github.com/TokenRhythm/InfraRSI/tree/512f8ea784054f4ca3331d03cc6589267a4cbdf5/skills)：完整 update、并行、内存、语义与恢复方法；迁入资源仍为 experimental。
- [ATTUNE 固定快照](https://github.com/amazon-science/attune/tree/c07fe30dcf2e16cae0ae47f62d1f857ce2a634b6/skill/scripts/profile_analyzer)：逐 rank trace 分析和受控测量；不提供本仓执行器。
- [TorchTitan 固定快照](https://github.com/pytorch/torchtitan/tree/72e5566782bbdafaa9bafd422733a307319213c5)：编译对照、数值验证和测试成本方法。
- Megatron-LM、verl、slime、vime：用于任务顺序、RL 边界和验证分层；逐项目来源见[项目映射](../.agents/skills/training-inference-change/UPSTREAM.md#调研方法的项目映射)。

## 推理与服务

- [SGLang 固定规则](https://github.com/sgl-project/sglang/tree/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.claude/rules)：Kernel 组织、测试准入、部署基线与评测可比性。
- [vLLM 固定 profiling 指南](https://github.com/vllm-project/vllm/blob/3f86db3b2df84dc2e4d10b81da43afad132d66c6/docs/contributing/profiling.md)：采集范围、开销与指令维护。
- [BBuf Skills 固定快照](https://github.com/bbuf/ai-infra-auto-driven-skills/tree/a27c911b3cc855a900bd293f81b3cc86bd66eea8)：Serving benchmark、容量和 profiler 方法。
- LMDeploy、TensorRT-LLM、MAX、DeepInfer、vLLM-Omni、SGLang-Omni：用于模型接入、多阶段生命周期和结果管理研究；不表示已迁入其运行时。

## Kernel 与 Ascend

- [Ascend msagent 固定快照](https://github.com/Ascend/msagent/tree/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler)：离线 profiling 产物与算子账本候选；接入前需核对 schema 和芯片差异。
- [HyperParallel 固定快照](https://github.com/weich97/hyper-parallel/tree/f8572d714007e52baad16b60096596a510d25114/.agent)：角色、证据契约、实验控制与资产评估；其自动提交和执行逻辑未迁入。
- KernelAgent、KDA、KernelBench、CANNBot 等用于研究生成、评测与门禁；KernelBench 是评测基础设施，不等于完整 Agent。
- FlashInfer、Liger、DeepEP、DeepGEMM、FlashMLA 等是实现和验证参考，不作为可直接安装的通用 Skill。

## 路线图与未实现 Runtime

历史调研曾提出独立 Training/Inference Runtime、Campaign Controller、经验数据库和多阶段 MVP。当前不采用这些重复草案：现有确定性脚本、Git、JSON 账本和人工 Review 已足够。

后续仍以 [RSI 设计](rsi-design.md#9-落地路线图与验收标准) 为唯一建设路线：先补真实任务集与客户端证据；只有人工排队和跨项目汇总成为已测量瓶颈时，才重新评估独立 Runtime、服务或数据库。
