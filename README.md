# agent-rsi-infra

面向 Coding Agent 递归自我改进（Recursive Self-Improvement，RSI）的工程基础设施，集中维护共享规范、Skills、工具适配与验证流程。

本仓库提供共享规则、Skill 资源和客户端适配，不提供 Agent Runtime、训练框架或自动规则晋级服务。改进由任务证据、回归测试和人工审查驱动。

## 从这里开始

| 你要做什么 | 入口 |
| --- | --- |
| 配置 Claude Code | 根 `CLAUDE.md` 导入 `AGENTS.md`，`.claude/skills` 共享技能；Hooks 按需启用 |
| 配置 Codex | 根 `AGENTS.md`、`.agents/skills/` 与生成的 `.codex/` 角色配置 |
| 配置 Gemini | 根 `GEMINI.md` 提供导入入口；目标版本的导入与技能发现仍需验证 |
| 按实际场景生成优化计划 | [场景路由](docs/skills.md#场景路由) → `python3 -m autoresearch.workflow.scenario scenario.json` |
| 选择 Skill 完成任务 | [领域分工与旧入口迁移](docs/skills.md#入口合并与分工) → [任务路由](docs/skills.md#任务路由) → 对应 `SKILL.md` |
| 检查并交付结果 | 下方检查命令与[任务契约、验证报告](docs/validation.md)；逐项记录未执行原因 |

具体部署步骤见[部署说明](docs/clients.md)。[兼容矩阵](docs/clients.md#能力与验证矩阵)区分静态检查和真实加载；当前未记录已验证的客户端精确版本。

## 性能优化入口

从[已有 trace 复核瓶颈](docs/validation.md#从原始-trace-复核瓶颈)，按同一步的最慢 rank 追踪 GPU 依赖，分清活动并集、链上工作和实际暴露时间。可把诊断关联到独立的 Benchmark v2 基线或候选。

[训练与推理优化调研及路线图](docs/infra-optimization-roadmap.md)汇总上游实践、项目优先级和 Ascend 910C 验收计划。[离线示例](autoresearch/README.md#模型接入与配置筛选)可直接检查模型映射、并行组合、训练 MFU 和多负载推理表现。 还可生成 HyperParallel 配置补丁，检查跨节点组和预估显存，转换训练与请求结构化日志。 [目标解析与预算回放](autoresearch/README.md#目标解析与预算回放)提供已有日志复核和候选建议。用[原始窗口复算](docs/validation.md#从原始窗口复算)核对训练吞吐、RL 完整迭代的有效样本吞吐、服务达标吞吐和算子调用方延迟。

| 任务 | 组合入口 | 主要交付 |
| --- | --- | --- |
| 训练吞吐/MFU | [optimize-training-throughput](.agents/skills/optimize-training-throughput/SKILL.md) | 完整 update、有效 tokens/s、MFU、数值与内存证据 |
| Serving goodput | [optimize-inference-serving](.agents/skills/optimize-inference-serving/SKILL.md) | 原始请求、SLO goodput、完整负载曲线与质量证据 |
| RL 完整 iteration | [optimize-rl-throughput](.agents/skills/optimize-rl-throughput/SKILL.md) | accepted samples/s、policy freshness、训推一致性 |
| MoE 系统 | [optimize-moe-system](.agents/skills/optimize-moe-system/SKILL.md) | 负载偏斜、dispatch/GEMM/combine 与守恒证据 |
| GPU Infra 迁移到 Ascend | [port-infra-to-ascend](.agents/skills/port-infra-to-ascend/SKILL.md) | 算法参考、框架与通信适配、分层验收 |
| Kernel 与 Ascend 移植 | [optimize-kernel-end-to-end](.agents/skills/optimize-kernel-end-to-end/SKILL.md)、[port-kernel-to-ascend](.agents/skills/port-kernel-to-ascend/SKILL.md) | 真实 shape、forward/backward、micro 到端到端 A/B |

这些 Workflow 只组合方法，不提供训练、服务或集群执行器。全部 Skill 类型、来源和依赖见[生成的清单](docs/skill-catalog.md)；真实设备任务未执行时保持 `not_run`。

Ascend 实现按职责集中在 [autoresearch/ascend](autoresearch/README.md#ascend-migration)，并行布局筛选见 [布局搜索](autoresearch/performance/layouts/search.py)。迁移可从 [17 个迁移子命令](.agents/skills/port-infra-to-ascend/references/acceptance.md)选择检查。按[单机 HCCL 示例](autoresearch/README.md#单机-hccl-验证与多用例报告)核对收发计划与载荷，再用[跨节点示例](autoresearch/README.md#跨节点-hccl-与-moe-前向)验证空 rank、固定路由 MoE 前向性能和长稳。[双节点 16 rank 示例](autoresearch/README.md#双节点-16-rank-尾延迟)覆盖 torch_npu.profiler 采集、慢步分析、图回放对照、[动态路由](autoresearch/README.md#动态路由和同步对照)和小时级验证。已有产物可按[昇腾原始诊断](docs/validation.md#昇腾-moe-原始诊断)复核 Level1 文件，独立复算 MoE 前向 A/B。多种精度和通信布局可以分别绑定输入配置，汇总为一份 JSON 或 Markdown 报告。

[算子微基准与调用方](docs/validation.md#关联算子微基准与调用方)提供可离线复算的 GEMM 样例。可用 `performance gemm` 检查逐轮耗时，用 `workflow.benchmark --microbenchmark` 关联正式对照及原始 GPU 事件。

验证优化经验能否迁移时，用 `python3 -m autoresearch.workflow.transfer plan.json runs.json` 比较原流程、增加规则的流程和可选的常规扫参。第二版还能核对计划摘要、负载隔离、基线漂移和失败开销。见[固定计划与离线示例](docs/validation.md#留出任务对照)。工具只汇总已有数据，结果交由人工审查。

## 典型任务：优化一个 Triton Kernel

1. 阅读目标项目指令、相关实现和调用方，加载 `triton-kernel-writing`；测量时再加载 `kernel-microbenchmark`。若目标为 SGLang，先用 `sglang-kernel-organization` 查找相同契约的实现。
2. 固定目标 revision、输入 shape/dtype、设备和优化范围；定义独立 reference、误差容限及边界输入，先约定验收条目。
3. 运行 baseline 数值测试，再实现候选并重跑相同测试，检查越界、尾块及不支持的输入。
4. 在相同环境、计时边界和缓存策略下预热并重复测量双方，保留原始样本；profiler 只用于诊断。
5. 按[完整示例](docs/skills.md#kernel-优化交付示例)生成 Validation Report，记录失败、未执行项和原因；没有 GPU 结果时不宣称加速。
6. 人工核对代码、数值和性能证据，决定接受、继续试验或拒绝。读取 Skill、报告结构通过都不等于优化验收通过。

用 `python3 -m autoresearch.profile_analyzer --help` 查看离线命令，无需 NumPy。使用 `python3 -m autoresearch.profile_analyzer triage --input trace.json.gz` 查看 Kernel 归因。用 `compact` 生成 CUDA Graph 显示副本，用 `bundle` 汇总 Markdown 报告。各子命令示例见[分析工具](autoresearch/README.md#pytorch-trace-分析)。

离线诊断还提供 [CUDA Graph trace 整理](.agents/skills/llm-torch-profiler-analysis/references/cuda-graph-trace.md)与[逐算子数值日志比较](.agents/skills/training-inference-change/references/offline-numerics.md)，均无需启动模型；真实设备与客户端验证边界见各参考。

训练优化还可按[专项路由](docs/skills.md#训练优化专项路由)选用 InfraRSI 的完整 update、内存、并行、语义与恢复等技能；它们均为 experimental，上游 harness 与设备任务未在本仓库验证。


## 资源与设计

- [工具索引](autoresearch/README.md) 汇总 Skill 调用的 Python 模块、Shell 工具、[微基准模块命令](autoresearch/README.md#gpu-微基准)、[离线数值诊断](autoresearch/README.md#离线数值诊断)和性能分析命令。
- [资源索引](.agents/README.md)：角色、Skills、[本仓 Skill 契约](.agents/local-skill-contracts.json)及同步命令。
- [训练、推理与算子生成 RSI 调研](docs/rsi-landscape.md)用两张图对照优化目标，按任务索引 25 个项目与研究、7 个基准和 14 份上游 Skill。
- [RSI 设计](docs/rsi-design.md)：架构边界与改进闭环。
- [文档索引](docs/README.md)：工程标准、领域实践、调研与部署。
- [贡献指南](CONTRIBUTING.md)：变更、审查与验证要求。

## 本地检查

基础工具：Python 3.10+、Bash、Git、jq。Shell 静态分析需要 shellcheck，Python 静态检查使用 Ruff。

```bash
python3 scripts/check.py --check
```

需要自动修复 Python 风格时使用 `python3 scripts/check.py --fix`；修复后会完整重新验证。默认或 `--check` 不修改源码。可用 `--json <path>` 写入新文件或更新本工具生成的原格式报告，详见[贡献指南](CONTRIBUTING.md)。

安装开发依赖后运行上述入口；Git 提交检查按需安装：

```bash
python3 -m pip install -e '.[dev]'
pre-commit install
pre-commit run --all-files
```

CI 在 Linux/Python 3.10、Linux/Python 3.13 和 macOS/Python 3.13 上运行同一入口；本地结果不代表远端 CI 已通过。

这里的 Python 安装用于管理开发依赖，不安装或部署 Agent 资源；配置仍从 Git 工作区选用。

测试使用临时 Git 仓库，替换 curl、桌面与语音通知命令。不会发送真实通知。

## 维护

- 当前目录职责见上方索引；工具使用方式见 [部署说明](docs/clients.md)。
- 配置索引、来源及署名：[Agent 资源索引](.agents/README.md)。
- 修改共享 Skill 时保留元数据和资源相对路径；工具适配层不复制正文。

许可证：[Apache-2.0](LICENSE)。外部资源保留各自声明。

离线 trace 分析见 [工具选择](docs/validation.md#本仓离线工具)，按需安装 `.[profiler]` 依赖。
