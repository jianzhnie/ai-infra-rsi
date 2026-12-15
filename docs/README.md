# 文档索引

## 使用与实践

- [训练优化任务模板](templates/training-optimization-task.md)：基线、工作负载、授权、预算和交付要求。
- [Skill 使用样例](skill-examples.md)：任务输入、反例、Kernel 优化交付与验证边界。
- [Agent 能力矩阵](agent-compatibility.md)：静态检查、真实客户端状态与加载 Smoke Test。
- [Skill 最小契约](skill-contract.md)：发现信息、侧车元数据与静态检查边界。
- [生成的 Skill 清单](skill-catalog.md)：原子/Workflow 类型、维护状态、来源与依赖；由生成器维护。
- [Ascend 910C](backends/ascend910c.md) 与 [CUDA](backends/cuda.md)：能力探测和验证状态。
- [任务契约与验证报告](task-evidence.md)：结果格式、性能环境与人工晋级。
- [工程实践标准](engineering-standards.md)：协作、实现与验证原则。
- [RSI 设计](rsi-design.md)：架构、共享资源、客户端适配与实践标准。
- [贡献与验证](../CONTRIBUTING.md)：调研实践的落地、检查入口与证据要求。
- [Agent 协作契约](agent-collaboration.md)：任务交接、角色边界与证据返回。
- [场景驱动的 Skill 路由](scenario-routing.md)：从结构化场景生成 Workflow、专项和证据计划。
- [任务与 Skill 路由](component-skills.md)：组件变更与诊断任务的阅读入口。
- [部署说明](deployment.md)：共享入口、各工具适配与验证边界。
- [CUDA 崩溃诊断](cuda-crash-debugging.md)：API 日志、异步错误与最小复现。
- [性能诊断参考](performance-profiling.md)：工具选择、采集开销与基准测量边界。
- [AI Infra 工程实践](ai-infra-agent.md)：训练、RL、推理、Kernel 与编译器的验证矩阵。

## 调研资料

- [Agent Kernel 工程调研](research/agent-kernel-engineering.md)。
- [推理框架调研](research/inference-frameworks-agent-engineering.md)。
- [训练框架调研](research/training-frameworks-agent-engineering.md)。
- [AI Infra RSI Skills 路线图](research/ai-infra-rsi-skills-roadmap.md)：调研、组合工作流与建设路线。
- [HyperParallel Agent 工作流与 RSI](research/hyperparallel-rsi.md)：角色、Skill、证据契约与实验控制调研。

以下为未实现的 Runtime 研究草案，不作为当前部署或能力承诺：

- [AI Infra 优化 Runtime](research/ai-infra-rsi-framework-design.md)。
- [训练 RSI MVP 架构](research/training-rsi-mvp-architecture.md)。

研究资料保留其原有内容与核查范围；归档不表示重新验证全部事实、上游链接或性能结果。
