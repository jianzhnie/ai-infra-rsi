# 文档索引

## 当前使用

- [RSI 设计](rsi-design.md)：架构边界、资源分层与建设路线。
- [客户端部署与兼容性](clients.md)：Claude、Codex、Gemini 配置及真实加载验证。
- [Skills：选择、使用与维护](skills.md)：任务路由、场景输入、契约和交付示例。
- [生成的 Skill 清单](skill-catalog.md)：类型、维护状态、来源与 Workflow 依赖。
- [验证与性能证据](validation.md)：任务报告、Benchmark、离线分析、领域验证与 profiling。
- [硬件后端](backends.md)：Ascend 910C 与 CUDA 的能力探测和验证边界。
- [双节点 HCCL 动态路由复盘](hccl-dynamic-routing.md)汇总 16 rank 性能、慢步归因与长稳证据。
- [CUDA 崩溃诊断](cuda-crash-debugging.md)：API 日志、异步错误与最小复现。
- [贡献与工程协作](../CONTRIBUTING.md)：修改流程、测试准入、Agent 交接和 PR 复审。

## 模板与调研

- [训练、推理与算子生成 RSI 调研](rsi-landscape.md)从实际任务选择项目、评测基准和上游 Skill。
- [训练与推理优化调研及路线图](infra-optimization-roadmap.md)覆盖模型接入、并行搜索和实测复核。
- [训练优化任务模板](templates/training-optimization-task.md)：固定 workload、授权、预算和验收。
- [性能场景模板](templates/performance-scenario.json)：结构化场景路由输入。
- [调研与来源](research.md)：上游快照、采用结论及未实现 Runtime 的边界。

文档只描述当前契约或明确标注的调研；文件存在不证明真实客户端、模型或设备能力已验证。
