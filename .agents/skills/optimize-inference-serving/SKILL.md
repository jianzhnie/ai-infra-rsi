---
name: optimize-inference-serving
description: 组织在线推理从固定负载基线到质量与 SLO 复核的完整优化。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-inference-serving

## 职责边界

负责组合服务专项并决策是否保留候选。单个容量问题直接使用 plan-serving-capacity。

按需组合 [`define-performance-contract`](../define-performance-contract/SKILL.md)、[`benchmark-serving`](../benchmark-serving/SKILL.md)、[`diagnose-serving-bottleneck`](../diagnose-serving-bottleneck/SKILL.md)、[`run-bounded-optimization-loop`](../run-bounded-optimization-loop/SKILL.md)、[`compare-performance-runs`](../compare-performance-runs/SKILL.md)。

## 输入条件

有效 serving baseline、SLO/质量门禁、设备授权、预算和回滚路径。

## 执行步骤

沿请求生命周期找最先饱和的环节，只组合与当前瓶颈有关的专项。
<!-- END LOCAL CONTRACT -->

新模型先用 [`onboard-model`](../onboard-model/SKILL.md) 核对加载器和缓存语义。多组调度配置从 `benchmark-serving` 采集原始请求，交给 [`optimize-serving-scheduler`](../optimize-serving-scheduler/SKILL.md) 逐点比较。

1. `define-performance-contract`：固定模型、请求分布、到达模型、缓存、资源、SLO 和质量门禁。
2. `benchmark-serving`：建立完整负载曲线和原始请求 baseline。
3. `diagnose-serving-bottleneck`：定位 queue/prefill/decode/KV/Host/communication 关键路径。
4. 调度瓶颈使用 `optimize-serving-scheduler`，KV 瓶颈使用 [`optimize-kv-cache`](../optimize-kv-cache/SKILL.md)，Graph 瓶颈使用 [`optimize-graph-execution`](../optimize-graph-execution/SKILL.md)，Speculative Decoding 使用 [`optimize-speculative-decoding`](../optimize-speculative-decoding/SKILL.md)，精度/量化使用 [`optimize-precision-and-quantization`](../optimize-precision-and-quantization/SKILL.md)；其他按证据选择 communication 专项，未实现的专项只作为后续路线，不假定本仓已有执行器。
5. `run-bounded-optimization-loop`：记录单变量候选、成本、正确性与 rollback。
6. 验证输出/服务质量、cache 隔离和 graph fallback，再做同到达模型、同资源的 matched serving A/B。
7. `compare-performance-runs` 比较 goodput 和硬约束；需要设备/成本选择时使用 [`plan-serving-capacity`](../plan-serving-capacity/SKILL.md)，独立复测后人工审查。

评估自动优化流程时，把默认引擎、同预算常规扫参和 Agent 的结果分列。扫参也要计入启动、编译、失败和复测成本。若还需归因于某条经验，再独立比较规则关闭和开启两组，保持请求轨迹、质量与超时约束一致。按[留出任务对照](../../../docs/validation.md#留出任务对照)分别读取规则组相对原流程与 `vs_sweep` 的收益。只超过默认引擎时，不宣称超越常规搜索。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

预算耗尽、模型质量或正确性失败、SLO 全面退化、环境不支持或结果落在噪声带内时停止/标记不确定。不得只报告最佳并发点，也不得把 CUDA graph 与 ACLGraph 能力互相继承。

## 交付内容

交付契约、原始请求、失败明细、完整负载曲线、SLO goodput、质量结果、实验账本和 rollback。真实 vLLM-Ascend 未执行时明确标 not_run。
<!-- END ACCEPTANCE -->
