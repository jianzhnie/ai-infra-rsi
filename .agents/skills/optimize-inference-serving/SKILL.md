---
name: optimize-inference-serving
description: Optimize LLM serving SLO goodput under a fixed workload, quality contract, and resource budget. Use for end-to-end serving optimization; not for claiming service gains from kernel or offline forward latency alone.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：固定质量、负载与资源下优化端到端 SLO goodput；不从局部 kernel 收益宣称服务提速。
- **输入与前置条件**：有效 serving baseline、SLO/质量门禁、设备授权、预算和回滚路径。
- **工作流程**：contract→benchmark→diagnosis→专项候选→质量/cache/graph 验证→matched A/B→独立复测。
- **验证**：全负载曲线和 goodput 硬约束；I01/vLLM-Ascend 未执行时标 not_run。
- **交付证据**：契约、原始请求、失败、完整曲线、goodput、质量、账本和 rollback。
- **组合依赖**：`define-performance-contract`, `onboard-model`, `benchmark-serving`, `diagnose-serving-bottleneck`, `optimize-serving-scheduler`, `plan-serving-capacity`, `optimize-kv-cache`, `optimize-graph-execution`, `optimize-speculative-decoding`, `optimize-precision-and-quantization`, `run-bounded-optimization-loop`, `compare-performance-runs`
<!-- END LOCAL CONTRACT -->

# Optimize inference serving

新模型先用 `onboard-model` 核对加载器和缓存语义。多组调度配置从 `benchmark-serving` 采集原始请求，交给 `optimize-serving-scheduler` 逐点比较。

## 组合工作流

1. `define-performance-contract`：固定模型、请求分布、到达模型、缓存、资源、SLO 和质量门禁。
2. `benchmark-serving`：建立完整负载曲线和原始请求 baseline。
3. `diagnose-serving-bottleneck`：定位 queue/prefill/decode/KV/Host/communication 关键路径。
4. 调度瓶颈使用 `optimize-serving-scheduler`，KV 瓶颈使用 `optimize-kv-cache`，Graph 瓶颈使用 `optimize-graph-execution`，Speculative Decoding 使用 `optimize-speculative-decoding`，精度/量化使用 `optimize-precision-and-quantization`；其他按证据选择 communication 专项，未实现的专项只作为后续路线，不假定本仓已有执行器。
5. `run-bounded-optimization-loop`：记录单变量候选、成本、正确性与 rollback。
6. 验证输出/服务质量、cache 隔离和 graph fallback，再做同到达模型、同资源的 matched serving A/B。
7. `compare-performance-runs` 比较 goodput 和硬约束；需要设备/成本选择时使用 `plan-serving-capacity`，独立复测后人工审查。

## 停止条件

预算耗尽、模型质量或正确性失败、SLO 全面退化、环境不支持或结果落在噪声带内时停止/标记不确定。不得只报告最佳并发点，也不得把 CUDA graph 与 ACLGraph 能力互相继承。

## 交付证据

交付契约、原始请求、失败明细、完整负载曲线、SLO goodput、质量结果、实验账本和 rollback。真实 I01/vLLM-Ascend 未执行时明确标 not_run。
