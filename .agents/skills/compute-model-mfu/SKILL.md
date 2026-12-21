---
name: compute-model-mfu
description: Compute model-level MFU or HFU from an explicit FLOPs ledger, effective tokens, measured wall time, allocated devices, and sourced peak throughput. Use for dense, MoE, long-sequence, and recompute accounting; not for confusing model MFU with single-operator GEMM utilization.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：从模型 FLOPs 账本、有效 token、完整 update 和设备峰值计算模型 MFU/HFU；不等同算子 GEMM 利用率。
- **输入与前置条件**：模型结构/dtype、并行布局、有效 token、墙钟窗口、设备数和峰值来源完整；缺失时输出 unknown。
- **工作流程**：dense、MoE、长序列分别记账；MFU 排除重计算额外 FLOPs，HFU 包含实际执行 FLOPs。用 training-sweep 对比相同更新序列的时间加权结果。
- **验证**：纯 CPU 合成算术覆盖 dense/MoE/长序列/recompute；真实结果须非 profiler benchmark 和实际峰值来源。
- **交付证据**：FLOPs 账本、有效 token 明细、原始窗口、峰值来源、MFU/HFU 或 unknown，以及全部假设。
<!-- END LOCAL CONTRACT -->

# Compute model MFU

## 输入与前置条件

需要模型结构和 dtype、并行布局、有效 token 计数、完整 update 墙钟时间、实际分配设备数，以及带来源的设备峰值。输入缺失或模型计算账目不完整时输出 unknown，不套用 `6N` 猜测。

## 工作流程

1. 定义全局有效 token：去除约定 padding、丢弃样本及 TP/CP/PP/EP 重复；DP 按样本所有权去重。全局吞吐使用同一稳态窗口的 `sum(tokens) / sum(wall_time)`。
2. 建立逐层理论 FLOPs 账本，覆盖 forward 和 backward、embedding/logits、attention 及实际序列分布。Dense Transformer 只有在参数矩阵计算占主导时才可用 `FLOPs/token ≈ 6 × N` 粗估，并标注假设。
3. MoE 按实际激活专家和路由计算，不能用总参数直接代替；长序列单独计算 attention。冻结参数、共享权重、稀疏计算和序列并行按真实语义调整。
4. MFU 不计 activation recompute 等额外运算：`MFU = theoretical_model_FLOPs / (wall_seconds × sum(device_peak_FLOPs_per_second))`。HFU 使用实际执行 FLOPs，包含重计算；无法可靠计数时标 unknown。
5. 记录每设备峰值、精度和 sparsity 约定及来源；混合精度分项或明确采用同一口径。区分物理芯片、die 和逻辑 device。
6. 用非 profiler 的完整 update benchmark 输入 Benchmark v2；同时交付 step time、tokens/s/device 和峰值内存，避免仅凭 MFU 决策。

## 验证

将完整窗口的 `effective_tokens`、`wall_seconds`、`theoretical_model_flops`、可选 `actual_executed_flops`、逐设备 `device_peak_flops_per_second` 和 `peak_source` 写入 JSON，运行：

```bash
python3 -m autoresearch.performance mfu mfu-ledger.json
```

理论 FLOPs 是整个测量窗口的有效模型计算，不是峰值，也不含额外重计算；实际 FLOPs 包含重计算且不能低于理论账本。无法可靠计数时设为 null，HFU 输出 unknown。

用合成 dense、MoE、长序列和 recompute 示例做纯 CPU 算术检查，核对单位、设备数、重复 token 与重计算边界。硬件峰值和真实 workload 必须引用实际采集；未运行不能产生实测 MFU。

对比多组同步更新时，按[训练候选复测顺序](references/sweep.md)汇总原始记录。可先用 `training-log` 转换 HyperParallel 逐 rank 结构化导出。

## 交付证据

交付 FLOPs 账本、有效 token 明细、窗口原始样本、峰值来源、MFU/HFU 数值或 unknown，以及所有假设。训练 MFU 与算子 GEMM peak utilization 分开命名。
