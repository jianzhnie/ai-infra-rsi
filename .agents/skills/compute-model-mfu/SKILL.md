---
name: compute-model-mfu
description: 从有效 token、理论 FLOPs 和设备峰值计算训练利用率。
---

<!-- BEGIN LOCAL CONTRACT -->
# compute-model-mfu

## 职责边界

区分模型计算量和实际执行量。缺少峰值来源或计算账本时保留未知，不从利用率直接推断瓶颈。

## 输入条件

需要模型结构和 dtype、并行布局、有效 token 计数、完整 update 墙钟时间、实际分配设备数，以及带来源的设备峰值。输入缺失或模型计算账目不完整时输出 unknown，不套用 `6N` 猜测。

## 执行步骤

dense、MoE、长序列分别记账。MFU 排除重计算额外 FLOPs，HFU 包含实际执行 FLOPs。用 training-sweep 对比相同更新序列的时间加权结果。
<!-- END LOCAL CONTRACT -->

1. 全局有效 token 数须为正整数。去除约定 padding、丢弃样本及 TP/CP/PP/EP 重复，DP 按样本所有权去重。全局吞吐使用同一稳态窗口的 `sum(tokens) / sum(wall_time)`。
2. 建立逐层理论 FLOPs 账本，覆盖 forward 和 backward、embedding/logits、attention 及实际序列分布。Dense Transformer 只有在参数矩阵计算占主导时才可用 `FLOPs/token ≈ 6 × N` 粗估，并标注假设。
3. MoE 按实际激活专家和路由计算，不能用总参数直接代替；长序列单独计算 attention。冻结参数、共享权重、稀疏计算和序列并行按真实语义调整。
4. MFU 不计 activation recompute 等额外运算：`MFU = theoretical_model_FLOPs / (wall_seconds × sum(device_peak_FLOPs_per_second))`。HFU 使用实际执行 FLOPs，包含重计算；无法可靠计数时标 unknown。
5. 记录每设备峰值、精度和 sparsity 约定及来源；混合精度分项或明确采用同一口径。区分物理芯片、die 和逻辑 device。
6. 用[逐步核查与复测](references/sweep.md)排除单步峰值异常。把未开启 profiler 的完整窗口交给 Benchmark v2，同时交付 step time、tokens/s/device 和峰值内存。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

将完整窗口的 `effective_tokens`、`wall_seconds`、`theoretical_model_flops`、可选 `actual_executed_flops`、逐设备 `device_peak_flops_per_second` 和 `peak_source` 写入 JSON，运行：

```bash
python3 -m autoresearch.performance mfu mfu-ledger.json
```

理论 FLOPs 是整个测量窗口的有效模型计算，不是峰值，也不含额外重计算。实际 FLOPs 包含重计算且不能低于理论账本。无法可靠计数时设为 null，HFU 输出 unknown。

用合成 dense、MoE、长序列和 recompute 示例做纯 CPU 算术检查，核对单位、设备数、重复 token 与重计算边界。硬件峰值和真实 workload 必须引用实际采集。未运行不能产生实测 MFU。

对比多组同步更新时，按[训练候选复测顺序](references/sweep.md)汇总原始记录。可先用 `training-log` 转换 HyperParallel 逐 rank 结构化导出。

## 交付内容

交付 FLOPs 账本、有效 token 明细、窗口原始样本、峰值来源、MFU/HFU 数值或 unknown，以及所有假设。训练 MFU 与算子 GEMM peak utilization 分开命名。
<!-- END ACCEPTANCE -->
