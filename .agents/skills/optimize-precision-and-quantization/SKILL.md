---
name: optimize-precision-and-quantization
description: Optimize precision or quantization with explicit dtype, real kernel-path evidence, quality thresholds, speed, and memory gates. Use for training or inference precision candidates; not for silent precision drops or unverified backend speedups.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：联合质量、真实 Kernel、速度和显存评估精度/量化；不允许静默降精度或未验证后端收益。
- **输入与前置条件**：固定模型/数据/质量阈值、dtype census、实际路径、双方延迟/内存；训练另需优化器语义。
- **工作流程**：质量方向→dtype/后端核对→联合门禁→forward/backward或输出质量→恢复→端到端 A/B。
- **验证**：合成覆盖退化/fallback/unknown；真实低精度按模型设备版本验证，未执行标 not_run。
- **交付证据**：dtype census、Kernel 路径、质量与阈值、延迟、显存、语义和端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize precision and quantization

## 输入与前置条件

需要固定模型/数据/质量指标、baseline/candidate dtype、实际 Kernel 路径、双方延迟和峰值内存。训练还需梯度、master weight、optimizer state 和更新语义；910C dtype 按目标设备探测。

## 工作流程

1. 固定质量方向（maximize/minimize）、阈值和代表性评测，区分数值容差与模型质量。
2. 核对参数、激活、累加、梯度/master/optimizer dtype 和 backend flags，确认实际执行 Kernel 而非 eager fallback。
3. 用 `python3 -m autoresearch.performance quantization quantization.json` 联合比较 speedup、quality delta、质量门禁、backend_verified 和显存增量；支持正负质量值。
4. backend 未验证、质量失败或候选不慢于 baseline 为 rejected；质量证据缺失为 inconclusive。
5. 训练验证 forward/dgrad/wgrad、loss/optimizer、checkpoint/resume；推理验证输出质量、cache 和完整 SLO goodput。
6. 局部低精度 Kernel 收益必须回到 layer/model/update/service，不用统一容差覆盖所有 dtype。

## 验证

合成覆盖质量退化、fallback、未知质量和显存变化。真实低精度路径绑定模型、设备和框架版本，未执行标 not_run。

## 交付证据

交付 dtype census、实际 Kernel、质量原始结果与阈值、延迟、显存、训练/推理语义和端到端 A/B。
