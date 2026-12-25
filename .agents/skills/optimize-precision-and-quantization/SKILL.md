---
name: optimize-precision-and-quantization
description: 联合验证混合精度或量化路径的质量、速度和显存变化。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-precision-and-quantization

## 职责边界

先证明实际算子与精度路径，再比较任务质量。仅更改配置名不能证明发生加速。

## 输入条件

需要固定模型/数据/质量指标、baseline/candidate dtype、实际 Kernel 路径、双方延迟和峰值内存。训练还需梯度、master weight、optimizer state 和更新语义。910C dtype 按目标设备探测。

## 执行步骤

把质量、资源和实际执行路径放在同一候选记录中逐项判定。
<!-- END LOCAL CONTRACT -->

1. 固定质量方向（maximize/minimize）、阈值和代表性评测，区分数值容差与模型质量。
2. 核对参数、激活、累加、梯度/master/optimizer dtype 和 backend flags，确认实际执行 Kernel 而非 eager fallback。
3. 用 `python3 -m autoresearch.performance quantization quantization.json` 联合比较 speedup、quality delta、质量门禁、backend_verified 和显存增量；支持正负质量值。
4. 基线和候选使用同一阈值，分别看 `baseline_quality_gate_passed` 和 `quality_gate_passed`。backend 未验证、任一质量失败或候选耗时大于等于基线均为 rejected。无已知失败但质量缺失为 inconclusive。峰值用正整数字节。
5. 训练验证 forward/dgrad/wgrad、loss/optimizer、checkpoint/resume；推理验证输出质量、cache 和完整 SLO goodput。
6. 局部低精度 Kernel 收益必须回到 layer/model/update/service，不用统一容差覆盖所有 dtype。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖质量退化、fallback、未知质量和显存变化。真实低精度路径绑定模型、设备和框架版本，未执行标 not_run。

## 交付内容

交付 dtype census、实际 Kernel、质量原始结果与阈值、延迟、显存、训练/推理语义和端到端 A/B。
<!-- END ACCEPTANCE -->
