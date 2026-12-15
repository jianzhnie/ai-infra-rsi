---
name: optimize-kernel-end-to-end
description: Optimize a real model kernel from workload extraction through numerics and microbenchmark to layer, model, update, or serving validation. Use to prevent kernel-only speedup claims; not for optimizing synthetic shapes unrelated to production.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：从真实模型 shape 到模型/update/service 的 Kernel 优化；不用于无关合成 shape 或局部收益外推。
- **输入与前置条件**：真实 workload、独立 reference、缓存/计时契约和端到端验收明确。
- **工作流程**：shape 提取→micro baseline→roofline→后端专项→correctness→micro/layer/end-to-end A/B。
- **验证**：forward/backward、边界、多 rank、代表性 shape 和非 profiler 独立复测。
- **交付证据**：workload、reference、数值、micro/layer/end-to-end 原始结果、环境与账本。
- **组合依赖**：`kernel-microbenchmark`, `triton-kernel-writing`, `ascend-kernel-optimization`, `optimize-kernel-fusion`, `run-bounded-optimization-loop`
<!-- END LOCAL CONTRACT -->

# Optimize kernel end to end

## 组合工作流

1. 从真实模型提取 shape/dtype/layout、调用频率、forward/backward 和缓存行为，固定独立 reference。
2. 用 `kernel-microbenchmark` 建立 baseline，分别记录 eager/graph、warm/cold cache、编译和稳态。
3. 根据 FLOPs、实际字节和 roofline 判断 compute/memory 瓶颈；峰值只作 sanity check。
4. 融合候选使用 `optimize-kernel-fusion`；其他按后端选择 `triton-kernel-writing`、`ascend-kernel-optimization`、FlashInfer 或目标框架专项，不复制不兼容实现。
5. 验证 forward/backward、尾块、stride、非连续、极端输入、梯度累积和适用的多 rank 语义。
6. 在相同口径下比较 microbenchmark，然后逐层、模型、完整 update 或 matched serving 验证。
7. 用 `run-bounded-optimization-loop` 记录候选；局部变快但端到端不变时只报告局部收益并保留/回滚由契约决定。

## 验证

先 correctness 后计时，双方合理调优并保留原始样本。性能门禁关闭 profiler；独立复测代表性 shape，检查其他 shape 退化。

## 交付证据

交付真实 workload、reference、数值、micro/layer/end-to-end 原始结果、环境和账本。K01 未执行时标 not_run，不用 Skill 结构检查宣称 Kernel 收益。
