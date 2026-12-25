---
name: optimize-kernel-end-to-end
description: 判断局部算子变化能否改善真实训练更新或推理请求。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-kernel-end-to-end

## 职责边界

连接代表形状、调用频次和端到端结果。只需隔离计时时用 kernel-microbenchmark。

按需组合 [`kernel-microbenchmark`](../kernel-microbenchmark/SKILL.md)、[`run-bounded-optimization-loop`](../run-bounded-optimization-loop/SKILL.md)。

## 输入条件

真实 workload、独立 reference、缓存/计时契约和端到端验收明确。

## 执行步骤

先确定算子在真实关键路径上的贡献，再决定是否保留替换实现。
<!-- END LOCAL CONTRACT -->

1. 从真实模型提取 shape/dtype/layout、调用频率、forward/backward 和缓存行为，固定独立 reference。
2. 用 `kernel-microbenchmark` 建立 baseline，分别记录 eager/graph、warm/cold cache、编译和稳态。
3. 根据 FLOPs、实际字节和 roofline 判断 compute/memory 瓶颈；访存受限时核对缓存命中和重复读写，不能从显存占用推断带宽饱和。
4. 融合候选使用 [`optimize-kernel-fusion`](../optimize-kernel-fusion/SKILL.md)；其他按后端选择 [`triton-kernel-writing`](../triton-kernel-writing/SKILL.md)、[`ascend-kernel-optimization`](../ascend-kernel-optimization/SKILL.md)、FlashInfer 或目标框架专项，不复制不兼容实现。
5. 验证 forward/backward、尾块、stride、非连续、极端输入、梯度累积和适用的多 rank 语义。
6. 在相同口径下比较 microbenchmark，然后逐层、模型、完整 update 或 matched serving 验证。
7. 用 `run-bounded-optimization-loop` 记录候选；局部变快但端到端不变时只报告局部收益并保留/回滚由契约决定。

回放时按[调用方复核要求](../compare-performance-runs/SKILL.md#独立复核与失败留档)提交完整更新或请求耗时。保存实际调度到的实现、转换开销、回退路径和未见形状。昇腾还要绑定同一版本的 Host 分块与设备代码。实现未命中或无法核实时，`dispatch` 分别记为 `failed` 或 `unknown`。

对 BF16 GEMM，按[原始微基准与调用方关联](../../../docs/validation.md#关联算子微基准与调用方)同时查看完整计时、局部分位数和命中的原始事件。若局部变快且调用方退化，检查格式转换、额外同步和重叠变化。不要将同名 kernel 或单个输出值当作调度、全量数值或梯度验收。

使用[逐形状反例](templates/caller-replay.json)预设常见输入、尾块与未见布局的容差和允许退化。从调用方采集同单位的基线与候选样本，保留格式转换、同步和实际调度路径。用[逐形状复核](../../../docs/validation.md#算子回接的逐形状复核)解释总体与个案结论不一致的原因。

使用[原始窗口](../../../docs/validation.md#从原始窗口复算)时，每个计划形状须按重复次数保存 `observations`。记录两组完整调用方毫秒数、实际实现、独立参考和双方输出。检查两组分别复算的最大绝对误差，单次 fallback 或误差越界就应拒绝。用脱敏的小型反例覆盖尾块和非连续输入，完整正确性验证另行保留。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

先 correctness 后计时，双方合理调优并保留原始样本。性能门禁关闭 profiler。独立复测代表性 shape，检查其他 shape 退化。

## 交付内容

交付真实 workload、reference、数值、micro/layer/end-to-end 原始结果、环境和账本。未执行时标 not_run，不用 Skill 结构检查宣称 Kernel 收益。
<!-- END ACCEPTANCE -->
