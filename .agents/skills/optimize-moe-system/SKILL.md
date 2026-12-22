---
name: optimize-moe-system
description: 联合诊断路由、专家计算、派发和合并的整体成本。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-moe-system

## 职责边界

负责跨环节取舍。单项守恒检查走 distributed-validation，热点分布走 optimize-moe-load-balance。

按需组合 [`optimize-moe-load-balance`](../optimize-moe-load-balance/SKILL.md)、[`moe-ep-communication`](../moe-ep-communication/SKILL.md)、[`profile-collective-communication`](../profile-collective-communication/SKILL.md)。

## 输入条件

路由契约、负载分布、EP mesh、通信与 GEMM trace、数值 reference 完整。

## 执行步骤

先核对路由结果，再把负载差异映射到各阶段的耗时。
<!-- END LOCAL CONTRACT -->

1. 固定 router top-k、capacity、aux loss、专家数、dtype 和训练/推理语义。
2. 用 `optimize-moe-load-balance` 获取 expert/rank 分布和热点。训练任务对齐[完整更新](../profile-whole-update/SKILL.md)，在线推理对齐[请求基线](../benchmark-serving/SKILL.md)。
3. 用 `moe-ep-communication` 核对目标框架 dispatcher、EP mesh、Grouped GEMM 和 combine 数值。
4. 用 `profile-collective-communication` 分析 dispatch/combine 的到达偏差与暴露通信，必要时选择 [`optimize-communication-overlap`](../optimize-communication-overlap/SKILL.md)。
5. 只有真实 shape 证明专家计算受限时进入 [`kernel-microbenchmark`](../kernel-microbenchmark/SKILL.md)/目标后端 Kernel 专项；CUDA fused/persistent 设计不能直接移植为 910C 支持结论。
6. 先验证 token conservation、路由权重、forward/dgrad/wgrad、专家/梯度映射，再比较完整 update 或服务 goodput。
7. MegaMoE 属于后续候选，必须先证明目标后端、尾块、异常路由和训练 backward 支持；不可用时保持 blocked。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

核对 token、权重和梯度守恒，覆盖零 token、容量尾块及反向。区分算法路由变更与纯系统优化，未运行的路径标记 not_run。

## 交付内容

原始路由分布、dispatch/GEMM/combine 区间、EP 拓扑、数值结果、最慢 rank、显存和端到端对照。
<!-- END ACCEPTANCE -->
