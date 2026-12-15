---
name: optimize-moe-system
description: Optimize the MoE router-to-dispatch-to-grouped-GEMM-to-combine path using measured load, topology, overlap, and token/gradient conservation. Use for end-to-end MoE training or inference; not for assuming MegaMoE or Ascend kernel support.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：组合优化 router/dispatch/Grouped GEMM/combine；不默认 MegaMoE 或 Ascend fused kernel 可用。
- **输入与前置条件**：路由契约、负载分布、EP mesh、通信与 GEMM trace、数值 reference 完整。
- **工作流程**：负载→dispatcher/mesh→通信 overlap→按需 Kernel→守恒/backward→端到端 A/B。
- **验证**：token/weight/grad 守恒、路由数值、尾块/backward、完整 update；T02/M01 未执行标 not_run。
- **交付证据**：负载、阶段区间、拓扑、守恒与数值、慢 rank、内存、A/B 和不支持项。
- **组合依赖**：`optimize-moe-load-balance`, `moe-ep-communication`, `profile-collective-communication`, `optimize-communication-overlap`, `kernel-microbenchmark`
<!-- END LOCAL CONTRACT -->

# Optimize MoE system

## 组合工作流

1. 固定 router top-k、capacity、aux loss、专家数、dtype 和训练/推理语义。
2. 用 `optimize-moe-load-balance` 获取 expert/rank 分布和热点。
3. 用 `moe-ep-communication` 核对目标框架 dispatcher、EP mesh、Grouped GEMM 和 combine 数值。
4. 用 `profile-collective-communication` 分析 dispatch/combine 的到达偏差与暴露通信，必要时选择 `optimize-communication-overlap`。
5. 只有真实 shape 证明专家计算受限时进入 `kernel-microbenchmark`/目标后端 Kernel 专项；CUDA fused/persistent 设计不能直接移植为 910C 支持结论。
6. 先验证 token conservation、路由权重、forward/dgrad/wgrad、专家/梯度映射，再比较完整 update 或服务 goodput。
7. MegaMoE 属于后续候选，必须先证明目标后端、尾块、异常路由和训练 backward 支持；不可用时保持 blocked。

## 验证与交付

交付原始路由分布、dispatch/GEMM/combine 区间、EP 拓扑、守恒与数值、慢 rank、内存和端到端 A/B。算法路由变更与纯系统优化分开报告，T02/M01 未执行时标 not_run。
