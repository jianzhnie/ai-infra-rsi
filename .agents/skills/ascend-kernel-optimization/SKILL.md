---
name: ascend-kernel-optimization
description: Optimize Ascend kernels using version-probed Ascend C, Triton-Ascend, TileLang-Ascend, or PyPTO with independent forward/backward numerics and matched benchmarks. Use only after target-device capability discovery; not for reusing CUDA assumptions or unverified CANNBot plugins.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：在已探测 Ascend 环境优化真实 Kernel；不照搬 CUDA/910B/950 能力或执行未审计插件。
- **输入与前置条件**：真实 shape/dtype/layout、独立 reference、精确 910C/CANN/toolkit 和能力矩阵。
- **工作流程**：能力探针→reference→支持后端→roofline/计时→小步调优→forward/backward→端到端。
- **验证**：尾块/stride/极端数值/autograd 和真实计时；K01/M01 未执行标 not_run。
- **交付证据**：探针、固定版本、编译日志、数值、原始计时、生成产物、fallback 和端到端 A/B。
<!-- END LOCAL CONTRACT -->

# Ascend kernel optimization

## 输入与前置条件

需要真实 shape/dtype/layout、独立 reference、目标 910C/CANN/toolkit 版本和 [能力矩阵](../../../docs/backends.md#ascend-910c)。逐项探测 Ascend C、Triton-Ascend、TileLang-Ascend、PyPTO；未安装或未知能力标 blocked，不自动下载插件。

## 工作流程

1. 从真实模型提取 forward/backward shape、stride、mask、累加 dtype 和尾块，建立非优化 reference。
2. 先验证 CPU/既有设备 baseline，再选择目标环境已支持的后端；记录编译器、生成代码和实际执行路径。
3. 用目标版本支持的 msprof/msopprof/event 计时，区分编译、launch、Device 执行和 Host 同步，缓存策略匹配生产路径。
4. 用真实内存流量和 FLOPs 做 roofline；理论峰值必须属于精确芯片/dtype，不能套用 910B/950。
5. 小步调整 tiling、片上缓冲、矩阵/向量协作或融合，每步验证 forward、dgrad/wgrad、边界和 stride。
6. 通过 `optimize-kernel-end-to-end` 验证 layer/model/update/service；局部收益不等于端到端收益。

## 验证

覆盖零/尾块、非连续、极端数值、对齐与 autograd；使用独立高精度或目标契约 reference。K01/M01 未执行时标 not_run，静态 Skill 检查不证明 NPU 编译或性能。

## 交付证据

交付能力探针、固定源码版本、编译/执行日志、数值、真实 shape 原始计时、生成产物和端到端 A/B。保留不支持与 fallback。
