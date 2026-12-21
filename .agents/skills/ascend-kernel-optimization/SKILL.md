---
name: ascend-kernel-optimization
description: 在已验证的昇腾后端优化现有算子的切分、访存与执行。
---

<!-- BEGIN LOCAL CONTRACT -->
# ascend-kernel-optimization

## 职责边界

先确认实际执行后端。首次从 CUDA 或 Triton 移植时先进入 port-kernel-to-ascend。

## 输入条件

需要真实 shape/dtype/layout、独立 reference、目标 910C/CANN/toolkit 版本和 [能力矩阵](../../../docs/backends.md#ascend-910c)。逐项探测 Ascend C、Triton-Ascend、TileLang-Ascend、PyPTO。未安装或未知能力标 blocked，不自动下载插件。

## 执行步骤

用实际热点形状约束候选范围，先验证数值，再比较设备时间。
<!-- END LOCAL CONTRACT -->

1. 从真实模型提取 forward/backward shape、stride、mask、累加 dtype 和尾块，建立非优化 reference。
2. 先验证 CPU/既有设备 baseline，再选择目标环境已支持的后端；记录编译器、生成代码和实际执行路径。
3. 用目标版本支持的 msprof/msopprof/event 计时，区分编译、launch、Device 执行和 Host 同步，缓存策略匹配生产路径。
4. 用真实内存流量和 FLOPs 做 roofline；理论峰值必须属于精确芯片/dtype，不能套用 910B/950。
5. 小步调整 tiling、片上缓冲、矩阵/向量协作或融合，每步验证 forward、dgrad/wgrad、边界和 stride。
6. 通过 `optimize-kernel-end-to-end` 验证 layer/model/update/service；局部收益不等于端到端收益。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

覆盖零/尾块、非连续、极端数值、对齐与 autograd。使用独立高精度或目标契约 reference。设备验证未执行时标 not_run，静态 Skill 检查不证明 NPU 编译或性能。

## 交付内容

交付能力探针、固定源码版本、编译/执行日志、数值、真实 shape 原始计时、生成产物和端到端 A/B。保留不支持与 fallback。
<!-- END ACCEPTANCE -->
