---
name: port-kernel-to-ascend
description: Port an operator to Ascend using a pinned upstream revision, capability matrix, conservative fallback, and forward/backward/distributed verification. Use for DeepEP, DeepGEMM, TileKernels, FlashMLA, or similar migrations; not for declaring 910C support from CUDA or Ascend 950 code.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按固定上游 revision 移植算子到 Ascend；不从 CUDA 或 950 实现声明 910C 支持。
- **输入与前置条件**：上游来源/许可、功能契约、独立 reference、目标框架与能力矩阵完整。
- **工作流程**：功能矩阵→原语审计→保守 fallback→forward/backward→多 rank→框架集成→端到端。
- **验证**：尾块/stride/dtype、dgrad/wgrad、HCCL 守恒和恢复；M01 未执行标 not_run。
- **交付证据**：功能矩阵、固定来源、fallback/unsupported、数值、逐 rank 与端到端证据。
<!-- END LOCAL CONTRACT -->

# Port kernel to Ascend

## 输入与前置条件

固定上游 URL/commit/license、功能契约、目标框架和精确 Ascend 环境。审查上游脚本，不执行未审计安装或远程命令。先读 [910C 能力矩阵](../../../docs/backends.md#ascend-910c)。

## 工作流程

1. 列出 shape/dtype/layout、forward/backward、autograd、collective、graph、异常和零 token 契约，建立独立 reference。
2. 检查 CUDA-only、950-only、NVSHMEM 或其他不支持原语；未知能力标 blocked，优先语义等价的保守 fallback，再优化。
3. 选择目标版本验证过的 Ascend C/Triton-Ascend/TileLang/PyPTO 路径，记录本地适配和来源，不复制已迁移插件的旧路径。
4. 先编译执行 forward，再验证 dgrad/wgrad、梯度累积、尾块/stride/dtype；训练支持不能由推理 forward 推断。
5. 多 rank 算子验证 token/weight/grad 守恒、collective 顺序、HCCL fallback 和跨节点行为。
6. 集成框架后执行 micro→layer→model/update/service A/B，并验证 checkpoint/resume。

## CUDA 与 Triton 的实现选择

先读[分块与流水检查表](references/ascend-tiling.md)，按原实现选择 Triton 或 Ascend C 分支。仅替换标准算子时直接检查语义和运行路径。

## 验证

DeepEP 重点 dispatch/combine 和容量/零 token；DeepGEMM 重点 BF16 GEMM/Grouped GEMM 与 dgrad/wgrad；FlashMLA 训练需无 cache 适用路径和 backward；DeepSelect 离散索引不默认可微。

## 交付证据

交付功能矩阵、固定来源、fallback/unsupported、reference、编译与数值、逐 rank 守恒和端到端结果。M01 未执行时明确标 not_run。
