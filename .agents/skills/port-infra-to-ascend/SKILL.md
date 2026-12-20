---
name: port-infra-to-ascend
description: Migrate a GPU algorithm, framework or distributed runtime to Ascend A3/A5. Route CUDA dependencies to reference, backend, kernel and communication checks before accepting performance claims.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：跨层迁移或 A5 到 A3 的重新适配。单算子直接用 port-kernel-to-ascend。
- **输入与前置条件**：目标仓库指令、上游 revision 与许可、目标设备、工作负载、验收预算和允许操作。
- **工作流程**：审计依赖与环境，冻结语义，按路径移植，逐层验收，再依据 trace 做 A/B。
- **验证**：分别检查能力、数值、训练、分布式、性能、长稳和恢复。未执行标 not_run。
- **交付证据**：依赖表、能力矩阵、分层证据、残余风险和回退条件。
- **组合依赖**：`define-accelerator-reference`, `port-framework-to-ascend`, `port-kernel-to-ascend`, `port-communication-to-ascend`, `ascend-profiler-analysis`, `compare-performance-runs`
<!-- END LOCAL CONTRACT -->

# GPU Infra 迁移到 Ascend

## 输入与前置条件

先读目标项目指令，固定源码 URL、commit、许可和本地补丁。记录训练或推理、真实 shape 分布、目标指标、正确性预算、设备时限与回滚点。只在已授权的目标项目执行构建和设备实验。缺设备仍可做审计和 CPU 参考。

## 专项工具

从[17 个专项入口](references/acceptance.md)选取所需检查。先冻结 revision 和必测清单，再按各目录模板执行。汇总入口为 [migration-report](../migration-report/SKILL.md)。

## 工作流程

1. 从训练或服务入口追到构建、注册、运行和反向。用 `rg -n 'torch\.cuda|\.cuda\(|CUDAExtension|CUDA_HOME|nvcc|sm_[0-9]+|cublas|cudnn|cutlass|__shfl|__syncthreads|cp\.async|inline_asm|num_warps|nccl|nvshmem|ibgda' .` 初筛，再查动态导入、间接依赖、生成代码和硬编码设备。逐处记录文件行号、调用方、依赖语义、复用/替换/重写/阻塞及验证用例。
2. 对照[设备矩阵](../../../docs/backends.md#ascend-910c)和 [TorchNPU 配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)。记录 OS、芯片与 die、互联、驱动、固件、CANN、算子包、PyTorch、torch_npu、编译器和插件版本。按芯片 × dtype × shape × 模式记录声明、编译、运行三个证据。核对实际 worker 绑定，不能以包可导入推断算子可用。
3. 用 [define-accelerator-reference](../define-accelerator-reference/SKILL.md) 冻结语义。框架走 [port-framework-to-ascend](../port-framework-to-ascend/SKILL.md)，CUDA/Triton 走 [port-kernel-to-ascend](../port-kernel-to-ascend/SKILL.md)，NCCL/NVSHMEM 走 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。只加载命中路径，混合项目先拆开验证，再合并。
4. 从标准 PyTorch NPU/HCCL 基线开始。已验证的 CANN 算子满足目标即可停止。若仍有瓶颈，用 [ascend-profiler-analysis](../ascend-profiler-analysis/SKILL.md) 区分计算、访存、Host 下发、通信等待和负载拖尾。每轮只改变一个因素，用 [compare-performance-runs](../compare-performance-runs/SKILL.md) 决定保留或回退。

## 验证

按编译加载 → 单算子前后向 → 层组合 → 多 rank → 模型完整 update 或服务请求 → 收敛或质量 → 长稳与恢复分层记录。出现首个偏差时保存最小失败输入，回到该层修复。仅推理通过时保留训练缺口。A5 的 UBMEM、通道、数据格式及峰值都需在 A3 独立核验。

## 交付证据

按[迁移验收表](references/acceptance.md)输出逐项结果、命令、原始产物位置和回退点。缺证据的能力保持 unknown，未执行测试标 not_run。只声明实测范围。
