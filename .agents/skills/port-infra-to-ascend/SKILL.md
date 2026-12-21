---
name: port-infra-to-ascend
description: 统筹 GPU 工程向昇腾迁移的依赖、环境、语义和验收。
---

<!-- BEGIN LOCAL CONTRACT -->
# port-infra-to-ascend

## 职责边界

按依赖选择框架、通信或算子专项。仅需汇总已有证据时直接使用 migration-report。

按需组合 [`define-accelerator-reference`](../define-accelerator-reference/SKILL.md)、[`port-framework-to-ascend`](../port-framework-to-ascend/SKILL.md)、[`port-kernel-to-ascend`](../port-kernel-to-ascend/SKILL.md)、[`port-communication-to-ascend`](../port-communication-to-ascend/SKILL.md)、[`ascend-profiler-analysis`](../ascend-profiler-analysis/SKILL.md)、[`compare-performance-runs`](../compare-performance-runs/SKILL.md)。

## 输入条件

先读目标项目指令，固定源码 URL、commit、许可和本地补丁。记录训练或推理、真实 shape 分布、目标指标、正确性预算、设备时限与回滚点。只在已授权的目标项目执行构建和设备实验。缺设备仍可做审计和 CPU 参考。

## 执行步骤

审计依赖与环境，冻结语义，按路径移植，逐层验收，再依据 trace 做 A/B。
<!-- END LOCAL CONTRACT -->

### 专项工具

从[17 个迁移子命令](references/acceptance.md)选取所需检查。先冻结 revision 和必测清单，再按各目录模板执行。汇总入口为 [migration-report](../migration-report/SKILL.md)。

1. 从训练或服务入口追到构建、注册、运行和反向。用 `rg -n 'torch\.cuda|\.cuda\(|CUDAExtension|CUDA_HOME|nvcc|sm_[0-9]+|cublas|cudnn|cutlass|__shfl|__syncthreads|cp\.async|inline_asm|num_warps|nccl|nvshmem|ibgda' .` 初筛，再查动态导入、间接依赖、生成代码和硬编码设备。逐处记录文件行号、调用方、依赖语义、复用/替换/重写/阻塞及验证用例。
2. 对照[设备矩阵](../../../docs/backends.md#ascend-910c)和 [TorchNPU 配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)。记录 OS、芯片与 die、互联、驱动、固件、CANN、算子包、PyTorch、torch_npu、编译器和插件版本。按芯片 × dtype × shape × 模式记录声明、编译、运行三个证据。核对实际 worker 绑定，不能以包可导入推断算子可用。
3. 用 [define-accelerator-reference](../define-accelerator-reference/SKILL.md) 冻结语义。框架走 [port-framework-to-ascend](../port-framework-to-ascend/SKILL.md)，CUDA/Triton 走 [port-kernel-to-ascend](../port-kernel-to-ascend/SKILL.md)，NCCL/NVSHMEM 走 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。只加载命中路径，混合项目先拆开验证，再合并。
4. 从标准 PyTorch NPU/HCCL 基线开始。已验证的 CANN 算子满足目标即可停止。若仍有瓶颈，用 [ascend-profiler-analysis](../ascend-profiler-analysis/SKILL.md) 区分计算、访存、Host 下发、通信等待和负载拖尾。每轮只改变一个因素，用 [compare-performance-runs](../compare-performance-runs/SKILL.md) 决定保留或回退。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

按编译加载 → 单算子前后向 → 层组合 → 多 rank → 模型完整 update 或服务请求 → 收敛或质量 → 长稳与恢复分层记录。出现首个偏差时保存最小失败输入，回到该层修复。仅推理通过时保留训练缺口。A5 的 UBMEM、通道、数据格式及峰值都需在 A3 独立核验。

## 交付内容

按[迁移验收表](references/acceptance.md)输出逐项结果、命令、原始产物位置和回退点。缺证据的能力保持 unknown，未执行测试标 not_run。只声明实测范围。
<!-- END ACCEPTANCE -->
