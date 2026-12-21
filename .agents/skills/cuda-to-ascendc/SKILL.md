---
name: cuda-to-ascendc
description: 按 UB、对齐和缓冲预算规划 CUDA 向量算子到 Ascend C 的切分。
---

<!-- BEGIN LOCAL CONTRACT -->
# cuda-to-ascendc

## 职责边界

输出可审查的切分计划。完整内核实现、编译与设备验收归 port-kernel-to-ascend。

## 输入条件

目标 revision 和 elements、cores、ub_bytes、reserved、bytes_per_element、buffers、alignment_elements。

## 执行步骤

计算每个缓冲区的实际字节数，为临时空间和尾块留出余量。
<!-- END LOCAL CONTRACT -->

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration cuda-to-ascendc case.json > cuda-to-ascendc.json`。路径按当前工作目录解析。
3. 按输入输出每元素总字节数和缓冲份数计空间，扣除临时量后向下对齐。将参数填入 Host tiling，依次实现 CopyIn、Compute 和 CopyOut。
4. 用[验收单](templates/acceptance.md)记录结果。

关联流程见 [port-kernel-to-ascend](../port-kernel-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

不把 Warp 直接映射到 AI Core。核对首块填充、末块排空。矩阵核须另算 L1/L0。

## 交付内容

tile、grid、used，容量不足拒绝生成。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
