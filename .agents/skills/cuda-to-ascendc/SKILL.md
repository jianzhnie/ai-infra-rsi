---
name: cuda-to-ascendc
description: CUDA 到 Ascend C。根据 UB 容量、对齐和多缓冲预算生成向量核 tiling 参数。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：根据 UB 容量、对齐和多缓冲预算生成向量核 tiling 参数。
- **输入与前置条件**：目标 revision 与elements、cores、ub_bytes、reserved、bytes_per_element、buffers、alignment_elements。
- **工作流程**：按模板准备输入，运行 cuda-to-ascendc，复查tiling、流水依赖。
- **验证**：不把 Warp 直接映射到 AI Core。核对首块填充、末块排空。矩阵核须另算 L1/L0。
- **交付证据**：tile、grid、used，容量不足拒绝生成。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# CUDA 到 Ascend C

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration cuda-to-ascendc case.json > cuda-to-ascendc.json`。路径按当前工作目录解析。
3. 按输入输出每元素总字节数和缓冲份数计空间，扣除临时量后向下对齐。将参数填入 Host tiling，依次实现 CopyIn、Compute 和 CopyOut。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-kernel-to-ascend](../port-kernel-to-ascend/SKILL.md)。
