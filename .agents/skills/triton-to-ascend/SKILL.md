---
name: triton-to-ascend
description: 为独立 Triton program 规划昇腾分核、循环步长和尾块有效元素。
---

<!-- BEGIN LOCAL CONTRACT -->
# triton-to-ascend

## 职责边界

只做分块算术检查。跨 program 依赖、编译和设备正确性由 port-kernel-to-ascend 核验。

## 输入条件

目标 revision、总元素数 elements、每块元素数 tile 和可用核数 cores。

## 执行步骤

按逻辑 program 总数推导分配，再核对每个尾块的有效范围。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration triton-to-ascend case.json > triton-to-ascend.json`。路径按当前工作目录解析。
3. 将逻辑 tile 按 pid 加 grid 步长迭代，核对 tl.load 和 tl.store 掩码。按 Vector 或含 dot 的 AI Core 数选 grid。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-kernel-to-ascend](../port-kernel-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

跨 program 自旋时不能直接折叠。检查内联 PTX、原子语义和编译器实际 Block Dim。

## 交付内容

tile、tiles、grid、last，空任务跳过 launch。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
