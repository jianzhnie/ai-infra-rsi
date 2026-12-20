---
name: nccl-to-hccl
description: NCCL 到 HCCL。生成变长通信接收矩阵、元素计数和组内位移。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：生成变长通信接收矩阵、元素计数和组内位移。
- **输入与前置条件**：目标 revision 与send、hidden。
- **工作流程**：按模板准备输入，运行 nccl-to-hccl，复查组序和收发矩阵。
- **验证**：按行 split 的接口不能再乘隐藏维度。空 rank 仍参与同序通信。
- **交付证据**：recv、recv_elements、offsets，位移以元素为单位。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# NCCL 到 HCCL

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration nccl-to-hccl case.json > nccl-to-hccl.json`。路径按当前工作目录解析。
3. 输入按组内源 rank 行、目的 rank 列给出 token 数。先交换计数，再构造相同 dtype 的扁平载荷。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。
