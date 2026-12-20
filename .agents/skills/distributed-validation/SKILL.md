---
name: distributed-validation
description: 分布式守恒验证。检查收发矩阵与展开后路由槽的多重集合，定位丢失或重复。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：检查收发矩阵与展开后路由槽的多重集合，定位丢失或重复。
- **输入与前置条件**：目标 revision 与send、recv、expected、actual。
- **工作流程**：按模板准备输入，运行 distributed-validation，复查守恒、拖尾、恢复。
- **验证**：仅比总行数会漏掉错发。权重、逆序恢复和梯度需另作数值对照。
- **交付证据**：counts_match、bad_ranks，接收行按组内 rank 排列。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# 分布式守恒验证

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration distributed-validation case.json > distributed-validation.json`。路径按当前工作目录解析。
3. 用源 rank、token、slot、专家拼接唯一标识，在网络去重恢复后采集。逐目的 rank 验证接收槽。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。
