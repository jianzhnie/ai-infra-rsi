---
name: distributed-validation
description: 分布式守恒验证。检查收发矩阵与展开后路由槽的多重集合，定位丢失或重复。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：检查收发矩阵与展开后路由槽的多重集合，定位丢失或重复。
- **输入与前置条件**：revision、send、recv、expected、actual。跨节点输入使用全局 rank 顺序，保存设备映射。
- **工作流程**：分别验证收发计数、路由槽守恒。实测长稳另用 nccl-to-hccl 核对所有 rank 的时长、错误和显存。
- **验证**：仅比总行数会漏掉错发。权重、逆序恢复和梯度需另作数值对照。
- **交付证据**：counts_match、bad_ranks、count_mismatches 和 slot_mismatches，分别定位错发和槽位丢失或重复。
<!-- END LOCAL CONTRACT -->

# 分布式守恒验证

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration distributed-validation case.json > distributed-validation.json`。路径按当前工作目录解析。
3. 用全局源 rank、token、slot、专家拼接唯一标识，在网络去重恢复后采集。逐目的 rank 验证接收槽。需要在线通信和长稳证据时另跑[多机 HCCL 实测](../nccl-to-hccl/references/multinode.md)。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。
