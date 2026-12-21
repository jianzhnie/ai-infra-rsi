---
name: distributed-validation
description: 核对分布式收发计数和展开后的路由槽，定位丢失与重复。
---

<!-- BEGIN LOCAL CONTRACT -->
# distributed-validation

## 职责边界

验证路由及通信守恒。链路实测用 nccl-to-hccl，等待归因用 profile-collective-communication。

## 输入条件

revision、send、recv、expected、actual。跨节点输入使用全局 rank 顺序，保存设备映射。

## 执行步骤

分别验证收发计数、路由槽守恒。实测长稳另用 nccl-to-hccl 核对所有 rank 的时长、错误和显存。
<!-- END LOCAL CONTRACT -->

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration distributed-validation case.json > distributed-validation.json`。路径按当前工作目录解析。
3. 用全局源 rank、token、slot、专家拼接唯一标识，在网络去重恢复后采集。逐目的 rank 验证接收槽。需要在线通信和长稳证据时另跑[多机 HCCL 实测](../nccl-to-hccl/references/multinode.md)。
4. 用[验收单](templates/acceptance.md)记录结果。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

仅比总行数会漏掉错发。权重、逆序恢复和梯度需另作数值对照。

## 交付内容

counts_match、bad_ranks、count_mismatches 和 slot_mismatches，分别定位错发和槽位丢失或重复。
<!-- END ACCEPTANCE -->
