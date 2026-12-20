---
name: nccl-to-hccl
description: NCCL 到 HCCL。规划变长通信并实测单机、跨节点 AllToAll，验证固定或双热点交替路由 MoE 前向性能、数值与长稳。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：规划变长收发，验证单机或跨节点 HCCL 往返，按需测量固定或双热点交替路由 MoE 前向与长稳。
- **输入与前置条件**：revision、send、hidden，默认离线 plan。实测指定 hccl、节点数 nodes、授权设备和各节点等量的 torchrun 进程。moe 可选。
- **工作流程**：核对 rank 映射和通信矩阵，验证 int32 载荷和回传，再按配置执行 FP32 前向及持续校验。
- **验证**：扁平元素 split 和按行 split 分开。空 rank 用通信专项验证。实测保留每个启动器退出码、每步最慢 rank 和长稳心跳。
- **交付证据**：收发计划、跨节点行数、observed_recv 与各 rank 往返结果。按需附 eager 或 graph 的原始样本、捕获成本、内存峰值、长稳时长和首错。
<!-- END LOCAL CONTRACT -->

# NCCL 到 HCCL

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration nccl-to-hccl case.json > nccl-to-hccl.json`。路径按当前工作目录解析。
3. 按组内源 rank 行、目的 rank 列填写 token 数。核对计划后，在已授权的空闲设备上使用[实测配置](templates/hccl.json)。运行 `torchrun --standalone --nproc-per-node=2 -m autoresearch.ascend_migration nccl-to-hccl hccl.json > pair.json`，进程数应等于矩阵行数。仅 rank 0 打印汇总 JSON，另存启动器退出码和 stderr。
4. 跨节点时按[多机指南](references/multinode.md)检查映射。先跑[含空 rank 的通信](templates/empty-rank.json)，再用[固定路由 MoE](templates/multinode.json)验证端到端前向和长稳。每个节点使用同一份输入，分别保存日志与退出码。
5. 用[双节点 16 rank 配置](templates/hotspot16.json)复测热点路由。先[定位慢步](../ascend-profiler-analysis/SKILL.md#固定路由慢步)，再独立做 eager 与 graph 对照和持续验证。用[动态路由对照](references/multinode.md#动态路由与同步对照)验证跨步切换和同步策略。
6. 用[验收单](templates/acceptance.md)记录结果。专项退出 0 表示完成，1 表示输入错误或检查失败，2 表示缺测。torchrun 可能重映射退出码，须同时复核全局结果和所有启动器。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。
