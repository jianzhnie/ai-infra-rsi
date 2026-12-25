---
name: moe-ep-communication
description: 分析专家并行中的派发、交换、合并与分组成本。
---

<!-- BEGIN LOCAL CONTRACT -->
# moe-ep-communication

## 职责边界

聚焦 dispatcher 和通信路径。专家热点归 optimize-moe-load-balance，端到端联动归 optimize-moe-system。

## 输入条件

路由索引、专家所有权、发送和接收分片、节点映射以及 dispatch/compute/combine 时间线。

## 执行步骤

先复原每个源 rank 到目标 rank 的 token 矩阵，区分本地、机内和跨节点流量。
<!-- END LOCAL CONTRACT -->

1. 核对 top-k 展开、重复槽、零长度分片和逆置换。先验收路由守恒，再比较通信路径。
2. 把计数交换、重排、载荷交换、专家计算和合并分开。逐步对齐最后到达者和最后完成者，检查首次等待是否来自前序计算。
3. 按[动态路由对照](../nccl-to-hccl/references/multinode.md#动态路由与同步对照)分别检查固定和交替热点。切换 dispatcher 后重验前向、反向与完整更新。
4. 昇腾 MoE 采集按[同步长尾拆分](../ascend-profiler-analysis/SKILL.md#同步长尾拆分)复核。轮换路由须计入普通预热和 profiler 预热消耗的路由次数。核对慢步的专家接收量与同一步其他 rank 的等待。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

目标版本 dispatcher/分组约束、路由与合并数值、负载分布和完整 update。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

收发矩阵、最慢组、跨节点字节数、暴露时间与路由正确性证据。
<!-- END ACCEPTANCE -->
