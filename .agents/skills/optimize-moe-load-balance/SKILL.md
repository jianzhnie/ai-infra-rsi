---
name: optimize-moe-load-balance
description: 量化专家、rank 和节点间的路由热点与负载偏斜。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-moe-load-balance

## 职责边界

分开报告 token 分布与耗时。只看到热点不能断定链路受限，通信归 moe-ep-communication。

## 输入条件

需要 post-routing/pre-capacity-drop 的逐 expert token 数、expert→rank/node 映射、router top-k/capacity、完整 update 和慢 rank。跨节点流量还需 source-rank 记录，不能由 owning rank 推测。

## 执行步骤

计算 p95/max/mean/CV，关联通信和 GEMM，优先放置/拓扑/dispatcher，再验证守恒和完整 update。
<!-- END LOCAL CONTRACT -->

1. 固定路由、辅助损失和训练语义，核对 token/weight/grad 守恒。
2. 用 `python3 -m autoresearch.performance moe-load records.json` 计算 expert/rank p95、max/mean、CV 和热点；全零负载的比值输出 null。
3. 关联慢 rank、dispatch/combine、Grouped GEMM shape 和拓扑，区分 router 不均衡、专家放置与通信等待。
4. 优先评估不改变算法的放置、拓扑映射、dispatcher、chunk 和 overlap。修改 load-balance loss、top-k、capacity 或 routing policy 是算法候选，需独立质量契约。
5. 验证 forward/backward、路由权重、combine 顺序、梯度和完整 update，不只比较专家平均负载。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成用例覆盖热点、rank 偏斜、全零与重复 expert。真实需 token/weight/grad 守恒、慢 rank 和完整 A/B。未执行时标 not_run。

## 交付内容

交付原始分布、expert/rank/node 映射、p95/max/mean/CV、慢 rank、跨节点流量或 unknown、语义验证和完整 update 结果。
<!-- END ACCEPTANCE -->
