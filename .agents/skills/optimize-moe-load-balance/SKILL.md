---
name: optimize-moe-load-balance
description: Measure and reduce MoE expert and rank token skew using p95, max/mean, CV, placement, and topology evidence. Use for hot experts or EP stragglers; not for changing router semantics as a silent performance optimization.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：分析 MoE hot expert 和 EP rank 偏斜；不把路由算法变化伪装为无语义影响的系统优化。
- **输入与前置条件**：post-routing 逐 expert token、owning rank/node、router 契约和慢 rank；跨节点流量需 source rank。
- **工作流程**：计算 p95/max/mean/CV，关联通信和 GEMM，优先放置/拓扑/dispatcher，再验证守恒和完整 update。
- **验证**：合成热点/零负载/重复 expert；真实 T02 验证 token/weight/grad、backward 和 A/B。
- **交付证据**：原始分布、映射、偏斜指标、慢 rank、流量或 unknown、语义与端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize MoE load balance

## 输入与前置条件

需要 post-routing/pre-capacity-drop 的逐 expert token 数、expert→rank/node 映射、router top-k/capacity、完整 update 和慢 rank。跨节点流量还需 source-rank 记录，不能由 owning rank 推测。

## 工作流程

1. 固定路由、辅助损失和训练语义，核对 token/weight/grad 守恒。
2. 用 `python3 -m autoresearch.performance moe-load records.json` 计算 expert/rank p95、max/mean、CV 和热点；全零负载的比值输出 null。
3. 关联慢 rank、dispatch/combine、Grouped GEMM shape 和拓扑，区分 router 不均衡、专家放置与通信等待。
4. 优先评估不改变算法的放置、拓扑映射、dispatcher、chunk 和 overlap。修改 load-balance loss、top-k、capacity 或 routing policy 是算法候选，需独立质量契约。
5. 验证 forward/backward、路由权重、combine 顺序、梯度和完整 update，不只比较专家平均负载。

## 验证

合成用例覆盖热点、rank 偏斜、全零与重复 expert。真实 T02 需 token/weight/grad 守恒、慢 rank 和完整 A/B；未执行时标 not_run。

## 交付证据

交付原始分布、expert/rank/node 映射、p95/max/mean/CV、慢 rank、跨节点流量或 unknown、语义验证和完整 update 结果。
