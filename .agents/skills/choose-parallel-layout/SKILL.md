---
name: choose-parallel-layout
description: 按批量、框架约束、节点拓扑和显存预算生成分布式训练布局。
---

<!-- BEGIN LOCAL CONTRACT -->
# choose-parallel-layout

## 职责边界

只筛选布局并核对配置与组成员。静态估算不能证明不会 OOM，实际吞吐需完整更新对照。

## 输入条件

设备总数、每节点 rank、全局 batch、序列长度分布、注意力头数、KV 头数与专家数、目标框架版本和显存上限。

## 执行步骤

先用 parallel-search 枚举算术可行解，再用 parallel-plan 生成配置和每个轴的组成员。
<!-- END LOCAL CONTRACT -->

1. 核对 world = TP × PP × CP × DP 和 GBS = DP × MBS × 每次更新微批数。专家组复用同一组 rank，不再乘入 world。
2. 按真实 rank 到节点的映射统计跨节点组，分开估计持久状态、激活、临时缓冲和余量。EP=1 时不构造专家组，也不预扣 EDP 分片节省。保留第一个冲突和一份被拒样例。显存估算必须为有限值。遇到溢出时先核对参数量与字节、GiB 单位，不能把输入错误计为容量不足。
3. 依照[规划与框架核验](references/search.md)用 hp-parser 解析目标 YAML。已有基线也要复核新布局的组成员和数据所有权。保留基线与候选的配置差异，缺实际组记录时标记未验证。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

核对所有轴的成员与顺序、全局 batch 和数据所有权。按最坏 rank 实测显存，比较同负载完整更新。解析通过但缺运行时证据时只报告静态结论。

## 交付内容

布局、模型约束、每轴成员、显存分项、淘汰理由和待实测清单。
<!-- END ACCEPTANCE -->
