---
name: optimize-graph-execution
description: Optimize CUDA Graph, ACLGraph, or compiler replay using capture, fallback, output, memory, and shape evidence. Use for Host/dispatch bottlenecks; not for assuming graph support, ignoring capture costs, or claiming end-to-end speedup from replay alone.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：评估 CUDA Graph/ACLGraph/编译 replay；不忽略 capture/fallback/显存，不从局部 replay 外推端到端。
- **输入与前置条件**：实际后端版本、shape、eager/replay/capture、双方内存、fallback 和输出证据完整。
- **工作流程**：能力探针→生命周期/动态 shape→局部对比→数值/多 rank/恢复→完整 update/RL/Serving A/B。
- **验证**：区分固定形状与动态输入。核对图内通信、逐步输出、捕获耗时、显存及回退，另跑非采集基准。
- **交付证据**：逐 shape 时间、输出、显存、fallback、动态 shape/恢复和端到端结果。
<!-- END LOCAL CONTRACT -->

# Optimize graph execution

## 输入与前置条件

需要实际后端/版本、shape/dtype、动态 shape 分布、eager/replay/capture 时间、双方峰值内存、fallback 次数和输出证据。先确认 Host dispatch 位于关键路径，并按目标环境探测 graph 能力。

## 工作流程

1. 固定输入、权重、采样和输出契约，区分 eager warmup、capture 与稳态 replay。
2. 核对指针/缓冲区生命周期、stream 顺序、动态 shape、RNG 和 fallback；CUDA Graph 与 ACLGraph 不互相继承。
3. 用 `python3 -m autoresearch.performance graph-execution graph.json` 比较 replay speedup、capture、显存增量和 fallback；输出 false 或 replay 不慢于 eager 为 rejected，null 为 inconclusive。
4. capture 成本不摊入稳态 speedup，另按生产 capture 频率评估 amortization；shape 局部 accepted 不等于端到端接受。
5. 验证动态 shape、cache 隔离、多 rank collective 顺序、checkpoint/resume 和长时间稳定性。
6. 回到完整 update、RL iteration 或 matched Serving goodput A/B，记录内存和回退退化。

## 验证

合成记录覆盖不一致、未知输出、fallback、capture 和显存。固定路由 MoE 已在特定版本实测，其他图、动态形状和未覆盖设备仍需单独验证。

## 交付证据

交付逐 shape eager/replay/capture、输出、显存、fallback、动态 shape/恢复测试和端到端结果。

## HCCL 固定路由回放

[双节点 16 rank 用例](../nccl-to-hccl/references/multinode.md#复测热点专家)适合验证图内两次变长通信的顺序和缓冲区复用。设置 `moe.execution` 为 `graph`。捕获前在独立流上预热张量输入和通信器，保留源、权重、收发区及图输出的生命周期。每步给静态设备张量写入新标记，再回放并读取结果。直接捕获 Python 标量会固定输入，连续重复首步可能被误判为正确。

- 固定矩阵下，每一步与独立 CPU 参考逐元素比较，覆盖标记回绕。输出区会被下次回放覆盖，在校验前不提交下一步。
- 主机端 c10d 事件可能消失，仍需从设备时间线确认两次 AllToAllV 和中间的 MatMul。保留单次捕获成本、各 rank 显存峰值和失败日志。该探针捕获失败即退出，未实现静默回退。
- 重建完整进程组做 eager 对照。局部间隙消失后仍需检查首次分发和末次同步。固定形状结论不能覆盖动态路由、反向或模型服务。

### 跨布局回放的计数器

两套布局轮流选中时，每张图每两步执行一次。按每张图的实际步距更新标记，首次选中、窗口重建和持续阶段切换时检查种子，覆盖 257 回绕前后。遇到不规则选择不能沿用固定步距，需核对实际标记与独立 CPU 参考。保留每张图对应的输入、输出和收发缓冲，避免下一次回放覆盖未检查的数据。

把 fill_ 移入图可以缩短常见下发间隔，但[动态路由消融](../../../docs/hccl-dynamic-routing.md#性能与代价)中单改计数器的 P50 降低约 12%，P99 却升高约 18%。组合方案同时改变步前对齐与同步范围，不能把全部改善归给图内计数器。
