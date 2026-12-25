---
name: optimize-graph-execution
description: 评估 CUDA Graph、ACLGraph 或编译回放的捕获条件和摊销。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-graph-execution

## 职责边界

关注地址、形状、流和回放生命周期。编译器自身错误转 pytorch-compiler-debugging。

## 输入条件

需要实际后端/版本、shape/dtype、动态 shape 分布、eager/replay/capture 时间、双方峰值内存、fallback 次数和输出证据。先确认 Host dispatch 位于关键路径，并按目标环境探测 graph 能力。

## 执行步骤

对照捕获前、首次执行和稳态回放，分别记录成本及失败路径。
<!-- END LOCAL CONTRACT -->

1. 固定输入、权重、采样和输出契约，区分 eager warmup、capture 与稳态 replay。
2. 核对指针/缓冲区生命周期、stream 顺序、动态 shape、RNG 和 fallback；CUDA Graph 与 ACLGraph 不互相继承。
3. 用 `python3 -m autoresearch.performance graph-execution graph.json` 比较 replay speedup、capture、显存增量和 fallback；输出未验证为 inconclusive。已有输出验证时，结果不一致或 replay 耗时大于等于 eager 为 rejected。峰值用正整数字节。
4. `break_even_replays` 是抵消一次 capture 所需的最少成功回放数，按 capture 除以单次节省时间向上取整，未提速时为 null。它忽略 fallback 和重捕获，不能替代真实分布下的端到端测量。
5. 验证动态 shape、cache 隔离、多 rank collective 顺序、checkpoint/resume 和长时间稳定性。
6. 回到完整 update、RL iteration 或 matched Serving goodput A/B，记录内存和回退退化。

### HCCL 固定路由回放

[双节点 16 rank 用例](../nccl-to-hccl/references/multinode.md#复测热点专家)适合验证图内两次变长通信的顺序和缓冲区复用。设置 `moe.execution` 为 `graph`。捕获前在独立流上预热张量输入和通信器，保留源、权重、收发区及图输出的生命周期。每步给静态设备张量写入新标记，再回放并读取结果。直接捕获 Python 标量会固定输入，连续重复首步可能被误判为正确。

- 固定矩阵下，每一步与独立 CPU 参考逐元素比较，覆盖标记回绕。输出区会被下次回放覆盖，在校验前不提交下一步。
- 主机端 c10d 事件可能消失，仍需从设备时间线确认两次 AllToAllV 和中间的 MatMul。保留单次捕获成本、各 rank 显存峰值和失败日志。该探针捕获失败即退出，未实现静默回退。
- 重建完整进程组做 eager 对照。局部间隙消失后仍需检查首次分发和末次同步。固定形状结论不能覆盖动态路由、反向或模型服务。

### 跨布局回放的计数器

两套布局轮流选中时，每张图每两步执行一次。按每张图的实际步距更新标记，首次选中、窗口重建和持续阶段切换时检查种子，覆盖 257 回绕前后。遇到不规则选择不能沿用固定步距，需核对实际标记与独立 CPU 参考。保留每张图对应的输入、输出和收发缓冲，避免下一次回放覆盖未检查的数据。

把 fill_ 移入图可以缩短常见下发间隔，但[动态路由消融](../../../docs/hccl-dynamic-routing.md#性能与代价)中单改计数器的 P50 降低约 12%，P99 却升高约 18%。组合方案同时改变步前对齐与同步范围，不能把全部改善归给图内计数器。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成记录覆盖不一致、未知输出、fallback、capture 和显存。固定路由 MoE 已在特定版本实测，其他图、动态形状和未覆盖设备仍需单独验证。

## 交付内容

交付逐 shape eager/replay/capture、输出、显存、fallback、动态 shape/恢复测试和端到端结果。
<!-- END ACCEPTANCE -->
