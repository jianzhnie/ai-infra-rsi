---
name: kernel-microbenchmark
description: 在相同形状、缓存与同步条件下比较单算子耗时。
---

<!-- BEGIN LOCAL CONTRACT -->
# kernel-microbenchmark

## 职责边界

隔离单算子收益。涉及启动、调度或整网收益时交给 optimize-kernel-end-to-end。

## 输入条件

算子入口、形状分布、dtype、布局、设备、参考结果和缓存策略。

## 执行步骤

先核对[数值参考](../triton-kernel-writing/references/kernel-numerics.md)，再固定运算量、输入驻留与同步边界。
<!-- END LOCAL CONTRACT -->

1. 按常用形状和尾块选择样本，分离首次编译、预热与重复计时。轮换基线和候选，报告原始分布和计时单位。
2. 区分设备活动、图回放和主机端到端时间。下表的模块均需目标硬件与执行授权。入口按仓库根目录解析。

   | 场景 | 入口 | 核查项 |
   | --- | --- | --- |
   | [CUPTI 计时](../../../autoresearch/benchmarks/cupti_microbenchmark.py) | `python3 -m autoresearch.benchmarks.cupti_microbenchmark` | 核对 FlashInfer 依赖，区分设备事件与主机开销 |
   | [图回放](../../../autoresearch/benchmarks/graph_replay_benchmark.py) | `python3 -m autoresearch.benchmarks.graph_replay_benchmark` | 排除捕获时间，核对权重轮换和每次回放内的调用数 |
   | [多卡 GEMM 与 ReduceScatter](../../../autoresearch/benchmarks/multi_gpu_gemm_rs.py) | `torchrun --standalone --nproc-per-node=8 --module autoresearch.benchmarks.multi_gpu_gemm_rs` | 8 卡仅为单机示例，先核对可用设备、分片整除和通信组 |

3. 用 `--output raw.json` 保存原始记录。核对 FP32 参考、逐工作区误差和输出覆盖情况。图回放每轮多次调用共享输出，计时后只能复核最后一次的结果。CUPTI 需查实际后端和回退日志。
4. 多卡表格的 `ring_ll` 和 `ldmc` 是普通内存、对称内存的历史列名。要从通信库日志或实际 trace 确认算法。多卡测量对齐通信组和最慢 rank。报告带宽时写清字节模型，峰值上限只用于量纲检查。对照[性能诊断](../../../docs/validation.md#性能诊断)与 [FlashInfer 计时](references/flashinfer-benchmark.md)。

### 离线复算

先用[合成基线](templates/baseline.json)和[候选](templates/candidate.json)复核计时单位。用 `python3 -m autoresearch.performance gemm baseline.json --candidate candidate.json` 读取原始记录。两边须有相同设备环境、形状顺序、种子、布局、计时器和轮换策略。每轮先取最慢 rank，再计算中位数和 P99。示例中位数改善 2 倍，P99 退化。三轮记录只供核对计算。

按[绑定模板](templates/binding.json)将两个原始文件、摘要及形状 ID 交给调用方验收。需要定位模型热点时另附[GPU 事件清单](templates/trace-manifest.json)和[诊断绑定](templates/profile-binding.json)，不得把采集耗时当作无采集样本。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

先验证数值，再按同一负载对照计时。核对异步任务完成点、缓存状态与原始样本，不能直接外推到整网。

## 交付内容

形状与缓存条件、计时边界、误差、重复样本和分布统计。
<!-- END ACCEPTANCE -->
