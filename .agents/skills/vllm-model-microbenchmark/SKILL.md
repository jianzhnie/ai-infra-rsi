---
name: vllm-model-microbenchmark
description: 用代表性形状隔离 vLLM 模型执行和分层耗时。
---

<!-- BEGIN LOCAL CONTRACT -->
# vllm-model-microbenchmark

## 职责边界

只解释模型执行路径。在线请求的排队、调度和 SLO 测量走 benchmark-serving。

## 输入条件

模型与权重版本、批次中各请求的查询长度和上下文长度、缓存状态、并行参数和图模式。

## 执行步骤

先核对目标 vLLM 版本的 vllm bench forward --help，确认支持的 case 语法和多卡入口。
<!-- END LOCAL CONTRACT -->

1. 分别构造 decode、prefill、分块预填充、前缀命中或推测验证样本。记录每种形状的频率，避免以单个合成批次代表线上流量。
2. 使用相同运行时、图模式、权重和缓存条件，预热后分窗口记录各 rank 时长。拆开首次捕获与稳态。
3. 如需解释差异，按相同步骤另采 kernel 分解并检查最慢 rank。正式计时用无 profiler 的独立运行，参阅[性能诊断](../../../docs/validation.md#性能诊断)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

核对版本支持、真实 forward 路径和分布式计时边界，分别报告样本波动与数值覆盖，不代替 serving 测量。

## 交付内容

逐 case 延迟、设备布局、内核分解和未覆盖的线上成本。
<!-- END ACCEPTANCE -->
