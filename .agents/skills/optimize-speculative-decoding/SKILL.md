---
name: optimize-speculative-decoding
description: Optimize speculative decoding using draft acceptance, target/draft/verification costs, output equivalence, and SLO goodput. Use for decode bottlenecks; not for claiming speedup from acceptance rate alone.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按接受率、target/draft/verification 全成本和输出证据优化 speculative decoding；不凭接受率宣称加速。
- **输入与前置条件**：target/draft/tokenizer/采样固定，baseline/spec 全耗时、draft/accepted/target calls 和输出完整。
- **工作流程**：固定契约→全成本与接受率→输出门禁→draft/验证候选→ITL/长尾→完整 goodput A/B。
- **验证**：合成覆盖零接受、退化、mismatch/unknown；真实框架按版本验证输出和性能。
- **交付证据**：模型采样版本、接受率、成本、原始延迟、输出证据、Serving 曲线和未验证项。
<!-- END LOCAL CONTRACT -->

# Optimize speculative decoding

## 输入与前置条件

需要固定 target/draft 模型、tokenizer、采样与输出契约、workload、baseline/speculative 全耗时、drafted/accepted tokens、target forward calls 和输出证据。先确认 decode 是关键路径。

## 工作流程

1. 固定 target/draft 权重、tokenizer/chat template、温度/top-k/top-p、输入输出分布和设备预算。
2. speculative 计时必须包含 draft、target verification、调度、传输和回退开销；与 baseline 使用同一边界。
3. 用 `python3 -m autoresearch.performance speculative-decoding speculative.json` 计算 draft acceptance、每 target 调用接受 token 和端到端 speedup；接受率为零合法，accepted 不得超过 drafted。
4. 输出 false 或 speculative 不慢于 baseline 为 rejected，输出未知为 inconclusive；高接受率不能抵消总成本或输出差异。
5. 按证据调整 draft 长度、draft 模型、验证 batch 或调度，检查 ITL 多 token 提交边界和长尾。
6. 验证输出分布/质量、cache 隔离和完整 Serving SLO goodput，不只比较单请求 decode。

## 验证

合成覆盖零接受、成本退化、输出不一致和未知。真实框架支持按安装版本探测，未运行时不宣称输出一致或加速。

## 交付证据

交付模型/采样版本、接受率、target/draft 成本、原始延迟、输出证据、完整 Serving 曲线和未验证项。
