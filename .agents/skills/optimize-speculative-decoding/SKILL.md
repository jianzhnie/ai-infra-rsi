---
name: optimize-speculative-decoding
description: 核算草稿生成、目标验证、拒绝和回滚后的净解码收益。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-speculative-decoding

## 职责边界

保持采样分布与输出质量。高接受率本身不能证明低延迟或高吞吐。

## 输入条件

需要固定 target/draft 模型、tokenizer、采样与输出契约、workload、baseline/speculative 全耗时、drafted/accepted tokens、target forward calls 和输出证据。先确认 decode 是关键路径。

## 执行步骤

将草稿生成和被拒 token 的代价分摊到实际交付的 token。
<!-- END LOCAL CONTRACT -->

1. 固定 target/draft 权重、tokenizer/chat template、温度/top-k/top-p、输入输出分布和设备预算。
2. speculative 计时必须包含 draft、target verification、调度、传输和回退开销；与 baseline 使用同一边界。
3. 用 `python3 -m autoresearch.performance speculative-decoding speculative.json` 计算 draft acceptance、每 target 调用接受 token 和端到端 speedup；接受率为零合法，accepted 不得超过 drafted。
4. 输出未知为 inconclusive。已有输出验证时，结果不一致或 speculative 耗时大于等于 baseline 均为 rejected。高接受率不能抵消总成本或输出差异。
5. 按证据调整 draft 长度、draft 模型、验证 batch 或调度，检查 ITL 多 token 提交边界和长尾。
6. 验证输出分布/质量、cache 隔离和完整 Serving SLO goodput，不只比较单请求 decode。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

合成覆盖零接受、成本退化、输出不一致和未知。真实框架支持按安装版本探测，未运行时不宣称输出一致或加速。

## 交付内容

交付模型/采样版本、接受率、target/draft 成本、原始延迟、输出证据、完整 Serving 曲线和未验证项。
<!-- END ACCEPTANCE -->
