---
name: validate-train-infer-consistency
description: 在同一输入下定位训练与推理路径的首个数值分歧。
---

<!-- BEGIN LOCAL CONTRACT -->
# validate-train-infer-consistency

## 职责边界

先对齐 tokenizer、位置、掩码和权重版本。服务自身的预填充与解码比较用 sglang-kl-consistency-test。

## 输入条件

需要固定 prompts、模型/权重/tokenizer revisions、采样与 mask、trainer/rollout logprob、token 对齐、policy version 和同步完成点。数值阈值按模型、dtype 和任务预先确定，不能套用统一 1e-3。

## 执行步骤

teacher-forced 对照，检查对齐、logprob/KL 尾部、同步版本与 stale 样本，再验证恢复。
<!-- END LOCAL CONTRACT -->

1. 固定初始权重和输入，核对 tokenization/chat template、BOS/EOS、截断、loss mask、position 和样本顺序。
2. 在同一权重版本比较 trainer 与 rollout 逐 token logprob；区分 prefill/decode 路径一致性和训练/推理引擎一致性。
3. 检查 KL、logprob 差异分布和尾部，结合采样温度、top-k/top-p、种子及 speculative 边界解释；采样随机性不能替代 teacher-forced 对照。
4. 验证权重同步前后版本、完成点和失败策略；异步场景记录 policy lag、stale 样本及允许上限。
5. 检查 reward/advantage 使用的是约定 policy 和样本，保存失败请求及原始 token 证据。
6. SGLang 专用 prefill/decode 问题可组合 `sglang-kl-consistency-test`，不能用单一后端结果证明所有框架一致。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

先运行小模型/固定输入 teacher-forced 对照，再覆盖权重同步和新进程恢复。无真实模型时只验证记录结构并标 not_run，不用 mock 数值宣称一致。

## 交付内容

交付 token 对齐样本、逐 token logprob/KL 原始值、阈值依据、权重版本链、采样配置、失败记录及恢复验证。性能收益必须在一致性通过后比较。
<!-- END ACCEPTANCE -->
