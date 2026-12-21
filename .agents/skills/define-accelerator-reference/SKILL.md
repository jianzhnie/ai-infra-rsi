---
name: define-accelerator-reference
description: 提取算法语义、构造独立数值参考，校验算子输出和反向梯度。
---

<!-- BEGIN LOCAL CONTRACT -->
# define-accelerator-reference

## 职责边界

提取 Python 函数语义、生成独立参考或校验前向输出与命名梯度。静态提取无法确认运行时派发，训练更新还需验证优化器状态。

## 输入条件

仅做静态提取时提供 revision、path 和唯一的 function，交付签名、调用、返回表达式与源码摘要即可。生成参考时指定 op 及其输入。比较已有结果时提供同序 expected、actual 和预设 atol、rtol，反向按梯度名配对。

完整数值验证需固定真实输入及哈希、布局、stride、输出顺序、累加/舍入点、别名、异常和随机数策略。将算法不变量与分块、线程、缓存、重排分开。随机算子对齐实际 mask 或样本，跨设备仅设同一 seed 不保证相同序列。

## 执行步骤

拆开数学定义与调度，构造独立参考，保存固定样例，逐层比较。
<!-- END LOCAL CONTRACT -->

1. 在目标仓库用独立 CPU FP64 或 FP32 小规模公式实现参考，避免复用候选融合路径。另存 NPU 非融合基线；有原 GPU 离线数据时分别对照参考，缺失时不宣称 GPU 一致性。
2. RMSNorm 沿约定维度以 FP32 计算 x / sqrt(mean(x²) + eps)，按契约乘权重并转回。测全零、极小值、极大值和长归约。RoPE 固定位置偏移、旋转维度和成对布局。Top-K 明确并列规则、屏蔽 ID 和分数归一化。
3. Attention 以显式 QKᵀ、缩放、mask、稳定 softmax、PV 做小尺寸对照。固定 causal 对齐、GQA 头映射、变长边界及全遮蔽行策略。用 logits [0,0]、V [2,8] 验证只允许首位得 2、全允许得 5。逐接口核对布尔极性，不能对加性 mask 机械取反。
4. 分块 softmax 保持每行最大值 m、分母 l、未归一化分子 u。对有效块 S，令 m' = max(m,max S)，a = exp(m−m')，p = exp(S−m')，更新 l' = a·l + sum(p)、u' = a·u + pV，最终 u/l。初值为负无穷、0、0，跳过全遮蔽块，空行按契约处理。

### 数值基准工具

按缺失证据选择子命令。已有独立基准时可直接校验输出或梯度。按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)准备配置，在仓库根目录执行 `python3 -m autoresearch.ascend_migration <子命令> case.json`。

| 子命令与原理 | 输入模板 | 判断要点 | 验收 |
| --- | --- | --- | --- |
| [algorithm-extraction](references/algorithm-extraction/references/guide.md) | [配置](references/algorithm-extraction/templates/config.json) | 对照调用点补齐维度、广播、mask、舍入和梯度定义。把重排与数学公式分开。 | [验收单](references/algorithm-extraction/templates/acceptance.md) |
| [reference-implementation](references/reference-implementation/references/guide.md) | [配置](references/reference-implementation/templates/config.json) | RMSNorm 在末维先求平方均值再加 eps。attention 输入已缩放 logits，True 表示可见，减最大值后归一化。 | [验收单](references/reference-implementation/templates/acceptance.md) |
| [kernel-correctness](references/kernel-correctness/references/guide.md) | [配置](references/kernel-correctness/templates/config.json) | 先核对 shape、布局、dtype、空输入和特殊值语义，再以相同顺序展开。固定独立参考与 atol、rtol。 | [验收单](references/kernel-correctness/templates/acceptance.md) |
| [backward-validation](references/backward-validation/references/guide.md) | [配置](references/backward-validation/templates/config.json) | 在相同输入和上游梯度下分别导出基线和候选梯度。固定随机掩码，检查重计算和累积前后的值。 | [验收单](references/backward-validation/templates/acceptance.md) |

<!-- BEGIN ACCEPTANCE -->
## 验收标准

按所选子命令的验收单判断。完整数值验证另需以下证据。

- 先比较 shape、dtype、索引及特殊值位置。允许的无穷按符号核对，意外 NaN/Inf 直接失败。有限元素检验 |实际−参考| ≤ atol + rtol·|参考|，同时报告最大绝对误差、带分母下限的相对误差、相对 L2 和超限比例。余弦仅作辅助。
- 用独立参考、原基线、归约长度及精度政策预设容差。离散结果精确比对，合法并列按集合及分值比较。禁止按失败结果放宽阈值。
- 固定上游梯度比较 dX、dW 和路由权重梯度。小规模可微输入用高精度差分复核，避开 Top-K 切换点。用 msProbe 或逐层 dump 定位首个异常，脱敏后保存。

## 交付内容

单项任务保留配置、状态和输出摘要。完整验证记录输入摘要、参考版本、容限依据、逐输出和梯度误差、首个失败位置及最小反例。无设备时明确区分公式自检和设备实测。
<!-- END ACCEPTANCE -->
