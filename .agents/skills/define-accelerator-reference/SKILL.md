---
name: define-accelerator-reference
description: 从设备实现中分离数学定义并建立独立数值基准。
---

<!-- BEGIN LOCAL CONTRACT -->
# define-accelerator-reference

## 职责边界

固定公式、边界条件和误差约定。只有源码结构时先做 algorithm-extraction，执行参考用 reference-implementation。

## 输入条件

固定真实输入及哈希、布局、stride、输出顺序、累加/舍入点、别名、异常和随机数策略。将算法不变量与分块、线程、缓存、重排分开。随机算子对齐实际 mask 或样本，跨设备仅设同一 seed 不保证相同序列。

## 执行步骤

拆开数学定义与调度，构造独立参考，保存固定样例，逐层比较。
<!-- END LOCAL CONTRACT -->

1. 在目标仓库用独立 CPU FP64 或 FP32 小规模公式实现参考，避免复用候选融合路径。另存 NPU 非融合基线；有原 GPU 离线数据时分别对照参考，缺失时不宣称 GPU 一致性。
2. RMSNorm 沿约定维度以 FP32 计算 x / sqrt(mean(x²) + eps)，按契约乘权重并转回。测全零、极小值、极大值和长归约。RoPE 固定位置偏移、旋转维度和成对布局。Top-K 明确并列规则、屏蔽 ID 和分数归一化。
3. Attention 以显式 QKᵀ、缩放、mask、稳定 softmax、PV 做小尺寸对照。固定 causal 对齐、GQA 头映射、变长边界及全遮蔽行策略。用 logits [0,0]、V [2,8] 验证只允许首位得 2、全允许得 5。逐接口核对布尔极性，不能对加性 mask 机械取反。
4. 分块 softmax 保持每行最大值 m、分母 l、未归一化分子 u。对有效块 S，令 m' = max(m,max S)，a = exp(m−m')，p = exp(S−m')，更新 l' = a·l + sum(p)、u' = a·u + pV，最终 u/l。初值为负无穷、0、0，跳过全遮蔽块，空行按契约处理。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

- 先比较 shape、dtype、索引及特殊值位置。允许的无穷按符号核对，意外 NaN/Inf 直接失败。有限元素检验 |实际−参考| ≤ atol + rtol·|参考|，同时报告最大绝对误差、带分母下限的相对误差、相对 L2 和超限比例。余弦仅作辅助。
- 用独立参考、原基线、归约长度及精度政策预设容差。离散结果精确比对，合法并列按集合及分值比较。禁止按失败结果放宽阈值。
- 固定上游梯度比较 dX、dW 和路由权重梯度。小规模可微输入用高精度差分复核，避开 Top-K 切换点。用 msProbe 或逐层 dump 定位首个异常，脱敏后保存。

## 交付内容

记录输入摘要、参考版本、容限依据、逐输出和梯度误差、首个失败位置及最小反例。无设备时明确区分公式自检和设备实测。
<!-- END ACCEPTANCE -->
