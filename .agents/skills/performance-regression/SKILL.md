---
name: performance-regression
description: 按指标方向和退化预算比较迁移前后的独立性能样本。
---

<!-- BEGIN LOCAL CONTRACT -->
# performance-regression

## 职责边界

遵守原迁移配置的门槛，额外分位数独立列示。通用 Benchmark v2 比较转 compare-performance-runs。

## 输入条件

revision、baseline、candidate、direction、max_regression_pct。同负载同计时边界，分布式每步先取最慢 rank。

## 执行步骤

比较独立样本的中位数，复核 P99、吞吐和两组波动。单独记录诊断和长稳，保留不确定结果。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration performance-regression case.json > performance-regression.json`。路径按当前工作目录解析。
3. 只比较相同输入、版本条件和采样边界。对 [HCCL 前向](../nccl-to-hccl/references/multinode.md)使用各次报告的 performance.step_ms，逐步最慢 rank 已计入。按[尾延迟对照](references/guide.md#如何判断尾延迟改善)另查 P99、波动、最差步和内存。长稳心跳不作为正式样本。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [compare-performance-runs](../compare-performance-runs/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

时延越低越好，吞吐越高越好。不同请求分布、预热和缓存策略不可混比。

## 交付内容

baseline、candidate、regression_pct，正数表示变差。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
