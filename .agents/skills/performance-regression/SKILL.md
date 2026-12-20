---
name: performance-regression
description: 性能回归判定。对同负载正值样本比较中位数，依指标方向和退化预算判定。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：对同负载正值样本比较中位数，依指标方向和退化预算判定。
- **输入与前置条件**：目标 revision 与baseline、candidate、direction、max_regression_pct。
- **工作流程**：按模板准备输入，运行 performance-regression，复查同负载 A/B、退化项。
- **验证**：时延越低越好，吞吐越高越好。不同请求分布、预热和缓存策略不可混比。
- **交付证据**：baseline、candidate、regression_pct，正数表示变差。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# 性能回归判定

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration performance-regression case.json > performance-regression.json`。路径按当前工作目录解析。
3. 只比较相同输入、版本条件和采样边界。分布式先取每步最慢 rank，再汇总。同时审阅尾延迟与峰值内存。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [compare-performance-runs](../compare-performance-runs/SKILL.md)。
