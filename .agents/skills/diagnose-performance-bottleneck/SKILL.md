---
name: diagnose-performance-bottleneck
description: 从完整基线和阶段证据识别关键路径并选择下一项验证。
---

<!-- BEGIN LOCAL CONTRACT -->
# diagnose-performance-bottleneck

## 职责边界

输出有反证条件的瓶颈假设。请求排队和服务阶段拆分优先用 diagnose-serving-bottleneck。

## 输入条件

需要固定 performance contract、非 profiler baseline、原始 trace/DB、逐 rank 环境和有效工作量。缺少关键路径证据时输出 unknown 和补采建议，不直接推荐配置。

## 执行步骤

排除计量问题，按 compute/memory/communication/Host/imbalance 归因，以置信度和可证伪假设路由专项。
<!-- END LOCAL CONTRACT -->

1. 先排除计量错误： warmup、有效 token、失败请求、计时边界、profiler 扰动、rank 映射和设备分配。
2. 按关键路径区分 compute、HBM/memory、communication、Host/data、load imbalance；只使用实际观察区间。
3. 对重叠事件使用并集和依赖，阶段最大值不能相加。通信长耗时先检查 rank 到达偏差，不直接归因为链路带宽。
4. 每条 finding 固定记录 phase、rank、shape、duration_us、critical_path、source_artifact、confidence、hypothesis、next_skill；没有证据的字段使用明确 unknown 语义，不填零。
5. 对已有 PyTorch trace，先看 `diagnose` 完整结果中的 `bottlenecks` 与 `falsifier`。用 `--findings-only` 导出 findings v1。`critical_path=true` 仅指本地观察链上的暴露时段。主机重合只给低置信度提示，缺流、同流重叠或主导项并列时先补证据。仅选择一到两个能验证最大暴露时间的专项：并行/内存、MoE、集合通信、Kernel/data/graph 或 Serving。
6. 写出可证伪假设、预期指标、正确性门禁和回滚路径，再进入受控实验。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

用 `autoresearch.performance.findings.validate_findings` 检查统一结构。同一离线输入必须重复产生相同结论。合成测试不证明真实瓶颈，最终收益由完整 update 或 matched serving A/B 决定。

## 交付内容

交付 findings、关键路径区间、置信度、反证、下一步 Skill 和补采需求。保留无法解释的尾部与其他假设，避免把相关性写成根因。
<!-- END ACCEPTANCE -->
