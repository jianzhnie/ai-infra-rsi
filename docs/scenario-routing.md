# 场景驱动的 Skill 路由

场景路由把用户问题转换为现有 Workflow 和证据计划，不启动训练、服务或集群任务。最优解指固定契约、预算和门禁下经验证的最佳有效候选，不承诺未经测量的全局最优。

## 输入

复制[场景模板](templates/performance-scenario.json)，填写：

- `domain`：training、serving、rl、moe、kernel。
- `objective`：目标指标、workload 和不可改变的语义。
- `hardware`：实际硬件与软件版本；路由结果仍要求能力探测。
- `has_baseline`：是否已有同口径可信 baseline。
- `symptoms`：当前已知症状，不支持自然语言猜测。
- `budget`：最大实验数、device-hour 和 wall seconds。

运行：

```bash
python3 scripts/route_scenario.py scenario.json
```

输出主 Workflow、contract/baseline/diagnosis/specialists/experiment/decision 各阶段 Skills、下一动作和预算。没有 baseline 时先测 baseline，有 baseline 时先收集诊断证据，再形成一个可证伪假设。

## 症状注册表

| domain | 可用 symptoms |
| --- | --- |
| training | config_invalid、low_mfu、oom、pp_bubble、long_context、communication_exposed、host_bound、kernel_bound、precision_candidate |
| serving | high_ttft、high_tpot、p99、low_goodput、kv_pressure、host_bound、capacity_planning、speculative_candidate、precision_candidate |
| rl | slow_iteration、rollout_bound、actor_bound、weight_sync、policy_staleness、communication_exposed |
| moe | expert_imbalance、dispatch_bound、expert_compute_bound、communication_exposed、precision_candidate |
| kernel | kernel_slow、fusion_candidate、ascend_port、memory_bound、precision_candidate |

症状不属于所选 domain 时路由失败，不跨领域猜测。多个症状会按注册顺序合并专项并去重；实际实验仍应优先选择关键路径上的一到两个假设，而不是同时修改全部候选。

## 与现有 Workflow 的关系

路由层只生成计划，执行仍由 `optimize-training-throughput`、`optimize-inference-serving`、`optimize-rl-throughput`、`optimize-moe-system` 或 `optimize-kernel-end-to-end` 负责。实验由 `run-bounded-optimization-loop` 记账，`compare-performance-runs` 比较，设备执行器保持外置。格式通过不证明场景事实、环境能力或性能收益。
