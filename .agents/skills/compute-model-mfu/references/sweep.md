# 训练候选复测顺序

用[合成记录](../templates/training-sweep.json)检查算术。根目录执行以下命令。

```bash
python3 -m autoresearch.performance training-sweep .agents/skills/compute-model-mfu/templates/training-sweep.json
```

一次输入对应同一 workload、设备、时钟和精度。每个 label 绑定一份可追溯的配置与日志。`rank_seconds` 按 rank 编号排列，一设备一项，仅用于对齐起点、同一完整 update 的非重叠计时。独立异步窗口改用原 `mfu` 命令输入真实全局墙钟。排除预热和 profiler 步，保留慢步。

- 每步只记一次全局有效 token 和理论 FLOPs，逐步取最慢 rank 的时间，再分别累加。不得把各步 MFU 或吞吐做算术平均。不同候选的 update ID、顺序、有效 token 和理论 FLOPs 必须相同。
- 每设备峰值用 FLOP/s，推导口径和来源写入 `peak_source`。激活重计算不计入理论 FLOPs。无法提供可信账本时先补证据，禁止填 0 或把 MoE 总参数直接套入 6N。
- 显存按每步最紧张 rank 的峰值填写，GiB 与上限同口径。语义验收填 `passed`、`failed` 或 `unknown`，须另存 loss、梯度、恢复验证记录。非 passed、显存超限或 MFU 超过 1 时保留结果，排除复测排序。
- 用吞吐降序、峰值显存升序和标签确定复测顺序。样例基线为 400 / 7 / 2 tokens/s/device，MFU 为 8000 / (7 × 2000)。单次排名不能证明收益，按独立重复窗口做 Benchmark v2，不能把相关的相邻步直接当独立重复。
