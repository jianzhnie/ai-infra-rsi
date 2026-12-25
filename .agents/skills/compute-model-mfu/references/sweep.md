# 训练候选复测顺序

用[合成记录](../templates/training-sweep.json)检查算术。根目录执行以下命令。

```bash
python3 -m autoresearch.performance training-sweep .agents/skills/compute-model-mfu/templates/training-sweep.json
```

一次输入对应同一 workload、设备、时钟和精度。每个 label 绑定一份可追溯的配置与日志。`rank_seconds` 按 rank 编号排列，一设备一项，仅用于对齐起点、同一完整 update 的非重叠计时。独立异步窗口改用原 `mfu` 命令输入真实全局墙钟。排除预热和 profiler 步，保留慢步。

- 每步只记一次全局有效 token 和理论 FLOPs，逐步取最慢 rank 的时间，再分别累加。不得把各步 MFU 或吞吐做算术平均。不同候选的 update ID、顺序、有效 token 和理论 FLOPs 必须相同。
- 每设备峰值用 FLOP/s，推导口径和来源写入 `peak_source`。激活重计算不计入理论 FLOPs。无法提供可信账本时先补证据，禁止填 0 或把 MoE 总参数直接套入 6N。
- 显存按每步最紧张 rank 的峰值填写，GiB 与上限同口径。语义验收填 `passed`、`failed` 或 `unknown`，须另存 loss、梯度、恢复验证记录。非 passed、显存超限、整窗或任一步 MFU 超过 1 时保留结果，排除复测排序。用 `implausible_update_ids` 定位可能被慢步掩盖的异常，核对计时、FLOPs 与设备峰值。
- 用吞吐降序、峰值显存升序和标签确定复测顺序。样例基线为 400 / 7 / 2 tokens/s/device，MFU 为 8000 / (7 × 2000)。单次排名不能证明收益，按独立重复窗口做 Benchmark v2，不能把相关的相邻步直接当独立重复。

## 转换逐 rank 训练记录

运行 `python3 -m autoresearch.performance training-log .agents/skills/compute-model-mfu/templates/training-log.json`。按[结构化样例](../templates/training-log.json)脱敏导出完整更新。hyperparallel-rank-v1 是本仓交换格式，需从同一运行提取 step、rank、duration_ms、peak_bytes，并附上已去重的全局有效 token 和理论 FLOPs。仅有 rank 0 心跳无法补齐其他 rank。各 rank 的全局工作量必须一致，不能累加重复计数。

每步取最慢 rank 耗时并累加，按 step 升序将 updates 放入 training-sweep 的对应 run，另填 label 和独立验证的 semantics。示例人工核算为 0.25 秒、512 token、峰值 2 GiB。核对原报告的步号范围和单位。转换器在排序后拒绝窗口内部跳步，保留整数 `peak_memory_bytes`。首尾截断和填错计量单位仍需对照采集清单。正式验收用[原始窗口协议](../../../../docs/validation.md#从原始窗口复算)预先固定完整步号与工作量，复算吞吐和最高字节数。

### 已有 HyperParallel 控制台日志

`python3 -m autoresearch.performance hp-progress train.log` 读取每步一条的详细回调字段。使用 `performance/step_time`（秒）和 `data/step_tokens` 重算吞吐，按六位有效数字容差对照 `performance/tokens_per_second`。检查 step 连续、loss、grad_norm 和 allocated ≤ reserved。目标版本 EnvironMeterCallback 将字节除以 2 的 30 次方，日志后缀 gb 在此按 GiB 处理。

只输入同一窗口的单路连续日志。累计步时不含启动时间，未自动丢弃预热。先人工检查首尾步号、累计 token、缺失尾部及是否计入 padding。聚合输出无法恢复每 rank 原始耗时或确认有效 token，不据此填补 training-log 和 MFU 账本。
