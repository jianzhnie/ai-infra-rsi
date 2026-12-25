# CUDA Graph trace 可视化

当 graph replay 产生大量单 Kernel stream 行时，使用 `compact` 子命令整理 Perfetto 泳道。它仅依赖 Python 标准库，在本地读取已有 trace。

```bash
python3 -m autoresearch.profile_analyzer compact input.json.gz -o view.json.gz
python3 -m autoresearch.profile_analyzer compact trace_directory --merge-pp-ranks -o merged.json.gz
```

输入为 PyTorch Chrome trace JSON 对象（含 `traceEvents`），支持 `.json`/`.json.gz`。GPU slice 需有合法 `pid/tid/ts/dur/args.stream`，`pid`、`tid` 与 stream 须为整数，原始 `tid` 应等于 stream。开始时间、时长和结束时间均须为有限数值，时长非负且正时长不能因精度丢失而退化成零。不兼容格式应报告，不能靠修改原 trace 伪造。

单 rank 重新分配显示用 `tid`/`args.stream`，保留 GPU slice 的名称、pid、时间戳、时长和其他参数；也会整理 annotation、metadata 和 flow。脚本验证 slice 不变和每个显示泳道不重叠，输出 JSON 摘要。显示泳道只供阅读。保留原 trace 用于分析。`compact`、`triage`、逐 rank 分析和 `diagnose` 均拒绝把带有 `cuda_graph_stream_compaction` 或 `cuda_graph_pp_merge` 的副本作为原始输入。

多 rank 模式先确认目录存在且包含至少两份同一次运行的 rank 文件。工具读取 `rank<N>_trace.json[.gz]`，`distributedInfo.rank` 和 `baseTimeNanoseconds` 必须是非负整数。各文件给出的 `world_size` 必须一致且覆盖所列 rank。按共同基准平移时间并重映射 pid，因此合并结果的 pid/时间戳不再与单份输入逐字相同。基准字段不证明跨节点时钟同步，采集方式和时钟误差需另行核实；不要混合不同 run。

PP 顺序按 `torchtitan_real_pp` 或 `mesh_pp` 的成员列表确定。所选 rank 须属于同一个有序组。组内有重复成员、不同文件顺序冲突或选中多个副本组时，先核对采集批次与并行布局。只有完全缺少 PP 组说明才回退到 global rank 顺序，此时需自行确认顺序。通信箭头依赖 `PP:<stage><op><microbatch>` 注解；无注解、截断窗口或未匹配箭头不直接说明通信错误，也不能证明真实因果或重叠收益。

默认拒绝已有输出；`--overwrite` 只允许替换输出副本，不能替换输入（包括链接别名）。保留输入与处理命令、版本、摘要及显示限制。回归使用合成 trace，尚未验证真实 GPU/多节点 trace 或 Perfetto 加载。
