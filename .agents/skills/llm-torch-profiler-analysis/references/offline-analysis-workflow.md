# 离线分析工作流

本地保留 SGLang、vLLM、TensorRT-LLM 和 TokenSpeed 的已有 trace 分析，不提供服务探测、在线采集、容器启动或 override 生成。需要采集时使用目标框架官方工具，方法与开销见 [性能诊断](../../../../docs/validation.md#性能诊断)。

```bash
python3 -m autoresearch.profile_analyzer triage --framework auto --input <trace-file-or-directory>
python3 -m autoresearch.profile_analyzer triage --mapping-input <mapping-trace> --formal-input <formal-trace>
```

单 trace 模式分析已有记录；双 trace 模式用 mapping 恢复调用归属，在 formal 中观察实际执行。配置不同的 trace 不能作为性能前后对照。优先输入逐 rank 文件，核对采集版本、负载、graph/compile 配置和覆盖范围。

名称为空时保留未映射状态。长模板前缀和别名只能提供归因线索，复核阶段、调用栈和来源位置后再给出结论。

输出 Kernel、重叠机会与融合模式三张表；默认过滤阈值为累计 GPU 时间占比 1%。表格上限可用 --kernel-table-limit 和 --overlap-table-limit 设置，0 表示不限制数量。

## 从窗口到依赖

用[原始 trace 核查示例](../../../../docs/validation.md#从原始-trace-复核瓶颈)练习区分设备忙时、最长观察链和暴露时间。先检查 `coverage.aligned_steps`。当各 rank 选到不同主步、world_size 冲突或有重复 rank 文件时，`aggregate_blocked` 为真，跨 rank 通信、流水线与阶段汇总不再混算。先选择共同的 `--step` 并核对文件，再用 `diagnose` 复算。

按 `critical_path.event_indices` 定位原始数组，核对 `flow_edges` 对应的发射与接收标记。未知流、缺失依赖和图回放重排都应单独说明。多次调用共享同一 External id 时不把完整 FLOPs 重复分配给各个 Kernel。跨窗事件只计窗内时间，不据截断时间计算完整工作量的速率。

## 核对同一步的逐 rank 报告

以下命令需要 NumPy。示例假定原始文件位于 `traces/`，包含 rank 0 的 `ProfilerStep#5`。

```bash
python3 -m autoresearch.profile_analyzer overview --profile-dir traces --step 5 --json
python3 -m autoresearch.profile_analyzer phases 0 --profile-dir traces --step 5 --json
python3 -m autoresearch.profile_analyzer gaps 0 --profile-dir traces --step 5 --top 10
python3 -m autoresearch.profile_analyzer kernels --profile-dir traces --step 5 --top-n 40
```

1. 从 `coverage` 核对步号、窗口来源和错误文件。同一 rank 有多份文件时，失败记录保留在 `errors`，重复有效文件列入顶层 `duplicates_skipped`。
2. 先检查 `primary.conservation.ok`。用 `buckets_us` 的计算、暴露通信、暴露拷贝、主机空闲总计、未归因空闲和细粒度空闲核对窗口时长。不要再加一次主机子项。并发流的 `sum_us` 会重复计算重叠时间。
3. 比较运行时使用 `python3 -m autoresearch.profile_analyzer diff traces-a traces-b` 检查匹配数、未匹配数和角色坐标。文本输出说明配对依据，JSON 输出保留两份报告。缺失 rank 或回退到全局 rank 时先复核映射。

## 汇总归因报告

案例事实见 [统一目录](fuse-overlap-catalog.md)，仅查 overlap 时使用 [专题索引](overlap-catalog.md)。模式匹配不证明数据依赖允许并行、模型结果不变或端到端加速。用独立数值测试和受控 benchmark 验证候选。

`bundle` 可替换已有的独立汇总文件，不能覆盖输入报告或其链接别名。[CUDA Graph 整理参考](cuda-graph-trace.md) 只生成显示副本，原始 trace 仍是分析依据。

从仓库根目录生成报告并汇总为 Markdown。批量处理时用 `--analysis-root` 递归查找 `analysis*.txt`，也可以重复传入 `--analysis-file` 选择报告。

```bash
python3 -m autoresearch.profile_analyzer triage --input trace.json.gz > analysis.txt
python3 -m autoresearch.profile_analyzer bundle --analysis-file analysis.txt -o report.md
```
