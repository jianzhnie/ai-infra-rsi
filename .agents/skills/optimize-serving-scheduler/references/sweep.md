# 固定请求回放下的调度对比

在相同模型、tokenizer、采样、设备、缓存状态和到达轨迹下，至少对比两组配置、两个不同的开环到达率。只改一个变量，例如 token budget。根目录可执行[合成反例](../templates/serving-sweep.json)。

```bash
python3 -m autoresearch.performance serving-sweep .agents/skills/optimize-serving-scheduler/templates/serving-sweep.json
```

1. 每个 `replay_id` 绑定同一请求内容、顺序和到达时间表。为所有配置使用同一组到达率和每点请求 ID，允许按完成顺序记录。工具只比对标识，采集方需保留原轨迹。窗口使用同一计时边界，从首个发出到最后一个完成或超时，包含排空，时长可不同。成功请求的端到端耗时不能超过排空窗口。
2. `quality` 来自独立质量评测，仅 `passed` 可入选，`unknown` 和 `failed` 都需留档。成功请求的 TTFT 可为零，端到端延迟必须大于零且不小于 TTFT。成功请求同时满足所有启用的 SLO 才计入 goodput。单 token 无 TPOT，在启用 TPOT 门槛时不计为达标。
3. `passed_requests` 除以全部请求数得到达标率。失败率分子为 `failed_requests` 与 `timeout_requests` 之和。每个点同时满足最小达标率和最大失败率后，按实测 `target_rps` 点的达标请求数/秒排序。同分按标签排序，空列表表示无候选合格。
4. 示例 candidate 在目标点达标 2 req/s，baseline 为 1 req/s。candidate 在低负载发生超时，超过预设零失败上限，故只复测 baseline。正式实验需扩大样本并复测全曲线，不能按示例样本量解读 p99。

## 转换请求记录

运行 `python3 -m autoresearch.performance serving-log .agents/skills/optimize-serving-scheduler/templates/serving-log.json`。按[脱敏样例](../templates/serving-log.json)从 vLLM-Ascend 客户端导出逐请求记录。vllm-ascend-request-v1 是本仓交换格式，窗口、TTFT 和端到端耗时均以秒计。失败或超时保留唯一 ID 和状态，三项测量填 null。工具将成功请求延迟转为毫秒，沿用 serving 的校验。

将 requests、window_seconds 放入 serving-sweep 的对应 point，另填原始回放 ID 和到达率。人工核对示例的两秒窗口内有一次超时、4 个成功输出 token，成功请求的 TTFT 和端到端延迟分别为 50 和 200 ms。仅有汇总分位数时无法恢复请求明细。

### 核对已有 vLLM 详细结果

`python3 -m autoresearch.performance vllm-details detail.json` 支持 [vLLM 0.10.2 bench serve](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/benchmarks/serve.py) 兼容的单次详细 JSON。核对 output_lens、ttfts、itls、errors 的长度和 completed、total_output_tokens。时间按秒读取，成功请求的 TTFT 不能超过总时长，均值输出毫秒。errors 非空按失败统计，输出不含原始错误和生成文本。仅有汇总数据时拒绝推算明细。没有逐请求端到端耗时与稳定请求 ID 时，不用分块间隔还原 E2E 或构造配对回放。
