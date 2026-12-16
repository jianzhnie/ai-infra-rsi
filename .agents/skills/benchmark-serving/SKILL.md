---
name: benchmark-serving
description: Benchmark LLM serving with fixed request distributions, arrival models, cache state, raw TTFT/TPOT/latency samples, failures, and SLO goodput. Use for matched online A/B; not for substituting offline forward microbenchmarks or averaging request P99 values.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：固定在线请求负载并测量 TTFT/TPOT/P99/goodput；不以离线 forward 或平均 P99 替代。
- **输入与前置条件**：模型/tokenizer/template、请求分布、采样、到达模型、缓存、资源和 SLO 固定。
- **工作流程**：分离 warmup/profile/正式窗口，保存逐请求与失败记录，从原始数据汇总并做完整负载曲线 A/B。
- **验证**：合成请求覆盖零 goodput、失败、单 token 和非法输入；真实框架/Ascend 路径另行验证。
- **交付证据**：原始请求、失败、SLO、分位数、输出吞吐、goodput、完整曲线和质量证据。
<!-- END LOCAL CONTRACT -->

# Benchmark serving

## 输入与前置条件

固定模型、tokenizer、chat template、输入/输出长度分布、采样配置、请求到达模型、缓存冷热、设备预算和框架版本。按实际安装版本检查 vLLM/SGLang benchmark `--help`；本 Skill 不自动启动服务。

## 工作流程

1. 分离 warmup、正式测量和诊断 profiling，保存负载生成命令、模型/服务配置及实际环境。
2. 覆盖短/长输入输出和多个并发或到达率，保存完整负载曲线，不只选择最佳点。
3. 每请求记录 `request_id`、`status`、`ttft_ms`、`latency_ms`、`output_tokens`；failed/timeout 的测量字段为 null，成功请求至少一个 output token。
4. 预先固定 TTFT/TPOT/E2E SLO。TPOT 为 `(latency-TTFT)/(output_tokens-1)`，单 token 请求不计算 TPOT；若 SLO 含 TPOT，此类请求不满足该 SLO。
5. 从全部原始成功请求计算 p50/p95/p99，失败与超时单独计数。goodput 为同时满足既定 SLO 的成功请求数/窗口时间，合法零值不能拒绝。
6. 用 `python3 -m autoresearch.performance serving requests.json --window-seconds N --slo slo.json` 离线汇总；将重复运行的 goodput 写入 Benchmark v2，用 `compare-performance-runs` 比较。

## 验证

离线合成用例覆盖失败、超时、单 token、零 goodput、非法 TTFT 和重复 ID。真实 vLLM-Ascend 路径必须按安装版本另行验证，CUDA 参数不能默认复用。

## 交付证据

交付原始请求、失败明细、SLO、窗口、完整曲线、TTFT/TPOT/E2E 分位数、输出 tokens/s、goodput 和服务质量结果。profiler 数据不能代替正式服务测量。
