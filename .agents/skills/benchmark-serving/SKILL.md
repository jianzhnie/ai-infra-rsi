---
name: benchmark-serving
description: 固定负载测量在线服务的首 token、逐 token、尾延迟与有效吞吐。
---

<!-- BEGIN LOCAL CONTRACT -->
# benchmark-serving

## 职责边界

交付请求级基线和失败分母。根因归类交给 diagnose-serving-bottleneck，容量选型交给 plan-serving-capacity。

## 输入条件

固定模型、tokenizer、chat template、输入/输出长度分布、采样配置、请求到达模型、缓存冷热、设备预算和框架版本。按实际安装版本检查 vLLM/SGLang benchmark `--help`。本 Skill 不自动启动服务。

## 执行步骤

分离 warmup/profile/正式窗口，保存逐请求与失败记录，从原始数据汇总并做完整负载曲线 A/B。
<!-- END LOCAL CONTRACT -->

1. 分离 warmup、正式测量和诊断 profiling，保存负载生成命令、模型/服务配置及实际环境。
2. 覆盖短/长输入输出和多个并发或到达率，保存完整负载曲线，不只选择最佳点。
3. 每请求记录 `request_id`、`status`、`ttft_ms`、`latency_ms`、`output_tokens`；failed/timeout 的测量字段为 null，成功请求至少一个 output token。
4. 预先固定 TTFT/TPOT/E2E SLO。TPOT 为 `(latency-TTFT)/(output_tokens-1)`，单 token 请求不计算 TPOT；若 SLO 含 TPOT，此类请求不满足该 SLO。
5. 从全部原始成功请求计算 p50/p95/p99，失败与超时单独计数。goodput 为同时满足既定 SLO 的成功请求数/窗口时间。窗口须从首个发出计至最后一次完成或超时，合法零值保留。若分位数与达标计数矛盾，回查逐请求记录。
6. 用 `python3 -m autoresearch.performance serving requests.json --window-seconds N --slo slo.json` 离线汇总；正式对照按[原始窗口协议](../../../docs/validation.md#从原始窗口复算)固定请求清单和逐窗门限，用 `compare-performance-runs` 检查两组的超时、失败、达标率和 P99。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

离线合成用例覆盖失败、超时、单 token、零 goodput、非法 TTFT 和重复 ID。真实 vLLM-Ascend 路径必须按安装版本另行验证，CUDA 参数不能默认复用。

## 交付内容

交付原始请求、失败明细、SLO、窗口、完整曲线、TTFT/TPOT/E2E 分位数、输出 tokens/s、goodput 和服务质量结果。profiler 数据不能代替正式服务测量。
<!-- END ACCEPTANCE -->
