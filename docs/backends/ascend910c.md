# Ascend 910C 能力矩阵

本文是采集契约，不是 910C 支持声明。当前仓库未执行真实 910C 采集，因此下列运行时能力均为 `unknown`，验证状态为 `not_run`。

## 必须逐环境记录

- 芯片完整标识、物理芯片/die/逻辑 device 映射、设备数与通信域。
- CANN、驱动、固件、torch、torch_npu、框架及 msagent/msprof 版本。
- HCCL 初始化日志、rank 到设备/节点映射、实际执行 kernel 和 fallback。
- dtype、graph、算子 forward/backward、跨节点通信分别探测；其他 Ascend 型号的结论不能继承。

| 能力 | 推荐只读/探测入口 | 当前状态 | 验证 |
| --- | --- | --- | --- |
| 设备发现 | `npu-smi`、`torch_npu` | unknown | not_run |
| 离线 profiling | torch_npu profiler、msprof、msagent | declared_not_tested | 本仓仅支持合成 findings，DB schema 未测 |
| HCCL 归因 | HCCL 初始化与逐 rank trace | unknown | not_run |
| ACLGraph | 按安装版本做 capture/replay/fallback 探针 | unknown | not_run |
| BF16/其他 dtype | 按目标算子和累加语义探测 | unknown | not_run |
| Kernel backward | 独立 reference 下验证 dgrad/wgrad | unknown | not_run |
| 跨节点通信 | 小尺寸到大尺寸 HCCL 实测 | unknown | not_run |

状态只允许 `supported_and_tested`、`declared_not_tested`、`unsupported`、`unknown`。执行证据应记录命令、产物、版本和日期；`declared_not_tested` 不能写成已支持。

## 离线诊断边界

`autoresearch.performance.findings` 提供 backend-neutral findings 和集合通信区间算法，不是 Ascend DB parser。消费 msagent 前需审核固定 commit、许可、附属脚本和输出 schema，并使用目标环境已安装的只读入口。本仓不自动采集、安装或启动任务。
