# 硬件后端能力记录

后端共用任务契约、findings 和验证门禁，但设备、通信、图执行和 Kernel 能力不能互相继承。状态只使用 `supported_and_tested`、`declared_not_tested`、`unsupported`、`unknown`；未探测能力不得写成已支持。

## Ascend 910C

本仓库未执行真实 910C 采集，运行时能力均为 `unknown`，验证状态为 `not_run`。

| 能力 | 探测入口与证据 | 当前状态 |
| --- | --- | --- |
| 设备与拓扑 | `npu-smi`、`torch_npu`；记录物理芯片/die/逻辑 device 与通信域 | unknown / not_run |
| 软件环境 | CANN、驱动、固件、torch、torch_npu、框架与 msagent/msprof 版本 | 逐环境记录 |
| 离线 profiling | torch_npu profiler、msprof、msagent；先核对 DB schema | declared_not_tested |
| HCCL | 初始化日志、rank 映射、逐 rank trace 和消息尺寸 | unknown / not_run |
| ACLGraph | capture/replay、动态 shape、fallback 探针 | unknown / not_run |
| dtype 与 Kernel | 按算子、累加语义和独立 reference 验证 forward/backward | unknown / not_run |
| 跨节点通信 | 不同尺寸 HCCL 实测 | unknown / not_run |

`autoresearch.performance.findings` 只提供后端无关的诊断结构和区间算法，不是 Ascend DB parser。消费 msagent 前审核固定 commit、许可和输出 schema；本仓不自动采集或安装。

## CUDA

| 能力 | 入口 | 证据要求 |
| --- | --- | --- |
| 设备与拓扑 | `nvidia-smi`、`torch.cuda` | 实际进程设备、NVLink/IB、NUMA |
| Profiling | PyTorch Profiler、Nsight Systems | 版本、采集扰动、逐 rank 原始 trace |
| Kernel | Nsight Compute、CUDA events | 真实 shape/dtype、同步与缓存口径 |
| 通信 | NCCL、可用的 NVSHMEM | 初始化路径、消息尺寸、rank 到达偏差 |
| Graph | CUDA Graph、Inductor | capture/replay、动态 shape、fallback |
| Kernel 实现 | CUDA、Triton、CuTe、CUTLASS | 编译版本、forward/backward、独立 reference |

已有 CUDA Skills 不代表目标机器支持全部特性。逐任务记录 GPU、驱动、CUDA、编译器、框架和通信版本。
