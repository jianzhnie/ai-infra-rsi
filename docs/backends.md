# 硬件后端能力记录

后端共用任务契约、findings 和验证门禁，但设备、通信、图执行和 Kernel 能力不能互相继承。状态只使用 `supported_and_tested`、`declared_not_tested`、`unsupported`、`unknown`；未探测能力不得写成已支持。

## Ascend 910C

下表保留 910C 型号级别的验证范围。另见[实测环境](#ascend910-固定路由前向)，设备名和软件栈不同的部署需要重新探测。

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

## Ascend910 固定路由前向

本次宿主机报告 Ascend910，驱动 26.0.rc3，容器使用 CANN 9.1.0、torch 2.14.0+cpu 和 torch_npu 2.14.0。以下 `supported_and_tested` 仅适用于[双节点 16 rank 用例](../autoresearch/README.md#双节点-16-rank-尾延迟)。

- 两台机器各 8 个逻辑设备。HCCL 验证计数、int32 变长载荷、回传和 FP32 固定路由前向。
- torch_npu.profiler Level1 采集 CPU 与 NPU，逐 rank 分析 trace_view.json。其他 schema、msprof DB 和 msagent 未验证。
- NPUGraph 捕获和回放固定路由的两次 AllToAllV、矩阵乘及合并，逐步与 CPU 参考比较。另验证了[两套预建布局间切换](hccl-dynamic-routing.md)。任意动态形状、图内反向和自动回退未验证。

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
