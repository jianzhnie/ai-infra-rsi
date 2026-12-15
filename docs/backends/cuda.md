# CUDA 能力记录

CUDA backend 与 Ascend 共用任务契约、findings 和验证门禁，但工具与特性能力不互相继承。

| 能力 | 入口 | 证据要求 |
| --- | --- | --- |
| 设备与拓扑 | `nvidia-smi`、`torch.cuda` | 实际进程设备、NVLink/IB 与 NUMA |
| Profiling | PyTorch Profiler、Nsight Systems | 采集版本、扰动和逐 rank 原始 trace |
| Kernel | Nsight Compute、CUDA events | 真实 shape/dtype、同步与缓存口径 |
| 通信 | NCCL、可用的 NVSHMEM | 初始化路径、消息尺寸、rank 到达偏差 |
| Graph | CUDA Graph、Inductor | capture/replay、动态 shape 和 fallback 探针 |
| Kernel 实现 | CUDA、Triton、CuTe、CUTLASS | 编译版本、forward/backward 和独立 reference |

仓库已有 CUDA trace 与 microbenchmark Skills，但这不证明目标机器支持所有特性。逐任务记录精确 GPU、驱动、CUDA、编译器、框架和通信版本；特性状态沿用 `supported_and_tested`、`declared_not_tested`、`unsupported`、`unknown`。
