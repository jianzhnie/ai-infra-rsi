# CUDA / Triton 到 Ascend 的分块与流水检查表

先测 PyTorch 非融合路径，再检查 torch_npu 或 aclnn 对布局、累加、反向及动态 shape 的支持。满足目标时保留已有实现。每次实验只改变一个因素。

## Triton 分支

按 [Triton-Ascend 迁移指南](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/migration_guide/migrate_from_gpu.md) 核对所用版本。替换设备探测、CUDA stream 和 event。移除内联 PTX，逐项核对 atomic、归约和掩码。独立建立调优空间，不能沿用 GPU 的 num_warps、num_stages 或最佳块长。

优先尝试一维 grid。纯向量任务参考 Vector Core 数，含 tl.dot 的任务参考 AI Core 数。区分逻辑 program、编译器折叠和实测 Block Dim。独立 tile 可按 pid、pid+program 数循环，检查无遗漏和重复。依赖其他 program 驻留的自旋等待可能挂起，应拆阶段或使用已验证同步机制。

## Ascend C 分支

- 从 Host tiling 传入任务数、块长、尾长和 workspace。N 个等成本任务分给 P>0 个核，q,r=divmod(N,P)，核 i 从 i·q+min(i,r) 开始，取 q+[i<r] 项。N=10、P=4 得 3/3/2/2。N<P 处理空核，稀疏任务改按有效工作量分配。
- Warp shuffle 依赖改为显式向量归约。Shared Memory 按用途分配到 UB、L1、L0 等，分别估算容量。向量双输入单输出全双缓冲时，UB 预算至少为 2×tile 元素数×三路元素字节数之和，再计转换、对齐、队列、临时量及保留空间。读目标平台可用容量。
- 按 CopyIn、Compute、CopyOut 编排 MTE 与 Vector/Cube。用队列或事件描述依赖，检查首块填充、末块排空和覆盖前最后一次读取。对比单缓冲与双缓冲，trace 确认搬运下一块、算当前块、写上一块确实重叠。
- 矩阵任务评估 Catlass 或 Ascend C。对 Y=XW 独立测 XW、dY Wᵀ、Xᵀ dY，记录 M/N/K、转置、对齐、累加及格式转换。Grouped GEMM 加入空组和极小 M。Attention 跟踪 Cube 的 QKᵀ、Vector 的在线归约、Cube 的 PV 之间的数据交换和状态保存。

## 反例与验收

测 0、1、T−1、T、T+1、多块加尾、非连续 stride、非对齐地址和极值。尾部 load 使用运算对应的中性值，store 仅写有效范围。检查哨兵、重复运行确定性和跨流复用。比较基线与融合后的真实访存、启动次数和额外空间。保留失败形状及可回退配置。
