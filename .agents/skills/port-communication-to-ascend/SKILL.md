---
name: port-communication-to-ascend
description: 选择昇腾集合通信、变长交换或共享内存迁移方案。
---

<!-- BEGIN LOCAL CONTRACT -->
# port-communication-to-ascend

## 职责边界

处理通信原语和同步语义。HCCL 往返走 nccl-to-hccl，共享内存可见性走 shmem-migration。

## 输入条件

固定 rank 到设备和节点的映射、组内顺序、拓扑、dtype、消息尺寸、超时及退出策略。区分 token、路由槽、元素、字节四种单位。逐接口查证 displacement 和 count 单位。

## 执行步骤

建立 HCCL 基线，核对收发矩阵，再验证单边协议、反向和异步重叠。
<!-- END LOCAL CONTRACT -->

1. 先用 torch.distributed 与 HCCL 验证等价路径。核对 AllReduce 的 op、AllGather 拼接顺序、ReduceScatter 的分片、Broadcast 的 root、PP 点对点的配对次序。组内各 rank 参与兼容的 collective 序列，含空输入。目标版本不支持零长度时采用有证明的填充与掩码，不能单边跳过。
2. 对变长交换先交换计数，等 dtype 等单位时 send[i,j] = recv[j,i]。检查非负、前缀和、互不覆盖和容量上界。例，按行发送 [[1,2],[0,1]] 个 token，rank 1 收 [2,1] 行。H=4 时按元素计数的接口收 [8,4]，按第零维分割的接口仍收 [2,1]。
3. 迁移 DeepEP 时保留 Buffer、handle 及路由契约，分离网络去重与本地展开。核对源 rank、token、slot、expert、权重、逆置换。显式区分 identity、零输出、无效专家和零权重。若 dispatch 丢弃槽，先核对 combine 需要的容量和映射，禁止用错误的稠密长度启动后续通信。
4. 单边实现先证明对称分配、地址与可见性、远端完成、通知顺序和复用条件。PUSH 先发布数据再通知，PULL 保持源区有效直到读完成。按目标 API 区分本地完成与远端可读，不能用本地 Event 替代远程确认。用代际号防止旧通知被新批次消费。A5 通道不可用时保留 HCCL 基线。
5. 生产流写完 → 通信流等待 → 传输完成 → 消费流读取 → 最后使用者释放。多轮交错重用 buffer，记录 handle、代际与事件。超时保存每个 rank 最后一个 collective、计数和错误，按目标框架协调退出，避免孤立 rank 重试。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

按 [nccl-to-hccl 多机指南](../nccl-to-hccl/references/multinode.md)先做跨节点空 rank 和偏斜验证，再跑固定路由前向。用 [distributed-validation](../distributed-validation/SKILL.md)单独核对业务层去重与展开。通信探针通过不能替代 DeepEP handle、真实权重、反向和恢复验证。

以复制矩阵 P 表示 dispatch，输出 PX，反向 PᵀdZ。combine 为 Pᵀ(g⊙Z)，专家输出梯度为 g⊙(P dY)，权重梯度为每槽 Z 与 P dY 的内积。逐槽与逐源验证，权重按契约只乘一次。

手算样例：同一 token 命中远端同 rank 两个专家，网络可发 1 行，本地展开 2 槽。专家输出 2、6，权重 0.25、0.75，合并得 5。上游梯度 4 时专家输出梯度为 1、3，归一化后权重自身的梯度为 8、24。分别测均匀、随机、单专家热点、动态偏斜、空专家、空 rank、跨节点和复用压力。

## 交付内容

交付逐 rank 计数、逆映射、误差、超时与恢复日志。分开报告有效载荷和实际传输口径，逐步比较通信基线与融合路径，记录最慢 rank。
<!-- END ACCEPTANCE -->
