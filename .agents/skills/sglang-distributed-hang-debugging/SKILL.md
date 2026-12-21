---
name: sglang-distributed-hang-debugging
description: 定位 SGLang 多进程卡住时最早停止推进的 rank 和执行阶段。
---

<!-- BEGIN LOCAL CONTRACT -->
# sglang-distributed-hang-debugging

## 职责边界

只根据现场证据缩小范围。超时延长或重启不能替代定位，破坏性操作需单独授权。

## 输入条件

所有参与进程的 rank、角色、主机、最后日志、堆栈、退出状态和进程组映射。

## 执行步骤

从最后一个全员完成的步骤开始，建立各 rank 推进表。
<!-- END LOCAL CONTRACT -->

1. 先查退出、OOM、设备错误、阻塞 I/O 和资源饥饿。保留首个异常，区分引发错误的进程和等待它的进程。
2. 按组对齐 collective 序号、类型、根 rank、张量形状与分片计数。对不一致的分支回查调度、缓存命中和请求状态。
3. 若各 rank 均到达同一操作，再检查流依赖、网络与超时。采集调用栈前核对附加权限，避免改变现场。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

逐 rank 核对堆栈、进程退出和 collective 顺序。真实设备复现不可用时只报告证据边界。

## 交付内容

首个失步点、相关进程、支持与反驳证据及最小验证建议。
<!-- END ACCEPTANCE -->
