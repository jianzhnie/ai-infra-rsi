---
name: discover-training-system
description: 核对训练进程实际使用的设备、拓扑、环境及代码路径。
---

<!-- BEGIN LOCAL CONTRACT -->
# discover-training-system

## 职责边界

只确认运行事实和缺口。配置文件中的意图需进程证据佐证，布局决策归 choose-parallel-layout。

## 输入条件

启动参数、节点与 rank 清单、运行时环境、目标代码版本、日志及资源配额。

## 执行步骤

先从作业进程取证，区分宿主机、容器与各 rank 实际看到的设备。
<!-- END LOCAL CONTRACT -->

1. 按[Ascend](../../../docs/backends.md#ascend-910c)或 [CUDA](../../../docs/backends.md#cuda)核对驱动、工具链和集合通信库，注明不可见项。
2. 把 rank、物理设备、CPU 亲和性、NUMA、网卡和进程组放到同一张表，查重复绑定、跨域流量与不对称降级。
3. 从有效配置追到函数调用和 trace。若替换前后执行路径相同，先排查缓存、后端选择与静默回退。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

实际进程 affinity、NUMA、版本和 backend 路径证据。不以配置存在证明执行。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

逐 rank 的环境表、配置与执行路径差异、证据位置和未确认能力。
<!-- END ACCEPTANCE -->
