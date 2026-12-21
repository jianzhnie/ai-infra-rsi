---
name: optimize-data-path
description: 消除数据读取、预处理、预取和主机传输造成的训练停顿。
---

<!-- BEGIN LOCAL CONTRACT -->
# optimize-data-path

## 职责边界

保持样本顺序、随机状态和 loss mask。不能用跳过慢样本或减少有效 token 获得提速。

## 输入条件

同一批样本的 ID、数据游标、分词与打包规则、worker 时间线和复制流记录。

## 执行步骤

先对齐取下一批数据的等待与设备空闲，排除前一步异步执行在取数处结算的时间。
<!-- END LOCAL CONTRACT -->

1. 拆分读取、解码、打包、主机拷贝与 H2D。比较队列深度和最慢 worker，识别存储抖动或 CPU 争用。
2. 一次只改预取深度、worker 数或拷贝方式之一。异步复用缓冲区前确认消费者完成，监视主机常驻内存。
3. 对照首批、稳态和恢复后的样本 ID、mask 及有效 token，再比较完整更新。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

数据与 token/loss-mask 契约、copy 依赖、buffer 复用、显存和完整 update。无环境时列出 not_run/blocked，不以结构验证替代实际结果。

## 交付内容

数据时间线、队列水位、内存开销和样本一致性记录。
<!-- END ACCEPTANCE -->
