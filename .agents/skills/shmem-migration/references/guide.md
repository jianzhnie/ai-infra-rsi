# 单边通信迁移的判断依据

把目标 trace 归一成按因果顺序排列的单生产者、单消费者事件。PUSH 在远端可见后通知，PULL 在读完后确认。

## 迁移规范

push 顺序 write → visible → notify → consume → ack → reuse。pull 顺序 write → notify → read_done → ack → reuse。每个 buffer 独立从 0 递增。

## 常见错误

本地发送完成不代表远端可读。跨主机未校时不能直接按时间戳排序。多消费者先验证全员确认。
