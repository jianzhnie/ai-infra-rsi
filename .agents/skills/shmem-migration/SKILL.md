---
name: shmem-migration
description: 按缓冲区和代际核对 PUSH 或 PULL 通知及单边通信的复用时序。
---

<!-- BEGIN LOCAL CONTRACT -->
# shmem-migration

## 职责边界

区分发起、完成与对端可见。集合通信的收发矩阵验证交给 nccl-to-hccl。

## 输入条件

目标 revision 和 mode、events。

## 执行步骤

逐代核对写入、通知、读取和复用，先找缺失的同步关系。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration shmem-migration case.json > shmem-migration.json`。路径按当前工作目录解析。
3. 把目标 trace 归一成按因果顺序排列的单生产者、单消费者事件。PUSH 在远端可见后通知，PULL 在读完后确认。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-communication-to-ascend](../port-communication-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

本地发送完成不代表远端可读。跨主机未校时不能直接按时间戳排序。多消费者先验证全员确认。

## 交付内容

buffers 或 position 与 expected，代际从 0 起。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
