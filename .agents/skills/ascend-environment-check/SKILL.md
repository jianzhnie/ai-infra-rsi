---
name: ascend-environment-check
description: 盘点 Ascend 软件栈、环境变量和 CANN 路径。
---

<!-- BEGIN LOCAL CONTRACT -->
# ascend-environment-check

## 职责边界

只收集环境线索。设备数值和反向可用性另用 ascend-capability-check 验证。

## 输入条件

目标 revision 和 当前 Python 解释器的包元数据与环境变量。

## 执行步骤

先确认日志来自哪个节点、容器和解释器，再核对各层依赖。
<!-- END LOCAL CONTRACT -->

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-environment-check case.json > ascend-environment-check.json`。路径按当前工作目录解析。
3. 在每个 worker 的同一解释器运行，记录驱动、固件与可见设备。对照目标版本配套表核对。
4. 用[验收单](templates/acceptance.md)记录结果。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

包元数据不等于运行时加载成功。容器内外库可能不同。

## 交付内容

packages、cann、visible，记录缺失组件。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
