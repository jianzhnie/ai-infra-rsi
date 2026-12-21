---
name: ascend-capability-check
description: 验证指定昇腾设备和精度的矩阵运算与反向能力。
---

<!-- BEGIN LOCAL CONTRACT -->
# ascend-capability-check

## 职责边界

按设备、dtype 和算子分别判定。包可导入不代表设备可执行，单个探针也不能证明整网兼容。

## 输入条件

目标 revision、device、dtype 和 backward。

## 执行步骤

按设备和精度分别运行探针，分开记录 A3 与 A5 的实测结果。
<!-- END LOCAL CONTRACT -->

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-capability-check case.json > ascend-capability-check.json`。路径按当前工作目录解析。只在已获授权的设备上运行。
3. 先锁定物理设备与逻辑编号关系，再对每种所需精度运行一次。用目标形状扩展探针。
4. 用[验收单](templates/acceptance.md)记录结果。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

单卡小矩阵通过不能证明图捕获、FP8、跨机或 A5 专有通道在 A3 可用。

## 交付内容

device、dtype、shape、backward，实测时附 chip、errors，缺测时附 reason。
<!-- END ACCEPTANCE -->
