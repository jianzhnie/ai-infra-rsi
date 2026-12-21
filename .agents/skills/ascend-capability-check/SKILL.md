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

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration ascend-capability-check case.json > ascend-capability-check.json`。路径按当前工作目录解析。只在已获授权的设备上运行。
3. 先锁定物理设备与逻辑编号关系，再对每种所需精度运行一次。用目标形状扩展探针。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

单卡小矩阵通过不能证明图捕获、FP8、跨机或 A5 专有通道在 A3 可用。

## 交付内容

device、dtype、shape、backward，实测时附 chip、errors，缺测时附 reason。
<!-- END ACCEPTANCE -->
