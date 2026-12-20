---
name: gpu-dependency-audit
description: GPU 依赖扫描。扫描目标源码中的设备、构建、计算与通信依赖，生成带行号的清单。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：扫描目标源码中的设备、构建、计算与通信依赖，生成带行号的清单。
- **输入与前置条件**：目标 revision 与root。
- **工作流程**：按模板准备输入，运行 gpu-dependency-audit，复查源码位置、调用链、替代路径。
- **验证**：文本命中只代表线索。动态导入、扩展库和生成代码要另查，零命中不证明可移植。
- **交付证据**：files、hits，按文件和行号复查。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# GPU 依赖扫描

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration gpu-dependency-audit case.json > gpu-dependency-audit.json`。路径按当前工作目录解析。
3. 从构建入口和实际调用链筛掉测试、注释与死代码。按调用频次和阻塞范围排序。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。
