---
name: migration-report
description: 迁移报告。汇总指定步骤的 JSON 结果，输出 Markdown，保留失败、缺测及证据路径。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：汇总指定步骤的 JSON 结果，输出 Markdown，保留失败、缺测及证据路径。
- **输入与前置条件**：目标 revision 与required、results。
- **工作流程**：按模板准备输入，运行 migration-report，复查分层状态、回滚版本。
- **验证**：报告只汇总指定检查，不能把离线模板通过解释成设备验收。缺项保持 not_run。
- **交付证据**：markdown，按 required 顺序显示每项证据。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# 迁移报告

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration migration-report case.json > migration-report.json`。路径按当前工作目录解析。加 --markdown 可直接输出 Markdown，重定向到 .md 文件。
3. 在运行前冻结 required 清单。每步将 CLI 输出保存为独立 JSON，再将文件路径填入 results。记录版本、输入摘要和回退点。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。
