---
name: migration-report
description: 按预先声明的迁移验收项汇总 JSON 证据并生成报告。
---

<!-- BEGIN LOCAL CONTRACT -->
# migration-report

## 职责边界

只复核已有结果。缺测、配置不匹配与执行失败分别呈现，不启动迁移任务。

## 输入条件

目标 revision、required、results。按用例验收时为每项指定唯一 id、skill 和原始 config 路径。

## 执行步骤

冻结必测清单，按用例收集证据，核对版本和配置摘要后汇总状态。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration migration-report case.json > migration-report.json`。路径按当前工作目录解析。加 --markdown 可直接输出 Markdown，重定向到 .md 文件。
3. 运行前按[多用例模板](templates/cases.json)冻结 required。每步将 CLI 输出保存为独立 JSON，再按 id 将文件路径填入 results。核对每项 Pinned、状态和原因，记录回退点。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

缺项保持 not_run。对绑定配置的多机或 MoE 实测核对各 rank、原始计时与所需长稳时长。日志真实性和启动器退出码另查。

## 交付内容

按 required 顺序给出 checks 和 Markdown，保留证据路径、摘要核对状态和缺测原因。
<!-- END ACCEPTANCE -->
