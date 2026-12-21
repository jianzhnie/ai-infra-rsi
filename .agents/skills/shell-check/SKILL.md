---
name: shell-check
description: 检查指定 Shell 文件、目录或 Git 工作区的语法与静态问题。
metadata:
  version: 1.0.0
  author: Robin
  platforms:
  - linux
  - macos
  - windows
  tags:
  - Check
  - Skill
  - Shell
  - Lint
  - Static-Analysis
  related_skills: []
---

<!-- BEGIN LOCAL CONTRACT -->
# shell-check

## 职责边界

只做语法和 ShellCheck 检查。网络、桌面、通知等运行行为需隔离测试。

## 输入条件

待检查路径或当前 Git 工作区，Bash 和 ShellCheck 的可用状态。

## 执行步骤

按目标范围选择文件、目录或仓库模式。
<!-- END LOCAL CONTRACT -->

从本仓根目录运行 [check-shell-scripts.sh](../../../autoresearch/tools/check-shell-scripts.sh)，不要临时重写文件收集与汇总逻辑：

```bash
bash autoresearch/tools/check-shell-scripts.sh [file-or-directory]
```

- 显式文件只检查该文件；目录递归检查 `.sh`。无参数时检查当前 Git 仓库中已跟踪及未跟踪、未忽略的 `.sh` 文件。
- 检查其他仓库时，在目标仓库中用本脚本的绝对路径调用。路径按调用目录解释；默认仓库模式从 Git 根运行。脚本使用 NUL 分隔，支持空格和换行文件名。
- 每项失败后继续。缺少 shellcheck 时仍执行语法检查，汇总为跳过并返回非零；没有选中脚本或目标无效时同样不报告通过。
- 根据实际输出报告文件数、失败和跳过项。检查通过不代表脚本运行行为已验证；行为变化还需相关回归测试。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

执行 bash -n 与 shellcheck，缺工具/无有效输入不算通过，汇总每项失败和退出状态。

## 交付内容

实际命令、文件总数、失败位置、跳过原因和退出码。
<!-- END ACCEPTANCE -->
