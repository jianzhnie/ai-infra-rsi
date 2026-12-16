---
name: shell-check
description: 检查 Shell 脚本语法（bash -n）并执行静态分析（shellcheck）。用法为 /shell-check [file_or_dir]；默认检查当前 Git 仓库中已跟踪及未跟踪且未被忽略的 .sh 文件。
license: Apache-2.0
metadata:
  version: 1.0.0
  author: Robin
  platforms: [linux, macos, windows]
  tags: [Check, Skill, Shell, Lint, Static-Analysis]
  related_skills: []
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按 shell-check 的 SKILL.md description 和正文选择任务；排除正文未支持的框架与运行模式，不用于无关改动。
- **输入与前置条件**：读取目标代码 revision、任务输入与项目指令；依赖、设备和允许操作以该 Skill 正文为准，缺失时报告而非自动安装。
- **工作流程**：先读取 skills/shell-check/SKILL.md，只加载其与当前任务相关的附属参考，遵守本地适配和用户授权。
- **验证**：执行 bash -n 与 shellcheck，缺工具/无有效输入不算通过，汇总每项失败和退出状态。
- **交付证据**：交付准确命令、结果、代码版本、日志/产物位置、适用设备及未执行项和原因；纯分析报告证据来源与覆盖范围。
<!-- END LOCAL CONTRACT -->

# Shell 检查

从本仓根目录运行 [check-shell-scripts.sh](../../../autoresearch/tools/check-shell-scripts.sh)，不要临时重写文件收集与汇总逻辑：

```bash
bash autoresearch/tools/check-shell-scripts.sh [file-or-directory]
```

- 显式文件只检查该文件；目录递归检查 `.sh`。无参数时检查当前 Git 仓库中已跟踪及未跟踪、未忽略的 `.sh` 文件。
- 检查其他仓库时，在目标仓库中用本脚本的绝对路径调用。路径按调用目录解释；默认仓库模式从 Git 根运行。脚本使用 NUL 分隔，支持空格和换行文件名。
- 每项失败后继续。缺少 shellcheck 时仍执行语法检查，汇总为跳过并返回非零；没有选中脚本或目标无效时同样不报告通过。
- 根据实际输出报告文件数、失败和跳过项。检查通过不代表脚本运行行为已验证；行为变化还需相关回归测试。
