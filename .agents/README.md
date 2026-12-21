# Agent 资源索引

共享开发指令见根目录 [AGENTS.md](../AGENTS.md)。按任务选择 Skill 时，先查[任务路由](../docs/skills.md)。

| 路径 | 内容 | 修改后执行 |
| --- | --- | --- |
| `roles/` | 通用角色定义 | `python3 scripts/sync_agents.py` |
| `skills/` | 共享 Skill、任务模板和参考资料 | `python3 scripts/sync_skills.py` |
| [local-skill-contracts.json](local-skill-contracts.json) | 本仓 Skill 的使用边界、维护状态与依赖关系 | `python3 scripts/sync_skills.py` |

以上命令从仓库根目录运行。Skill 同步会更新各 `SKILL.md` 的契约区块和[清单索引](../docs/skill-catalog.md)。

## 命名约定

- roles/ 使用职责名，例如 debugger、performance-analyzer；skills/ 使用任务名，框架专用流程带框架前缀，例如 vllm-model-recipes、sglang-code-cleanup。
- 文件夹与 Markdown 参考使用 kebab-case，Python 脚本使用 snake_case。参考文件名说明内容，例如 strict-review-checklist.md、experiment-records.md。
- Skill 参考资料放入 `references/`。本仓维护的 Python 和 Shell 工具按用途归入 [autoresearch](../autoresearch/README.md)，在技能正文中链接实现并给出从仓库根目录执行的命令。
- Skill 目录名与 Frontmatter 的 name 一致。入口按[维护规范](../docs/skills.md#skill-最小契约)组织，保留附属资源的相对路径。

## 资源索引

路径相对本文件。Skill 的任务分工、原始文件版本和署名见[清单](../docs/skill-catalog.md)。

| 名称 | 文件 | 用途 |
| --- | --- | --- |
| debugger | [角色](roles/debugger.md) | 复现、定位和修复问题 |
| performance-analyzer | [角色](roles/performance-analyzer.md) | 根据性能测量分析瓶颈 |
| context | [脚本](../.claude/hooks/session/context.sh) | 初始化会话，compact/resume 时保留已有记录 |
| record-event | [脚本](../.claude/hooks/logging/record-event.sh) | 命令、Agent、配置及异常日志 |
| guard-tool | [脚本](../.claude/hooks/tools/guard-tool.sh) | 工具调用前的补充拦截 |
| format-file | [脚本](../.claude/hooks/tools/format-file.sh) | 编辑后的 pre-commit 与 Shell 检查 |
| notify | [脚本](../.claude/hooks/notifications/notify.sh) | 可选桌面、语音与 Server酱通知 |
| summarize | [脚本](../.claude/hooks/session/summarize.sh) | 可选会话摘要通知 |
| status-line | [脚本](../.claude/scripts/status-line.sh) | 上下文用量、模型与 Git 状态 |
| settings | [设置示例](../.claude/settings.example.json) | 可选 Hook 事件绑定与状态栏 |

Claude 角色适配生成到 `.claude/agents/`，Codex 角色配置生成到 `.codex/agents/`；Skills 仍通过 `.claude/skills -> ../.agents/skills` 共享。角色修改后运行 `python3 scripts/sync_agents.py`，禁止手工修改生成文件。工程与提交约定由根 `CLAUDE.md` 导入 `AGENTS.md`。

`code-reviewer` 与两档清单统一维护在 `.agents/skills/code-reviewer/`，通过 `skills` 链接供 Claude 使用；不再维护重复 Agent。

## 维护状态与验证边界

`active` 表示当前维护并接受缺陷反馈；`experimental` 表示适用边界仍在试用；`deprecated` 必须注明替代入口与退出计划。状态不代表任务成功率或真实客户端兼容性。目前未标记弃用资源，领域 Skills 按 experimental 管理，待真实任务报告支持后逐项调整。

目标客户端为 Claude Code、Codex，以及待核实发现机制的 Gemini；精确版本与逐能力状态统一维护在[兼容矩阵](../docs/clients.md#能力与验证矩阵)，此处不重复版本事实。各资源的真实客户端版本和最近真实任务验证日期均未记录；静态检查日期见兼容矩阵，不能代替任务执行日期。

共享角色、Claude Hooks 与设置模板为 active；生成适配随源文件维护。角色执行、Hook 事件和通知的真实验证仍按兼容矩阵分别记录。通知可选依赖桌面命令或外部服务，不能由隔离测试推定已接通。

[使用样例](../docs/skills.md#使用样例)提供任务输入、反例与交付要求。维护进展以可复现失败、回归结果、真实任务证据和兼容性记录衡量，不以 Skill/角色数量、Prompt 长度或配置文件数衡量。

## 部署

参见 [部署说明](../docs/clients.md)。`settings.example.json` 仅保留 Hooks 和状态栏，不预设模型、权限豁免、插件或外部工具授权；选择需要的事件再合并到目标设置。

- `.claude/hooks/notifications/common.sh` 随脚本部署，不单独注册为 Hook。
- 基础依赖为 Bash、Git、jq；格式检查使用 pre-commit 和 shellcheck。
- 通知密钥从目标项目 `.claude/.env` 的 `SCT_SENDKEY` 读取，不执行该文件内容。无密钥时不发送网络通知。
- 测试替换 curl、osascript 和 say，不发送真实通知。真实客户端加载与事件触发需另行确认。
- `guard-tool` 仅补充已定义的拦截，不是完整的 Shell 安全边界。

## 维护来源

本地脚本、状态栏和原始设置可追溯到仓库 Git 历史，如 `80faff2`、`a241329`、`1cf2354`、`65be515`、`f52ed88`。共享资源保留各自署名与许可；不因目录迁移改写来源。
