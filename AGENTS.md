# 仓库开发指令

本仓库为 `agent-rsi-infra`，提供面向 Coding Agent 递归自我改进（RSI）的共享工程规范、Skills、工具适配与验证流程。没有训练、推理或 Kernel 业务实现；相关资料用于指导目标项目中的工作。

## 目录与事实来源

- `.agents/` 只存放说明、配置、许可和静态资源，不放实现代码或指向代码的链接。Skill 工具代码统一维护在 `autoresearch/`。
- `.agents/README.md`：资源索引；`.agents/roles/`：通用角色源文件。
- `.agents/skills/`：共享 Skills，保留发现名、调用限制和附属资源。署名、上游文件与版本集中在 `docs/skill-catalog.md`。
- `.agents/local-skill-contracts.json`：本仓 Skill 使用契约和依赖的源文件。
- `.codex/`：Codex 专用角色注册与生成适配。
- `.claude/`：Claude 专用角色适配、Skills 链接、Hooks、脚本与配置示例。
- `AGENTS.md`、`CLAUDE.md`、`GEMINI.md`：客户端入口，不复制通用规范正文。
- `scripts/check.py`：本地与 CI 共用的检查入口；`scripts/sync_skills.py` 生成各 Skill 的契约区块和清单索引，保留清单的手写来源附录。
- `autoresearch/`：集中维护本仓 Skill 的可执行代码，目录和命令见 [工具索引](autoresearch/README.md)。
- `autoresearch/common/`：跨工具共享的 JSON 读写、输入校验、统计与判定规则，只依赖 Python 标准库。领域专用逻辑留在各自模块。
- `autoresearch/ascend/`：迁移检查、通信计划、HCCL 和 MoE 采集分析。根目录保留 `ascend_migration.py` 和 `ascend_moe_profile.py` 命令入口。
- `autoresearch/performance/layouts/`：并行布局搜索、HyperParallel 规划和解析器验证。
- `autoresearch/workflow/`：场景路由、实验账本、基准和任务报告。
- `autoresearch/performance/`：按 training、serving、kernels、RL 分域的离线记录汇总，以及记录校验和 findings。`autoresearch/profile_analyzer/` 负责 PyTorch trace 分析。
- `tests/`：布局、技能发现与隔离运行回归。
- `docs/`：规划、部署和调研资料。

本文件是共享开发指令的唯一来源；所有路径以仓库根目录为基准。

## 工作要求

- 先读取任务材料与目标仓库指令，再选择并加载适用 Skill，最后分析和实现；修改前核对现有实现、调用路径与相关测试，控制变更范围。
- 修改共享规范时同步检查各客户端入口，不假设它们有相同的加载与继承行为。
- 沿用现有结构并显式管理状态；注释解释不直观的约束，避免一次性的小包装和无关重构。
- 只为当前需求增加抽象、配置和回退路径；版本差异用明确的版本或能力契约表达，避免用 `hasattr` / `getattr` 掩盖接口不匹配。
- 修改有意重复的逻辑时，搜索所有副本并核对受影响的实现；语义相同的部分同步修复，必要差异说明原因。不为保持一致而复制已知缺陷。
- 生成文件先查找模板和生成命令，修改源文件后重新生成，不直接修补生成结果。
- 运行时输入校验使用显式异常，不依赖会被 `python -O` 移除的 assert；测试断言沿用现有框架。
- Python 格式和静态检查以 `pyproject.toml` 为准；Shell 运行语法检查与 shellcheck。
- 引入 Skill 时核对完整资源与许可，按 docs/skills.md 的格式改写，保留相对路径和必要声明。
- 修改 Hooks 或通知时，用隔离测试替换网络、桌面和语音命令。
- `.claude/settings.example.json` 是可选模板。启用前按目标环境选择 Hook 事件与状态栏；不将其内容自动复制为活动配置。
- 用户可见的路径、命令或部署方式变化，同步更新 README、部署文档及测试。
- 报告实际命令、结果、未运行项及原因；未经测量不宣称性能收益。

## 环境与验证

- 优先使用用户或项目已选定的解释器。工具不可用时检查项目及父目录的 `.venv`，明确缺少什么，不静默切换环境或全局安装依赖。
- 回归测试从真实失败构造，放到已有的相关测试文件，验证修复前失败、修复后通过；设备和模型依赖按影响说明。
- 测试优先通过公开接口使用真实对象和最小代表性输入，避免绕过初始化或用手工拼装对象替代真实契约。外部网络、桌面和语音等不可在测试中直接运行的边界使用替身；纯函数或无法经公开接口确定性覆盖的行为可单独测试。
- 临时实验使用独立临时目录；诊断文件用唯一名称，避免覆盖已有结果。面向远程任务时提供日志或可提取的结构化产物，不只依赖开发机上的文件。
- 检查 CI 时确认完整的当前提交结果；优先使用 `gh pr checks` 或正确分页的 API，不能把截断的检查列表当作通过。

## 协作与提交

- 默认使用简洁中文，技术标识保留原文。
- 提交信息采用 `type(scope): description`；按变更选择 `feat`、`fix`、`docs`、`refactor`、`test` 或 `chore`。
- 仅在用户要求时提交；默认创建新提交，不擅自 amend、不跳过提交钩子、不强制推送 main/master。改写或拆分已有提交时保留其来源和 PR 元数据 trailers。
- 不提交密钥；修改活动设置或 Hooks 时遵循用户授权范围。

## 常用检查

从仓库根目录运行：

```bash
python3 scripts/check.py --check
pre-commit run --all-files
```

默认或 `--check` 只检查源码。需要自动修复 Python 风格时显式运行 `python3 scripts/check.py --fix`；它先应用安全 Ruff 修复和格式化，再完整检查。不要额外引入 Black/isort 等独立配置。

Shell 检查按变更文件运行 `bash -n` 与 `shellcheck`；缺少工具应说明，不算通过。pre-commit 的 `--all-files` 处理 Git 跟踪文件，新文件还应单独检查。

## 领域任务

修改训练、RL、推理、Kernel 或编译器行为时，读取目标仓库指令，按 [任务路由](docs/skills.md) 选择适用 Skill，参考 `docs/validation.md#validation` 中的验证要求选择检查范围。配置与普通文档修改不因此要求 GPU 或模型评测。

## 进一步阅读

- `CONTRIBUTING.md`：贡献、验证与有证据的流程改进。
- `docs/clients.md`：工具入口与部署。
- `docs/validation.md#validation`：领域工程实践与验证要求。
