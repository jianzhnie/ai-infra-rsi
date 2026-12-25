# 客户端部署与兼容性

本仓库提供共享指令、Skills、角色适配和可选 Hooks，不提供 Agent Runtime。目录存在、静态检查和真实客户端加载是不同验证层级。

## 共享资源

保留完整的 `autoresearch/` 目录。原有 `python3 -m` 命令不变，直接导入内部模块的工具需同步调整路径。

| 原模块（相对 autoresearch） | 当前模块 |
| --- | --- |
| `ascend_hccl`、`ascend_moe` | `ascend.hccl_exchange`、`ascend.moe_forward` |
| `ascend_moe_profile.trace_steps`、`collect`、`analyze` | `ascend.moe_trace` 下的同名函数 |
| `performance.parallel`、`performance.planning`、`performance.hyperparallel` | `performance.layouts.search`、`performance.layouts.hyperparallel_plan`、`performance.layouts.parser_check` |
| `performance.onboarding`、`performance.logs`、`performance.updates` | `performance.model_preflight`、`performance.log_adapters`、`performance.training_sweep` |
| `performance.serving.requests.summarize_curve` | 使用公开入口 `performance.serving.summarize_curve`，实现位于 `performance.serving.curve` |
| `performance.metrics` | 负载分布移至 `performance.training`，区间合并移至 `common.stats` |

运行[模型接入与配置筛选示例](../autoresearch/README.md#模型接入与配置筛选)时一并保留对应 Skill 的 `references/`、`templates/` 和同版本的 `autoresearch/`。合成筛选示例仅需 Python 3.10+ 标准库。目标解析器 hp-parser 另需固定版本的 HyperParallel 及其依赖。

- `AGENTS.md` 是通用开发指令唯一来源，`.agents/skills/` 是 Skills 唯一来源。
- 本仓 Skill 的使用边界和依赖维护在 `.agents/local-skill-contracts.json`。在仓库根目录运行 `python3 scripts/sync_skills.py`，同步正文和清单索引。清单下半部分由人工维护，不能删除后重新生成。分发时一并保留[来源与独立条款](skill-catalog.md#上游参考)、[根许可](../LICENSE)和相关 NOTICE。
- 使用带工具的 Skill 时，部署同一版本的 `.agents/` 和 `autoresearch/`，保留两者的同级关系。旧版 Skill 目录中的 `scripts/` 和 `benchmarks/` 路径已迁移，命令见[工具索引](../autoresearch/README.md)。从仓库根目录运行模块命令。
- 部署数值基准时保留 `define-accelerator-reference/references/` 下的四组模板和指南。PyTorch 补丁和迁移回归的资源随 `port-framework-to-ascend` 和 `compare-performance-runs` 部署。使用[原始窗口复算](validation.md#从原始窗口复算)时保留 `compare-performance-runs/templates/benchmark-windows.json`，同步部署 `autoresearch/common`、`performance` 与 `workflow`。旧入口迁移见[任务路由](skills.md#入口合并与分工)。
- 迁移时保留隐藏目录和符号链接；不支持链接的环境需使用客户端支持的导入或副本同步方案。
- 目标项目的模型、GPU、框架依赖和权限由目标环境管理，本仓库不自动安装或启动它们。

离线数值诊断已从单文件脚本迁移到 `python3 -m autoresearch.numerics`。部署时同时保留 `autoresearch/numerics/` 与 `autoresearch/common/`，使用方法见[离线数值诊断](../autoresearch/README.md#离线数值诊断)。

微基准模板共用矩阵用例和统计模块，请保留完整的 `autoresearch/`，按[微基准命令](../autoresearch/README.md#gpu-微基准)使用 `python3 -m` 或 `torchrun --module`。

[GPU 微基准](../autoresearch/README.md#gpu-微基准)的离线复算需要同版本的 `autoresearch/benchmarks`、`performance` 和 `common`。采集用目标环境的 PyTorch，CUPTI 另需 FlashInfer，多卡模板另需 vLLM、NCCL 和对称内存支持。`--output` 只由 rank 0 保存原始 JSON，默认表格另需 pandas。部署 `workflow.benchmark --microbenchmark` 时同时保留[绑定样例](../.agents/skills/kernel-microbenchmark/templates/binding.json)及同目录的输入文件。合并 `--profile` 示例还需保留原始 GPU trace 的相对路径。

场景、实验、基准和任务报告从 `autoresearch.workflow` 下的模块运行，离线指标使用 `python3 -m autoresearch.performance`。两者依赖完整的 [common 公共模块](../autoresearch/README.md#公共模块)，运行这些工具无需部署仓库根目录的 `scripts/`。留出任务对照使用 `python3 -m autoresearch.workflow.transfer`，与同一版本的[计划模板](../.agents/skills/improve-optimization-skills/templates/transfer-plan-v2.json)配套。命令只依赖 Python 标准库，[合成示例](validation.md#复算合成示例)另外使用 jq 拼装输入。

Ascend 专项使用 `python3 -m autoresearch.ascend_migration`。离线规划和汇总只依赖标准库。设备检查使用目标环境的 PyTorch 与 torch_npu，HCCL 还需同一环境的 torchrun 和可见 NPU。分配设备后，核对宿主机占用、容器映射和逻辑编号，按[单机验证示例](../autoresearch/README.md#单机-hccl-验证与多用例报告)启动。

[多机验证](../autoresearch/README.md#跨节点-hccl-与-moe-前向)要求每台机器的容器主机名不同、进程数相同、主节点地址可达。各节点从相同代码和配置启动，工具不调度远程节点。共享目录使用同一任务路径和分节点日志。归档时保留原始配置、全局结果、各启动器退出码和日志。异地复核需更新清单中的文件路径。

[HCCL 尾延迟采集](../autoresearch/README.md#双节点-16-rank-尾延迟)另用 `python3 -m autoresearch.ascend_moe_profile collect`，依赖目标环境的 torch_npu.profiler Level1 和每个 rank 独立可写的输出目录。离线 `analyze`、`manifest` 及[昇腾 MoE 原始诊断](validation.md#昇腾-moe-原始诊断)只依赖标准库，需要配置、各 rank 的 metadata.json 和完整的 trace_view.json。容器生成的文件应对分析用户可读。图回放另要求 torch.npu.NPUGraph 和图内 HCCL，默认仍为 eager。 [双热点对照](../autoresearch/README.md#动态路由和同步对照)需要为两套路由保留独立图和设备缓冲。

通用 PyTorch trace 分析从 `python3 -m autoresearch.profile_analyzer` 运行。离线指标和 trace 分析均依赖 `autoresearch/common/stats.py`，部署时保留整个 `autoresearch/` 目录。Kernel 归因、CUDA Graph 显示整理和 Markdown 汇总分别使用 `triage`、`compact`、`bundle` 子命令，三者只依赖 Python 标准库。查看主命令和子命令的帮助无需 NumPy。直接导入内部函数的脚本请将 `cli.analyze_path` 和 `cli.load_run` 迁到 `rank_analysis` 下的同名函数。`compact.compact_trace` 与 `compact.merge_pp_traces` 继续可用。GPU 多 rank 分析和 GPU 清单的 `diagnose` 需要 NumPy。使用 `workflow.benchmark --profile` 时保留完整的 `autoresearch/`，以及 `llm-torch-profiler-analysis/templates/` 和 `compare-performance-runs/templates/` 之间的相对位置。独立基准和命令帮助仍只依赖标准库。参见[诊断与绑定示例](validation.md#从原始-trace-复核瓶颈)。

更新工具时一并部署新增的步时、报告和泳道模块。原有 `decompose.Rank`、`decompose.v1_compat`、`report` 报告函数和 `rank_analysis.run_json` 入口保留。分析缓存键新增 Kernel 和空闲间隔的保留上限，首次使用会重建旧分析缓存。原始 trace 和解析缓存无需删除。

## Claude Code

- `CLAUDE.md` 通过 `@AGENTS.md` 导入共享指令。
- `.claude/skills` 链接共享 Skills，`.claude/agents/` 由共享角色生成。
- Hooks 与状态栏按需从 `.claude/settings.example.json` 合并到目标设置，不自动启用通知、权限豁免或外部服务。
- Hook 脚本按 `.claude/hooks/` 和 `.claude/scripts/` 部署；`notifications/common.sh` 是库，不单独注册。

## Codex

- 根 `AGENTS.md` 提供指令，`.codex/config.toml` 注册角色，`.codex/agents/*.toml` 保存生成适配。
- 角色配置不预设模型、网络或权限豁免；性能分析角色声明只读 sandbox，其他角色继承运行环境。
- 修改 `.agents/roles/` 后在开发环境运行 `python3 scripts/sync_agents.py`，用 `--check` 检查漂移。生成器和 Skill 检查共用 `scripts/agent_metadata.py` 与 PyYAML。Codex 角色从自身目录直接引用共享 Skills，Claude 角色使用 `.claude/skills` 链接。
- 同步前先检查所有目标。缺少角色源目录、输出目录被重定向或同名手写配置占用目标时，生成器停止写入。手工维护的客户端配置需在目标项目自行合并，保留仓库生成标记的文件由生成器管理。

## Gemini

`GEMINI.md` 使用 `@AGENTS.md` 作为入口。导入语法、Skills 发现和角色机制需在目标版本实测；本仓库未提供专用角色或 Hook 适配。

## 能力与验证矩阵

状态只描述本仓库配置的验证程度：`declared` 表示提供资源，`static-checked` 表示路径/格式/生成一致，`client-tested` 表示精确版本的真实加载证据，`not-tested` 表示未验证，`unsupported` 必须具有明确版本依据。

| 客户端 | 共享指令与 Skills | 角色与 Hooks | 真实客户端状态 |
| --- | --- | --- | --- |
| Claude Code | static-checked：入口、链接、索引与资源 | static-checked：生成适配、模板和隔离 Hook 回归 | not-tested |
| Codex | static-checked：根指令和共享资源 | static-checked：TOML 与生成一致；无 Codex Hook 适配 | not-tested |
| Gemini | 入口存在；导入与发现机制待核实 | 无专用角色或 Hook 适配 | not-tested |

静态检查可重放：

```bash
python3 scripts/sync_agents.py --check
python3 -m pytest tests/test_layout.py tests/test_runtime.py tests/test_skills.py -q
```

## 最小加载 Smoke Test

在独立临时工作区记录客户端精确版本、OS、项目 revision/diff、配置和信任状态，不修改个人全局配置：

1. 用无副作用标记确认共享指令在新会话实际加载。
2. 通过客户端真实发现机制调用临时 Skill；仅查看文件或内置技能列表不算通过。
3. 区分角色“可见”和实际委派执行，分别记录。
4. 只测试选定 Hook 事件，以临时文件和通知替身核对参数及退出行为。
5. 保存命令、日志、限制和未测项，清理本次临时资源。

适配或客户端版本变化后重跑受影响检查；旧记录不能自动升级为当前版本的 `client-tested`。证据格式见[验证与性能证据](validation.md)。

## 本地与 CI 验证

```bash
python3 scripts/check.py --check
pre-commit run --all-files
```

开发依赖安装见根 [README](../README.md#本地检查)。这些命令验证仓库自身，不替代真实客户端、模型或设备验证。
