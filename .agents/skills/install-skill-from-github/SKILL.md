---
name: install-skill-from-github
description: 从明确指定的 GitHub 仓库与路径安装 Skill 并核验来源。
---

<!-- BEGIN LOCAL CONTRACT -->
# install-skill-from-github

## 职责边界

负责下载和静态检查。接入共享清单、执行附属程序和授予权限分别处理。

## 输入条件

明确的仓库、路径、版本、目标目录及安装授权。

## 执行步骤

先区分独立安装和纳入本仓共享目录。共享迁入先在独立目录审查，再整理入口与附属资源。
<!-- END LOCAL CONTRACT -->

使用 [install.py](../../../autoresearch/skill_installer/install.py)。从本仓根目录运行，默认安装到 `.agents/skills/`；不写入用户的 `~/.codex/skills`。

### 输入与运行

接受仓库与路径，或 GitHub `tree` / `blob/.../SKILL.md` 链接：

```bash
python3 -m autoresearch.skill_installer.install \
  --repo owner/repository --path path/to/skill --ref <commit-or-ref>

python3 -m autoresearch.skill_installer.install \
  --url https://github.com/owner/repository/blob/main/path/to/skill/SKILL.md
```

URL 中包含版本时，额外传入的 `--ref` 必须与之相同。下载请求只在初始受信地址使用令牌，重定向不转发认证头。优先固定用户指定版本，需要可复现快照时使用完整 commit SHA。分支名含 `/` 时，使用 `--repo`、`--path`、`--ref` 分别传参，避免 URL 的分支与路径边界歧义。

- `--path` 可传多个目录，或以 `SKILL.md` 结尾的路径；仓库根技能使用 `--path SKILL.md --name <skill-name>`。
- `--dest` 显式指定其他技能集合目录；相对目标路径按调用目录解释。
- `--name` 仅用于单个技能，不改写其 Frontmatter；需要改名时同步核对发现名称，不能假装原文未变。
- `--method auto|download|git`：默认先下载 ZIP，401/403/404 时尝试 Git HTTPS/SSH。私有下载读取 `GITHUB_TOKEN` 或 `GH_TOKEN`，Git 使用已有凭证；不要输出凭证。

### 安装边界

先检查上游技能内容、附属文件、许可和工具依赖。安装会复制完整技能目录（不复制 `.git`），不会安装第三方工具、启用 Hooks、改写权限或执行下载的脚本。

目标已存在（含失效链接）、路径越界、目录链接或指向技能外的文件链接均拒绝。批量任务先验证所有来源，再写入；失败时回滚本次创建的技能目录，不覆盖原有内容。

如果技能没有自带许可，脚本尝试保留仓库根的 `LICENSE`、`LICENSE.txt` 或 `COPYING`，并保留根 `NOTICE`。额外许可或技能外引用需人工检查，不能把自动复制当作完整许可审查。

每个技能生成 `INSTALL_SOURCE.json`，记录仓库、路径、请求版本与可确认的 commit。下载可变分支时 `resolved_commit` 可能为 `null`，不得将其描述为固定快照。来源自带同名文件时停止，避免覆盖其元数据。

### 完成迁入

纳入共享目录时核对相对资源与依赖，按[维护流程](../../../docs/skills.md)在清单中登记源文件和提交，集中保留许可与署名。核对同一来源的仓库、路径与完整提交，避免把多个上游条目拼成一个快照。安装器原始副本及安装记录留在暂存目录。

报告安装位置、版本、改动和未验证范围。下轮可发现新技能；实际客户端加载按其发现与显式调用策略确认。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

检查完整资源、许可、路径与来源，运行结构和相关离线安装器回归。不执行下载代码。

## 交付内容

安装路径、版本与校验信息、保留的资源、未验证依赖及客户端发现状态。
<!-- END ACCEPTANCE -->
