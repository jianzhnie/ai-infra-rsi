---
name: pytorch-to-ascend
description: PyTorch 设备移植。生成针对 torch.cuda 运行时和显式设备常量的可审查补丁。
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：生成针对 torch.cuda 运行时和显式设备常量的可审查补丁。
- **输入与前置条件**：目标 revision 与source。
- **工作流程**：按模板准备输入，运行 pytorch-to-ascend，复查插件、图执行和回退。
- **验证**：禁止替换字符串日志、注释或所有 cuda 标识。别名、硬编码 ordinal、AMP 和自定义扩展需人工处理。
- **交付证据**：proposed、diff、edits，零编辑时人工审计。保留配置、退出码和证据。
<!-- END LOCAL CONTRACT -->

# PyTorch 设备移植

## 执行步骤

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration pytorch-to-ascend case.json > pytorch-to-ascend.json`。路径按当前工作目录解析。
3. 在独立目标分支核对 torch_npu 初始化、local rank 与插件入口。审查 diff 后应用，分别跑 eager、图模式及原后端回归。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。补丁使用示例文件名，先核对目标文件及上下文。

关联流程见 [port-framework-to-ascend](../port-framework-to-ascend/SKILL.md)。
