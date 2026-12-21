---
name: pytorch-to-ascend
description: 对 torch.cuda 调用和显式设备常量生成可审查的迁移补丁。
---

<!-- BEGIN LOCAL CONTRACT -->
# pytorch-to-ascend

## 职责边界

处理代码级设备迁移线索。后端注册和自定义算子分别转框架、算子迁移。

## 输入条件

目标 revision 和 source。

## 执行步骤

对生成的每个替换点核对设备初始化、流语义和原后端兼容性。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration pytorch-to-ascend case.json > pytorch-to-ascend.json`。路径按当前工作目录解析。
3. 在独立目标分支核对 torch_npu 初始化、local rank 与插件入口。审查 diff 后应用，分别跑 eager、图模式及原后端回归。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。补丁使用示例文件名，先核对目标文件及上下文。

关联流程见 [port-framework-to-ascend](../port-framework-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

禁止替换字符串日志、注释或所有 cuda 标识。别名、硬编码 ordinal、AMP 和自定义扩展需人工处理。

## 交付内容

proposed、diff、edits，零编辑时人工审计。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
