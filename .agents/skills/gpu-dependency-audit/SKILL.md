---
name: gpu-dependency-audit
description: 静态定位源代码中的设备、编译、算子和通信依赖。
---

<!-- BEGIN LOCAL CONTRACT -->
# gpu-dependency-audit

## 职责边界

记录依赖位置及待核查的动态分支。运行环境盘点和后端替换分别进入对应迁移阶段。

## 输入条件

目标 revision 和 root。

## 执行步骤

按构建、导入和执行时机分类，先找阻塞目标后端加载的依赖。
<!-- END LOCAL CONTRACT -->

1. 阅读[原理与边界](references/guide.md)，复制[输入示例](templates/config.json)为任务目录下的 `case.json`。替换样例值，填写与其他步骤相同的 revision。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration gpu-dependency-audit case.json > gpu-dependency-audit.json`。路径按当前工作目录解析。
3. 从构建入口和实际调用链筛掉测试、注释与死代码。按调用频次和阻塞范围排序。
4. 用[验收单](templates/acceptance.md)记录结果。退出 0 表示本步骤完成，1 表示输入错误或检查失败，2 表示缺测。无有效 JSON 时保留 stderr 并修正输入。

关联流程见 [port-infra-to-ascend](../port-infra-to-ascend/SKILL.md)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

文本命中只代表线索。动态导入、扩展库和生成代码要另查，零命中不证明可移植。

## 交付内容

files、hits，按文件和行号复查。保留配置、退出码和证据。
<!-- END ACCEPTANCE -->
