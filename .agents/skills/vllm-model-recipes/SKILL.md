---
name: vllm-model-recipes
description: 检索、核对或更新适用于目标版本的 vLLM 模型配方。
---

<!-- BEGIN LOCAL CONTRACT -->
# vllm-model-recipes

## 职责边界

交付候选配置和适用条件。配方不代表设备能力、实测结果或服务启动授权。

## 输入条件

模型 ID 与 revision、vLLM 版本、设备与显存、精度、上下文和并发目标。

## 执行步骤

查询时使用对应模型变体的已解析 JSON。创建或更新配方时才修改源 YAML，分别核对变体、硬件与策略覆盖项。
<!-- END LOCAL CONTRACT -->

1. 从[配方索引](https://recipes.vllm.ai/models.json)按完整模型 ID 定位对应变体的 `json` 路径，避免将说明页、父配方或 YAML 当作输入。保存到本地后，从本仓根目录用[读取工具](../../../autoresearch/tools/read-vllm-recipe.sh)检查硬件、依赖和已知限制。

   ```bash
   recipe=/path/to/recipe.json
   bash autoresearch/tools/read-vllm-recipe.sh "$recipe"
   bash autoresearch/tools/read-vllm-recipe.sh "$recipe" prerequisites troubleshooting
   ```

   标题前缀匹配忽略大小写，包含子节，跳过代码围栏中的示例标题。未找到目标时检查命令退出码和 `guide_sections`。

2. 逐项核对目标版本的 CLI 参数、并行切分、KV 容量、量化后端和精度要求。沿用真实配置源，禁止在文档中复制令牌。
3. 更新配方时对照配置解析结果和受影响文档。未实测的容量与吞吐明确标注待验证。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

核对官方配置来源、硬件/拓扑和验证状态，查询不启动服务。改写 recipe 需目标环境验证。

## 交付内容

配方路径、版本差异、参数依据和待验证项。
<!-- END ACCEPTANCE -->
