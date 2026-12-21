---
name: onboard-model
description: Preflight a new Hugging Face model against a training or serving loader. Check architecture, configuration and checkpoint key coverage, then plan reference and distributed tests. No checkpoint execution or hardware compatibility certification.
license: Apache-2.0
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：新架构接入训练或推理框架时，核对 HF 配置、分片索引与加载器映射。
- **输入与前置条件**：固定源和目标版本，提供 config、weight_map、目标参数名与融合映射。
- **工作流程**：离线键覆盖检查 → 原生加载路径 → 数值参考 → 训练或推理专项 → 分布式回归。
- **验证**：构造漏键、重复、错配和融合映射用例，运行时结果按目标设备另验。
- **交付证据**：配置差异、未覆盖键、分片统计、运行时验证清单和未执行原因。
<!-- END LOCAL CONTRACT -->

# 新模型接入

先确定目标是训练还是推理。记录框架、模型、tokenizer 和算子版本，优先找相同架构的原生实现与测试。架构已有注册时，先复现已有路径的失败。缺少实现时，按[接入清单](references/acceptance.md)分开处理注册、权重映射和计算语义。

## 离线预检

复制[清单模板](templates/model-preflight.json)。从目标模型或加载器导出独立的逻辑参数名，填入 `target_keys`。从源模型导出 config 和分片索引。示例可在仓库根目录直接执行。

```bash
d=.agents/skills/onboard-model/templates
python3 -m autoresearch.performance model-preflight "$d/model-preflight.json" \
  --config "$d/config.json" --index "$d/model.safetensors.index.json"
```

1. 用 `expected_config` 固定模型类型相关的顶层标量，尤其是 head 数、KV head 数、专家数和 top-k。值和类型均需相同。嵌套字段由目标解析器另验。
2. 只为改名和融合权重填写 `mappings`。显式映射优先，剩余键按原名匹配。每个源键最多消费一次。无改名时填空列表。
3. 读取 `status` 和 `gaps`。有缺口时停止进入性能实验。键已覆盖时按 `runtime_checks` 逐项执行，保留命令和原始输出。程序退出码 0 只表示生成了报告。
4. 训练验证 loss、梯度、一次更新和恢复，推理验证 prefill、连续 decode、缓存和批间隔离。通过后分别进入 `optimize-training-throughput` 或 `optimize-inference-serving`。

输入仅限本地 JSON。工具不加载模型、导入远端代码、打开分片或判定精度。单文件权重需要先导出同结构的键清单。共享权重按加载器实际消费的唯一键记账，单源拆分多目标需另做转换测试。
