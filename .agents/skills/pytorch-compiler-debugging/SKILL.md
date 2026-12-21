---
name: pytorch-compiler-debugging
description: 显式请求时定位 torch.compile 的断图、重编译、降级失败和数值偏差。
disable-model-invocation: true
---

<!-- BEGIN LOCAL CONTRACT -->
# pytorch-compiler-debugging

## 职责边界

只诊断 PyTorch 编译链。已有图的回放性能交给 optimize-graph-execution。

## 输入条件

显式调试请求、最小复现、PyTorch 版本、输入形状和 stride、编译参数、原始异常或数值差异。

## 执行步骤

先在相同输入上区分 eager 自身失败与编译后失败。
<!-- END LOCAL CONTRACT -->

1. 依次缩小到 torch.compile 的 eager、aot_eager 和 inductor 后端，区分 Dynamo 捕获、AOTAutograd 与代码生成。核对目标版本支持的后端。
2. 断图查看 TORCH_LOGS=graph_breaks，重复编译查看 recompiles 和 guards。优先定位首个失效的形状、类型或对象身份，不能用屏蔽异常证明修复。
3. 数值问题在同一随机状态下逐层比较前向与反向。保留失败图、生成代码和最小输入，调试开关限制在复现进程中，最后用原配置回归。功能正确但出现性能退化时，转到[编译区域与计时诊断](../../../docs/validation.md#编译优化先测量再选择区域)。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

仅显式调用，按目标 PyTorch 编译器问题复现与缩小范围。保存日志和版本，不自动扩大任务。

## 交付内容

最小复现、首个失效阶段、触发 guard 或异常、修复前后结果。
<!-- END ACCEPTANCE -->
