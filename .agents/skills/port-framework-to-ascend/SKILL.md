---
name: port-framework-to-ascend
description: 生成 PyTorch 设备迁移补丁，核对 Ascend 框架注册、构建与算子分派。
---

<!-- BEGIN LOCAL CONTRACT -->
# port-framework-to-ascend

## 职责边界

按目标选择静态补丁预览或框架集成验证。单个算子实现交给 port-kernel-to-ascend。

## 输入条件

仅预览补丁时提供 revision 和 Python source，无需启动设备。框架集成另需以下信息。

固定启动命令、worker 创建方式、可见设备、local rank、目标版本和支持模式。列出模型、运行时、通信和算子注册入口。先测原设备最小导入与调用。

## 执行步骤

框架集成模式下，隔离 CUDA 依赖，注册后端和算子，先 eager 再测图及回退。
<!-- END LOCAL CONTRACT -->

### PyTorch 补丁预览

1. 核对[原理与边界](references/guide.md)，按[运行约定](../port-infra-to-ascend/references/acceptance.md#运行约定)填写[配置](templates/config.json)。
2. 从仓库根目录运行 `python3 -m autoresearch.ascend_migration pytorch-to-ascend case.json > pytorch-to-ascend.json`。路径按当前工作目录解析。
3. 核对 torch_npu 初始化、local rank 与插件入口。仅请求补丁时交付 diff 即止。获准实施后再进入框架集成。
4. 用[验收单](templates/acceptance.md)记录结果。补丁使用示例文件名，先核对目标文件及上下文。

预览交付 proposed、diff、edits。零编辑需人工排查。不要全局替换 cuda、日志或注释，另查别名、硬编码 ordinal、AMP、扩展与流语义。补丁生成不能证明设备可用。 保留配置、退出码和原始证据。

### 框架集成

1. 可在独立进程用版本支持的 transfer_to_npu 做兼容性摸底，记录被替换接口。正式路径优先复用目标平台插件，如 [vLLM 平台插件](https://docs.vllm.ai/en/stable/design/plugin_system/)。隔离可选依赖，保留 CPU/CUDA 导入及选择行为。
2. 在后端集中处理设备选择、Stream、Event、同步、内存统计、AMP 和 RNG。将 torch.cuda 相关调用逐项核对 torch.npu 等价行为，工厂函数显式继承输入设备。按可见设备内的 local rank 绑定，再初始化 HCCL。逐进程记录 global rank、local rank、物理设备和通信组。
3. 先跑 eager 标准算子，再按芯片、版本、dtype、布局、shape、反向及图能力选融合实现。对不支持组合返回明确错误或有证据的等价基线，记录命中计数、原因和实际设备。禁止捕获所有异常后静默切 CPU。
4. 自定义算子按 [PyTorch 注册指南](https://docs.pytorch.org/tutorials/advanced/python_custom_ops_registrations.html) 核对 schema、变异和别名、设备派发、autograd、FakeTensor 和动态 shape。opcheck 检查注册，另用独立梯度验证数学结果。

<!-- BEGIN ACCEPTANCE -->
## 验收标准

预览只检查 diff 和未覆盖调用。框架集成按以下路径验收。

- 无 NPU 包进程导入原后端，NPU 进程确认实际 kernel 和隐式 Cast、Contiguous、TransData、Host 拷贝。用明确不支持的输入触发一次拒绝或回退。
- 比较 eager 与图捕获、回放、变长重编译和回退。核实地址生命周期、流依赖、随机状态与通信捕获范围。
- 训练覆盖梯度累积、重计算、混合精度、优化器一步和断点续训。推理拆开 prefill/decode，对比 logits、KV 页表、缓存复用、并发请求隔离与取消后的资源释放。

## 交付内容

框架集成模式下，按入口列出旧调用、后端实现、版本边界、命中证据及禁用开关。附导入、正常路径、负路径和恢复结果，未测图模式单列。
<!-- END ACCEPTANCE -->
