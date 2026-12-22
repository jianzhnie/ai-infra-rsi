# Ascend 迁移验收与报告

按任务选择下列入口。左列是 CLI 子命令。数值基准的四个子命令共用 [define-accelerator-reference](../../define-accelerator-reference/SKILL.md)，PyTorch 补丁和回归检查由框架迁移和性能比较承接。表中链接直接定位操作说明。

## 运行约定

复制所选模板到独立任务目录，替换示例数据，保持各步 revision 一致。在仓库根目录执行命令，传入实际配置路径，分别保存 JSON、stderr 和退出码。0 表示本步完成，1 表示输入错误或检查失败，仅当 JSON 状态为 `not_run` 时，退出码 2 表示缺测。命令行参数解析失败也可能返回 2。无有效 JSON 时先排查输入与启动日志。torchrun 还需核对各节点退出码与全局结果。

## 专项索引

| 专项入口 | 关联流程 | 必留证据 |
| --- | --- | --- |
| [gpu-dependency-audit](../../gpu-dependency-audit/SKILL.md) | port-infra-to-ascend | 源码位置、调用链、替代路径 |
| [ascend-environment-check](../../ascend-environment-check/SKILL.md) | port-infra-to-ascend | 配套版本、rank 映射 |
| [ascend-capability-check](../../ascend-capability-check/SKILL.md) | port-infra-to-ascend | A3/A5 分开的运行探针 |
| [algorithm-extraction](../../define-accelerator-reference/references/algorithm-extraction/references/guide.md) | define-accelerator-reference | 公式与不变量 |
| [reference-implementation](../../define-accelerator-reference/references/reference-implementation/references/guide.md) | define-accelerator-reference | 独立输入输出、哈希 |
| [pytorch-to-ascend](../../port-framework-to-ascend/SKILL.md#pytorch-补丁预览) | port-framework-to-ascend | 插件、图执行和回退 |
| [triton-to-ascend](../../triton-to-ascend/SKILL.md) | port-kernel-to-ascend | grid、编译产物 |
| [cuda-to-ascendc](../../cuda-to-ascendc/SKILL.md) | port-kernel-to-ascend | tiling、流水依赖 |
| [nccl-to-hccl](../../nccl-to-hccl/SKILL.md) | port-communication-to-ascend | 组序和收发矩阵 |
| [shmem-migration](../../shmem-migration/SKILL.md) | port-communication-to-ascend | 可见性、远端完成 |
| [kernel-correctness](../../define-accelerator-reference/references/kernel-correctness/references/guide.md) | define-accelerator-reference | 尾块和数值 |
| [backward-validation](../../define-accelerator-reference/references/backward-validation/references/guide.md) | define-accelerator-reference | dX、dW、路由梯度 |
| [distributed-validation](../../distributed-validation/SKILL.md) | port-communication-to-ascend | 守恒、拖尾、恢复 |
| [ascend-profiling](../../ascend-profiling/SKILL.md) | ascend-profiler-analysis | 原始时间线和瓶颈 |
| [kernel-autotuning](../../kernel-autotuning/SKILL.md) | ascend-kernel-optimization | 候选、预算、淘汰原因 |
| [performance-regression](../../compare-performance-runs/SKILL.md#迁移回归判定) | compare-performance-runs | 同负载 A/B、退化项 |
| [migration-report](../../migration-report/SKILL.md) | port-infra-to-ascend | 分层状态、回滚版本 |

## 实验与判定

1. 先冻结预算、语义、通过标准、baseline/candidate revision、输入哈希、并行布局、时钟与缓存策略。预热后在计时区间两端同步所有相关工作，批量耗时除以次数只代表均值。分位数取自独立样本。分离编译、Host、设备 Event 与端到端时间，采集 trace 的轮次不计入正式样本。
2. 计算上界取 min(对应精度峰值，算术强度 × 对应层带宽)。BF16 向量加法无复用时每元素 1 FLOP、6 字节，先查访存。Add+RMSNorm 仅在残差无需另存时才能省去该次写回。核实融合未挤占缓冲或降低有效并行度。
3. MoE 比较普通 AllToAll、整批融合与 2/4/8 块候选。固定路由，分短长序列和热点，按区间并集算重叠，逐步取最慢 rank 后再统计。增加分块可能省显存却增加启动开销。记录峰值 allocated、reserved、通信池和 workspace，注明是否已计入，避免重复累加。
4. 训练看完整 update 的有效 tokens/s/die 和 MFU，写清激活专家、重计算及分母。推理固定请求分布和并发，记录 TTFT、TPOT、P99、SLO goodput 和质量。附原始样本、预热和重复数、波动与最差退化。超出预算、证据不足或回归时恢复已验证路径，不晋级候选。

## 逐项填写

| 层级与用例 | 预期与阈值 | 命令、退出码、产物 | 状态 | 失败或未执行原因、下一步 |
| --- | --- | --- | --- | --- |
| 每个设备、模式和用例各一行 | 预先填写 | 可复现路径 | passed / failed / not_run | 首个分歧或所缺环境 |

汇总时列出实测组合、未支持组合、回退开关、复测命令和人工审查结论。离线样例通过不能替代设备执行。
