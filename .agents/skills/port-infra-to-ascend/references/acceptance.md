# Ascend 迁移验收与报告

按任务选择下列入口。表中短名用于对应迁移阶段，实际调用右列已注册 Skill。依赖的专项只在命中时加载。

| 迁移能力 | Skill | 必留证据 |
| --- | --- | --- |
| gpu-dependency-audit | port-infra-to-ascend | 源码位置、调用链、替代路径 |
| ascend-environment-check | port-infra-to-ascend | 配套版本、rank 映射 |
| ascend-capability-check | port-infra-to-ascend | A3/A5 分开的运行探针 |
| algorithm-extraction | define-accelerator-reference | 公式与不变量 |
| reference-implementation | define-accelerator-reference | 独立输入输出、哈希 |
| pytorch-to-ascend | port-framework-to-ascend | 插件、图执行和回退 |
| triton-to-ascend | port-kernel-to-ascend | grid、编译产物 |
| cuda-to-ascendc | port-kernel-to-ascend | tiling、流水依赖 |
| nccl-to-hccl | port-communication-to-ascend | 组序和收发矩阵 |
| shmem-migration | port-communication-to-ascend | 可见性、远端完成 |
| kernel-correctness | define-accelerator-reference | 尾块和数值 |
| backward-validation | define-accelerator-reference | dX、dW、路由梯度 |
| distributed-validation | port-communication-to-ascend | 守恒、拖尾、恢复 |
| ascend-profiling | ascend-profiler-analysis | 原始时间线和瓶颈 |
| kernel-autotuning | ascend-kernel-optimization | 候选、预算、淘汰原因 |
| performance-regression | compare-performance-runs | 同负载 A/B、退化项 |
| migration-report | port-infra-to-ascend | 分层状态、回滚版本 |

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
