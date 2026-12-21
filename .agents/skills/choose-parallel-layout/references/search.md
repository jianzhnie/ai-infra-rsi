# 并行布局筛选

从仓库根目录执行。输入为[128 rank 示例](../templates/parallel-search.json)，使用一设备一进程、整节点、均匀切分 query heads 和普通路由专家的假设。

```bash
python3 -m autoresearch.performance parallel-search .agents/skills/choose-parallel-layout/templates/parallel-search.json
```

固定全局 batch、序列、数据顺序和精度。各轴填非空、无重复的正整数集合。单次最多 100000 个组合，超出时按 PP 等轴拆分。Dense 模型用 `num_experts=0` 且 EP、ETP 均为 1。MoE 只计均分的可训练路由专家，排除共享或恒等专家。

- `DP = world_size / (TP × PP × CP)`，`dp_shard = DP / dp_replicate`。两者均须整除。这里的 shard 指逻辑数据切分，不等于所有框架实际的参数分片组大小。
- 每次更新的本地微批数 `M = GBS / (DP × MBS)`。只有一次流水调用消耗整次更新时，PP 的微批数才等于 M。外层另累积 K 次时还应按实际调度拆分。
- 序列长度须能被 `CP × cp_alignment` 整除，默认示例用 1。需要对称双块的实现可用 2，变长样本、padding 和 pack 内每段单独验。
- 下表只定义算术模型。借用哪些 rank 由目标版本的 mesh 构造决定，不按框架名自动猜测。

| expert_mesh | 可用 rank 池 | 条件 |
| --- | --- | --- |
| stage | world_size / PP | EP × ETP 整除池大小，商为该分解下的专家数据并行度 |
| shard_cp_tp | dp_shard × CP × TP | ETP 固定 1，外层副本不参与，商为池内剩余分组数 |
| dp | DP | ETP 固定 1，只从数据并行维度组建 EP |

每个失败组合只记第一项冲突，并保留一例。`necessarily_cross_node` 仅标出单组大于每节点 rank 数的轴。组更小也可能跨节点。理想填排空比例 `(PP−1)/(M+PP−1)` 假设单次均衡非交错流水，不能预测实际时延。

复测前在目标解析器核验 KV 分片或复制、层数与 stage 映射、SP、ETP、CP mask 及真实进程组。用逐 rank 显存、互联和可用预算筛选少量候选，再做完整更新对照。示例应得到 144 组中的 114 组，前者为搜索空间，后者仍需设备验证。
