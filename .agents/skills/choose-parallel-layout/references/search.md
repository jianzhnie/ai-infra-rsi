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

## 从候选导出 HyperParallel 配置

使用[双节点合成输入](../templates/parallel-plan.json)。适配 HyperParallel `1cf468691e80dee6249afee2f3851b59c071d8ac` 的 `hyper_parallel/distributed/mesh.py` 中的 `ParallelTopologySpec.from_config`、`resolve_parallel_layout` 和 `MeshContext`。只支持 stage 专家域、ETP=1、普通连续流水段和默认 VP=1。其他版本先对照源码并更新适配与回归，不要替换版本号绕过校验。

```bash
input=.agents/skills/choose-parallel-layout/templates/parallel-plan.json
out=$(mktemp -d)
python3 -m autoresearch.performance parallel-plan "$input" > "$out/plans.json"
jq -e '.plans[0].config' "$out/plans.json" > "$out/patch.json"
```

将补丁按字段合入目标 Trainer 配置的 accelerator、fsdp_config 和 training 三节，保留其他字段。示例的 4 个算术可行布局中有 2 个超过 12 GiB 预算，另有 1 个原始组合因批量不能整除被排除。导出的 MBS 为 1 和 2，预估含预留分别为 10 和 11 GiB。

- 每个搜索轴可给列表或 `"auto"`。自动从 world 的正因数生成，MBS 用 GBS 的正因数，ETP 取 1。先过原有算术检查。world 上限 4096，GBS 上限 100 万，算术可行数乘 world 不超过 200 万，导出上限 limit 乘 world 不超过 32768。超限先缩小轴范围。
- 采用均匀层切分、KV heads 均分且不复制、SP 需要 TP 大于 1 的保守策略。每种实际输入长度必须整除到 CP 和对齐粒度，启用 SP 时额外按 TP 切。需自行核验实际 packing、padding、mask 和位置语义。专家数据并行度为 world / PP / EP，必须能被 edp_shard_size 整除。
- 拓扑用 rank_nodes 的下标表示全局 rank，值是节点标识。三个行优先视图依次为 (PP, DP, CP, TP)、(PP, FSDP 副本, FSDP 分片, TP)、(PP, EDP 副本, EDP 分片, EP)。保留 DP 副本数，FSDP 分片数取布局 dp_shard × CP。groups 按轴列出所有成员列表。每个启用的逻辑轴都保留单元素组，同一 rank 仅出现一次。节点标识不可带首尾空白。
- require_local 中任一轴有跨节点组即排除，空列表只统计。先按各轴跨节点组数之和升序，再按预估显存和理想空泡升序，最多输出 limit 个。candidate_count 是截断前数量。组数只表示跨节点范围，不反映链路带宽、消息大小或实测性能。

### Dense 与关闭 EP 的 MoE

固定版本的 `resolve_parallel_layout` 对所有模型都检查 `world / PP / EP` 能否整除 `edp_shard_size`。但是 `MeshContext._build_expert_parallel_mesh` 在 EP=1 时不会建组。此时 `groups` 里的 `ep`、`edp_replicate`、`edp_shard` 均为空列表，跨节点计数为零。旧记录若为这三项填了假定的组成员，需要重新按实际网格整理。只有静态计划时，保持未验证状态。

例如从上面的输入构造 Dense 计划。关闭专家轴，清零专家参数，保留其他预算。首个候选预计占用 8 GiB，包含工作区和预留。

```bash
jq '.search.num_experts=0 | .search.axes.ep=[1] | .memory.expert_params=0' "$input" > "$out/dense.json"
python3 -m autoresearch.performance parallel-plan "$out/dense.json"
```

### 核对显存账目

使用每设备可用容量的最小值。参数量是全模型互斥的 dense 和 routed expert 两部分。state_bytes_per_param 包含权重、梯度和优化器状态，假设全部按对应组均匀分片。dense 除以 PP × TP × FSDP 分片，EP 大于 1 时 expert 除以 PP × EP × EDP 分片。MoE 关闭 EP 时，按每段完整专家状态估算，只除以 PP。若框架另有分片，此估算可能偏高。激活字节估算用最长输入 / CP × MBS × min(PP, 每次更新微批数) × 每段层数 × 每 token 每层激活字节。按非交错 1F1B 估算，不提前计入 SP 节省。

用同模型、精度和重计算策略的历史峰值校准系数。workspace_gib 覆盖临时聚合、路由、通信和非均匀层开销，reserve_gib 留给碎片及误差。required 包含两者，headroom 为容量减 required。估算不足以保证不会 OOM，实际以最坏 rank 峰值为准。

### 复核解析器与组成员

默认状态为 `requires_parser_and_groups`。在目标版本独立解析合并后的配置，并从已有框架记录按上述顺序整理各轴成员，保留组内 rank 顺序。将以下五项写入同一个 JSON，运行 `python3 -m autoresearch.performance parallel-plan "$input" --evidence evidence.json`。

| 字段 | 来源 |
| --- | --- |
| revision、input_sha256 | 核对框架版本与原计划输入摘要 |
| parser_accepted | 解析器成功时的布尔值 true |
| config | 从解析后的有效配置中提取补丁对应字段 |
| groups | 目标框架实际组成员，轴名和顺序与计划格式一致 |

只有完全匹配的候选才标记为 `parser_and_groups_matched`。不能将计划输出当作观察证据。工具不会调用目标框架，也不能证明证据来源。没有独立记录时保留待验证状态，禁止据此宣称已通过短跑。

### 使用目标 Trainer 解析器

在已安装目标依赖的环境中，把可信 HyperParallel checkout 加入 PYTHONPATH。仅对可信 YAML 使用此命令，框架解析会导入 Python 模块。命令核对 Git revision 和 hyper_parallel 目录已跟踪源码的差异，按导出补丁逐字段覆盖 YAML，再调用 load_training_config、ParallelTopologySpec.from_config 和 resolve_parallel_layout。不会初始化分布式进程组。

```bash
PYTHONPATH="$HP:${PYTHONPATH:-}" python3 -m autoresearch.performance hp-parser \
  .agents/skills/choose-parallel-layout/templates/parallel-plan.json \
  --index 0 --yaml "$HP/examples/training_demo/qwen3_moe/train_parallel_offline.yaml"
```

index 从 0 开始。核对解析前后原 YAML 的 SHA-256（64 位小写十六进制）及解析后补丁，布尔值与整数不能互换。示例只验证字段和拓扑，另行检查模型、训练策略与实际输入是否适用。未传 `--observed` 时 runtime_groups 保持 not_run。已有独立采集时，可附加 `--observed capture.json`。文件只含 revision、input_sha256、yaml_sha256、config、groups 五项，最后一项来自运行时组成员记录。计划或 YAML 改动、成员不符都应拒绝。matched 只表示输入记录一致。
