# Kernel 有界调优的判断依据

固定形状与输入，枚举 tile、核数、缓冲份数。每轮只改一项，先验精度再预热采样，按预算停止。

## 迁移规范

budget 为候选数上限。correct 必须来自数值检查。只将 peak_bytes 不超限的合格候选按 ms 中位数排序，拒绝重复名称。

需要筛选稳定性时预设 `max_relative_spread`。对数值、显存合格的样本计算 `(max-min)/median`，等于上限仍可入选。模板省略该字段。示例中 `tile64` 的中位数为 3 ms，波动约 33.33%。若预设 10% 上限，它也会被剔除。`tile128` 数值不合格，无论用时多短都被剔除。旧输入省略门槛时保留原排名规则和返回字段，不能据此声称计时稳定。

## 常见错误

不要把候选自报的单次最快值当作收益。最优配置必须在独立重复实验和端到端负载复测。

## 目标项目实测

在已授权的目标进程调用 autoresearch.ascend_migration.benchmark_candidates。传入名单 names 和关键字参数 build、verify、synchronize、memory、budget、max_bytes、warmup、repeat。build(name) 绑定固定输入并返回无参 kernel，verify(output) 对照独立参考返回布尔值，synchronize() 等待全部相关流，memory.reset() 和 memory.peak() 负责重置并读取峰值字节数。

预算按候选数计。先核对正确性，失败候选跳过计时。通过后预热并逐次同步，记录包含 Host 提交和同步的时延。显存阈值用于实测后筛选，不能阻止 OOM。把返回字典与 revision 一起保存为 CLI 配置，再运行排名与独立 A/B。禁止从配置加载任意命令。
