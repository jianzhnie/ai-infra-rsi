# NCCL 到 HCCL验收单

- 目标版本、设备、输入摘要、原始证据路径：待填
- 命令、退出码、状态（passed / failed / not_run）：待填
- 离线核对 send、recv、两侧元素计数和偏移，注明 hidden 与组内 rank 顺序。
- 实测填写 mode、world_size、逻辑设备映射、observed_recv、每个 rank 的 dispatch 和 round_trip。仅生成计划时实测标 not_run。
- 多机附 nodes、各宿主机占用快照、全局 rank 到主机和设备的映射、cross_node_rows、每个启动器退出码和 stderr。
- MoE 附路由矩阵、每步源 token、跨节点有效字节、预热和步数、rank_us、step_ms、P50/P99、吞吐和最差样本。
- 长稳附目标和最短实测时长、步数、心跳、首错步、显存预算、各 rank 的 max_growth_kib、peak_allocated_kib 和 reserved_kib。跳过时标 not_run。
- 反例：按行 split 的接口不能再乘隐藏维度。空 rank 仍参与同序通信。
- 实际覆盖范围、未测项、回退版本与复测命令：待填
- 图回放附 execution、逐 rank 的 capture_us、peak_allocated_kib、peak_reserved_kib 和每步变化的输入校验结果。捕获失败或回退不得记作回放成功。
- 小时级长稳要求实际目标拓扑，检查所有 rank 的 elapsed_ms 最小值至少 3,600,000、first_error_step 全为 0、增长在预算内、启动器全部成功且最终结果可离线复核。
