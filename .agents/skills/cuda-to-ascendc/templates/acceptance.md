# CUDA 到 Ascend C验收单

- 目标版本、设备、输入摘要、原始证据路径：待填
- 命令、退出码、状态（passed / failed / not_run）：待填
- 必查结果：tile、grid、used，容量不足拒绝生成。
- 反例：不把 Warp 直接映射到 AI Core。核对首块填充、末块排空。矩阵核须另算 L1/L0。
- 实际覆盖范围、未测项、回退版本与复测命令：待填
