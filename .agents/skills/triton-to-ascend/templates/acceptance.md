# Triton 分块规划验收单

- 目标版本、设备、输入摘要、原始证据路径：待填
- 命令、退出码、状态（passed / failed / not_run）：待填
- 必查结果：tile、tiles、grid、last，空任务跳过 launch。
- 反例：跨 program 自旋时不能直接折叠。检查内联 PTX、原子语义和编译器实际 Block Dim。
- 实际覆盖范围、未测项、回退版本与复测命令：待填
