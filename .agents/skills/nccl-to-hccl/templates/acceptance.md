# NCCL 到 HCCL验收单

- 目标版本、设备、输入摘要、原始证据路径：待填
- 命令、退出码、状态（passed / failed / not_run）：待填
- 必查结果：recv、recv_elements、offsets，位移以元素为单位。
- 反例：按行 split 的接口不能再乘隐藏维度。空 rank 仍参与同序通信。
- 实际覆盖范围、未测项、回退版本与复测命令：待填
