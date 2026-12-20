# Triton 分块规划的判断依据

将逻辑 tile 按 pid 加 grid 步长迭代，核对 tl.load 和 tl.store 掩码。按 Vector 或含 dot 的 AI Core 数选 grid。

## 迁移规范

tiles=ceil(elements/tile)，grid=min(tiles,cores)。最后一块用偏移小于 elements 判定。空任务 grid 为 0。

## 常见错误

跨 program 自旋时不能直接折叠。检查内联 PTX、原子语义和编译器实际 Block Dim。
