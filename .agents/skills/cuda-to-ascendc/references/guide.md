# CUDA 到 Ascend C的判断依据

按输入输出每元素总字节数和缓冲份数计空间，扣除临时量后向下对齐。将参数填入 Host tiling，依次实现 CopyIn、Compute 和 CopyOut。

## 迁移规范

可用字节除以各路元素总字节与缓冲份数，再按元素粒度向下取整。reserved 包含对齐损耗和所有临时空间。

## 常见错误

不把 Warp 直接映射到 AI Core。核对首块填充、末块排空。矩阵核须另算 L1/L0。
