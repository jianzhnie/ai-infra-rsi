# 迁移报告的判断依据

在运行前冻结 required 清单。每步将 CLI 输出保存为独立 JSON，再将文件路径填入 results。记录版本、输入摘要和回退点。

## 迁移规范

results 是专项名称到 JSON 文件的映射。核对 skill、revision 和输入摘要字段。failed 优先于 not_run，缺少必需步骤时不能通过。

## 常见错误

报告只汇总指定检查，不能把离线模板通过解释成设备验收。缺项保持 not_run。
