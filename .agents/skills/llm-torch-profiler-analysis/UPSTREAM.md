# 来源与适配

- 上游：[sgl-project/sglang](https://github.com/sgl-project/sglang)。
- 固定 commit：`049bf85d931c9633d26094ae5ff9a7dbac6723b4`。
- [原始技能目录](https://github.com/sgl-project/sglang/blob/049bf85d931c9633d26094ae5ff9a7dbac6723b4/.agents/skills/llm-torch-profiler-analysis)；完整资源随目录迁入。
- 许可见 [LICENSE](LICENSE)，保留上游署名，不推断个人作者。

本地适配：补充目标环境与操作边界，修复技能外引用，按本仓库配置整理 Python 风格。默认不启动服务、远程任务或发布 PR；迁入不表示已授权执行附属脚本。未保留安装器生成的来源 JSON；此文件记录快照与适配。

本机验证只覆盖可离线执行的脚本、测试及结构检查，不代表 GPU、真实服务、线上采集或目标框架行为已验证。上游示例、路径、历史数据和结论需按目标版本核实。

后续补充：TorchTitan CUDA Graph trace 整理脚本及回归，固定来源、独立 BSD 许可和适配范围见 [TorchTitan 来源记录](references/torchtitan/UPSTREAM.md)。

代码整理：缩小网络与 trace 读取的异常捕获范围；只有 chat endpoint 返回 HTTP 404、405 或 501 时才尝试 completion endpoint，鉴权失败、服务端错误和超时直接报告失败，避免重复生成请求。离线回归使用网络替身，未验证真实服务。

本地整理：删除仅转发统一入口的 analyze_sglang_torch_profile.py；旧命令不再提供兼容。融合与重叠案例统一维护在 references/fuse-overlap-catalog.md，overlap-catalog.md 改为专题索引；迁入其中独有的 TokenSpeed 通信案例并核对案例入口，不重新声称已验证上游当前 PR 状态。

收敛为离线工具：删除 run_*_host.sh、probe_llm_server.py 和 make_trtllm_py_executor_override.py；移除 CLI URL/在线采集参数及公共模块中失去调用方的网络与采集代码。原线上工作流改为离线输入与结果说明，不承诺旧在线命令兼容。

参考文件命名整理：upstream-workflow.md → offline-analysis-workflow.md；source-map.md → upstream-source-map.md。仅调整本地文件名及引用。

Kernel、重叠和融合分析位于 `autoresearch/profile_analyzer/triage/`，与多 rank 分析共用 `trace_io.py`。报告汇总位于 `triage/bundle.py`，CUDA Graph 显示副本工具位于 `autoresearch/profile_analyzer/compact.py`。

本地维护时将融合规则拆分到 `triage/fusion_patterns.py`，由 `triage/fusion.py` 执行匹配与排序。Kernel 归因和重叠分析共享 `triage/events.py`。重叠分析按启动线程关联 CUDA 调用与 Python 栈，保留编号为 0 的 stream。
