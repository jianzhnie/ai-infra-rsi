---
name: kernel-microbenchmark
description: Build, debug, and interpret GPU kernel microbenchmarks for CUDA, ROCm/HIP, Triton, and CuteDSL, including CUPTI timing, correctness checks, generated-code inspection, multi-GPU measurements, and SOL sanity checks. Use when measuring or comparing the performance of a single GPU kernel or op, validating a claimed kernel speedup, or investigating a noisy or surprising benchmark result.
---

<!-- BEGIN LOCAL CONTRACT -->
## 本仓使用契约

- **适用范围**：按 kernel-microbenchmark 的 SKILL.md description 和正文选择任务；排除正文未支持的框架与运行模式，不用于无关改动。
- **输入与前置条件**：读取目标代码 revision、任务输入与项目指令；依赖、设备和允许操作以该 Skill 正文为准，缺失时报告而非自动安装。
- **工作流程**：先读取 skills/kernel-microbenchmark/SKILL.md，只加载其与当前任务相关的附属参考，遵守本地适配和用户授权。
- **验证**：先 correctness，再同负载基线计时；记录缓存、计时边界、原始样本和硬件，不能外推端到端收益。
- **交付证据**：交付准确命令、结果、代码版本、日志/产物位置、适用设备及未执行项和原因；纯分析报告证据来源与覆盖范围。
<!-- END LOCAL CONTRACT -->

# Kernel Microbenchmark

## Workflow

1. Create an isolated repro or benchmark when the existing harness is noisy.
2. Check correctness before timing. Keep tolerances explicit. For low-precision
   forward/backward, use the [three-way numerics reference](../triton-kernel-writing/references/kernel-numerics.md);
   its diagnostic examples do not replace the target project tolerance.
3. Time only the operation under study. Exclude allocation, compilation, random
   input generation, logging, and host-device transfers unless those are the
   target.
4. Compare against a baseline and report enough metadata to reproduce the
   result: GPU, dtype, shape, command, branch/commit, and relevant env vars.
5. Treat explanations as hypotheses until backed by an artifact: ablation,
   generated PTX/SASS or AMD ISA, profiler output, or controlled benchmark.
6. If the result changes the conclusion, preserve the compact lesson in a note,
   comment, benchmark table, or final summary. For experiments, a short
   `Question / Change / Correctness / Result / Observation / Next` note is
   usually enough.

## Benchmark Defaults

- Choose the timer and cache policy for the target workload. On supported CUDA
  environments, FlashInfer CUPTI timing is an option:
  `from flashinfer.testing import bench_gpu_time_with_cupti`. Otherwise use
  validated device-event or profiler timing and report the method. Separate
  graph replay from eager execution, and label warm-cache vs cold-cache runs.
- Replaying fixed pointers in a graph or event-timed loop can repeatedly reuse
  L2. For a cold-cache question, flush between invocations or rotate inputs
  with a footprint comfortably above the relevant cache capacity. Explain a
  hot-cache result using the production reuse pattern; a large total footprint
  alone does not prove that every access misses cache.
- On ROCm, use supported HIP event or graph timing instead of CUDA CUPTI.
  [graph_replay_benchmark.py](../../../autoresearch/benchmarks/graph_replay_benchmark.py) demonstrates
  rotating weights on CUDA/ROCm. Size its footprint for the actual device and
  validate the cache assumption; the example's fixed size is not universal.
- Account for the memory path: local-device, peer-GPU and mapped host reads do
  not necessarily share cache behavior. Peer reads can reuse remote cache;
  verify host-mapping policy on the target architecture rather than assuming
  a device-L2 flush controls all memory traffic.
- No single timer is required. SGLang's `marker.do_bench` is an option in a
  compatible checkout, alongside device events, CUPTI or other validated
  methods. Check launch/event overhead for small kernels and report the method.
- For compute-heavy kernels, report TFLOPS with the FLOP formula in the
  benchmark. For memory-heavy kernels, report estimated bytes moved and GB/s.
  For mixed kernels, report the most honest metric available and call out the
  caveats. TFLOPS and memory bandwidth should be computed from the theoretical
  best for the operation, not from a particular kernel implementation. For
  example, memory bandwidth should assume all data is read exactly once from
  global memory.
- When comparing across shapes, prefer throughput metrics such as TFLOPS or
  GB/s as the primary table columns; keep latency for absolute cost.
- If a result exceeds expected peak/SOL, first inspect units, FLOP/byte
  formulas, skipped work, sparsity, caching, and whether the baseline is doing
  the same operation.
- Force compilation/autotuning before measuring compiled kernels.
- Tune every arm of a comparison before trusting it. A variant's default or
  inherited config can be far from its optimum, so conclusions drawn from
  untuned variants — especially negative ones — are unreliable. A coarse
  sweep of the cheap knobs at a couple of representative shapes is enough;
  report the winning config with the numbers.
- Seed inputs when correctness comparisons matter.
- Keep metadata setup, plan construction, allocation, random input generation,
  and logging outside the timed region unless that overhead is the experiment.

## Hardware Limits

Compare against the exact device SKU and precision mode's documented compute
and memory limits. State FLOP and byte accounting, including sparsity and
cache assumptions. Hardware peaks are sanity checks, not acceptance thresholds.
A microbenchmark speedup alone does not establish an end-to-end serving gain.

## Multi-GPU Benchmarks

- State whether the run is local or multi-node and report the GPU topology,
  world size, GPUs per node, collective backend, and relevant library versions.
- Compare like-for-like TP configurations. Report both per-rank and global
  dimensions, and do not compare results from different TP sizes without an
  explicit normalization or scaling question.
- Define the timed operation boundary before benchmarking. If the production
  wrapper performs input staging, flag resets, generation barriers, padding,
  or output copies, keep them in the timed region for an end-to-end comparison.
  Use a separate, clearly labeled ablation for kernel-only timing.
- Check distributed correctness before timing. Seed each rank deliberately,
  form the reference with the same collective semantics, and synchronize before
  reading or comparing outputs.
- Use a device-side barrier immediately before each measured replay. Keep this
  common synchronization outside the timed interval, but keep barriers required
  by the candidate implementation inside it.
- With CUDA graphs, warm up before capture, coordinate capture across ranks,
  rotate pointer-distinct graphs when cache reuse matters, and ensure every
  collective is issued in the same order on every rank.
- Measure every rank and reduce each sample with `MAX`; report the median of
  those per-sample maxima. A rank-local event time is not a distributed latency.
- Reset reusable symmetric-memory flags before each invocation and establish a
  device-side generation barrier before peers may signal them. Otherwise a fast
  rank can signal before a slow rank resets its flags, causing a lost arrival
  and intermittent deadlock.
- Preserve symmetric-memory handles, CUDA graphs, streams, and graph outputs for
  the full measurement lifetime. Allocate and rendezvous symmetric buffers in
  identical order and with identical shapes on all ranks.
- Treat hangs and isolated millisecond outliers as synchronization bugs or rank
  skew until disproven. Add stage markers, bounded synchronization checks, and
  per-rank diagnostics before blaming compilation or kernel performance.
- For multi-node runs, record the scheduler allocation and verify the fabric
  supports the required multicast or NVLink-domain assumptions. Do not describe
  a two-node TP run as equivalent to a local NVLink-domain run without checking.
- Stabilize GPU clocks or run enough untimed work to reach a steady state.
  Alternate candidate order so clock, thermal, and rank-skew effects are shared.
- ROCm: capturing ProcessGroupNCCL collectives in HIP graphs trips the NCCL
  watchdog (HIP forbids querying an event recorded in a capturing stream;
  the watchdog aborts the process). `TORCH_NCCL_BLOCKING_WAIT=1` before
  `import torch` disables the watchdog — benchmark-only knob. Ask for backend
  `"nccl"`; torch routes it to RCCL automatically (there is no `"rccl"`
  backend string).

For FlashInfer backend comparisons, read the
[FlashInfer benchmark reference](references/flashinfer-benchmark.md) for
reference checks, actual timer selection and reproducible result export.

## Included Examples

- Use [cupti_microbenchmark.py](../../../autoresearch/benchmarks/cupti_microbenchmark.py)
  as a minimal single-GPU FlashInfer CUPTI timing pattern.
- Use
  [graph_replay_benchmark.py](../../../autoresearch/benchmarks/graph_replay_benchmark.py)
  as a graph-replay timing pattern over rotating buffers sized past the
  last-level cache — the ROCm/HIP default, also usable on CUDA.
- Use
  [multi_gpu_gemm_rs.py](../../../autoresearch/benchmarks/multi_gpu_gemm_rs.py) as a
  minimal distributed CUDA-graph timing pattern.

Run the adapted templates as modules from the repository root. The last
example assumes eight local GPUs.

```bash
python3 -m autoresearch.benchmarks.cupti_microbenchmark
python3 -m autoresearch.benchmarks.graph_replay_benchmark
torchrun --standalone --nproc-per-node=8 --module autoresearch.benchmarks.multi_gpu_gemm_rs
```

These are upstream templates, not validated benchmarks for the target project.
The single-device examples require PyTorch and pandas; CUPTI also requires
FlashInfer and compatible CUDA tooling. The distributed example additionally
requires a compatible vLLM checkout, PyTorch symmetric-memory APIs, and NCCL.
Inspect GPU memory requirements before running. Adapt the operation, cases,
work formula, and correctness tolerances; the built-in torch.mm self-checks
only check template plumbing, not an independent implementation reference.

When a timing result needs profiling, consult the
[performance diagnosis reference](../../../docs/validation.md#性能诊断) for
tool selection, collection overhead, and unprofiled confirmation runs.

Source and local adaptations: [UPSTREAM.md](UPSTREAM.md).
