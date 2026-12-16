"""Framework-specific evidence and thresholds for fusion candidates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FusionPatternSpec:
    pattern: str
    candidate_path: str
    active_keywords: tuple[str, ...] = ()
    split_groups: tuple[tuple[str, ...], ...] = ()
    rationale_hint: str = ""
    origin: str = "mainline"
    model_include: tuple[str, ...] = ()
    model_exclude: tuple[str, ...] = ()
    min_tp_size: int = 1
    require_tp: bool = False
    min_share: float = 0.25
    likely_share: float = 3.0
    priority: int = 0
    subsumes: tuple[str, ...] = ()


FUSION_PATTERN_REGISTRY: tuple[FusionPatternSpec, ...] = (
    FusionPatternSpec(
        pattern="Fused residual add + RMSNorm",
        candidate_path=(
            "python/sglang/srt/layers/layernorm.py"
            "<br>python/sglang/srt/layers/quantization/modelslim/modelslim.py"
        ),
        active_keywords=(
            "fused_add_rmsnorm",
            "gemma_fused_add_rmsnorm",
            "npu_add_rms_norm",
            "add_rmsnorm_bias",
        ),
        rationale_hint=(
            "Residual add plus RMSNorm already has fused implementations across"
            " several backends."
        ),
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="FlashInfer unified allreduce_fusion",
        candidate_path=(
            "python/sglang/srt/layers/flashinfer_comm_fusion.py"
            "<br>python/sglang/srt/layers/layernorm.py"
            "<br>python/sglang/srt/layers/layer_boundary/residual/add_norm.py"
        ),
        active_keywords=(
            "allreduce_fusion",
            "fusedaddrmsnormkernel",
            "flashinfer_comm_fusion.py",
        ),
        split_groups=(
            (
                "cross_device_reduce",
                "allreduce",
                "all_reduce",
                "custom_all_reduce_ops.py",
            ),
            ("rmsnorm", "layernorm", "fused_add_rmsnorm", "layernorm.py"),
        ),
        rationale_hint=(
            "FlashInfer has a TP all-reduce plus residual/RMSNorm fusion path."
        ),
        require_tp=True,
        min_tp_size=2,
        min_share=0.5,
        likely_share=4.0,
    ),
    FusionPatternSpec(
        pattern="AITER allreduce fusion",
        candidate_path=(
            "python/sglang/srt/distributed/communication_op.py"
            "<br>python/sglang/srt/layers/layer_boundary/residual/add_norm.py"
            "<br>python/sglang/srt/layers/layernorm.py"
        ),
        active_keywords=(
            "tensor_model_parallel_fused_allreduce_rmsnorm",
            "apply_aiter_all_reduce_fusion",
            "custom_fused_ar_rms",
        ),
        split_groups=(
            ("allreduce", "all_reduce", "cross_device_reduce"),
            ("rmsnorm", "layernorm"),
        ),
        rationale_hint=(
            "ROCm already has an AITER fused all-reduce plus RMSNorm family."
        ),
        require_tp=True,
        min_tp_size=2,
        min_share=0.5,
        likely_share=4.0,
    ),
    FusionPatternSpec(
        pattern="Fused activation-and-mul (SwiGLU / GeGLU)",
        candidate_path="python/sglang/srt/layers/activation.py",
        active_keywords=("silu_and_mul", "gelu_and_mul", "npu_swiglu"),
        rationale_hint=(
            "Packed MLP activation and multiply already has dedicated fused ops."
        ),
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="In-place QK RMSNorm",
        candidate_path=(
            "python/sglang/srt/models/utils.py"
            "<br>python/sglang/kernels/ops/layernorm/norm.py"
        ),
        active_keywords=("fused_inplace_qknorm", "minimaxm2rmsnormtp"),
        split_groups=(("apply_qk_norm", "q_norm", "k_norm", "qknorm"),),
        rationale_hint=(
            "Q/K normalization already has in-place or model-specific fused"
            " implementations."
        ),
        min_share=0.3,
        likely_share=2.0,
    ),
    FusionPatternSpec(
        pattern="Fused QK RMSNorm + RoPE",
        candidate_path=(
            "python/sglang/kernels/ops/attention/fused_qknorm_rope.py"
            "<br>python/sglang/srt/models/qwen3_moe.py"
        ),
        active_keywords=("fused_qknorm_rope", "fused_qk_norm_rope"),
        split_groups=(
            ("apply_qk_norm", "q_norm", "k_norm", "qknorm"),
            ("apply_rope", "rotary", "rope", "mrope"),
        ),
        rationale_hint=("SGLang has a fused QK-norm plus RoPE kernel family."),
        min_share=0.3,
        likely_share=2.0,
        priority=30,
    ),
    FusionPatternSpec(
        pattern="Fused QK RoPE reshape + KV cache write",
        candidate_path=(
            "python/sglang/kernels/ops/attention/fused_qk_rope_reshape_and_cache.py"
        ),
        active_keywords=("fused_qk_rope_reshape_and_cache",),
        split_groups=(
            ("rotary", "rope", "mrope"),
            ("reshape", "set_kv", "kv_cache", "cache write", "paged kv"),
        ),
        rationale_hint=(
            "Attention prep already has a fused RoPE plus reshape plus cache"
            " write path."
        ),
        min_share=0.4,
        likely_share=2.0,
        priority=40,
        subsumes=("Fused RoPE + KV cache store",),
    ),
    FusionPatternSpec(
        pattern="Fused RoPE + KV cache store",
        candidate_path=(
            "python/sglang/kernels/ops/attention/rope.py"
            "<br>python/sglang/srt/models/utils.py"
        ),
        active_keywords=("fused_set_kv_buffer",),
        split_groups=(
            ("rotary", "rope", "mrope"),
            ("set_kv_buffer", "kv cache write", "paged kv", "cache write"),
        ),
        rationale_hint=(
            "RoPE application and KV cache storage already have fused fast"
            " paths in several models."
        ),
        min_share=0.3,
        likely_share=1.5,
        priority=20,
    ),
    FusionPatternSpec(
        pattern="Fused decode metadata setup",
        candidate_path=("python/sglang/srt/layers/attention/flashattention_backend.py"),
        active_keywords=(
            "normal_decode_set_metadata",
            "cache_seqlens_int32",
            "cu_seqlens_k",
            "swa_page_table",
        ),
        rationale_hint=(
            "Decode metadata setup already has a fused Triton preparation path."
        ),
        min_share=0.05,
        likely_share=0.5,
    ),
    FusionPatternSpec(
        pattern="NSA fused metadata copy for graph replay",
        candidate_path="python/sglang/kernels/ops/attention/dsa/fused_metadata_copy.py",
        active_keywords=(
            "fused_metadata_copy",
            "fused_metadata_copy_multi",
            "fused_nsa_cache_seqlens",
            "fused_flashmla_metadata",
        ),
        rationale_hint=(
            "NSA replay metadata copies are already fused into one-kernel families."
        ),
        min_share=0.02,
        likely_share=0.2,
    ),
    FusionPatternSpec(
        pattern="DeepSeek MLA fused projection + norm + RoPE",
        candidate_path=(
            "python/sglang/srt/models/deepseek_common/attention_forward_methods/"
            "forward_mla_fused_rope_cpu.py"
            "<br>python/sglang/srt/models/deepseek_common/attention_forward_methods/"
            "forward_mla_fused_rope_rocm.py"
        ),
        active_keywords=(
            "qkv_proj_with_rope_fused_weight",
            "fused_qkv_a_proj_with_mqa",
            "forward_absorb_fused_mla_rope",
        ),
        split_groups=(
            ("mla", "qkv_a_proj", "q_a_proj"),
            ("qknorm", "rmsnorm", "apply_qk_norm"),
            ("rope", "rotary"),
        ),
        rationale_hint=(
            "DeepSeek MLA has backend-specific fused projection, norm, and"
            " RoPE prep paths."
        ),
        model_include=("deepseek", "glm"),
        min_share=0.4,
        likely_share=2.0,
        priority=80,
        subsumes=("Fused QK RMSNorm + RoPE",),
    ),
    FusionPatternSpec(
        pattern="Fused QK RoPE concat + MLA cache write",
        candidate_path=(
            "python/sglang/srt/layers/rocm_linear_utils.py"
            "<br>python/sglang/srt/models/deepseek_common/attention_forward_methods/"
            "forward_mla.py"
        ),
        active_keywords=("fused_qk_rope_cat_and_cache_mla", "set_mla_kv_buffer"),
        split_groups=(
            ("mla", "rope", "rotary"),
            ("cache", "kv_buffer", "concat"),
        ),
        rationale_hint=(
            "MLA RoPE packing and cache write already have fused backend paths."
        ),
        model_include=("deepseek", "glm"),
        min_share=0.3,
        likely_share=1.5,
        priority=85,
        subsumes=("Fused RoPE + KV cache store",),
    ),
    FusionPatternSpec(
        pattern="Qwen3 decode fused QK norm + 3D mRoPE + KV cache write",
        candidate_path="python/sglang/srt/models/qwen3.py",
        active_keywords=("fused_qk_norm_mrope_3d_cache_pts_quant_shuffle",),
        split_groups=(
            ("apply_qk_norm", "q_norm", "k_norm", "qknorm"),
            ("mrope", "3d rope", "rotary"),
            ("cache", "kv_buffer", "paged kv", "cache write"),
        ),
        rationale_hint=(
            "Qwen3-style decode already has a fused QK-norm plus 3D mRoPE plus"
            " cache-write path."
        ),
        model_include=("qwen3",),
        model_exclude=("qwen3.5", "qwen3_5"),
        min_share=0.4,
        likely_share=2.0,
        priority=90,
        subsumes=(
            "Fused QK RMSNorm + RoPE",
            "Fused QK RoPE reshape + KV cache write",
            "Fused RoPE + KV cache store",
        ),
    ),
    FusionPatternSpec(
        pattern="Fused MoE router / top-k / softcapping",
        candidate_path="python/sglang/srt/layers/moe/router.py",
        active_keywords=("fusedmoerouter", "fused_moe_router"),
        split_groups=(
            ("router", "gate", "router logits"),
            ("topk", "softmax", "softcap", "tanh"),
        ),
        rationale_hint=(
            "MoE routing already has fused router, softcap, and top-k kernels."
        ),
        min_share=0.3,
        likely_share=1.5,
        priority=30,
    ),
    FusionPatternSpec(
        pattern="Fused MoE grouped-topk / gate kernels",
        candidate_path="python/sglang/srt/layers/moe/topk.py",
        active_keywords=(
            "fused_topk_deepseek",
            "moe_fused_gate",
            "aiter_fused_topk",
            "kimi_k2_moe_fused_gate",
        ),
        split_groups=(
            ("grouped_topk", "topk", "biased_grouped_topk"),
            ("gate", "router", "renorm", "routed scaling"),
        ),
        rationale_hint=(
            "Grouped-topk, bias handling, and routed scaling already have fused"
            " gate kernels."
        ),
        min_share=0.3,
        likely_share=1.5,
        priority=50,
        subsumes=("Fused MoE router / top-k / softcapping",),
    ),
    FusionPatternSpec(
        pattern="Qwen-style shared-expert append into routed top-k output",
        candidate_path=(
            "python/sglang/srt/models/qwen2_moe.py"
            "<br>python/sglang/srt/layers/moe/moe_runner/triton_utils/"
            "fused_moe_triton_kernels.py"
        ),
        active_keywords=(
            "_append_shared_to_topk_output",
            "fused_append_shared_experts_with_weights",
            "_fused_append_shared_experts_with_weights_kernel",
        ),
        split_groups=(
            ("_append_shared_to_topk_output", "topk", "grouped_topk"),
            ("shared_expert", "shared_expert_gate", "sigmoid"),
        ),
        rationale_hint=(
            "Qwen-style shared experts can already be appended into routed top-k"
            " output in one Triton prep kernel before fused MoE execution."
        ),
        min_share=0.05,
        likely_share=0.5,
        priority=55,
    ),
    FusionPatternSpec(
        pattern="Fused MoE sum + all-reduce",
        candidate_path=("python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py"),
        active_keywords=("fuse_sum_all_reduce", "enable_fused_moe_sum_all_reduce"),
        split_groups=(
            ("fused_moe", "expert", "moe"),
            ("allreduce", "all_reduce", "cross_device_reduce"),
        ),
        rationale_hint=(
            "The second MoE GEMM already has a fused sum-plus-all-reduce path."
        ),
        require_tp=True,
        min_tp_size=2,
        min_share=0.4,
        likely_share=2.0,
    ),
    FusionPatternSpec(
        pattern="Fused MoE activation + quant / re-quant",
        candidate_path=(
            "python/sglang/srt/layers/moe/ep_moe/kernels.py"
            "<br>python/sglang/kernels/ops/gemm/nvfp4_gemm_swiglu_nvfp4_quant.py"
            "<br>python/sglang/srt/layers/moe/cutlass_w4a8_moe.py"
        ),
        active_keywords=(
            "silu_and_mul_scaled_fp4",
            "npu_dequant_swiglu_quant",
            "swiglu_quant",
        ),
        split_groups=(
            ("silu", "gelu", "act_and_mul"),
            ("quant", "fp8", "mxfp", "nvfp4", "dequant"),
        ),
        rationale_hint=(
            "Quantized MoE backends already fuse activation with re-quantization."
        ),
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="DeepSeek comm-prep fused RMSNorm + quant / flatten-quant",
        candidate_path=(
            "python/sglang/srt/layers/layer_boundary/residual/add_norm.py"
            "<br>python/sglang/srt/models/deepseek_common/attention_forward_methods/"
            "forward_mla.py"
            "<br>python/sglang/srt/models/deepseek_common/attention_forward_methods/"
            "forward_mha.py"
        ),
        active_keywords=(
            "fused_rms_fp8_group_quant",
            "fused_rms_mxfp4_quant",
            "fused_flatten_fp8_group_quant",
            "fused_flatten_mxfp4_quant",
        ),
        split_groups=(
            ("rmsnorm", "layernorm", "flatten"),
            ("fp8", "mxfp4", "quant"),
        ),
        rationale_hint=(
            "DeepSeek comm preparation already fuses norm or flatten work with"
            " quantization."
        ),
        model_include=("deepseek", "glm"),
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="NSA fused top-k transform / page-table build",
        candidate_path="python/sglang/srt/layers/attention/nsa_backend.py",
        active_keywords=(
            "fast_topk_transform_fused",
            "fast_topk_transform_ragged_fused",
        ),
        rationale_hint=(
            "NSA top-k metadata preparation already has fused transform kernels."
        ),
        min_share=0.05,
        likely_share=0.3,
    ),
    FusionPatternSpec(
        pattern="NSA fused quantize + indexed K-cache store",
        candidate_path=(
            "python/sglang/kernels/ops/kvcache/dsa_fused_store_index_cache.py"
            "<br>python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
        ),
        active_keywords=("fused_store_index_k_cache",),
        split_groups=(
            ("act_quant", "quant", "scale_buffer"),
            ("index_k", "cache", "store"),
        ),
        rationale_hint=(
            "NSA already has a fused quantize-and-indexed-store kernel family."
        ),
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="Fused sampling temperature + softmax",
        candidate_path=(
            "python/sglang/srt/layers/fused_sampling.py"
            "<br>python/sglang/srt/layers/sampler.py"
        ),
        active_keywords=("fused_temperature_softmax",),
        split_groups=(
            ("temperature", "temp_scale"),
            ("softmax", "sampling"),
        ),
        rationale_hint=(
            "Decode-time sampling already has fused temperature and softmax kernels."
        ),
        min_share=0.05,
        likely_share=0.5,
    ),
    FusionPatternSpec(
        pattern="Fused logit softcap",
        candidate_path=(
            "python/sglang/srt/layers/elementwise.py"
            "<br>python/sglang/srt/layers/logits_processor.py"
        ),
        active_keywords=("fused_softcap", "final_logit_softcapping"),
        rationale_hint=(
            "Logit softcap math already has dedicated fused elementwise kernels."
        ),
        min_share=0.02,
        likely_share=0.2,
    ),
    FusionPatternSpec(
        pattern="PR #20667 Qwen3.5 fused QK norm + RoPE + KV cache write",
        candidate_path=(
            "PR #20667"
            "<br>python/sglang/srt/models/qwen3_5.py"
            "<br>python/sglang/srt/models/utils.py"
        ),
        active_keywords=(
            "fused_qk_norm_rope_cache_pts_quant_shuffle",
            "fused_qk_norm_mrope_3d_cache_pts_quant_shuffle",
        ),
        split_groups=(
            ("apply_qk_norm", "qknorm", "q_norm", "k_norm"),
            ("rotary", "rope", "mrope"),
            ("cache", "kv_buffer", "cache write"),
        ),
        rationale_hint=(
            "Open SGLang ROCm PR wires a fused QK-norm plus RoPE plus KV-cache"
            " family for Qwen3.5."
        ),
        origin="inflight",
        model_include=("qwen3.5", "qwen3_5"),
        min_share=0.4,
        likely_share=2.0,
        priority=100,
        subsumes=(
            "Fused QK RMSNorm + RoPE",
            "Fused QK RoPE reshape + KV cache write",
            "Fused RoPE + KV cache store",
        ),
    ),
    FusionPatternSpec(
        pattern="PR #22392 CUTLASS FP8 scaled MM replacing nvjet",
        candidate_path=(
            "PR #22392"
            "<br>python/sglang/kernels/aot/python/sgl_kernel/gemm.py"
            "<br>python/sglang/srt/layers/quantization/fp8_utils.py"
        ),
        active_keywords=("cutlass_scaled_mm", "fp8_scaled_mm"),
        split_groups=(
            ("nvjet", "_scaled_mm"),
            ("memset", "memcpy128"),
        ),
        rationale_hint=(
            "Open SGLang PR replaces nvjet FP8 GEMM with CUTLASS to remove"
            " memset bubbles and extra copies."
        ),
        origin="inflight",
        min_share=0.2,
        likely_share=1.0,
        priority=90,
    ),
    FusionPatternSpec(
        pattern="SGLang LTX2 fused Ada values",
        candidate_path=(
            "PR #29390"
            "<br>python/sglang/kernels/ops/diffusion/triton/ltx2_ada_values.py"
            "<br>python/sglang/multimodal_gen/runtime/models/dits/ltx_2.py"
        ),
        active_keywords=(
            "ltx2_ada_values9",
            "ltx2_ada_values",
            "LTX2TransformerBlock",
        ),
        split_groups=(
            ("scale_shift_table", "timestep", "reshape"),
            ("get_ada_values", "ada", "adaln"),
            ("slice", "split", "unbind"),
        ),
        rationale_hint=(
            "SGLang mainline fuses LTX-2.3 Ada value materialization for"
            " video/audio streams; split Ada table add/reshape/slice ladders"
            " should be checked against this diffusion Triton kernel first."
        ),
        origin="upstream",
        model_include=("ltx", "ltx-2", "ltx2"),
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="SGLang LTX2 residual-gate add CUDA fast path",
        candidate_path=(
            "PR #29361"
            "<br>python/sglang/kernels/ops/diffusion/residual_gate_add.py"
            "<br>python/sglang/kernels/jit/csrc/diffusion/residual_gate_add.cuh"
            "<br>python/sglang/multimodal_gen/runtime/models/dits/ltx_2.py"
        ),
        active_keywords=(
            "diffusion_residual_gate_add",
            "residual_gate_add",
            "_ltx2_residual_gate_add",
        ),
        split_groups=(
            ("add", "mul", "gate"),
            ("residual", "update", "gate"),
            ("hidden_states", "attn_hidden_states", "gate"),
        ),
        rationale_hint=(
            "SGLang mainline fuses LTX2 residual + update * gate sites into"
            " a CUDA custom op; split add/mul gate ladders should be checked"
            " against this path before proposing a new diffusion elementwise"
            " fusion."
        ),
        origin="upstream",
        model_include=("ltx", "ltx-2", "ltx2"),
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TokenSpeed CuTe DSL MLA prefill / decode",
        candidate_path=(
            "python/tokenspeed/runtime/layers/attention/backends/tokenspeed_mla.py"
            "<br>tokenspeed-mla/python/tokenspeed_mla/mla_decode.py"
            "<br>tokenspeed-mla/python/tokenspeed_mla/mla_prefill.py"
            "<br>tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/"
            "tokenspeed_mla/__init__.py"
        ),
        active_keywords=(
            "tokenspeed_mla_decode",
            "tokenspeed_mla_prefill",
            "BlackwellMultiHeadLatentAttentionForward",
        ),
        split_groups=(
            ("mla", "flashmla", "attention", "fmha"),
            ("prefill", "decode", "verify"),
            ("fp8", "kv_cache", "page_table"),
        ),
        rationale_hint=(
            "TokenSpeed ships Blackwell CuTe DSL MLA prefill/decode kernels;"
            " split MLA support kernels should be checked against backend"
            " selection before being called novel."
        ),
        origin="upstream",
        model_include=("deepseek", "kimi", "qwen3.5", "qwen3_5"),
        min_share=0.4,
        likely_share=2.0,
    ),
    FusionPatternSpec(
        pattern="TokenSpeed MLA KV pack + FP8 quantize",
        candidate_path=(
            "tokenspeed-mla/python/tokenspeed_mla/mla_kv_pack_quantize_fp8.py"
            "<br>tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/"
            "tokenspeed_mla/__init__.py"
        ),
        active_keywords=(
            "_mla_kv_pack_quantize_fp8_kernel",
            "mla_kv_pack_quantize_fp8",
        ),
        split_groups=(
            ("k_nope", "k_pe", "cat", "concat", "pack"),
            ("quant", "fp8", "float8"),
            ("v", "kv", "cache"),
        ),
        rationale_hint=(
            "TokenSpeed fuses MLA K/V pack, concat, and FP8 quantization into"
            " one Triton kernel for chunked prefill."
        ),
        origin="upstream",
        model_include=("deepseek", "kimi", "qwen3.5", "qwen3_5"),
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TokenSpeed fused top-k + top-p sampling",
        candidate_path=(
            "tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/"  # codespell:ignore thirdparty
            "fused_topk_topp.py"
            "<br>tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/"  # codespell:ignore thirdparty
            "csrc/fused_topk_topp/fused_topk_topp.cu"
        ),
        active_keywords=("fused_topk_topp", "fused_topk_topp_renorm"),
        split_groups=(
            ("topk", "top_k"),
            ("topp", "top_p"),
            ("sampling", "renorm", "softmax"),
        ),
        rationale_hint=(
            "TokenSpeed has a fused top-k/top-p renormalization path for"
            " decode sampling."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=0.8,
    ),
    FusionPatternSpec(
        pattern="TokenSpeed persistent lm_head GEMM",
        candidate_path=(
            "tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/"  # codespell:ignore thirdparty
            "lm_head_gemm.py"
            "<br>tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/"  # codespell:ignore thirdparty
            "csrc/lm_head_gemm.cu"
        ),
        active_keywords=("lm_head_gemm",),
        split_groups=(
            ("lm_head", "logits", "vocab"),
            ("gemm", "matmul", "linear"),
        ),
        rationale_hint=(
            "TokenSpeed has a shape-gated persistent lm_head GEMM path; visible"
            " lm_head matmul ladders should be compared against it."
        ),
        origin="upstream",
        model_include=("kimi", "qwen"),
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TokenSpeed NVFP4 GEMM + SwiGLU + quant",
        candidate_path=(
            "tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/"  # codespell:ignore thirdparty
            "nvfp4_gemm_swiglu_nvfp4_quant.py"
        ),
        active_keywords=("nvfp4_gemm_swiglu_nvfp4_quant",),
        split_groups=(
            ("gemm", "nvfp4", "fp4"),
            ("swiglu", "silu", "activation", "mul"),
            ("quant", "scale", "sfc"),
        ),
        rationale_hint=(
            "TokenSpeed's CuTe DSL kernel fuses NVFP4 GEMM, SwiGLU, and"
            " optional output quantization in one expert-style path."
        ),
        origin="upstream",
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin Attention + Quantization",
        candidate_path=(
            "vllm/compilation/passes/fusion/attn_quant_fusion.py"
            "<br>vllm/v1/attention/ops/merge_attn_states.py"
            "<br>vllm/csrc/attention/merge_attn_states.cu"
            "<br>vllm/docs/design/fusions.md"
        ),
        active_keywords=(
            "merge_attn_states",
            "attn_quant_fusion",
            "output_scale",
            "output_group_scale",
        ),
        split_groups=(
            ("attention", "flash_attn", "flashattention", "mla"),
            ("quant", "fp8", "nvfp4", "group_scale"),
        ),
        rationale_hint=(
            "vLLM combines attention merge with attention-epilogue quantization."
        ),
        origin="upstream",
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin DSV3.2 fused indexer projections",
        candidate_path=(
            "vllm/model_executor/models/deepseek_v2.py"
            "<br>vllm/model_executor/models/deepseek_mtp.py"
        ),
        active_keywords=("wk_weights_proj",),
        split_groups=(
            ("wk_weights_proj", "wk", "weights_proj"),
            ("mergedcolumnparallellinear", "gemm", "matmul"),
        ),
        rationale_hint=(
            "vLLM already fuses the paired `wk` and `weights_proj` indexer"
            " projections into one DSV3.2 linear family."
        ),
        origin="upstream",
        min_share=0.2,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin RMSNorm + Quantization",
        candidate_path=(
            "vllm/compilation/passes/fusion/rms_quant_fusion.py"
            "<br>vllm/docs/design/fusions.md"
        ),
        active_keywords=(
            "fused_add_rms_norm_static_fp8_quant",
            "rms_quant_fusion",
            "norm_quant",
        ),
        split_groups=(
            ("rmsnorm", "layernorm", "fused_add_rms_norm"),
            ("quant", "fp8", "fp4", "per-group"),
        ),
        rationale_hint=(
            "vLLM already has a compile-time norm-plus-quant fusion family."
        ),
        origin="upstream",
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin SiLU+Mul + Quantization",
        candidate_path=(
            "vllm/compilation/passes/fusion/act_quant_fusion.py"
            "<br>vllm/docs/design/fusions.md"
        ),
        active_keywords=(
            "silu_mul_quant_fp4",
            "fused_silu_mul_block_quant",
            "act_quant_fusion",
        ),
        split_groups=(
            ("silu", "gelu", "act_and_mul"),
            ("quant", "fp8", "fp4", "block_quant"),
        ),
        rationale_hint=("vLLM has an activation-plus-quant fusion family."),
        origin="upstream",
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin DSV3 router GEMM",
        candidate_path=(
            "vllm/model_executor/layers/fused_moe/router/gate_linear.py"
            "<br>vllm/csrc/moe/dsv3_router_gemm_entry.cu"
        ),
        active_keywords=("dsv3_router_gemm", "fp32_router_gemm"),
        split_groups=(
            ("router", "gate", "router logits"),
            ("gemm", "matmul", "cublas", "cutlass"),
        ),
        rationale_hint=(
            "vLLM has a specialized DeepSeek router GEMM family for small"
            " decode batches."
        ),
        origin="upstream",
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin GPT-OSS router GEMM",
        candidate_path=(
            "vllm/_custom_ops.py"
            "<br>vllm/model_executor/layers/fused_moe/router/gate_linear.py"
            "<br>vllm/csrc/moe/gpt_oss_router_gemm.cu"
        ),
        active_keywords=("gpt_oss_router_gemm",),
        split_groups=(
            ("router", "gate", "router logits", "gpt_oss"),
            ("gemm", "matmul", "cublas", "cutlass"),
        ),
        rationale_hint=("vLLM has a GPT-OSS-specific router GEMM path."),
        origin="upstream",
        model_include=("gpt-oss", "gpt_oss"),
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM-origin DeepSeek min-latency fused QKV-A projection",
        candidate_path=(
            "vllm/model_executor/models/deepseek_v2.py"
            "<br>vllm/csrc/dsv3_fused_a_gemm.cu"
        ),
        active_keywords=("dsv3_fused_a_gemm", "fused_qkv_a_proj"),
        split_groups=(
            ("q_a_proj", "kv_a_proj", "weights_proj"),
            ("gemm", "matmul", "cutlass", "cublas"),
        ),
        rationale_hint=(
            "vLLM has a fused DeepSeek QKV-A projection family for decode"
            " latency reduction."
        ),
        origin="upstream",
        model_include=("deepseek", "glm"),
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="PR #38621 fused QK norm + RoPE + cache + quant",
        candidate_path=(
            "PR #38621"
            "<br>vllm/csrc/fused_qk_norm_rope_cache_quant.cu"
            "<br>vllm/compilation/passes/fusion/qk_norm_rope_cache_quant_fusion.py"
        ),
        active_keywords=("fused_qk_norm_rope_cache_quant",),
        split_groups=(
            ("qknorm", "q_norm", "k_norm"),
            ("rope", "rotary", "mrope"),
            ("cache", "kv_buffer", "cache write"),
            ("quant", "fp8", "nvfp4"),
        ),
        rationale_hint=(
            "Open vLLM PR covers QK-norm plus RoPE plus cache plus quant as"
            " one fusion family."
        ),
        origin="inflight",
        min_share=0.4,
        likely_share=2.0,
        priority=100,
        subsumes=("vLLM-origin Attention + Quantization",),
    ),
    FusionPatternSpec(
        pattern="vLLM-origin MiniMax allreduce_rms kernels",
        candidate_path="vllm/model_executor/models/minimax_m2.py",
        active_keywords=("minimax_allreduce_rms", "minimax_allreduce_rmsnorm"),
        split_groups=(
            ("q_norm", "k_norm", "rmsnorm", "minimax"),
            ("allreduce", "all_reduce", "cross_device_reduce"),
        ),
        rationale_hint=(
            "vLLM includes the TRTLLM-derived MiniMax allreduce-plus-RMSNorm"
            " kernel family."
        ),
        origin="upstream",
        model_include=("minimax",),
        min_share=0.3,
        likely_share=1.5,
    ),
    FusionPatternSpec(
        pattern="vLLM fused residual add + RMSNorm",
        candidate_path=(
            "vllm/_custom_ops.py<br>vllm/compilation/passes/fusion/rms_quant_fusion.py"
        ),
        active_keywords=(
            "fused_add_rms_norm",
            "fused_add_rms_norm_static_fp8_quant",
        ),
        rationale_hint=(
            "vLLM exposes fused residual-add-plus-RMSNorm kernels and matching"
            " compile-time hooks."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="vLLM fused activation-and-mul",
        candidate_path=(
            "vllm/_custom_ops.py<br>vllm/compilation/passes/fusion/act_quant_fusion.py"
        ),
        active_keywords=(
            "silu_and_mul",
            "silu_and_mul_quant",
            "silu_and_mul_per_block_quant",
            "act_and_mul",
        ),
        rationale_hint=(
            "vLLM ships fused activation-and-multiply kernels plus quantized"
            " variants for the MLP epilogue."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TensorRT-LLM FlashInfer residual add + RMSNorm",
        candidate_path=(
            "tensorrt_llm/_torch/custom_ops/flashinfer_custom_ops.py"
            "<br>tensorrt_llm/_torch/modules/rms_norm.py"
            "<br>tensorrt_llm/_torch/auto_deploy/transform/library/fused_add_rms_norm.py"
        ),
        active_keywords=(
            "flashinfer_fused_add_rmsnorm",
            "flashinfer_gemma_fused_add_rmsnorm",
            "flashinfer::norm::FusedAddRMSNormKernel",
            "FusedAddRMSNormKernel",
            "auto_deploy::flashinfer_fused_add_rms_norm_inplace",
        ),
        rationale_hint=(
            "TensorRT-LLM exposes a FlashInfer fused residual-add plus RMSNorm"
            " family, including AutoDeploy rewrites."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TensorRT-LLM Triton fused residual add + RMSNorm + FP8 quant",
        candidate_path=(
            "tensorrt_llm/_torch/auto_deploy/custom_ops/normalization/"
            "triton_fused_add_rms_norm_quant_fp8.py"
            "<br>tensorrt_llm/_torch/auto_deploy/transform/library/"
            "fuse_rmsnorm_quant_fp8.py"
        ),
        active_keywords=(
            "triton_fused_add_rms_norm_quant_fp8",
            "fuse_rmsnorm_quant_fp8",
        ),
        rationale_hint=(
            "TensorRT-LLM mainline has a Triton residual-add plus RMSNorm plus"
            " FP8-quant family in AutoDeploy."
        ),
        origin="upstream",
        min_share=0.2,
        likely_share=1.0,
        priority=20,
    ),
    FusionPatternSpec(
        pattern="TensorRT-LLM FlashInfer RMSNorm family",
        candidate_path=(
            "tensorrt_llm/_torch/custom_ops/flashinfer_custom_ops.py"
            "<br>tensorrt_llm/_torch/modules/rms_norm.py"
            "<br>tensorrt_llm/_torch/auto_deploy/custom_ops/normalization/rms_norm.py"
        ),
        active_keywords=(
            "flashinfer_rmsnorm",
            "flashinfer_gemma_rmsnorm",
            "auto_deploy::flashinfer_rms_norm",
        ),
        rationale_hint=(
            "TensorRT-LLM lowers RMSNorm-style ladders to FlashInfer kernels"
            " and AutoDeploy custom ops."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=1.0,
    ),
    FusionPatternSpec(
        pattern="TensorRT-LLM FlashInfer activation / gate epilogues",
        candidate_path=(
            "tensorrt_llm/_torch/custom_ops/flashinfer_custom_ops.py"
            "<br>tensorrt_llm/_torch/auto_deploy/transform/library/fuse_silu_mul.py"
            "<br>tensorrt_llm/_torch/models/modeling_gemma3.py"
        ),
        active_keywords=(
            "flashinfer_silu_and_mul",
            "flashinfer_gelu_tanh_and_mul",
            "auto_deploy::silu_and_mul",
        ),
        rationale_hint=(
            "TensorRT-LLM already rewrites gate activation plus multiply"
            " ladders into FlashInfer epilogue kernels."
        ),
        origin="upstream",
        min_share=0.1,
        likely_share=1.0,
    ),
)
