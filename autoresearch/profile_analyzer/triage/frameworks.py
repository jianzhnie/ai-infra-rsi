"""Identify the serving framework from local trace metadata and event labels."""

import json
from pathlib import Path

from .. import trace_io
from .normalization import normalize_text

FRAMEWORK_LABELS = {
    "auto": "auto",
    "sglang": "SGLang",
    "vllm": "vLLM",
    "trtllm": "TensorRT-LLM",
    "tokenspeed": "TokenSpeed",
}
FRAMEWORK_ALIASES = {
    "": "auto",
    "auto": "auto",
    "sglang": "sglang",
    "sgl": "sglang",
    "vllm": "vllm",
    "trt": "trtllm",
    "tllm": "trtllm",
    "trtllm": "trtllm",
    "tensorrt-llm": "trtllm",
    "tensorrtllm": "trtllm",
    "tokenspeed": "tokenspeed",
    "token-speed": "tokenspeed",
    "ts": "tokenspeed",
}


def canonicalize_framework(value: object) -> str:
    lowered = normalize_text(value).lower().replace("_", "-")
    return FRAMEWORK_ALIASES.get(lowered, "auto")


def framework_display_name(value: object) -> str:
    return FRAMEWORK_LABELS.get(canonicalize_framework(value), str(value))


def detect_framework_from_text(text: object) -> str | None:
    lowered = normalize_text(text).lower()
    if not lowered:
        return None
    if any(token in lowered for token in ("tokenspeed", "token-speed", "/ts/")):
        return "tokenspeed"
    if any(
        token in lowered
        for token in (
            "tensorrt_llm",
            "tensorrt-llm",
            "trtllm",
            "pyexecutor",
        )
    ):
        return "trtllm"
    if "vllm" in lowered:
        return "vllm"
    if any(token in lowered for token in ("python/sglang/", "sgl_kernel/", "sglang/")):
        return "sglang"
    return None


def detect_framework_from_server_args(server_args: dict | None) -> str | None:
    if not isinstance(server_args, dict) or not server_args:
        return None
    lowered_keys = {normalize_text(key).lower() for key in server_args}
    text = json.dumps(server_args, sort_keys=True)
    if any(token in text.lower() for token in ("tokenspeed", "token-speed")):
        return "tokenspeed"
    if lowered_keys & {
        "attn_tp_size",
        "dense_tp_size",
        "moe_tp_size",
        "enable_mla_l1_5_cache",
        "mla_chunk_multiplier",
        "comm_fusion_max_num_tokens",
        "enable_allreduce_fusion",
    }:
        return "tokenspeed"
    text_hint = detect_framework_from_text(text)
    if text_hint:
        return text_hint
    if lowered_keys & {
        "attention_backend",
        "sampling_backend",
        "disable_cuda_graph",
        "disable_piecewise_cuda_graph",
        "chunked_prefill_size",
        "schedule_policy",
    }:
        return "sglang"
    return None


def detect_framework_from_trace(trace: object) -> str | None:
    text_samples: list[str] = []
    for event in trace_io.extract_trace_events(trace)[:256]:
        text_samples.extend(
            [
                str(event.get("name", "")),
                str(event.get("cat", "")),
                str(event.get("pid", "")),
            ]
        )
        trace_args = event.get("args")
        if isinstance(trace_args, dict):
            for key, value in list(trace_args.items())[:8]:
                text_samples.append(str(key))
                if isinstance(value, str):
                    text_samples.append(value)
    return detect_framework_from_text(" ".join(text_samples))


def resolve_framework(
    requested: str, *, input_path: Path, server_args: dict | None, traces: list[Path]
) -> str:
    """Prefer explicit and metadata hints, then probe only selected traces."""
    explicit = canonicalize_framework(requested)
    if explicit != "auto":
        return explicit
    hint = detect_framework_from_server_args(server_args) or detect_framework_from_text(
        str(input_path)
    )
    if hint:
        return hint
    for path in traces:
        try:
            hint = detect_framework_from_trace(trace_io.load_trace_json(path))
        except (OSError, ValueError, EOFError):
            continue
        if hint:
            return hint
    return "sglang"
