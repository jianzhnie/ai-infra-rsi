"""Strict UTF-8 JSON for offline workflow and performance commands."""

import hashlib
import json
from pathlib import Path

from .validation import finite_value


def canonical_json_bytes(value: object) -> bytes:
    """Stable encoding shared by whole records and streaming trace events."""
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def json_fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    return finite_value(float(token), "JSON number")


def strict_decoder() -> json.JSONDecoder:
    """Give incremental and whole-file readers the same JSON value rules."""
    return json.JSONDecoder(
        object_pairs_hook=_unique_object,
        parse_constant=_finite_float,
        parse_float=_finite_float,
    )


def _decode(text: str, source: str):
    try:
        return strict_decoder().decode(text)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def read_json(path: Path):
    return _decode(path.read_text(encoding="utf-8"), str(path))


def read_jsonl(path: Path) -> list:
    """Keep physical line numbers even when the ledger contains blank lines."""
    with path.open(encoding="utf-8") as stream:
        return [
            _decode(line, f"{path}:{number}")
            for number, line in enumerate(stream, 1)
            if line.strip()
        ]


def print_json(result: object) -> None:
    # Finish serialization before writing stdout so failures leave no partial report.
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
