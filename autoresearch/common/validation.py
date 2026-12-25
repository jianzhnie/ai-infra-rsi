"""Validate offline inputs, record identities and report destinations."""

import math
from collections.abc import Iterable, Iterator
from pathlib import Path


def output_aliases_input(output: Path, inputs: Iterable[Path]) -> bool:
    """Check both resolved paths and file identities to catch hard links."""
    destination = output.resolve()
    exists = destination.exists()
    return any(
        destination == source.resolve()
        or (exists and source.exists() and destination.samefile(source))
        for source in inputs
    )


def required_text(value: object, label: str) -> str:
    """Reject blank fields without normalizing identifiers or evidence."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def required_identifier(value: object, label: str) -> str:
    """Reject padding instead of silently changing the identity in a receipt."""
    identifier = required_text(value, label)
    if identifier != identifier.strip():
        raise ValueError(f"Unexpected whitespace in {label}")
    return identifier


def required_mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def exact_fields(value: object, fields: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} has missing or unknown fields")
    return value


def finite_value(value, label: str) -> float:
    """Accept signed quality scores, including zero, but reject boolean flags."""
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be finite")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def finite_number(value, label: str, *, allow_zero: bool = False) -> float:
    value = finite_value(value, label)
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be {qualifier}")
    return value


def nonnegative_integer(value, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < 0 or (positive and value < 1):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be a {qualifier} integer")
    return value


def require_list_size(values: object, label: str, minimum: int) -> None:
    """Check the collection before computing statistics or iterating records."""
    nonnegative_integer(minimum, "minimum", positive=True)
    if not isinstance(values, list) or len(values) < minimum:
        raise ValueError(f"{label} requires at least {minimum} entries")


def unique_records(
    records: list[dict], fields: set[str], label: str, key: str, *, minimum: int = 1
) -> Iterator[dict]:
    """Validate records in input order before each domain-specific calculation."""
    require_list_size(records, f"{label} list", minimum)
    seen = set()
    for record in records:
        exact_fields(record, fields, label)
        identifier = required_text(record[key], key)
        if identifier in seen:
            raise ValueError(f"Duplicate {key}")
        seen.add(identifier)
        yield record


def unique_identifiers(values: list, label: str) -> set[str]:
    require_list_size(values, label, 1)
    ids = {required_identifier(item, label) for item in values}
    if len(ids) != len(values):
        raise ValueError(f"Duplicate {label}")
    return ids
