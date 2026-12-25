"""Shared YAML parsing for Skill entries and client role adapters."""

import re

import yaml

FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.S)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects ambiguous duplicate mapping keys."""


def _construct_unique_mapping(loader, node, deep=False):
    # Check keys before SafeLoader flattens YAML merge keys. Explicit values
    # may override merged defaults, but duplicate keys in the authored mapping
    # itself are almost certainly an authoring error.
    seen = set()
    for key_node, _value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
        except TypeError:
            # Let SafeLoader raise its normal error for an unhashable key.
            continue
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def yaml_mapping(text: str, label: str) -> dict:
    metadata = yaml.load(text, Loader=_UniqueKeyLoader)
    if not isinstance(metadata, dict):
        raise ValueError(f"{label} must be a mapping")
    return metadata


def parse_metadata(text: str) -> dict:
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError("Missing frontmatter")
    return yaml_mapping(match[1], "Frontmatter")
