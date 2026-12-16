"""Synchronize local Skill contract blocks and the generated catalog."""

import argparse
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs/skill-catalog.md")
SKILLS = Path(".agents/skills")
CONTRACTS = Path(".agents/local-skill-contracts.json")
LABELS = {
    "when_to_use": "适用范围",
    "preconditions": "输入与前置条件",
    "workflow": "工作流程",
    "validation": "验证",
    "deliverables": "交付证据",
}
CONTRACT_FIELDS = tuple(LABELS)
START = "<!-- BEGIN LOCAL CONTRACT -->"
END = "<!-- END LOCAL CONTRACT -->"
FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.S)
BLOCK = re.compile(rf"\n?{re.escape(START)}.*?{re.escape(END)}\n?", re.S)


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


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_json_object(path: Path) -> dict[str, object]:
    """Load a JSON object and reject duplicate keys or unexpected top-level types."""
    try:
        value = json.loads(path.read_text(), object_pairs_hook=_unique_json_object)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def parse_metadata(text: str) -> dict:
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError("Missing frontmatter")
    metadata = yaml.load(match[1], Loader=_UniqueKeyLoader)
    if not isinstance(metadata, dict):
        raise ValueError("Frontmatter must be a mapping")
    return metadata


def render_block(contract: dict) -> str:
    lines = [START, "## 本仓使用契约", ""]
    for field in CONTRACT_FIELDS:
        lines.append(f"- **{LABELS[field]}**：{contract[field]}")
    requires = contract.get("requires_skills", [])
    if requires:
        lines.append(f"- **组合依赖**：{', '.join(f'`{name}`' for name in requires)}")
    lines.extend([END, ""])
    return "\n".join(lines)


def synchronize_text(text: str, contract: dict) -> str:
    text = BLOCK.sub("\n", text)
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError("Missing frontmatter")
    prefix = match[0]
    suffix = text[len(prefix) :].lstrip("\n")
    return f"{prefix}\n{render_block(contract)}\n{suffix}"


def synchronize_blocks(root: Path = ROOT, *, check: bool = False) -> list[Path]:
    contracts = load_json_object(root / CONTRACTS)
    pending = {}
    for entry in sorted((root / SKILLS).glob("*/SKILL.md")):
        original = entry.read_text()
        expected = synchronize_text(original, contracts[entry.parent.name])
        if original == expected:
            continue
        pending[entry] = expected
    if not check:
        for entry, expected in pending.items():
            entry.write_text(expected)
    return list(pending)


def render_catalog(root: Path = ROOT) -> str:
    contracts = load_json_object(root / CONTRACTS)
    lines = [
        "# Skill 清单",
        "",
        "<!-- 由 scripts/sync_skills.py 生成，请勿手工编辑。 -->",
        "",
        f"执行方法以各 SKILL.md 为准，本地边界以 `{CONTRACTS.as_posix()}` 为准；"
        "任务选择见[路由](skills.md)。状态不表示真实客户端或设备验证通过。",
        "",
        "| Skill | 类型 | 维护状态 | 适用任务 | 来源 |",
        "| --- | --- | --- | --- | --- |",
    ]
    workflows = []
    for entry in sorted((root / SKILLS).glob("*/SKILL.md")):
        try:
            metadata = parse_metadata(entry.read_text())
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"{entry}: {error}") from error
        name = metadata["name"]
        contract = contracts[name]
        kind = contract.get("kind", "atomic")
        status = contract.get("maintenance_status", "experimental")
        description = metadata["description"].replace("|", "\\|").replace("\n", " ")
        upstream = entry.parent / "UPSTREAM.md"
        if not upstream.exists():
            upstream = entry.parent / "references/UPSTREAM.md"
        source = (
            f"[上游适配](../{upstream.relative_to(root).as_posix()})"
            if upstream.exists()
            else "本仓维护"
        )
        link = f"[{name}](../{entry.relative_to(root).as_posix()})"
        lines.append(f"| {link} | {kind} | {status} | {description} | {source} |")
        requires = contract.get("requires_skills", [])
        if requires:
            workflows.append((name, requires))
    lines.extend(["", "## Workflow 依赖", ""])
    for name, requires in workflows:
        skills = ", ".join(f"`{required}`" for required in requires)
        lines.append(f"- `{name}`：{skills}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Detect stale outputs")
    args = parser.parse_args()
    expected_catalog = render_catalog()
    destination = ROOT / OUTPUT
    catalog_stale = (
        not destination.exists() or destination.read_text() != expected_catalog
    )
    stale_blocks = synchronize_blocks(check=args.check)
    if args.check and (stale_blocks or catalog_stale):
        details = [str(path) for path in stale_blocks]
        if catalog_stale:
            details.append(str(destination))
        parser.exit(
            1,
            "Stale Skill outputs; run scripts/sync_skills.py\n"
            + "\n".join(details)
            + "\n",
        )
    if not args.check and catalog_stale:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(expected_catalog)
    print(
        f"Skill outputs synchronized: {len(stale_blocks)} contract block(s) updated."
        if not args.check
        else "Skill contract blocks and catalog are synchronized."
    )


if __name__ == "__main__":
    main()
