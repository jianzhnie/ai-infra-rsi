"""Synchronize local Skill contract blocks and the generated catalog."""

import argparse
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs/skill-catalog.md")
CONTRACT_FIELDS = (
    "when_to_use",
    "preconditions",
    "workflow",
    "validation",
    "deliverables",
)
LABELS = {
    "when_to_use": "适用范围",
    "preconditions": "输入与前置条件",
    "workflow": "工作流程",
    "validation": "验证",
    "deliverables": "交付证据",
}
START = "<!-- BEGIN LOCAL CONTRACT -->"
END = "<!-- END LOCAL CONTRACT -->"
FRONTMATTER = re.compile(r"\A(---\r?\n.*?\r?\n---(?:\r?\n|$))", re.S)
BLOCK = re.compile(rf"\n?{re.escape(START)}.*?{re.escape(END)}\n?", re.S)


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
    prefix = match[1]
    suffix = text[len(prefix) :].lstrip("\n")
    return f"{prefix}\n{render_block(contract)}\n{suffix}"


def synchronize_blocks(root: Path = ROOT, *, check: bool = False) -> list[Path]:
    contracts = json.loads((root / ".agents/local-skill-contracts.json").read_text())
    stale = []
    for entry in sorted((root / ".agents/skills").glob("*/SKILL.md")):
        original = entry.read_text()
        expected = synchronize_text(original, contracts[entry.parent.name])
        if original == expected:
            continue
        stale.append(entry)
        if not check:
            entry.write_text(expected)
    return stale


def render_catalog(root: Path = ROOT) -> str:
    contracts = json.loads((root / ".agents/local-skill-contracts.json").read_text())
    lines = [
        "# Skill 清单",
        "",
        "<!-- 由 scripts/sync_skills.py 生成，请勿手工编辑。 -->",
        "",
        "执行方法以各 SKILL.md 为准，本地边界以 `.agents/local-skill-contracts.json` 为准；"
        "任务选择见[路由](skills.md)。状态不表示真实客户端或设备验证通过。",
        "",
        "| Skill | 类型 | 维护状态 | 适用任务 | 来源 |",
        "| --- | --- | --- | --- | --- |",
    ]
    workflows = []
    for entry in sorted((root / ".agents/skills").glob("*/SKILL.md")):
        text = entry.read_text()
        match = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", text, re.S)
        if not match:
            raise ValueError(f"Missing frontmatter: {entry}")
        metadata = yaml.safe_load(match[1])
        name = metadata["name"]
        contract = contracts[name]
        kind = contract.get("kind", "atomic")
        status = contract.get("maintenance_status", "experimental")
        description = metadata["description"].replace("|", "\\|").replace("\n", " ")
        upstream = entry.parent / "UPSTREAM.md"
        if not upstream.exists():
            upstream = entry.parent / "references/UPSTREAM.md"
        source = (
            f"[上游适配](../.agents/skills/{name}/{upstream.relative_to(entry.parent).as_posix()})"
            if upstream.exists()
            else "本仓维护"
        )
        link = f"[{name}](../.agents/skills/{name}/SKILL.md)"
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
    if not args.check:
        destination.write_text(expected_catalog)
    print(
        f"Skill outputs synchronized: {len(stale_blocks)} contract block(s) updated."
        if not args.check
        else "Skill contract blocks and catalog are synchronized."
    )


if __name__ == "__main__":
    main()
