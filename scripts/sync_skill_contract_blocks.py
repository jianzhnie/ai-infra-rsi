"""Synchronize uniform local contract blocks without rewriting upstream Skill bodies."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


def synchronize(root: Path = ROOT, *, check: bool = False) -> list[Path]:
    contracts = json.loads((root / ".agents/skill-contracts.json").read_text())
    stale = []
    for entry in sorted((root / ".agents/skills").glob("*/SKILL.md")):
        expected = synchronize_text(entry.read_text(), contracts[entry.parent.name])
        if entry.read_text() == expected:
            continue
        stale.append(entry)
        if not check:
            entry.write_text(expected)
    return stale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = synchronize(check=args.check)
    if args.check and stale:
        parser.exit(
            1,
            "Stale local Skill contracts; run scripts/sync_skill_contract_blocks.py\n"
            + "\n".join(str(path) for path in stale)
            + "\n",
        )
    print(
        f"Skill contract blocks synchronized: {len(stale)} updated"
        if not args.check
        else "Skill contract blocks are synchronized."
    )


if __name__ == "__main__":
    main()
