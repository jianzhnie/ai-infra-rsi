"""Generate the Skill catalog from frontmatter and local sidecar contracts."""

import argparse
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs/skill-catalog.md")


def render_catalog(root: Path = ROOT) -> str:
    contracts = json.loads((root / ".agents/skill-contracts.json").read_text())
    lines = [
        "# Skill 清单",
        "",
        "<!-- 由 scripts/sync_skill_catalog.py 生成，请勿手工编辑。 -->",
        "",
        "执行方法以各 SKILL.md 为准，本地边界以 `.agents/skill-contracts.json` 为准；"
        "任务选择见[路由](component-skills.md)。状态不表示真实客户端或设备验证通过。",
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
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = ROOT / OUTPUT
    expected = render_catalog()
    if args.check:
        if not destination.exists() or destination.read_text() != expected:
            parser.exit(
                1, "Skill catalog is stale; run scripts/sync_skill_catalog.py\n"
            )
    else:
        destination.write_text(expected)
    print("Skill catalog is synchronized.")


if __name__ == "__main__":
    main()
