"""Uniform Skill contract blocks are idempotent and preserve upstream content."""

import json
from pathlib import Path

from scripts.sync_skills import CONTRACT_FIELDS, synchronize_blocks


def test_contract_blocks_preserve_frontmatter_and_body(tmp_path: Path) -> None:
    skill = tmp_path / ".agents/skills/example/SKILL.md"
    skill.parent.mkdir(parents=True)
    original = "---\nname: example\ncustom: preserved\n---\n\nUpstream body.\n"
    skill.write_text(original)
    contract = dict.fromkeys(CONTRACT_FIELDS, "Local policy")
    (tmp_path / ".agents/local-skill-contracts.json").write_text(
        json.dumps({"example": contract})
    )

    assert synchronize_blocks(tmp_path) == [skill]
    first = skill.read_text()
    assert "custom: preserved" in first
    assert "Upstream body." in first
    assert first.count("## 本仓使用契约") == 1
    assert synchronize_blocks(tmp_path) == []
    assert skill.read_text() == first


def test_contract_block_update_does_not_duplicate_content(tmp_path: Path) -> None:
    skill = tmp_path / ".agents/skills/example/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: example\n---\nBody\n")
    contract = {field: f"Before {field}" for field in CONTRACT_FIELDS}
    catalog = tmp_path / ".agents/local-skill-contracts.json"
    catalog.write_text(json.dumps({"example": contract}))
    synchronize_blocks(tmp_path)
    contract["workflow"] = "After"
    catalog.write_text(json.dumps({"example": contract}))

    synchronize_blocks(tmp_path)

    text = skill.read_text()
    assert "Before workflow" not in text
    assert text.count("After") == 1
    assert text.count("## 本仓使用契约") == 1
