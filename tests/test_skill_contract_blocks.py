"""Uniform Skill contract blocks are idempotent and preserve authored procedures."""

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
    assert first.count("## 职责边界") == 1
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
    assert text.count("## 职责边界") == 1


def test_missing_marker_cannot_swallow_procedure(tmp_path):
    import pytest

    from scripts.sync_skills import synchronize_text

    broken = "---\nname: example\n---\n<!-- BEGIN LOCAL CONTRACT -->\nManual procedure"
    with pytest.raises(ValueError, match="markers"):
        synchronize_text(broken, dict.fromkeys(CONTRACT_FIELDS, "policy"))


def test_nested_markers_do_not_delete_handwritten_content():
    import pytest

    from scripts.sync_skills import END, FOOTER, FOOTER_END, START, synchronize_text

    broken = (
        f"---\nname: example\n---\n{FOOTER}\n{START}\nx\n{END}\nProcedure\n{FOOTER_END}"
    )
    with pytest.raises(ValueError, match="markers"):
        synchronize_text(broken, dict.fromkeys(CONTRACT_FIELDS, "policy"))
