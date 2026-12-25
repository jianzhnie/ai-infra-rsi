"""Local skill contracts detect drift without normalizing upstream metadata."""

import json

import pytest

from scripts.check_skills import CONTRACT_FIELDS, check
from scripts.sync_skills import OUTPUT, render_catalog, synchronize_blocks


def fixture(root):
    folder = root / ".agents/skills/example"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nname: example\ndescription: "Use: example task"\n'
        "vendor_extension: {custom: true}\n---\n# Example\n[detail](detail.md)\n"
    )
    (folder / "detail.md").write_text("Task details\n")
    (root / ".agents/README.md").write_text("[example](skills/example/SKILL.md)\n")
    (root / ".agents/local-skill-contracts.json").write_text(
        json.dumps({"example": dict.fromkeys(CONTRACT_FIELDS, "Local policy")})
    )
    return folder


def test_upstream_extensions_and_sidecar_are_supported(tmp_path) -> None:
    fixture(tmp_path)
    assert check(tmp_path) == []


@pytest.mark.parametrize("fault", ["resource", "section", "index", "yaml"])
def test_invalid_skill_resources_or_contracts_are_reported(tmp_path, fault) -> None:
    folder = fixture(tmp_path)
    if fault == "resource":
        (folder / "detail.md").unlink()
    elif fault == "section":
        p = tmp_path / ".agents/local-skill-contracts.json"
        data = json.loads(p.read_text())
        data["example"].pop("validation")
        p.write_text(json.dumps(data))
    elif fault == "index":
        (tmp_path / ".agents/README.md").write_text("")
    else:
        (folder / "SKILL.md").write_text("---\nname: [broken\n---\n")
    assert check(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "python3 -m autoresearch.old_entry",
        "python -S -m autoresearch.old_entry",
        "torchrun --standalone --nproc-per-node=8 --module autoresearch.old_entry",
        "bash autoresearch/tools/old-entry.sh",
        "python3 scripts/old_entry.py",
    ],
)
def test_local_commands_are_checked_in_prose_and_fenced_examples(tmp_path, command):
    folder = fixture(tmp_path)
    for example in (f"Use `{command}`.", f"```sh\n{command} input.json\n```"):
        (folder / "detail.md").write_text(example)
        errors = check(tmp_path)
        assert any(
            "detail.md" in error and "Missing or escaping command" in error
            for error in errors
        )


def test_local_command_targets_are_resolved_without_execution(tmp_path):
    root = tmp_path / "project"
    folder = fixture(root)
    (folder / "detail.md").write_text(
        "python3 -m autoresearch.pkg\npython3 -m autoresearch.cli\n"
        "bash ./autoresearch/tools/local.sh\npython3 scripts/local.py\n"
        "python3 -m external.pkg\npython3 -m autoresearch.$MODULE\n"
    )
    for target in [
        "autoresearch/pkg/__main__.py",
        "autoresearch/cli.py",
        "autoresearch/tools/local.sh",
        "scripts/local.py",
    ]:
        path = root / target
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('raise RuntimeError("must not run")')
    assert check(root) == []
    (root / "autoresearch/pkg/__main__.py").unlink()
    assert len(check(root)) == 1
    outside = tmp_path / "outside.py"
    outside.write_text("pass")
    script = root / "scripts/local.py"
    script.unlink()
    script.symlink_to(outside)
    assert len(check(root)) == 2


def test_bad_url_does_not_interrupt_resource_checks(tmp_path):
    folder = fixture(tmp_path)
    (folder / "detail.md").write_text("[bad](https://[missing)\n[also](gone.md)")
    errors = check(tmp_path)
    assert len(errors) == 2
    assert any("Invalid link" in error for error in errors)
    assert any("gone.md" in error for error in errors)


def test_duplicate_frontmatter_keys_are_rejected(tmp_path) -> None:
    folder = fixture(tmp_path)
    (folder / "SKILL.md").write_text(
        "---\nname: example\nname: shadow\ndescription: Example skill.\n---\n"
    )

    errors = check(tmp_path)

    assert any("duplicate key 'name'" in error for error in errors)


def test_duplicate_nested_frontmatter_keys_are_rejected(tmp_path) -> None:
    folder = fixture(tmp_path)
    (folder / "SKILL.md").write_text(
        "---\nname: example\ndescription: Example skill.\n"
        "vendor_extension:\n  nested:\n    enabled: true\n    enabled: false\n"
        "---\n"
    )

    errors = check(tmp_path)

    assert any("duplicate key 'enabled'" in error for error in errors)


def test_yaml_merge_key_can_be_overridden_explicitly(tmp_path) -> None:
    folder = fixture(tmp_path)
    (folder / "SKILL.md").write_text(
        "---\nname: example\ndescription: Example skill.\n"
        "defaults: &defaults\n  nested: {enabled: true}\n"
        "vendor_extension:\n  <<: *defaults\n  nested: {enabled: false}\n"
        "---\n"
    )

    assert check(tmp_path) == []


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("[]", "Expected a JSON object"),
        ('{"example": {}, "example": {}}', "Duplicate JSON key"),
    ],
)
def test_sidecar_catalog_rejects_invalid_json_objects(
    tmp_path, content, expected
) -> None:
    fixture(tmp_path)
    (tmp_path / ".agents/local-skill-contracts.json").write_text(content)

    errors = check(tmp_path)

    assert any(expected in error for error in errors)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ("[]", "Expected a JSON object"),
        (
            '{"repository": "https://github.com/example/repo"}',
            "Invalid provenance path",
        ),
        (
            json.dumps(
                {
                    "repository": "https://github.com/example/repo",
                    "path": "../outside",
                    "requested_ref": "main",
                    "resolved_commit": None,
                }
            ),
            "Invalid provenance path",
        ),
        (
            json.dumps(
                {
                    "repository": "https://github.com/example/repo",
                    "path": "skills/example",
                    "requested_ref": "main",
                }
            ),
            "Missing resolved_commit",
        ),
        (
            '{"repository": "https://github.com/example/repo", '
            '"path": "skills/example", "requested_ref": "main", '
            '"requested_ref": "shadow", "resolved_commit": null}',
            "Duplicate JSON key",
        ),
    ],
)
def test_install_source_requires_valid_snapshot_shape(
    tmp_path, metadata, expected
) -> None:
    folder = fixture(tmp_path)
    (folder / "INSTALL_SOURCE.json").write_text(metadata)

    errors = check(tmp_path)

    assert any(expected in error for error in errors)


def test_workflow_rejects_unknown_dependency(tmp_path) -> None:
    fixture(tmp_path)
    path = tmp_path / ".agents/local-skill-contracts.json"
    contract = dict.fromkeys(CONTRACT_FIELDS, "Local policy")
    contract.update(kind="workflow", requires_skills=["missing"])
    path.write_text(json.dumps({"example": contract}))

    errors = check(tmp_path)

    assert any("unknown required Skill missing" in error for error in errors)


def test_workflow_rejects_dependency_cycle(tmp_path) -> None:
    fixture(tmp_path)
    other = tmp_path / ".agents/skills/other"
    other.mkdir()
    (other / "SKILL.md").write_text(
        "---\nname: other\ndescription: Other workflow.\n---\n"
    )
    (tmp_path / ".agents/README.md").write_text(
        "[example](skills/example/SKILL.md)\n[other](skills/other/SKILL.md)\n"
    )
    example = dict.fromkeys(CONTRACT_FIELDS, "Local policy")
    example.update(kind="workflow", requires_skills=["other"])
    other_contract = dict.fromkeys(CONTRACT_FIELDS, "Local policy")
    other_contract.update(kind="workflow", requires_skills=["example"])
    (tmp_path / ".agents/local-skill-contracts.json").write_text(
        json.dumps({"example": example, "other": other_contract})
    )

    errors = check(tmp_path)

    assert any("Workflow dependency cycle" in error for error in errors)


def test_generated_skill_catalog_detects_stale_content(tmp_path) -> None:
    fixture(tmp_path)
    (tmp_path / ".agents/README.md").write_text("Roles are indexed separately.\n")
    document = tmp_path / OUTPUT
    document.parent.mkdir()
    document.write_text("# Skill 清单\n\n## 上游参考\n")
    document.write_text(render_catalog(tmp_path))
    synchronize_blocks(tmp_path)
    assert check(tmp_path) == []

    document.write_text("stale\n" + document.read_text())
    assert any("stale generated Skill catalog" in error for error in check(tmp_path))


@pytest.mark.parametrize("dependencies", [None, 1, [{}]])
def test_invalid_dependencies_are_reported_before_traversal(tmp_path, dependencies):
    fixture(tmp_path)
    contract = dict.fromkeys(CONTRACT_FIELDS, "Local policy")
    contract.update(kind="workflow", requires_skills=dependencies)
    path = tmp_path / ".agents/local-skill-contracts.json"
    path.write_text(json.dumps({"example": contract}))
    assert any("Invalid requires_skills" in error for error in check(tmp_path))


def test_manual_catalog_sources_survive_regeneration(tmp_path):
    fixture(tmp_path)
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    sha = "a" * 40
    appendix = f"## 上游参考\n\n### example\n\n- [`aaaaaaa`](https://github.com/example/project/blob/{sha}/skills/x/SKILL.md)\n\n## 署名与许可\n\nAttribution.\n"
    path.write_text("# Skill 清单\n\n" + appendix)
    rendered = render_catalog(tmp_path)
    assert rendered.endswith(appendix)
    assert "[源文件](#example)" in rendered
    path.write_text(rendered)
    assert render_catalog(tmp_path) == rendered

    for broken in (
        rendered.replace(sha, "main"),
        rendered.replace("### example", "### absent"),
        rendered.replace("aaaaaaa`", "bbbbbbb`"),
        rendered.replace("## 上游参考", "## Lost"),
    ):
        path.write_text(broken)
        with pytest.raises(ValueError):
            render_catalog(tmp_path)


def test_all_sources_require_pinned_links_even_for_multi_source_skill(tmp_path):
    fixture(tmp_path)
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    path.write_text(
        "# Skill 清单\n\n## 上游参考\n\n### example\n\n"
        f"- [`aaaaaaa`](https://github.com/example/project/blob/{'a' * 40}/skills/x/SKILL.md)\n"
        "- [extra](https://github.com/example/project/blob/main/skills/y/SKILL.md)\n"
    )
    with pytest.raises(ValueError, match="pinned"):
        render_catalog(tmp_path)


def test_catalog_groups_every_entry_by_domain():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    contracts = json.loads((root / ".agents/local-skill-contracts.json").read_text())
    catalog = render_catalog(root)
    for name, contract in contracts.items():
        section = catalog.split(f"## {contract['domain']}\n", 1)[1].split("\n## ", 1)[0]
        link = f"](../.agents/skills/{name}/SKILL.md)"
        assert section.count(link) == catalog.count(link) == 1


@pytest.mark.parametrize(
    "domain", [None, "", "  ", "上游参考", "Workflow 依赖", "a\n## b", 2]
)
def test_invalid_catalog_domain_cannot_break_regeneration(tmp_path, domain):
    fixture(tmp_path)
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    path.write_text("# Skill 清单\n\n## 上游参考\n")
    contracts = tmp_path / ".agents/local-skill-contracts.json"
    data = json.loads(contracts.read_text())
    data["example"]["domain"] = domain
    contracts.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="domain"):
        render_catalog(tmp_path)


@pytest.mark.parametrize(
    "target", ["detail.md#pytorch 补丁预览", "detail.md#obsolete", "#missing"]
)
def test_skill_links_require_live_sections(tmp_path, target):
    folder = fixture(tmp_path)
    (folder / "detail.md").write_text("### PyTorch 补丁预览\n")
    entry = folder / "SKILL.md"
    valid = entry.read_text() + "[preview](detail.md#pytorch-补丁预览)\n"
    entry.write_text(valid)
    assert not check(tmp_path)
    entry.write_text(valid + f"[broken]({target})\n")
    assert any(target in error for error in check(tmp_path))


def test_multiline_role_dependencies_are_checked(tmp_path):
    fixture(tmp_path)
    roles = tmp_path / ".agents/roles"
    roles.mkdir()
    role = roles / "review.md"
    role.write_text(
        "---\nname: review\nmetadata:\n  related_skills:\n    - removed-skill\n---\n"
    )
    assert any("removed-skill" in error for error in check(tmp_path))
    role.write_text(role.read_text().replace("removed-skill", "example"))
    assert not check(tmp_path)


@pytest.mark.parametrize(
    "json_text", ['{"value": 1, "value": 2}', '{"v": NaN}', '{"v": 1e500}', "[]", "{"]
)
def test_invalid_json_templates_are_reported_with_file(tmp_path, json_text):
    folder = fixture(tmp_path) / "templates"
    folder.mkdir()
    path = folder / "sample.json"
    path.write_text(json_text)
    assert any(str(path) in error for error in check(tmp_path))


@pytest.mark.parametrize(
    "bad",
    [
        "policy: {allow_implicit_invocation: 'false'}",
        "policy: {allow_implicit_invocation: true, allow_implicit_invocation: false}",
        "policy: false",
        "interface: {default_prompt: 'Use $retired-name to inspect'}",
    ],
)
def test_invalid_client_adapters_fail_discovery(tmp_path, bad):
    folder = fixture(tmp_path) / "agents"
    folder.mkdir()
    path = folder / "openai.yaml"
    path.write_text(bad)
    assert any(str(path) in error for error in check(tmp_path))
    path.write_text(
        "interface: {default_prompt: 'Use $example'}\npolicy: {allow_implicit_invocation: false}"
    )
    assert not check(tmp_path)


def test_no_duplicate_or_self_references_in_navigation(tmp_path):
    folder = fixture(tmp_path)
    entry = folder / "SKILL.md"
    entry.write_text(
        entry.read_text().replace(
            "vendor_extension:",
            "metadata: {related_skills: [example, example]}\nvendor_extension:",
        )
    )
    assert any("related_skills" in error for error in check(tmp_path))


@pytest.mark.parametrize(
    "change",
    [
        "match",
        "match_tree",
        "different_ref",
        "wrong_repo",
        "wrong_path",
        "mixed_sources",
        "bad_url",
        "not_canonical",
        "unresolved",
        "no_source",
    ],
)
def test_installed_source_matches_one_complete_catalog_entry(tmp_path, change):
    skill = fixture(tmp_path)
    (tmp_path / ".agents/README.md").write_text("Roles are indexed separately.\n")
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    first, second = "a" * 40, "b" * 40
    appendix = (
        f"### example\n\n- [first](https://github.com/example/project/blob/{first}/skills/x/SKILL.md)\n"
        f"- [second](https://github.com/example/other/tree/{second}/skills/y)\n"
    )
    path.write_text(
        "# Skill 清单\n\n## 上游参考\n\n" + ("" if change == "no_source" else appendix)
    )
    path.write_text(render_catalog(tmp_path))
    synchronize_blocks(tmp_path)
    metadata = {
        "repository": "https://github.com/Example/Project",
        "path": "skills/x",
        "requested_ref": "main",
        "resolved_commit": first.upper(),
    }
    if change == "match_tree":
        metadata.update(
            repository="https://github.com/example/other",
            path="skills/y",
            resolved_commit=second,
        )
    elif change == "different_ref":
        metadata["requested_ref"] = second
    elif change == "wrong_repo":
        metadata["repository"] = "https://github.com/owner/project"
    elif change == "wrong_path":
        metadata["path"] = "skills/other"
    elif change == "mixed_sources":
        metadata["resolved_commit"] = second
    elif change == "bad_url":
        metadata["repository"] += "?x=1"
    elif change == "not_canonical":
        metadata["path"] = "skills//x"
    elif change == "unresolved":
        metadata["resolved_commit"] = None
    (skill / "INSTALL_SOURCE.json").write_text(json.dumps(metadata))
    errors = check(tmp_path)
    if change in ("match", "match_tree"):
        assert not errors
    else:
        assert any("INSTALL_SOURCE.json" in error for error in errors)


@pytest.mark.parametrize(
    "invalid", ["../other", "%2e%2e/other", "a//b", "a/./b", "a?rev=main"]
)
def test_catalog_rejects_ambiguous_pinned_paths(tmp_path, invalid):
    fixture(tmp_path)
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    path.write_text(
        "# Skill 清单\n\n## 上游参考\n\n### example\n\n"
        f"- [x](https://github.com/example/project/blob/{'a' * 40}/{invalid}/SKILL.md)\n"
    )
    with pytest.raises(ValueError, match="pinned"):
        render_catalog(tmp_path)


def test_manual_document_references_must_pin_upstream_commits(tmp_path):
    fixture(tmp_path)
    path = tmp_path / OUTPUT
    path.parent.mkdir()
    path.write_text(
        "# Skill 清单\n\n## 上游参考\n\n## 专项文档参考\n\n"
        "- [local](validation.md) · [upstream](https://github.com/example/project/blob/main/SKILL.md)\n"
    )
    with pytest.raises(ValueError, match="pinned"):
        render_catalog(tmp_path)
