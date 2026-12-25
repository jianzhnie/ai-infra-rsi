"""Check deployment paths and index coverage without starting external services."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.sync_agents import render

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / ".claude"


class LayoutTests(unittest.TestCase):
    def test_shared_agent_resources_exclude_implementation_code(self) -> None:
        sources = {
            ".py",
            ".pyc",
            ".sh",
            ".bash",
            ".zsh",
            ".fish",
            ".ps1",
            ".bat",
            ".cmd",
            ".js",
            ".ts",
            ".mjs",
            ".cjs",
            ".rb",
            ".pl",
            ".go",
            ".rs",
            ".java",
            ".c",
            ".cc",
            ".cpp",
            ".h",
            ".hpp",
            ".cu",
            ".cuh",
            ".ipynb",
        }
        for path in (ROOT / ".agents").rglob("*"):
            if path.is_file() or path.is_symlink():
                self.assertNotIn(path.resolve().suffix.lower(), sources, path)
                if path.is_file():
                    with path.open("rb") as stream:
                        self.assertNotEqual(stream.read(2), b"#!", path)

    def test_registered_runtime_paths_exist(self) -> None:
        settings = json.loads((AGENT / "settings.example.json").read_text())
        commands = [
            hook["command"]
            for groups in settings["hooks"].values()
            for group in groups
            for hook in group["hooks"]
        ] + [settings["statusLine"]["command"]]
        registered = set()
        for command in commands:
            self.assertTrue(command.startswith('"${CLAUDE_PROJECT_DIR}/.claude/'))
            self.assertTrue(command.endswith('"'))
            path = command.removeprefix('"${CLAUDE_PROJECT_DIR}/.claude/').removesuffix(
                '"'
            )
            self.assertTrue((AGENT / path).is_file(), path)
            registered.add(path)
        expected = {
            str(path.relative_to(AGENT))
            for path in (AGENT / "hooks").rglob("*.sh")
            if path.name != "common.sh"
        } | {"scripts/status-line.sh"}
        self.assertEqual(registered, expected)

    def test_index_covers_all_configuration_entries(self) -> None:
        text = (ROOT / ".agents/README.md").read_text()
        # Index tables contain one local file link per configuration entry.
        links = [
            target
            for line in text.split("## 维护状态与验证边界", 1)[0].splitlines()
            if line.startswith("| ")
            for target in re.findall(r"\]\(([^)]+)\)", line)
            if not target.startswith("https://")
        ]
        self.assertEqual(len(links), len(set(links)))
        expected = {
            "local-skill-contracts.json",
            "../.claude/settings.example.json",
            "../.claude/scripts/status-line.sh",
        }
        for folder in ("roles",):
            expected.update(
                str(p.relative_to(ROOT / ".agents"))
                for p in (ROOT / ".agents" / folder).glob("*.md")
            )
        catalog = (ROOT / "docs/skill-catalog.md").read_text()
        links.extend(
            re.findall(r"\]\(\.\./\.agents/(skills/[^)]+/SKILL\.md)\)", catalog)
        )
        expected.update(
            "skills/" + str(p.relative_to(ROOT / ".agents/skills"))
            for p in (ROOT / ".agents/skills").glob("*/SKILL.md")
        )
        expected.update(
            "../.claude/" + str(p.relative_to(AGENT))
            for p in (AGENT / "hooks").rglob("*.sh")
            if p.name != "common.sh"
        )
        self.assertEqual(set(links), expected)

    def test_agent_adapters_match_shared_definitions(self) -> None:
        outputs = render()
        self.assertTrue(outputs)
        self.assertFalse((AGENT / "agents").is_symlink())
        for path, content in outputs.items():
            self.assertEqual(path.read_text(), content, str(path))
        sources = {p.stem for p in (ROOT / ".agents/roles").glob("*.md")}
        self.assertEqual(sources, {p.stem for p in (AGENT / "agents").glob("*.md")})
        self.assertEqual(
            sources, {p.stem for p in (ROOT / ".codex/agents").glob("*.toml")}
        )

    def test_adapter_instructions_resolve_markdown_links(self):
        for adapter, text in render().items():
            for target in re.findall(r"\]\(([^)]+)\)", text):
                if not target.startswith(("http:", "https:", "#")):
                    self.assertTrue(
                        (adapter.parent / target.split("#")[0]).is_file(),
                        (adapter, target),
                    )

    def test_role_description_with_colon_remains_yaml_string(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".agents/roles/debugger.md"
            source.parent.mkdir(parents=True)
            source.write_text(
                '---\nname: debugger\ndescription: Inspect: "failure"\n---\n\nDebug.\n'
            )
            outputs = render(root)
            adapter = outputs[root / ".claude/agents/debugger.md"]
            value = re.search(r"^description: (.+)$", adapter, re.M).group(1)
            self.assertEqual(json.loads(value), 'Inspect: "failure"')
            source.write_text("---\nname: debugger\n---\nDebug.\n")
            with self.assertRaisesRegex(ValueError, "Missing role"):
                render(root)

    def test_shared_skills_resolve_to_single_source(self) -> None:
        self.assertEqual((AGENT / "skills").resolve(), ROOT / ".agents/skills")
        for skill in (ROOT / ".agents/skills").rglob("*"):
            if not skill.is_file():
                continue
            self.assertTrue(
                (
                    AGENT / "skills" / skill.relative_to(ROOT / ".agents/skills")
                ).samefile(skill)
            )

    def test_client_instruction_imports_resolve(self) -> None:
        for name in ("CLAUDE.md", "GEMINI.md"):
            entry = ROOT / name
            imports = re.findall(r"^@(.+)$", entry.read_text(), re.M)
            self.assertTrue(imports, name)
            for target in imports:
                self.assertTrue((entry.parent / target).is_file(), (name, target))

    def test_rsi_report_references_are_versioned(self) -> None:
        report = (ROOT / "docs/rsi-landscape.md").read_text()
        for url in re.findall(r"\]\((https?://[^)]+)\)", report):
            if url.startswith("https://github.com/"):
                self.assertRegex(url, r"/(?:blob|tree)/[0-9a-f]{40}/")
            elif url.startswith("https://arxiv.org/"):
                self.assertRegex(url, r"/abs/\d{4}\.\d+v[1-9]\d*$")

    def test_rsi_diagrams_are_self_contained(self) -> None:
        report = ROOT / "docs/rsi-landscape.md"
        figures = re.findall(r"!\[[^\]]+\]\(([^)]+\.svg)\)", report.read_text())
        self.assertTrue(figures)
        for path in figures:
            svg = ET.parse(report.parent / path).getroot()
            ids = {element.get("id") for element in svg.iter()}
            for ref in svg.attrib["aria-labelledby"].split():
                self.assertIn(ref, ids, path)
            for element in svg.iter():
                for key, ref in element.attrib.items():
                    if key.endswith("href"):
                        self.assertTrue(ref.startswith("#") and ref[1:] in ids, path)

    def test_local_document_links_resolve(self) -> None:
        for doc in [
            ROOT / "README.md",
            ROOT / ".agents/README.md",
            ROOT / "autoresearch/README.md",
            *sorted((ROOT / ".agents/roles").glob("*.md")),
            ROOT / "AGENTS.md",
            ROOT / "CONTRIBUTING.md",
            *sorted((ROOT / ".agents/skills").rglob("*.md")),
            *sorted((ROOT / "docs").glob("*.md")),
        ]:
            for target in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
                if target.startswith(("https://", "http://", "#")):
                    continue
                self.assertTrue(
                    (doc.parent / target.split("#")[0]).is_file(), (doc, target)
                )


def test_git_excludes_run_artifacts_but_keeps_source_templates(tmp_path, monkeypatch):
    # A hook may export the caller's index or worktree. Never stage into it.
    for key in subprocess.check_output(
        ["git", "rev-parse", "--local-env-vars"], text=True
    ).splitlines():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    outputs = [
        "tests/fixtures/hccl-run.json",
        "a.csv",
        "b.JSONL",
        "tables/foo.tsv",
        "weights.pt",
        "large.pth",
        "x.safetensors",
        "t.pt.trace.json.gz",
        "logs/dump.npz",
        "nested/trace.parquet",
        "results/rank0.txt",
        ".agents/skills/example/templates/result.json",
        "notes.tsv.gz",
        ".agents/skills/example/templates/config.json",
        "backup.bundle",
    ]
    sources = [
        ".agents/local-skill-contracts.json",
        ".claude/settings.example.json",
        "docs/templates/performance-scenario.json",
        ".agents/skills/onboard-model/templates/config.json",
        "docs/results.md",
        "tests/test_replay.py",
    ]
    for name in outputs + sources:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    kept = subprocess.check_output(
        ["git", "ls-files"], cwd=tmp_path, text=True
    ).splitlines()
    assert set(kept) == {".gitignore", *sources}
    script = ROOT / "scripts/check_artifacts.py"
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-f", "--", *outputs], cwd=tmp_path, check=True)
    checked = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True
    )
    assert checked.returncode == 1
    for name in outputs:
        assert name in checked.stderr


@unittest.skipUnless((ROOT / ".git").exists(), "source archive without a Git index")
def test_git_index_has_no_generated_results():
    subprocess.run([sys.executable, "scripts/check_artifacts.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
