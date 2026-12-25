"""Verify the discovery names of the remaining local skills."""

import re
import unittest
from pathlib import Path

import yaml

from autoresearch.ascend_migration import TASKS
from autoresearch.performance.__main__ import COMMANDS
from autoresearch.profile_analyzer.cli import SUBCOMMANDS
from scripts.check_skills import MODULE_COMMAND

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents" / "skills"


class SkillResourcesTests(unittest.TestCase):
    def test_skill_names_match_discovery_directories(self) -> None:
        names = []
        entries = sorted(SKILLS.glob("*/SKILL.md"))
        self.assertTrue(entries, "No shared skills were discovered")
        for entry in entries:
            header = entry.read_text().split("---", 2)[1]
            name = re.search(r"^name: (.+)$", header, re.M).group(1).strip()
            self.assertEqual(name, entry.parent.name)
            names.append(name)
        self.assertEqual(len(names), len(set(names)))

    def test_metadata_is_parseable_and_descriptions_are_nonempty(self) -> None:
        for entry in SKILLS.glob("*/SKILL.md"):
            with self.subTest(skill=entry.parent.name):
                metadata = yaml.safe_load(entry.read_text().split("---", 2)[1])
                self.assertIsInstance(metadata, dict)
                self.assertEqual(metadata.get("name"), entry.parent.name)
                description = metadata.get("description")
                self.assertIsInstance(description, str)
                self.assertTrue(description.strip())

    def test_reference_style_resource_links_exist(self) -> None:
        for doc in SKILLS.rglob("*.md"):
            for target in re.findall(r"^\[[^]]+\]:\s+(\S+)", doc.read_text(), re.M):
                if target.startswith(("https://", "http://", "#")):
                    continue
                self.assertTrue(
                    (doc.parent / target.split("#")[0]).exists(), (doc, target)
                )

    def test_uniform_sections(self) -> None:
        sections = ["职责边界", "输入条件", "执行步骤", "验收标准", "交付内容"]
        for path in SKILLS.glob("*/SKILL.md"):
            with self.subTest(skill=path.parent.name):
                text = path.read_text()
                self.assertEqual(re.findall(r"^## (.+)$", text, re.M), sections)
                self.assertNotIn("UPSTREAM.md", text)

    def test_upstream_records_are_centralized(self) -> None:
        for path in SKILLS.rglob("*"):
            if path.is_file():
                self.assertNotIn(
                    path.name.upper(),
                    {"UPSTREAM.MD", "LICENSE", "ATTUNE_LICENSE"},
                    path,
                )

    def test_documented_subcommands_match_offline_registries(self) -> None:
        registries = {
            "autoresearch.ascend_migration": set(TASKS),
            "autoresearch.performance": set(COMMANDS),
            "autoresearch.profile_analyzer": {
                *SUBCOMMANDS,
                "triage",
                "compact",
                "bundle",
                "diagnose",
            },
        }
        seen = set()
        for doc in [*SKILLS.rglob("*.md"), ROOT / "autoresearch/README.md"]:
            text = doc.read_text().replace("\\\n", " ")
            for match in MODULE_COMMAND.finditer(text):
                module = match[1]
                if module not in registries:
                    continue
                action = re.match(r"[ \t]+([a-zA-Z][\w-]*)", text[match.end() :])
                if action:
                    with self.subTest(doc=doc, module=module, command=action[1]):
                        self.assertIn(action[1], registries[module])
                    seen.add(module)
        self.assertEqual(seen, set(registries))

    def test_tool_links_survive_rewrites(self) -> None:
        for name, tools in {
            "kernel-microbenchmark": [
                "benchmarks/cupti_microbenchmark.py",
                "benchmarks/graph_replay_benchmark.py",
                "benchmarks/multi_gpu_gemm_rs.py",
            ],
            "vllm-model-recipes": ["tools/read-vllm-recipe.sh"],
        }.items():
            text = (SKILLS / name / "SKILL.md").read_text()
            for tool in tools:
                self.assertIn(f"](../../../autoresearch/{tool})", text)

    def test_compiler_debugging_requires_explicit_invocation(self) -> None:
        compiler = SKILLS / "pytorch-compiler-debugging"
        header = yaml.safe_load((compiler / "SKILL.md").read_text().split("---", 2)[1])
        policy = yaml.safe_load((compiler / "agents/openai.yaml").read_text())["policy"]
        self.assertIs(header["disable-model-invocation"], True)
        self.assertIs(policy["allow_implicit_invocation"], False)


if __name__ == "__main__":
    unittest.main()
