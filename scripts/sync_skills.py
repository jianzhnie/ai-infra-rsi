"""Synchronize local Skill contract blocks and the generated catalog."""

import argparse
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from urllib.parse import unquote

import yaml

if __package__:
    from .agent_metadata import FRONTMATTER, parse_metadata
else:
    from agent_metadata import FRONTMATTER, parse_metadata

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs/skill-catalog.md")
SKILLS = Path(".agents/skills")
CONTRACTS = Path(".agents/local-skill-contracts.json")
CONTRACT_FIELDS = (
    "when_to_use",
    "preconditions",
    "workflow",
    "validation",
    "deliverables",
)
SOURCES = "## 上游参考"
FOOTER = "<!-- BEGIN ACCEPTANCE -->"
FOOTER_END = "<!-- END ACCEPTANCE -->"
START = "<!-- BEGIN LOCAL CONTRACT -->"
END = "<!-- END LOCAL CONTRACT -->"


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _finite_json_number(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {token}")
    return number


def load_json_object(path: Path) -> dict[str, object]:
    """Load a JSON object and reject duplicate keys or unexpected top-level types."""
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_float=_finite_json_number,
            parse_constant=_finite_json_number,
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def synchronize_text(text: str, contract: dict) -> str:
    """Keep the authored procedure between the generated scope and acceptance."""
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError("Missing frontmatter")
    body = text[match.end() :]
    markers = re.findall(r"<!-- (?:BEGIN|END) (?:LOCAL CONTRACT|ACCEPTANCE) -->", body)
    # Accept an uninitialized entry or the legacy header-only format. Never
    # strip out-of-order blocks: their span can include the authored procedure.
    if markers not in ([], [START, END], [START, END, FOOTER, FOOTER_END]):
        raise ValueError("Invalid contract markers")
    for start, end in ((START, END), (FOOTER, FOOTER_END)):
        if start in body:
            body = body[: body.index(start)] + body[body.index(end) + len(end) :]
    metadata = parse_metadata(text)
    header = [
        START,
        f"# {metadata['name']}",
        "",
        "## 职责边界",
        "",
        contract["when_to_use"],
    ]
    requires = contract.get("requires_skills", [])
    if requires:
        header.extend(
            [
                "",
                "按需组合 "
                + "、".join(f"[`{n}`](../{n}/SKILL.md)" for n in requires)
                + "。",
            ]
        )
    header.extend(
        [
            "",
            "## 输入条件",
            "",
            contract["preconditions"],
            "",
            "## 执行步骤",
            "",
            contract["workflow"],
            END,
        ]
    )
    footer = [
        FOOTER,
        "## 验收标准",
        "",
        contract["validation"],
        "",
        "## 交付内容",
        "",
        contract["deliverables"],
        FOOTER_END,
    ]
    sections = [match[0].rstrip(), "\n".join(header), body.strip(), "\n".join(footer)]
    return "\n\n".join(section for section in sections if section) + "\n"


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


class SourcePin(NamedTuple):
    repository: str
    directory: str
    commit: str


_REPOSITORY = r"https://github\.com/[A-Za-z0-9_-]+/(?!\.{1,2}(?:/|$))[A-Za-z0-9_.-]+"
_SOURCE_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")


def source_location(repository, directory) -> tuple[str, str]:
    """Use the installer's normalized directory, including '.' for a root skill."""
    if not isinstance(repository, str) or not re.fullmatch(_REPOSITORY, repository):
        raise ValueError("Invalid provenance repository")
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("Invalid provenance path")
    path = PurePosixPath(directory)
    if (
        "\\" in directory
        or path.is_absolute()
        or ".." in path.parts
        or str(path) != directory
    ):
        raise ValueError("Invalid provenance path")
    return repository.lower(), directory


def _pinned_link(name, label, url) -> SourcePin:
    target = re.fullmatch(
        rf"({_REPOSITORY})/(blob|tree)/([a-f0-9]{{40}})/([^?#]+)(?:#L[0-9]+(?:-L[0-9]+)?)?",
        url,
    )
    if not target:
        raise ValueError(f"Expected pinned source link for {name}: {url}")
    repo, kind, sha, resource = target.groups()
    try:
        repo, resource = source_location(repo, unquote(resource, errors="strict"))
    except ValueError as exc:
        raise ValueError(f"Invalid pinned source for {name}: {url}") from exc
    if label.startswith("`") and (
        not re.fullmatch(r"`[a-f0-9]{7,40}`", label) or not sha.startswith(label[1:-1])
    ):
        raise ValueError(f"Invalid source version for {name}: {label}")
    directory = str(PurePosixPath(resource).parent) if kind == "blob" else resource
    return SourcePin(repo, directory, sha)


def catalog_sources(root: Path) -> tuple[str, dict[str, set[SourcePin]]]:
    """The hand-maintained appendix is the only copy of provenance."""
    path = root / OUTPUT
    if not path.exists():
        raise ValueError(f"Restore {OUTPUT} before syncing source records")
    text = path.read_text()
    if text.count("\n" + SOURCES + "\n") != 1:
        raise ValueError(f"Missing or duplicate source appendix in {path}")
    appendix = text[text.index("\n" + SOURCES + "\n") + 1 :]
    records = {}
    source_text = re.split(r"^## ", appendix, flags=re.M)[1]
    for section in re.split(r"^### ", source_text, flags=re.M)[1:]:
        name, _, body = section.partition("\n")
        if name in records or not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(f"Invalid source heading: {name}")
        pins = {
            _pinned_link(name, label, url) for label, url in _SOURCE_LINK.findall(body)
        }
        if not pins:
            raise ValueError(f"Missing pinned source link for {name}")
        records[name] = pins
    for references in re.findall(
        r"^## 专项文档参考\n(.*?)(?=^## |\Z)", appendix, re.M | re.S
    ):
        for label, url in _SOURCE_LINK.findall(references):
            if "://" in url:
                _pinned_link("专项文档参考", label, url)
    return appendix, records


def source_appendix(root: Path) -> tuple[str, dict[str, set[str]]]:
    """Preserve the commit-only view used by catalog consumers."""
    appendix, records = catalog_sources(root)
    return appendix, {
        name: {pin.commit for pin in pins} for name, pins in records.items()
    }


def render_catalog(root: Path = ROOT) -> str:
    contracts = load_json_object(root / CONTRACTS)
    appendix, sources = source_appendix(root)
    if sources.keys() - contracts.keys():
        raise ValueError(
            f"Source entries without a Skill: {sorted(sources.keys() - contracts.keys())}"
        )
    lines = [
        "# Skill 清单",
        "",
        "<!-- 上半部分由 scripts/sync_skills.py 生成。上游参考及附录由维护者编辑。 -->",
        "",
        "按[任务路由](skills.md)选择入口。状态表示维护阶段，设备、客户端与性能结论需另查验证记录。",
        "",
    ]
    workflows = []
    entries = (root / SKILLS).glob("*/SKILL.md")

    def order(entry):
        contract = contracts[entry.parent.name]
        domain = contract.get("domain", "其他")
        if (
            not isinstance(domain, str)
            or not domain
            or not domain.isprintable()
            or domain != domain.strip()
            or domain in {"Workflow 依赖", "上游参考", "专项文档参考", "署名与许可"}
        ):
            raise ValueError(f"Invalid domain for {entry.parent.name}: {domain!r}")
        return (
            domain,
            contract.get("kind") != "workflow",
            entry.parent.name,
        )

    current = None
    for entry in sorted(entries, key=order):
        domain = order(entry)[0]
        if domain != current:
            if current is not None:
                lines.append("")
            lines.extend(
                [
                    f"## {domain}",
                    "",
                    "| Skill | 类型 | 状态 | 适用任务 | 任务边界 | 上游 |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            current = domain
        try:
            metadata = parse_metadata(entry.read_text())
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"{entry}: {error}") from error
        name = metadata["name"]
        contract = contracts[name]
        kind = contract.get("kind", "atomic")
        status = contract.get("maintenance_status", "experimental")
        description = metadata["description"].replace("|", "\\|").replace("\n", " ")
        source = f"[源文件](#{name})" if name in sources else "本仓"
        boundary = contract["when_to_use"].replace("|", r"\|").replace("\n", " ")
        link = f"[{name}](../{entry.relative_to(root).as_posix()})"
        lines.append(
            f"| {link} | {kind} | {status} | {description} | {boundary} | {source} |"
        )
        requires = contract.get("requires_skills", [])
        if requires:
            workflows.append((name, requires))
    lines.extend(["", "## Workflow 依赖", ""])
    for name, requires in workflows:
        skills = ", ".join(f"`{required}`" for required in requires)
        lines.append(f"- `{name}`：{skills}")
    lines.extend(["", appendix])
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
