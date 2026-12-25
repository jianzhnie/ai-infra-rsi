"""Check discoverability and local contracts and their workflow dependencies."""

import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

if __package__:
    from scripts import sync_skills
    from scripts.agent_metadata import yaml_mapping
else:
    import sync_skills
    from agent_metadata import yaml_mapping

ROOT = sync_skills.ROOT
CONTRACT_FIELDS = sync_skills.CONTRACT_FIELDS
FENCED_BLOCK = re.compile(r"(?ms)^(`{3,}|~{3,}).*?^\1\s*$")


# Inspect literal entry points only. Example arguments and external tools need
# the owning project's contracts and must never be executed during discovery.
MODULE_COMMAND = re.compile(
    r"(?<!\S)(?:-m|--module)[ \t]+(autoresearch(?:\.[a-zA-Z_]\w*)+)(?![\w.$-])"
)
SCRIPT_COMMAND = re.compile(
    r"\b(?:python(?:3(?:\.\d+)?)?|bash|sh)[ \t]+(?:-S[ \t]+)?"
    r"(?:\./)?((?:autoresearch|scripts)/[\w./-]+\.(?:py|sh))\b"
)


def _missing_commands(root: Path, text: str) -> list[str]:
    root = root.resolve()
    missing = []
    for match in MODULE_COMMAND.finditer(text):
        module = match[1]
        base = root.joinpath(*module.split("."))
        source = base.with_suffix(".py")
        if (base / "__init__.py").is_file() or not source.is_file():
            source = base / "__main__.py"
        if not source.is_file() or not source.resolve().is_relative_to(root):
            missing.append(module)
    for script in SCRIPT_COMMAND.findall(text):
        target = root / script
        if not target.is_file() or not target.resolve().is_relative_to(root):
            missing.append(script)
    return missing


def markdown_anchors(text: str) -> set[str]:
    """Resolve local ATX headings and explicit anchors used in Skill guides."""
    text = FENCED_BLOCK.sub("", text)
    anchors = set(re.findall(r"""<a\s+(?:name|id)=["']([^"']+)["']""", text))
    for heading in re.findall(r"^#{1,6}[ \t]+(.+)$", text, re.M):
        base = re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-")
        slug = base
        suffix = 0
        while slug in anchors:
            suffix += 1
            slug = f"{base}-{suffix}"
        anchors.add(slug)
    return anchors


def _check_adapter(path: Path, name: str) -> None:
    data = yaml_mapping(path.read_text(encoding="utf-8"), "Skill adapter")
    policy = data.get("policy", {})
    if (
        not isinstance(policy, dict)
        or type(policy.get("allow_implicit_invocation", True)) is not bool
    ):
        raise ValueError("Expected a boolean policy.allow_implicit_invocation")
    interface = data.get("interface", {})
    if not isinstance(interface, dict):
        raise ValueError("Expected an interface mapping")
    if "default_prompt" in interface:
        prompt = interface["default_prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty default_prompt")
        targets = re.findall(r"\$([a-z][a-z0-9-]*)", prompt)
        if targets and name not in targets:
            raise ValueError(f"default_prompt does not reference ${name}")


def _installed_snapshot(data: dict) -> sync_skills.SourcePin | None:
    repository, directory = sync_skills.source_location(
        data.get("repository"), data.get("path")
    )
    requested = data.get("requested_ref")
    if not isinstance(requested, str) or not requested.strip():
        raise ValueError("Invalid requested_ref")
    if "resolved_commit" not in data:
        raise ValueError("Missing resolved_commit")
    commit = data["resolved_commit"]
    if commit is not None and (
        not isinstance(commit, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", commit)
    ):
        raise ValueError("Invalid resolved_commit")
    if re.fullmatch(r"[a-fA-F0-9]{40}", requested) and (
        commit is None or requested.lower() != commit.lower()
    ):
        raise ValueError("Requested commit differs from resolved_commit")
    # A mutable branch downloaded as an archive may have no recorded commit.
    if commit is None:
        return None
    return sync_skills.SourcePin(repository, directory, commit.lower())


def check(root: Path = ROOT) -> list[str]:
    errors = []
    skills = root / sync_skills.SKILLS
    catalog_path = root / sync_skills.CONTRACTS
    try:
        catalog = sync_skills.load_json_object(catalog_path)
    except (OSError, ValueError) as error:
        errors.append(f"{catalog_path}: {error}")
        catalog = {}

    names = set()
    dependencies = {}
    metadata_by_path = {}
    entries = sorted(skills.glob("*/SKILL.md"))
    if not entries:
        errors.append("No skills discovered")
    index = (root / ".agents/README.md").read_text()
    indexed = re.findall(r"\]\(skills/([^/]+)/SKILL\.md\)", index)
    generated_index = root / sync_skills.OUTPUT
    if generated_index.exists():
        indexed += re.findall(
            r"\]\(\.\./\.agents/skills/([^/]+)/SKILL\.md\)",
            generated_index.read_text(),
        )
    for entry in entries:
        try:
            text = entry.read_text()
            metadata = sync_skills.parse_metadata(text)
            metadata_by_path[entry] = metadata
            name = metadata.get("name")
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-z0-9]+(?:-[a-z0-9]+)*", name
            ):
                raise ValueError("Invalid name")
            if name != entry.parent.name or name in names:
                raise ValueError("Name must match directory and be unique")
            names.add(name)
            description = metadata.get("description")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("Missing description")
            contract = catalog.get(name)
            if not isinstance(contract, dict):
                raise ValueError("Missing local contract")
            for field in CONTRACT_FIELDS:
                if (
                    not isinstance(contract.get(field), str)
                    or not contract[field].strip()
                ):
                    raise ValueError(f"Missing contract section: {field}")
            if contract.get("maintenance_status", "experimental") not in (
                "active",
                "experimental",
                "deprecated",
            ):
                raise ValueError("Invalid maintenance_status")
            kind = contract.get("kind", "atomic")
            if kind not in ("atomic", "workflow"):
                raise ValueError("Contract kind must be atomic or workflow")
            requires = contract.get("requires_skills", [])
            if (
                not isinstance(requires, list)
                or any(not isinstance(item, str) or not item for item in requires)
                or len(set(requires)) != len(requires)
                or name in requires
            ):
                raise ValueError("Invalid requires_skills")
            if kind == "atomic" and requires:
                raise ValueError("Atomic skills cannot declare workflow dependencies")
            dependencies[name] = requires
        except (ValueError, yaml.YAMLError) as error:
            errors.append(f"{entry}: {error}")
    for path in sorted(skills.rglob("*.json")):
        if path.name == "INSTALL_SOURCE.json":
            continue
        try:
            sync_skills.load_json_object(path)
        except (OSError, ValueError) as error:
            errors.append(f"{path}: {error}")
    for adapter in sorted(skills.glob("*/agents/openai.yaml")):
        try:
            _check_adapter(adapter, adapter.parents[1].name)
        except (OSError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{adapter}: {error}")
    for name, requires in dependencies.items():
        for required in requires:
            if required not in names:
                errors.append(f"{name}: unknown required Skill {required}")
    visiting = set()
    visited = set()

    def visit(name: str, path: tuple[str, ...]) -> None:
        if name in visiting:
            errors.append(f"Workflow dependency cycle: {' -> '.join((*path, name))}")
            return
        if name in visited:
            return
        visiting.add(name)
        for required in dependencies.get(name, []):
            if required in names:
                visit(required, (*path, name))
        visiting.remove(name)
        visited.add(name)

    for name in sorted(names):
        visit(name, ())
    sources = None
    for entry in entries:
        provenance = entry.parent / "INSTALL_SOURCE.json"
        if not provenance.exists():
            continue
        try:
            pin = _installed_snapshot(sync_skills.load_json_object(provenance))
            if generated_index.exists():
                if sources is None:
                    _, sources = sync_skills.catalog_sources(root)
                if pin is None or pin not in sources.get(entry.parent.name, set()):
                    raise ValueError(
                        "Installed snapshot differs from Skill catalog repository, path or commit"
                    )
        except (OSError, ValueError, TypeError) as error:
            errors.append(f"{provenance}: {error}")
    if set(catalog) != names:
        errors.append("Sidecar catalog differs from discovered skills")
    if set(indexed) != names or len(indexed) != len(set(indexed)):
        errors.append("Skill index is incomplete or duplicated")
    roles = list((root / ".agents/roles").glob("*.md"))
    for role in roles:
        try:
            metadata_by_path[role] = sync_skills.parse_metadata(role.read_text())
        except (ValueError, yaml.YAMLError) as error:
            errors.append(f"{role}: {error}")
    for entry, header in metadata_by_path.items():
        metadata = header.get("metadata")
        if isinstance(metadata, dict):
            related = metadata.get("related_skills", [])
            if (
                not isinstance(related, list)
                or any(
                    not isinstance(item, str) or item not in names for item in related
                )
                or len(set(related)) != len(related)
                or (entry.name == "SKILL.md" and entry.parent.name in related)
            ):
                errors.append(f"{entry}: Invalid related_skills {related}")

    anchors = {}
    for doc in [*skills.rglob("*.md"), *roles, *(root / "docs").glob("skills.md")]:
        text = doc.read_text()
        for target in _missing_commands(root, text):
            errors.append(f"{doc}: Missing or escaping command {target}")
        # Fenced Markdown links are sample input, not resource declarations.
        text = FENCED_BLOCK.sub("", text)
        targets = re.findall(r"\]\(([^)\n]+)\)", text)
        targets += re.findall(r"^\[[^]]+\]:\s+(\S+)", text, re.M)
        for target in targets:
            target = target.strip().strip("<>")
            try:
                parsed = urlsplit(target)
            except ValueError as error:
                errors.append(f"{doc}: Invalid link {target}: {error}")
                continue
            if parsed.scheme or parsed.netloc:
                continue
            resource = (
                (doc.parent / unquote(parsed.path)).resolve()
                if parsed.path
                else doc.resolve()
            )
            if parsed.path.startswith((".claude/", ".codex/")) or any(
                part in (".claude", ".codex") for part in Path(parsed.path).parts
            ):
                errors.append(
                    f"{doc}: Shared skill links to client-private resource {target}"
                )
            if not resource.is_relative_to(root.resolve()) or not resource.exists():
                errors.append(f"{doc}: Missing or escaping resource {target}")
            elif parsed.fragment and resource.suffix == ".md" and resource.is_file():
                if resource not in anchors:
                    anchors[resource] = markdown_anchors(resource.read_text())
                if unquote(parsed.fragment) not in anchors[resource]:
                    errors.append(f"{doc}: Missing Markdown section {target}")
    if generated_index.exists() and not errors:
        try:
            if generated_index.read_text() != sync_skills.render_catalog(root):
                errors.append(f"{generated_index}: stale generated Skill catalog")
            for entry in sync_skills.synchronize_blocks(root, check=True):
                errors.append(f"{entry}: stale local contract block")
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            errors.append(
                f"{generated_index}: cannot validate generated catalog: {error}"
            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        errors = check()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Skill check failed: {error}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Skill discovery, local contracts, resources and index passed.")


if __name__ == "__main__":
    main()
