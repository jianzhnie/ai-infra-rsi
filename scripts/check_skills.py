"""Check discoverability and local contracts and their workflow dependencies."""

import argparse
import re
from pathlib import Path, PurePosixPath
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
    for entry in entries:
        provenance = entry.parent / "INSTALL_SOURCE.json"
        if provenance.exists():
            try:
                data = sync_skills.load_json_object(provenance)
                repository = data.get("repository")
                parsed_repository = (
                    urlsplit(repository) if isinstance(repository, str) else None
                )
                repository_parts = (
                    [part for part in parsed_repository.path.split("/") if part]
                    if parsed_repository
                    else []
                )
                if (
                    parsed_repository is None
                    or parsed_repository.scheme != "https"
                    or parsed_repository.netloc != "github.com"
                    or len(repository_parts) != 2
                ):
                    raise ValueError("Invalid provenance repository")
                source_path = data.get("path")
                normalized_path = (
                    PurePosixPath(source_path) if isinstance(source_path, str) else None
                )
                if (
                    normalized_path is None
                    or not source_path.strip()
                    or "\\" in source_path
                    or normalized_path.is_absolute()
                    or ".." in normalized_path.parts
                ):
                    raise ValueError("Invalid provenance path")
                requested_ref = data.get("requested_ref")
                if not isinstance(requested_ref, str) or not requested_ref.strip():
                    raise ValueError("Invalid requested_ref")
                if "resolved_commit" not in data:
                    raise ValueError("Missing resolved_commit")
                commit = data["resolved_commit"]
                if commit is not None and (
                    not isinstance(commit, str)
                    or not re.fullmatch(r"[0-9a-fA-F]{40}", commit)
                ):
                    raise ValueError("Invalid resolved_commit")
                if commit and generated_index.exists():
                    _, sources = sync_skills.source_appendix(root)
                    pins = sources.get(entry.parent.name)
                    if pins and commit.lower() not in pins:
                        errors.append(
                            f"{provenance}: snapshot differs from Skill catalog"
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
        # Ignore fenced examples: example paths are not resource declarations.
        text = FENCED_BLOCK.sub("", text)
        targets = re.findall(r"\]\(([^)\n]+)\)", text)
        targets += re.findall(r"^\[[^]]+\]:\s+(\S+)", text, re.M)
        for target in targets:
            target = target.strip().strip("<>")
            parsed = urlsplit(target)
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
