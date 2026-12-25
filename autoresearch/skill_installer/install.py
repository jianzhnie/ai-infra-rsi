#!/usr/bin/env python3
"""Install complete GitHub skills into this collection.

Adapted from OpenAI skill-installer; local changes documented in docs/skill-catalog.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .github_utils import github_request, redact_credentials

DEFAULT_REF = "main"


@dataclass
class Args:
    url: str | None = None
    repo: str | None = None
    path: list[str] | None = None
    ref: str | None = None
    dest: str | None = None
    name: str | None = None
    method: str = "auto"


@dataclass
class Source:
    owner: str
    repo: str
    ref: str
    paths: list[str]
    repo_url: str | None = None


class InstallError(Exception):
    pass


def _tmp_root() -> str:
    base = os.path.join(tempfile.gettempdir(), "agent-rsi-infra")
    os.makedirs(base, exist_ok=True)
    return base


def _request(url: str) -> bytes:
    return github_request(url, "agent-rsi-infra-skill-install")


def _parse_github_url(
    url: str, default_ref: str | None
) -> tuple[str, str, str, str | None]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com":
        raise InstallError("Only GitHub URLs are supported for download mode.")
    parts = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise InstallError("Invalid GitHub URL.")
    owner, repo = parts[0], parts[1]
    ref = DEFAULT_REF if default_ref is None else default_ref
    subpath = ""
    if len(parts) > 2:
        if parts[2] in ("tree", "blob"):
            if len(parts) < 4:
                raise InstallError("GitHub URL missing ref or path.")
            ref = parts[3]
            if default_ref is not None and default_ref != ref:
                raise InstallError(
                    "URL ref conflicts with --ref. Use --repo, --ref and --path."
                )
            subpath = "/".join(parts[4:])
        else:
            subpath = "/".join(parts[2:])
    return owner, repo, ref, subpath or None


def _download_repo_zip(owner: str, repo: str, ref: str, dest_dir: str) -> str:
    zip_url = f"https://codeload.github.com/{owner}/{repo}/zip/{urllib.parse.quote(ref, safe='')}"
    zip_path = os.path.join(dest_dir, "repo.zip")
    try:
        payload = _request(zip_url)
    except urllib.error.HTTPError as exc:
        raise InstallError(f"Download failed: HTTP {exc.code}") from exc
    with open(zip_path, "wb") as file_handle:
        file_handle.write(payload)
    with zipfile.ZipFile(zip_path, "r") as zip_file:
        _safe_extract_zip(zip_file, dest_dir)
        top_levels = {name.split("/")[0] for name in zip_file.namelist() if name}
    if not top_levels:
        raise InstallError("Downloaded archive was empty.")
    if len(top_levels) != 1:
        raise InstallError("Unexpected archive layout.")
    return os.path.join(dest_dir, next(iter(top_levels)))


def _run_git(args: list[str]) -> None:
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        timeout=120,
    )
    if result.returncode != 0:
        raise InstallError(result.stderr.strip() or "Git command failed.")


def _safe_extract_zip(zip_file: zipfile.ZipFile, dest_dir: str) -> None:
    dest_root = os.path.realpath(dest_dir)
    members = set()
    for info in zip_file.infolist():
        # Reject aliases that extractall would silently normalize or overwrite.
        name = info.filename.removesuffix("/")
        if "\\" in name or any(part in ("", ".", "..") for part in name.split("/")):
            raise InstallError(f"Noncanonical archive path: {info.filename!r}")
        if name in members:
            raise InstallError(f"Duplicate archive member: {name!r}")
        members.add(name)
        extracted_path = os.path.realpath(os.path.join(dest_dir, info.filename))
        if extracted_path == dest_root or extracted_path.startswith(dest_root + os.sep):
            continue
        raise InstallError("Archive contains files outside the destination.")
    zip_file.extractall(dest_dir)


def _normalize_skill_path(path: str) -> str:
    if "\\" in path or path.startswith("/") or ".." in path.split("/"):
        raise InstallError("Skill path must be a relative path inside the repo.")
    path = path.rstrip("/")
    if path == "SKILL.md":
        return "."
    if path.endswith("/SKILL.md"):
        path = path[: -len("/SKILL.md")]
    if not path or ":" in path or path.startswith("-"):
        raise InstallError("Invalid skill path.")
    normalized = os.path.normpath(path)
    if normalized.startswith("-"):
        raise InstallError("Invalid skill path.")
    return normalized


def _validate_skill_name(name: str) -> None:
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
        raise InstallError(
            "Skill name must be lowercase letters, digits, and hyphens (max 64)."
        )


def _git_sparse_checkout(
    repo_url: str, ref: str, paths: list[str], dest_dir: str
) -> str:
    repo_dir = os.path.join(tempfile.mkdtemp(prefix="checkout-", dir=dest_dir), "repo")
    clone_cmd = [
        "git",
        "clone",
        "--filter=blob:none",
        "--depth",
        "1",
        "--sparse",
        "--single-branch",
        "--branch",
        ref,
        repo_url,
        repo_dir,
    ]
    try:
        _run_git(clone_cmd)
    except InstallError:
        repo_dir = os.path.join(
            tempfile.mkdtemp(prefix="checkout-", dir=dest_dir), "repo"
        )
        _run_git(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--depth",
                "1",
                "--sparse",
                "--single-branch",
                repo_url,
                repo_dir,
            ]
        )
        _run_git(["git", "-C", repo_dir, "fetch", "--depth", "1", "origin", ref])
        ref = "FETCH_HEAD"
    _run_git(["git", "-C", repo_dir, "sparse-checkout", "set", *paths])
    _run_git(["git", "-C", repo_dir, "checkout", ref])
    return repo_dir


def _validate_skill(path: str, repo_root: str) -> None:
    resolved_repo_root = os.path.realpath(repo_root)
    resolved_path = os.path.realpath(path)
    try:
        inside_repo = (
            os.path.commonpath([resolved_repo_root, resolved_path])
            == resolved_repo_root
        )
    except ValueError:
        inside_repo = False
    if not inside_repo:
        raise InstallError("Skill path must be inside the repo.")

    relative_path = os.path.relpath(path, repo_root)
    current_path = repo_root
    for component in relative_path.split(os.path.sep):
        current_path = os.path.join(current_path, component)
        if os.path.islink(current_path):
            raise InstallError(
                f"Symbolic links are not allowed in skills: {os.path.relpath(current_path, repo_root)}"
            )

    if not os.path.isdir(path):
        raise InstallError(f"Skill path not found: {path}")
    skill_md = os.path.join(path, "SKILL.md")
    if not os.path.isfile(skill_md):
        raise InstallError("SKILL.md not found in selected skill directory.")

    for root, directories, files in os.walk(path):
        for name in directories + files:
            entry_path = os.path.join(root, name)
            relative_entry = os.path.relpath(entry_path, repo_root)
            if os.path.islink(entry_path):
                resolved_entry = os.path.realpath(entry_path)
                try:
                    inside_skill = (
                        os.path.commonpath([resolved_path, resolved_entry])
                        == resolved_path
                    )
                except ValueError:
                    inside_skill = False
                if not inside_skill or not os.path.isfile(resolved_entry):
                    raise InstallError(
                        f"Unsupported symbolic link in skill: {relative_entry}"
                    )
                continue
            if not os.path.isdir(entry_path) and not os.path.isfile(entry_path):
                raise InstallError(f"Unsupported file type in skill: {relative_entry}")


def _build_repo_url(owner: str, repo: str) -> str:
    return f"https://github.com/{owner}/{repo}.git"


def _build_repo_ssh(owner: str, repo: str) -> str:
    return f"git@github.com:{owner}/{repo}.git"


def _prepare_repo(source: Source, method: str, tmp_dir: str) -> str:
    if method in ("download", "auto"):
        try:
            return _download_repo_zip(source.owner, source.repo, source.ref, tmp_dir)
        except InstallError as exc:
            if method == "download":
                raise
            err_msg = str(exc)
            if "HTTP 401" in err_msg or "HTTP 403" in err_msg or "HTTP 404" in err_msg:
                pass
            else:
                raise
    if method in ("git", "auto"):
        repo_url = source.repo_url or _build_repo_url(source.owner, source.repo)
        try:
            return _git_sparse_checkout(repo_url, source.ref, source.paths, tmp_dir)
        except InstallError:
            repo_url = _build_repo_ssh(source.owner, source.repo)
            return _git_sparse_checkout(repo_url, source.ref, source.paths, tmp_dir)
    raise InstallError("Unsupported method.")


def _resolve_source(args: Args) -> Source:
    if args.url:
        owner, repo, ref, url_path = _parse_github_url(args.url, args.ref)
        if args.path is not None:
            paths = list(args.path)
        elif url_path:
            paths = [url_path]
        else:
            paths = []
        if not paths:
            raise InstallError("Missing --path for GitHub URL.")
        return Source(owner=owner, repo=repo, ref=ref, paths=paths)

    if not args.repo:
        raise InstallError("Provide --repo or --url.")
    if "://" in args.repo:
        return _resolve_source(
            Args(url=args.repo, repo=None, path=args.path, ref=args.ref)
        )

    repo_parts = args.repo.split("/")
    if len(repo_parts) != 2:
        raise InstallError("--repo must be in owner/repo format.")
    if not args.path:
        raise InstallError("Missing --path for --repo.")
    paths = list(args.path)
    return Source(
        owner=repo_parts[0],
        repo=repo_parts[1],
        ref=DEFAULT_REF if args.ref is None else args.ref,
        paths=paths,
    )


def _default_dest() -> str:
    return str(Path(__file__).resolve().parents[2] / ".agents/skills")


def _parse_args(argv: list[str]) -> Args:
    parser = argparse.ArgumentParser(description="Install a skill from GitHub.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="owner/repo")
    source.add_argument("--url", help="GitHub tree URL or blob URL ending in SKILL.md")
    parser.add_argument(
        "--path",
        nargs="+",
        help="Path(s) to skill(s) inside repo",
    )
    parser.add_argument("--ref", help="Commit or ref (default: URL ref or main)")
    parser.add_argument(
        "--dest",
        help="Destination collection (default: this script's skills directory)",
    )
    parser.add_argument(
        "--name", help="Destination skill name (defaults to basename of path)"
    )
    parser.add_argument(
        "--method",
        choices=["auto", "download", "git"],
        default="auto",
    )
    return parser.parse_args(argv, namespace=Args())


def _prepare_skill(
    src: str, stage: str, repo_root: str, source: Source, path: str
) -> None:
    """Stage a validated skill with license notices and honest source metadata."""
    if os.path.lexists(os.path.join(src, "INSTALL_SOURCE.json")):
        raise InstallError(
            "Upstream skill already contains reserved INSTALL_SOURCE.json."
        )
    shutil.copytree(src, stage, ignore=shutil.ignore_patterns(".git"))
    if not any(
        os.path.isfile(os.path.join(stage, n))
        for n in ("LICENSE", "LICENSE.txt", "COPYING")
    ):
        for name in ("LICENSE", "LICENSE.txt", "COPYING"):
            candidate = os.path.join(repo_root, name)
            if os.path.isfile(candidate) and not os.path.islink(candidate):
                shutil.copy2(candidate, os.path.join(stage, name))
                break
    notice = os.path.join(repo_root, "NOTICE")
    if (
        os.path.isfile(notice)
        and not os.path.islink(notice)
        and not os.path.lexists(os.path.join(stage, "NOTICE"))
    ):
        shutil.copy2(notice, os.path.join(stage, "NOTICE"))
    commit = source.ref if re.fullmatch(r"[0-9a-fA-F]{40}", source.ref) else None
    if os.path.isdir(os.path.join(repo_root, ".git")):
        result = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
    metadata = {
        "repository": f"https://github.com/{source.owner}/{source.repo}",
        "path": path,
        "requested_ref": source.ref,
        "resolved_commit": commit,
    }
    Path(stage, "INSTALL_SOURCE.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    created = []
    try:
        source = _resolve_source(args)
        if any(
            not re.fullmatch(r"[a-zA-Z0-9_.-]+", part) or part in (".", "..")
            for part in (source.owner, source.repo)
        ):
            raise InstallError("Invalid GitHub owner or repository name.")
        if (
            not source.ref
            or source.ref.startswith("-")
            or re.search(r"[\s\x00-\x1f]", source.ref)
        ):
            raise InstallError("Invalid GitHub ref.")
        source.paths = [_normalize_skill_path(path) for path in source.paths]
        if args.name and len(source.paths) != 1:
            raise InstallError("--name requires exactly one skill path.")
        dest_root = os.path.abspath(os.path.expanduser(args.dest or _default_dest()))
        plans = []
        for path in source.paths:
            name = args.name or (source.repo if path == "." else os.path.basename(path))
            _validate_skill_name(name)
            dest = os.path.join(dest_root, name)
            if any(previous[2] == dest for previous in plans):
                raise InstallError(f"Duplicate destination: {name}")
            if os.path.lexists(dest):
                raise InstallError(f"Destination already exists: {dest}")
            plans.append((path, name, dest))
        with tempfile.TemporaryDirectory(
            prefix="skill-install-", dir=_tmp_root()
        ) as tmp:
            repo_root = _prepare_repo(source, args.method, tmp)
            prepared = []
            for index, (path, name, dest) in enumerate(plans):
                src = os.path.join(repo_root, path)
                _validate_skill(src, repo_root)
                stage = os.path.join(tmp, f"prepared-{index}")
                _prepare_skill(src, stage, repo_root, source, path)
                prepared.append((name, stage, dest))
            os.makedirs(dest_root, exist_ok=True)
            for _name, stage, dest in prepared:
                os.mkdir(
                    dest
                )  # Exclusive creation: never replace an existing directory or symlink.
                created.append(dest)
                shutil.copytree(stage, dest, dirs_exist_ok=True)
        for name, _, dest in prepared:
            print(f"Installed {name} to {dest}")
        return 0
    except (
        InstallError,
        OSError,
        urllib.error.URLError,
        zipfile.BadZipFile,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        for dest in reversed(created):
            shutil.rmtree(dest)
        print(f"Error: {redact_credentials(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
