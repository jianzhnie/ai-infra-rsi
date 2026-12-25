"""Exercise complete skill imports using local fixtures, never GitHub services."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from autoresearch.skill_installer import install as installer

ROOT = Path(__file__).resolve().parents[1]


class InstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "source"
        self.repo.mkdir()
        self.dest = self.base / "destination with spaces"
        (self.repo / "LICENSE").write_text("Fixture license\n")
        (self.repo / "NOTICE").write_text("Fixture attribution\n")
        self.source_skill("one")
        self.source_skill("two")

    def source_skill(self, name):
        folder = self.repo / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test fixture.\n---\nUse references/detail.txt.\n"
        )
        (folder / "references").mkdir()
        (folder / "references/detail.txt").write_text("Resource\n")
        return folder

    def install(self, *args):
        output, error = io.StringIO(), io.StringIO()
        with (
            patch.object(
                installer, "_prepare_repo", return_value=str(self.repo)
            ) as prepare,
            patch.object(installer, "_tmp_root", return_value=str(self.base)),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(error),
        ):
            status = installer.main([*args, "--dest", str(self.dest)])
        return status, output.getvalue(), error.getvalue(), prepare

    def test_rejects_ambiguous_source_before_any_io(self):
        for args in (
            [
                "--url",
                "https://github.com/example/repo/tree/main/skills/one",
                "--ref",
                "a" * 40,
            ],
            [
                "--url",
                "https://github.com/example/repo/tree/dev/skills/one",
                "--ref",
                "main",
            ],
            ["--repo", "example//repo", "--path", "skills/one"],
            ["--repo", "example/repo", "--path", "skills/one", "--ref=-bad"],
            ["--url", "https://github.com/example%2Frepo/foo/tree/main/skills/one"],
        ):
            with self.subTest(args=args):
                status, _, error, prepare = self.install(*args)
                self.assertEqual(status, 1, error)
                prepare.assert_not_called()

    def test_ambiguous_archive_members_are_rejected_before_extraction(self):
        for member in (
            "snapshot/skills/../other",
            "snapshot//SKILL.md",
            "/snapshot/SKILL.md",
            "snapshot/./SKILL.md",
            "snapshot\\SKILL.md",
        ):
            with self.subTest(member=member):
                data = io.BytesIO()
                with zipfile.ZipFile(data, "w") as archive:
                    archive.writestr("snapshot/SKILL.md", "first")
                    archive.writestr(member, "second")
                target = self.base / "extract"
                with (
                    zipfile.ZipFile(data) as archive,
                    self.assertRaises(installer.InstallError),
                ):
                    installer._safe_extract_zip(archive, str(target))
                self.assertFalse(target.exists())

    def test_default_destination_is_repository_collection(self) -> None:
        with patch.dict(os.environ, {"CODEX_HOME": str(self.base / "global")}):
            self.assertEqual(Path(installer._default_dest()), ROOT / ".agents/skills")

    def test_blob_link_preserves_resources_and_notices(self) -> None:
        status, output, error, _ = self.install(
            "--url", "https://github.com/example/repo/blob/main/skills/one/SKILL.md"
        )
        self.assertEqual(status, 0, error)
        target = self.dest / "one"
        self.assertEqual(
            (target / "SKILL.md").read_bytes(),
            (self.repo / "skills/one/SKILL.md").read_bytes(),
        )
        self.assertEqual((target / "references/detail.txt").read_text(), "Resource\n")
        self.assertEqual((target / "LICENSE").read_text(), "Fixture license\n")
        self.assertEqual((target / "NOTICE").read_text(), "Fixture attribution\n")
        source = json.loads((target / "INSTALL_SOURCE.json").read_text())
        self.assertEqual(source["path"], "skills/one")
        self.assertEqual(source["requested_ref"], "main")
        self.assertIsNone(source["resolved_commit"])
        self.assertIn("Installed one", output)

    def test_zip_install_handles_branch_names_without_network(self) -> None:
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("snapshot/skills/one/SKILL.md", "Skill content\n")
            archive.writestr("snapshot/skills/one/references/detail.txt", "Resource\n")
            archive.writestr("snapshot/LICENSE", "Archive license\n")
        with (
            patch.object(
                installer, "_request", return_value=data.getvalue()
            ) as request,
            patch.object(installer, "_tmp_root", return_value=str(self.base)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            status = installer.main(
                [
                    "--repo",
                    "example/repo",
                    "--path",
                    "skills/one",
                    "--ref",
                    "feature/typing",
                    "--dest",
                    str(self.dest),
                    "--method",
                    "download",
                ]
            )
        self.assertEqual(status, 0)
        self.assertIn("feature%2Ftyping", request.call_args.args[0])
        self.assertEqual((self.dest / "one/LICENSE").read_text(), "Archive license\n")
        metadata = json.loads((self.dest / "one/INSTALL_SOURCE.json").read_text())
        self.assertIsNone(metadata["resolved_commit"])

    def test_file_paths_and_commit_provenance(self) -> None:
        revision = "a" * 40
        status, _, error, _ = self.install(
            "--repo", "example/repo", "--path", "skills/one/SKILL.md", "--ref", revision
        )
        self.assertEqual(status, 0, error)
        source = json.loads((self.dest / "one/INSTALL_SOURCE.json").read_text())
        self.assertEqual(source["resolved_commit"], revision)

    def test_existing_destination_is_not_changed_or_downloaded(self) -> None:
        (self.dest / "one").mkdir(parents=True)
        sentinel = self.dest / "one/user-content"
        sentinel.write_text("keep")
        status, _, _, prepare = self.install(
            "--repo", "example/repo", "--path", "skills/one"
        )
        self.assertEqual(status, 1)
        prepare.assert_not_called()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_broken_destination_symlink_is_not_replaced(self) -> None:
        self.dest.mkdir()
        target = self.dest / "one"
        target.symlink_to(self.base / "missing")
        status, _, _, prepare = self.install(
            "--repo", "example/repo", "--path", "skills/one"
        )
        self.assertEqual(status, 1)
        self.assertTrue(target.is_symlink())
        prepare.assert_not_called()

    def test_invalid_paths_and_duplicate_targets_fail_before_download(self) -> None:
        for paths in (
            ["../one"],
            ["skills/../one"],
            ["/absolute"],
            ["skills/one", "skills/one"],
        ):
            with self.subTest(paths=paths):
                status, _, _, prepare = self.install(
                    "--repo", "example/repo", "--path", *paths
                )
                self.assertEqual(status, 1)
                prepare.assert_not_called()

    def test_name_cannot_silently_rename_a_batch(self) -> None:
        status, _, _, prepare = self.install(
            "--repo",
            "example/repo",
            "--path",
            "skills/one",
            "skills/two",
            "--name",
            "alias",
        )
        self.assertEqual(status, 1)
        prepare.assert_not_called()

    def test_invalid_second_source_leaves_no_partial_install(self) -> None:
        (self.repo / "skills/two/SKILL.md").unlink()
        status, _, _, _ = self.install(
            "--repo", "example/repo", "--path", "skills/one", "skills/two"
        )
        self.assertEqual(status, 1)
        self.assertFalse((self.dest / "one").exists())

    def test_copy_failure_rolls_back_only_this_invocation(self):
        self.dest.mkdir()
        sentinel = self.dest / "existing"
        sentinel.write_text("keep")
        copytree = shutil.copytree

        def failing_copy(src, dest, *args, **kwargs):
            if Path(dest) == self.dest / "two":
                raise OSError("Simulated disk failure")
            return copytree(src, dest, *args, **kwargs)

        with patch.object(installer.shutil, "copytree", side_effect=failing_copy):
            status, _, error, _ = self.install(
                "--repo", "example/repo", "--path", "skills/one", "skills/two"
            )
        self.assertEqual(status, 1)
        self.assertIn("Simulated disk failure", error)
        self.assertFalse((self.dest / "one").exists())
        self.assertFalse((self.dest / "two").exists())
        self.assertEqual(sentinel.read_text(), "keep")

    def test_escaping_source_link_is_rejected(self) -> None:
        (self.repo / "skills/one/outside").symlink_to(self.base / "outside")
        status, _, _, _ = self.install("--repo", "example/repo", "--path", "skills/one")
        self.assertEqual(status, 1)
        self.assertFalse((self.dest / "one").exists())

    def test_zip_traversal_is_rejected_before_extraction(self) -> None:
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("../escape", "untrusted")
        data.seek(0)
        with (
            zipfile.ZipFile(data) as archive,
            self.assertRaises(installer.InstallError),
        ):
            installer._safe_extract_zip(archive, str(self.base / "extract"))
        self.assertFalse((self.base / "escape").exists())

    def test_root_skill_does_not_copy_git_state(self) -> None:
        (self.repo / "SKILL.md").write_text("Root skill\n")
        (self.repo / ".git").mkdir()
        (self.repo / ".git/keep").write_text("private Git state")
        # This fixture is not a real Git checkout; its source revision stays unknown.
        with patch.object(installer.subprocess, "run") as run:
            run.return_value.returncode = 1
            status, _, error, _ = self.install(
                "--repo", "example/repo", "--path", "SKILL.md", "--name", "root-skill"
            )
        self.assertEqual(status, 0, error)
        self.assertFalse((self.dest / "root-skill/.git").exists())

    def test_reserved_provenance_cannot_overwrite_source_metadata(self) -> None:
        source = self.repo / "skills/one/INSTALL_SOURCE.json"
        source.write_text('{"original": true}')
        status, _, _, _ = self.install("--repo", "example/repo", "--path", "skills/one")
        self.assertEqual(status, 1)
        self.assertFalse((self.dest / "one").exists())
        self.assertEqual(source.read_text(), '{"original": true}')

    def test_source_directory_symlink_is_rejected(self) -> None:
        alias = self.repo / "skills/alias"
        alias.symlink_to(self.repo / "skills/one", target_is_directory=True)
        status, _, _, _ = self.install(
            "--repo", "example/repo", "--path", "skills/alias"
        )
        self.assertEqual(status, 1)
        self.assertFalse((self.dest / "alias").exists())

    def test_git_failure_redacts_tokens(self) -> None:
        with (
            patch.dict(os.environ, {"GH_TOKEN": "private-fixture-token"}),
            patch.object(
                installer,
                "_prepare_repo",
                side_effect=installer.InstallError("auth private-fixture-token"),
            ),
            contextlib.redirect_stderr(io.StringIO()) as error,
        ):
            status = installer.main(
                [
                    "--repo",
                    "example/repo",
                    "--path",
                    "skills/one",
                    "--dest",
                    str(self.dest),
                ]
            )
        self.assertEqual(status, 1)
        self.assertNotIn("private-fixture-token", error.getvalue())
        self.assertIn("[REDACTED]", error.getvalue())

    def test_git_can_fetch_an_older_commit(self):
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(self.repo), *args], text=True
            ).strip()

        git("init", "-q")
        git("config", "user.name", "Fixture")
        git("config", "user.email", "fixture@example.invalid")
        git("add", ".")
        git("-c", "commit.gpgsign=false", "commit", "-qm", "first")
        old = git("rev-parse", "HEAD")
        (self.repo / "skills/one/SKILL.md").write_text("Changed\n")
        git("add", ".")
        git("-c", "commit.gpgsign=false", "commit", "-qm", "second")
        checkout = self.base / "checkout"
        checkout.mkdir()
        result = installer._git_sparse_checkout(
            self.repo.as_uri(), old, ["skills/one"], str(checkout)
        )
        content = Path(result, "skills/one/SKILL.md").read_text()
        self.assertIn("name: one", content)


if __name__ == "__main__":
    unittest.main()
