"""原子制品与 JSON 禁止 NaN 的回归测试。"""

from __future__ import annotations

import ctypes
import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brptd.artifacts as artifacts
from brptd.artifacts import ArtifactError, staged_output_directory, write_csv_records, write_manifest


class ArtifactTests(unittest.TestCase):
    def test_manifest_is_stable_and_rejects_nan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "manifest.json"
            write_manifest(target, {"b": [1, 2], "a": 3})
            first = target.read_bytes()
            write_manifest(target, {"b": [1, 2], "a": 3})
            self.assertEqual(first, target.read_bytes())
            with self.assertRaises(ArtifactError):
                write_manifest(target, {"bad": float("nan")})
            self.assertEqual(first, target.read_bytes())

    def test_csv_column_order_null_and_failed_write_preserve_old_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "trial.csv"
            write_csv_records(target, ("a", "b"), ({"b": None, "a": 1.25},))
            before = target.read_text(encoding="utf-8")
            self.assertEqual("a,b\n1.25,\n", before)
            with self.assertRaises(ArtifactError):
                write_csv_records(target, ("a", "b"), ({"a": 1},))
            self.assertEqual(before, target.read_text(encoding="utf-8"))

    def test_artifact_rejects_unsupported_nested_values_and_extra_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "artifact.json"
            with self.assertRaises(ArtifactError):
                write_manifest(target, {"unsupported": {1, 2}})
            with self.assertRaises(ArtifactError):
                write_manifest(target, {"nested": [float("inf")]})
            target.write_text("old", encoding="utf-8")
            with self.assertRaises(ArtifactError):
                write_csv_records(target, ("a",), ({"a": 1, "b": 2},))
            self.assertEqual("old", target.read_text(encoding="utf-8"))


class StagedOutputDirectoryTests(unittest.TestCase):
    """验证整目录发布在成功、失败和竞争路径上保持原子语义。"""

    def test_publishes_directory_only_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result"

            with staged_output_directory(target) as staging:
                self.assertEqual(target.parent, staging.parent)
                (staging / "manifest.json").write_text("{}\n", encoding="utf-8")
                self.assertFalse(target.exists())

            self.assertEqual("{}\n", (target / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(staging.exists())

    def test_body_failure_cleans_only_created_staging_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            target = parent / "result"
            unrelated = parent / "keep.txt"
            unrelated.write_text("keep", encoding="utf-8")
            staging: Path | None = None

            with self.assertRaisesRegex(RuntimeError, "正文失败"):
                with staged_output_directory(target) as candidate:
                    staging = candidate
                    (candidate / "partial.csv").write_text("partial", encoding="utf-8")
                    raise RuntimeError("正文失败")

            assert staging is not None
            self.assertFalse(staging.exists())
            self.assertFalse(target.exists())
            self.assertEqual("keep", unrelated.read_text(encoding="utf-8"))

    def test_existing_target_is_rejected_without_modification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result"
            target.mkdir()
            (target / "old.txt").write_text("old", encoding="utf-8")

            with self.assertRaises(ArtifactError):
                with staged_output_directory(target):
                    self.fail("已有目录必须在进入暂存阶段前被拒绝")

            self.assertEqual("old", (target / "old.txt").read_text(encoding="utf-8"))

    def test_target_created_before_publish_is_preserved_and_staging_is_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result"
            staging: Path | None = None

            with self.assertRaisesRegex(ArtifactError, "发布前已出现"):
                with staged_output_directory(target) as candidate:
                    staging = candidate
                    (candidate / "new.txt").write_text("new", encoding="utf-8")
                    target.mkdir()
                    (target / "winner.txt").write_text("winner", encoding="utf-8")

            assert staging is not None
            self.assertFalse(staging.exists())
            self.assertEqual("winner", (target / "winner.txt").read_text(encoding="utf-8"))

    def test_atomic_publish_race_preserves_empty_competitor_directory(self) -> None:
        """竞争者恰在重命名前建目录时，发布方必须拒绝覆盖该目录。"""

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result"
            staging: Path | None = None
            competitor_inode: int | None = None
            original_replace = os.replace
            original_no_replace = getattr(artifacts, "_rename_directory_no_replace", None)

            def create_competitor() -> None:
                nonlocal competitor_inode
                target.mkdir()
                competitor_inode = target.stat().st_ino

            def racing_replace(source: str | Path, destination: str | Path) -> None:
                create_competitor()
                original_replace(source, destination)

            def racing_no_replace(source: Path, destination: Path) -> None:
                create_competitor()
                assert callable(original_no_replace)
                original_no_replace(source, destination)

            with (
                patch.object(os, "replace", side_effect=racing_replace),
                patch.object(
                    artifacts,
                    "_rename_directory_no_replace",
                    side_effect=racing_no_replace,
                    create=True,
                ),
                self.assertRaisesRegex(ArtifactError, "输出目录.*已存在|发布前已出现"),
            ):
                with staged_output_directory(target) as candidate:
                    staging = candidate
                    (candidate / "manifest.json").write_text("{}\n", encoding="utf-8")

            assert staging is not None
            self.assertFalse(staging.exists())
            self.assertEqual(competitor_inode, target.stat().st_ino)
            self.assertEqual([], list(target.iterdir()))


class RenameDirectoryNoReplaceTests(unittest.TestCase):
    """验证 Linux no-replace 重命名边界的错误映射。"""

    def test_existing_target_errnos_are_mapped_to_artifact_error(self) -> None:
        rename_no_replace = getattr(artifacts, "_rename_directory_no_replace", None)
        assert callable(rename_no_replace), "缺少 no-replace 目录重命名辅助函数"

        for error_code in (errno.EEXIST, errno.ENOTEMPTY):
            with self.subTest(error_code=error_code):

                def reject_existing(*_arguments: object, selected_error: int = error_code) -> int:
                    ctypes.set_errno(selected_error)
                    return -1

                with (
                    patch.object(artifacts, "_load_renameat2", return_value=reject_existing, create=True),
                    self.assertRaisesRegex(ArtifactError, "输出目录.*已存在"),
                ):
                    rename_no_replace(Path("staging"), Path("target"))

    def test_unsupported_renameat2_is_rejected_without_fallback(self) -> None:
        rename_no_replace = getattr(artifacts, "_rename_directory_no_replace", None)
        assert callable(rename_no_replace), "缺少 no-replace 目录重命名辅助函数"

        def reject_unsupported(*_arguments: object) -> int:
            ctypes.set_errno(errno.ENOSYS)
            return -1

        with (
            patch.object(artifacts, "_load_renameat2", return_value=reject_unsupported, create=True),
            patch.object(os, "replace") as fallback_replace,
            self.assertRaisesRegex(ArtifactError, "不支持.*renameat2"),
        ):
            rename_no_replace(Path("staging"), Path("target"))

        fallback_replace.assert_not_called()

    def test_missing_renameat2_symbol_is_rejected(self) -> None:
        load_renameat2 = getattr(artifacts, "_load_renameat2", None)
        assert callable(load_renameat2), "缺少 renameat2 加载辅助函数"

        with (
            patch.object(ctypes, "CDLL", return_value=object()),
            self.assertRaisesRegex(ArtifactError, "不支持.*renameat2"),
        ):
            load_renameat2()


if __name__ == "__main__":
    unittest.main()
