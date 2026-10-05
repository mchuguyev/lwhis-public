import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from tools.check_shared_drift import (
    check_common_files, check_shared_files, default_common_root, default_sibling_root,
    main,
)


class CheckSharedDriftTests(unittest.TestCase):
    def test_standalone_opt_in_preserves_strict_explicit_and_partial_checks(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp) / "dictation"
            package = root / "lwhis_common"
            package.mkdir(parents=True)
            (package / "asr_audio_filter.py").touch()
            (package / "whisper_alignment.py").touch()
            (package / "runtime_identity.py").touch()
            args = ["--root", str(root), "--allow-missing-sibling"]
            self.assertEqual(main(args), 0)
            self.assertEqual(main(["--root", str(root)]), 1)
            self.assertEqual(main(args + ["--sibling", str(Path(tmp) / "missing")]), 1)
            (root.parent / "lwhis-live").mkdir()
            self.assertEqual(main(args), 1)

    def test_renamed_dictation_detects_own_common_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "lwhis-public"
            (root / "lwhis_common").mkdir(parents=True)
            self.assertEqual(default_common_root(root), root)
            self.assertEqual(default_sibling_root(root), root.parent / "lwhis-live")

    def test_live_detects_default_dictation_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "renamed-live"
            root.mkdir()
            self.assertEqual(default_common_root(root), root.parent / "lwhis")
            self.assertEqual(default_sibling_root(root), root.parent / "lwhis")

    def test_matching_files_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "left"
            sibling = Path(tmp) / "right"
            root.mkdir()
            sibling.mkdir()
            (root / "shared.py").write_text("VALUE = 1\n")
            (sibling / "shared.py").write_text("VALUE = 1\n")

            self.assertEqual(check_shared_files(root, sibling, ["shared.py"]), [])

    def test_different_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "left"
            sibling = Path(tmp) / "right"
            root.mkdir()
            sibling.mkdir()
            (root / "shared.py").write_text("VALUE = 1\n")
            (sibling / "shared.py").write_text("VALUE = 2\n")

            self.assertEqual(
                check_shared_files(root, sibling, ["shared.py"]),
                ["changed: shared.py"],
            )

    def test_missing_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "left"
            sibling = Path(tmp) / "right"
            root.mkdir()
            sibling.mkdir()
            (root / "shared.py").write_text("VALUE = 1\n")

            self.assertEqual(
                check_shared_files(root, sibling, ["shared.py"]),
                ["missing in sibling: shared.py"],
            )

    def test_missing_common_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = Path(tmp) / "common"
            common.mkdir()

            self.assertEqual(
                check_common_files(common, ["lwhis_common/shared.py"]),
                ["missing in common package: lwhis_common/shared.py"],
            )

    def test_existing_common_files_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = Path(tmp) / "common"
            path = common / "lwhis_common" / "shared.py"
            path.parent.mkdir(parents=True)
            path.write_text("VALUE = 1\n")

            self.assertEqual(
                check_common_files(common, ["lwhis_common/shared.py"]),
                [],
            )


if __name__ == "__main__":
    unittest.main()
