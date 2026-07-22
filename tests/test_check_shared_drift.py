import tempfile
import unittest
from pathlib import Path

from tools.check_shared_drift import check_common_files, check_shared_files


class CheckSharedDriftTests(unittest.TestCase):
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
