import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import asr_audio_filter
import lwhis_common.asr_audio_filter as canonical_filter


class CommonPackageLoadingTests(unittest.TestCase):
    def test_shim_exports_canonical_objects_without_duplicate_module(self):
        for name in canonical_filter.__all__:
            self.assertIs(getattr(asr_audio_filter, name), getattr(canonical_filter, name))
        self.assertNotIn("_lwhis_common_asr_audio_filter", sys.modules)

    def _app(self, root):
        root.mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[1] / "asr_audio_filter.py", root / "asr_audio_filter.py")
        shutil.copyfile(Path(__file__).resolve().parents[1] / "common_package.py", root / "common_package.py")
        (root / "private_module.py").write_text("VALUE = 'app'\n")
        return root

    def _package(self, root):
        package = root / "lwhis_common"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "asr_audio_filter.py").write_text("class Marker: pass\n__all__ = ('Marker',)\n")
        (package / "whisper_alignment.py").write_text("class Marker: pass\n")
        if not (root / "private_module.py").exists():
            (root / "private_module.py").write_text("VALUE = 'other-product'\n")

    def _import(self, app, **configured):
        env = dict(os.environ)
        env.pop("LWHIS_COMMON_ROOT", None)
        env.pop("PYTHONPATH", None)
        env.update(configured)
        return subprocess.run(
            [sys.executable, "-c", "from common_package import load_common_module; "
             "alignment = load_common_module('whisper_alignment'); "
             "import lwhis_common.whisper_alignment as canonical_alignment; "
             "assert alignment is canonical_alignment; "
             "import asr_audio_filter as shim; "
             "import lwhis_common.asr_audio_filter as common; "
             "assert shim.Marker is common.Marker; "
             "import private_module; assert private_module.VALUE == 'app'; print(common.__file__)"],
            cwd=app, env=env, capture_output=True, text=True, timeout=5,
        )

    def test_renamed_checkout_uses_own_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(Path(tmp) / "lwhis-public")
            self._package(app)
            result = self._import(app)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(app), result.stdout)

    def test_live_legacy_sibling_source_remains_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(Path(tmp) / "renamed-live")
            source = Path(tmp) / "lwhis"
            self._package(source)
            result = self._import(app)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(source), result.stdout)

    def test_configured_source_need_not_be_a_sibling_or_named_lwhis(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(Path(tmp) / "live")
            source = Path(tmp) / "custom-source"
            self._package(source)
            result = self._import(app, LWHIS_COMMON_ROOT=str(source))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(source), result.stdout)

    def test_importable_package_does_not_require_a_source_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(Path(tmp) / "live")
            installed = Path(tmp) / "site-packages"
            self._package(installed)
            result = self._import(app, PYTHONPATH=str(installed))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(installed), result.stdout)

    def test_invalid_explicit_source_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(Path(tmp) / "live")
            installed = Path(tmp) / "site-packages"
            self._package(installed)
            result = self._import(app, PYTHONPATH=str(installed), LWHIS_COMMON_ROOT=str(Path(tmp) / "missing"))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("LWHIS_COMMON_ROOT does not contain", result.stderr)
