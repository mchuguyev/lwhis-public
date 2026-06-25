import tempfile
import unittest
from pathlib import Path
from unittest import mock

import asr_server_process


class ASRServerProcessTests(unittest.TestCase):
    def test_server_root_prefers_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict("os.environ", {"LWHIS_ASR_SERVER_ROOT": str(root)}):
                self.assertEqual(asr_server_process.resolve_server_root(app_dir=Path("/live")), root.resolve())

    def test_server_root_prefers_sibling_lwhis_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "lwhis-live"
            dictation = Path(tmp) / "lwhis"
            live.mkdir()
            dictation.mkdir()
            (dictation / "asr_server.py").write_text("# marker\n")

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=live), dictation)

    def test_server_root_falls_back_to_current_app_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "lwhis-live"
            app_dir.mkdir()

            self.assertEqual(asr_server_process.resolve_server_root(app_dir=app_dir), app_dir)

    def test_start_process_runs_from_resolved_server_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(asr_server_process, "resolve_server_root", return_value=root), mock.patch(
                "subprocess.Popen"
            ) as popen:
                asr_server_process.start_asr_server_process()

        _, kwargs = popen.call_args
        self.assertEqual(kwargs["cwd"], str(root))
        self.assertEqual(kwargs["env"]["LWHIS_ASR_SERVER_CHILD"], "1")


if __name__ == "__main__":
    unittest.main()
