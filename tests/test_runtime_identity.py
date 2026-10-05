from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common_package import load_common_module

identity = load_common_module("runtime_identity")


class RuntimeIdentityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.common = self.root / "lwhis_common"
        self.common.mkdir()
        (self.common / "__init__.py").write_text("# Shared code\n")
        for name in identity.CONTRACT_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Contract code\n")

    def source(self):
        return identity.source_identity(self.root, product="test", common_root=self.common)

    def test_source_only_checkout_has_deterministic_identity(self):
        first = self.source()
        self.assertEqual(first, self.source())
        self.assertIsNone(first["revision"])
        (self.root / "README.md").write_text("Documentation changed")
        (self.root / "settings.json").write_text("{}")
        self.assertEqual(first, self.source())

    def test_private_runtime_change_does_not_change_contract(self):
        first = self.source()
        (self.root / "asr_scheduler.py").write_text("# Scheduler change")
        second = self.source()
        self.assertNotEqual(first["build_id"], second["build_id"])
        self.assertEqual(first["contract_id"], second["contract_id"])

    def test_asr_build_ignores_hud_and_auxiliary_tools_but_tracks_server_code(self):
        def server():
            return identity.source_identity(self.root, product="asr", common_root=self.common)
        first = server()
        for name in ("dictation_feedback.py", "dictation_app.py", "tools/app_icons.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Client-only update")
            self.assertEqual(server()["build_id"], first["build_id"])
            self.assertEqual(server()["contract_id"], first["contract_id"])
        (self.root / "asr_scheduler.py").write_text("# Queue update")
        self.assertNotEqual(server()["build_id"], first["build_id"])

    def test_contract_and_common_changes_are_detected(self):
        for path in (self.root / "asr_transport.py", self.common / "audio.py"):
            first = self.source()
            path.write_text("# Updated code")
            self.assertNotEqual(first["contract_id"], self.source()["contract_id"])

    def test_missing_contract_file_is_not_reported_as_compatible(self):
        (self.root / "asr.py").unlink()
        with self.assertRaises(FileNotFoundError):
            self.source()

    def test_revision_does_not_affect_content_identity(self):
        first = self.source()
        with patch.object(identity.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "other-public-revision\n"
            second = self.source()
        self.assertEqual(first["build_id"], second["build_id"])
        self.assertNotEqual(first["revision"], second["revision"])

    def test_compatibility_states_are_explicit(self):
        expected = self.source()
        for updates, status in (({}, "ready"), ({"protocol_version": 2}, "incompatible"),
                                ({"protocol_version": True}, "incompatible"),
                                ({"contract_id": "different"}, "mismatch"),
                                ({"build_id": "old"}, "restart"), ({"build_id": None}, "unknown")):
            with self.subTest(status=status):
                result = identity.server_compatibility(
                    {"status": "ok", "runtime": {**expected, **updates}}, expected, expected_server=expected)
                self.assertEqual(result.status, status)
                self.assertEqual(result.ready, status == "ready")
        self.assertEqual(identity.server_compatibility({"status": "ok"}, expected).status, "unknown")
        for health in (None, [], {"status": "error"}):
            self.assertEqual(identity.server_compatibility(health, expected).status, "unavailable")

    def test_live_can_match_contract_without_same_product_build(self):
        expected = self.source()
        health = {"status": "ok", "runtime": {**expected, "product": "asr", "build_id": "server-build"}}
        self.assertTrue(identity.server_compatibility(health, expected).ready)

    def test_idle_observation_fails_closed_on_missing_state(self):
        self.assertTrue(identity.server_is_idle({"scheduler": {"running": False, "pending": 0, "closed": False}}))
        for state in ({}, {"running": True, "pending": 0, "closed": False},
                      {"running": False, "pending": 1, "closed": False},
                      {"running": False, "pending": 0, "closed": True}):
            self.assertFalse(identity.server_is_idle({"scheduler": state}))
