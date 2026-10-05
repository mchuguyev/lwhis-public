from pathlib import Path
import unittest
from unittest.mock import patch

from tools import prepare_release


class PrepareReleaseTests(unittest.TestCase):
    def test_coordinated_checks_include_both_suites_drift_and_audit(self):
        root, live = Path("/source/dictation"), Path("/source/live")
        commands = prepare_release.release_commands(root, live)
        self.assertEqual([cwd for cwd, _ in commands], [root, live, root, root])
        self.assertIn("discover", commands[0][1])
        self.assertIn("discover", commands[1][1])
        self.assertEqual(commands[2][1][-2:], ["--sibling", str(live)])
        self.assertIn("audit_public_repo.sh", commands[3][1][0])

    def test_standalone_check_is_explicit_and_keeps_common_validation(self):
        commands = prepare_release.release_commands(Path("/source/dictation"), None)
        self.assertEqual(len(commands), 3)
        self.assertIn("--allow-missing-sibling", commands[1][1])

    def test_unavailable_server_is_reported_without_starting_it(self):
        with patch.object(prepare_release, "ASRClient") as client:
            client.return_value.health.side_effect = prepare_release.ASRClientError("offline")
            result = prepare_release.inspect_runtime({})
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["idle"])
        client.return_value.close.assert_called_once()
