import unittest
import plistlib
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from scripts.install_login_agents import AGENT_LABEL, app_bundle, agent_contents, install_agent


class LoginAgentTests(unittest.TestCase):
    def test_app_bundle_launches_at_gui_login_without_relaunching_on_exit(self):
        app = Path("/Applications/LWhis Dictation.app")
        agent = agent_contents("com.example.dictation", app)
        self.assertEqual(agent["ProgramArguments"], ["/usr/bin/open", "-g", "-a", str(app)])
        self.assertTrue(agent["RunAtLoad"])
        self.assertEqual(agent["LimitLoadToSessionType"], "Aqua")
        self.assertNotIn("KeepAlive", agent)

    def test_agent_uses_only_the_local_dictation_bundle(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "lwhis"
            self.assertEqual(app_bundle(root), root / "LWhis Dictation.app")
            self.assertEqual(AGENT_LABEL, "com.mchuguyev.lwhis-dictation.autostart")

    def test_install_writes_only_the_dictation_agent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "lwhis"
            app = app_bundle(root)
            app.mkdir(parents=True)
            agents = Path(directory) / "LaunchAgents"
            with patch("scripts.install_login_agents.subprocess.run") as run:
                plist_path = install_agent(AGENT_LABEL, app, launch_agents=agents, uid=501)
            self.assertEqual([path.name for path in agents.glob("*.plist")], [f"{AGENT_LABEL}.plist"])
            self.assertEqual(plistlib.loads(plist_path.read_bytes()), agent_contents(AGENT_LABEL, app.resolve()))
            self.assertEqual(run.call_count, 2)
