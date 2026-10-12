#!/usr/bin/env python3
"""Install a login-time launch agent for the Dictation app bundle."""

import os
import plistlib
import subprocess
import tempfile
from pathlib import Path


AGENT_LABEL = "com.mchuguyev.lwhis-dictation.autostart"
APP_NAME = "LWhis Dictation.app"


def agent_contents(label, app_path):
    return {
        "Label": label,
        "ProgramArguments": ["/usr/bin/open", "-g", "-a", str(app_path)],
        "RunAtLoad": True,
        "LimitLoadToSessionType": "Aqua",
    }


def app_bundle(root):
    return Path(root) / APP_NAME


def install_agent(label, app_path, *, launch_agents=None, uid=None):
    app_path = Path(app_path).resolve()
    if not app_path.is_dir():
        raise FileNotFoundError(app_path)
    launch_agents = Path(launch_agents or Path.home() / "Library" / "LaunchAgents")
    launch_agents.mkdir(parents=True, exist_ok=True)
    plist_path = launch_agents / f"{label}.plist"
    with tempfile.NamedTemporaryFile(dir=launch_agents, prefix=f".{label}.", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.write(plistlib.dumps(agent_contents(label, app_path)))
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    os.replace(temporary_path, plist_path)
    domain = f"gui/{os.getuid() if uid is None else uid}"
    subprocess.run(["launchctl", "bootout", f"{domain}/{label}"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["launchctl", "bootstrap", domain, str(plist_path)], check=True)
    return plist_path


def main():
    root = Path(__file__).resolve().parents[1]
    app = app_bundle(root)
    print(f"Installed {install_agent(AGENT_LABEL, app)} -> {app}")


if __name__ == "__main__":
    main()
