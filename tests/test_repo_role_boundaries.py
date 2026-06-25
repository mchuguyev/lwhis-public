import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def imported_modules(path):
    tree = ast.parse((ROOT / path).read_text())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


class RepoRoleBoundaryTests(unittest.TestCase):
    def test_dictation_entrypoint_uses_dictation_shell(self):
        modules = imported_modules("app_dictation.py")

        self.assertIn("dictation_app", modules)
        self.assertNotIn("app", modules)

    def test_dictation_shell_has_no_live_imports(self):
        modules = imported_modules("dictation_app.py")

        self.assertFalse([name for name in modules if name.startswith("live_")])
        self.assertNotIn("glossary_sync", modules)
        self.assertNotIn("vault_export", modules)


if __name__ == "__main__":
    unittest.main()
