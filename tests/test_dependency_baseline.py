from pathlib import Path
import tomllib
import unittest

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import lwhis_common.asr_audio_filter as common_filter


ROOT = Path(__file__).resolve().parents[1]


def requirements(path):
    return [Requirement(line) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith(("#", "-"))]


class DependencyBaselineTests(unittest.TestCase):
    def test_core_and_transitive_constraints_have_exact_versions(self):
        for filename in ("requirements.txt", "requirements-constraints.txt"):
            for requirement in requirements(ROOT / filename):
                with self.subTest(filename=filename, dependency=requirement.name):
                    specifiers = list(requirement.specifier)
                    self.assertEqual(len(specifiers), 1)
                    self.assertEqual(specifiers[0].operator, "==")
                    self.assertNotIn("*", specifiers[0].version)

    def test_core_versions_match_shared_constraints(self):
        self.assertIn("-c requirements-constraints.txt", (ROOT / "requirements.txt").read_text())
        locked = {canonicalize_name(req.name): str(req.specifier)
                  for req in requirements(ROOT / "requirements-constraints.txt")}
        for requirement in requirements(ROOT / "requirements.txt"):
            self.assertEqual(str(requirement.specifier), locked[canonicalize_name(requirement.name)])

    def test_common_distribution_contains_only_shared_package(self):
        source = Path(common_filter.__file__).resolve().parents[1]
        metadata = tomllib.loads((source / "pyproject.toml").read_text())
        self.assertEqual(metadata["tool"]["setuptools"]["packages"], ["lwhis_common"])
        self.assertEqual(metadata["project"]["name"], "lwhis-common")
        locked = {canonicalize_name(req.name): next(iter(req.specifier)).version
                  for req in requirements(ROOT / "requirements-constraints.txt")}
        for raw in metadata["project"]["dependencies"]:
            requirement = Requirement(raw)
            self.assertIn(locked[canonicalize_name(requirement.name)], requirement.specifier)

    def test_bootstrap_installs_common_without_changing_resolved_dependencies(self):
        script = (ROOT / "scripts" / "bootstrap_macos.sh").read_text()
        self.assertIn("--no-deps --no-build-isolation --editable", script)
        self.assertLess(script.index("requirements.txt"), script.index("--editable"))
        self.assertIn('"asr_audio_filter"', script)
