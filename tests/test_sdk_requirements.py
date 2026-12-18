"""Run with python3 -m unittest discover -s tests -p test_sdk_requirements.py."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.sync_sdk_requirements import sdk_version, sync


class TestSDKRequirements(unittest.TestCase):
    def test_check_then_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "VERSION"
            source.write_text("1.0.3\n")
            version = sdk_version(source)
            readme = root / "README.md"
            readme.write_text("pip install --upgrade 'aperturedb>=1.0.4,<2'")
            notebook = root / "notebooks/simple/test.ipynb"
            notebook.parent.mkdir(parents=True)
            cell = {"source": ['%pip install --quiet --upgrade "aperturedb[langchain]>=1.0.3.2,<2" pandas'],
                    "outputs": [{"text": ["aperturedb>=1.0.4,<2"]}]}
            original = json.dumps({"cells": [cell]}, indent=1)
            notebook.write_text(original)

            self.assertEqual(sync(root, version, True),
                             [Path("README.md"), Path("notebooks/simple/test.ipynb")])
            self.assertEqual(notebook.read_text(), original)
            self.assertIn("1.0.4", readme.read_text())
            sync(root, version, False)
            self.assertEqual(readme.read_text(), "pip install --upgrade 'aperturedb>=1.0.3,<2'")
            self.assertEqual(notebook.read_text(), original.replace("1.0.3.2", "1.0.3"))
            self.assertEqual(sync(root, version, True), [])

    def test_sdk_version_without_trailing_newline(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "VERSION"
            source.write_text("10.20.0")
            self.assertEqual(sdk_version(source), "10.20.0")

    def test_reject_invalid_sdk_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "VERSION"
            for value in ("", "1.0", "1.0.3.3", "v1.0.3", "1.0.03", "1.0.3-rc.0",
                          " 1.0.3", "1.0.3 ", "1.0.3\n1.0.4", '__version__ = "1.0.3"'):
                with self.subTest(value=value):
                    source.write_text(value + "\n")
                    with self.assertRaises(ValueError):
                        sdk_version(source)
