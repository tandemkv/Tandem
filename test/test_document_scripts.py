"""Exercise the PDF workflow without requiring a TeX installation."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"


class DocumentScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "docs").mkdir()

    def run_script(self, script: str, *args: str) -> str:
        return subprocess.run(
            [sys.executable, SCRIPTS / script, *args],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def test_record_select_and_prune(self) -> None:
        for name in ("one.tex", "two.md", "two.tex", "README.md", "shared.txt"):
            (self.root / "docs" / name).touch()
        (self.root / "docs/one.fls").write_text(
            f"PWD {self.root}\nINPUT docs/shared.txt\nINPUT docs/one.log\n"
        )
        for source in ("docs/one.tex", "docs/two.md"):
            self.run_script("record_deps.py", source, ".pdf-deps.json")
        manifest = self.root / ".pdf-deps.json"
        self.assertEqual(
            json.loads(manifest.read_text())["docs/one.tex"], ["docs/one.tex", "docs/shared.txt"]
        )
        self.assertEqual(self.run_script("select_docs.py", "--changed", "docs/shared.txt"), "docs/one.tex\n")
        self.assertEqual(
            self.run_script("select_docs.py", "--changed", "Makefile"), "docs/one.tex\ndocs/two.md\n"
        )
        (self.root / "docs/one.tex").unlink()
        self.run_script("record_deps.py", "--prune", ".pdf-deps.json")
        self.assertEqual(json.loads(manifest.read_text()), {"docs/two.md": ["docs/two.md"]})

    def test_index_escapes_filenames_and_includes_dates(self) -> None:
        (self.root / "docs/a&b.pdf").touch()
        (self.root / "template").write_text("<!-- PDF_LIST --><!-- GENERATED -->")
        self.run_script("build_index.py", "--public", "docs", "--template", "template", "--output", "index")
        page = (self.root / "index").read_text()
        self.assertIn('<a href="a&amp;b.pdf">a&amp;b.pdf</a>', page)
        self.assertIn('<time class="updated"', page)
        self.assertIn('<time class="generated"', page)
