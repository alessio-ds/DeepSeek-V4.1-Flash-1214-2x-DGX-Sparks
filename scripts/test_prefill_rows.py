"""Exercise the shared AOT/serve settings without contacting either node."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PrefillRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        source = Path(__file__).resolve().parent
        for name in ("config.sh", "nodes.sh", "memavail.sh", "prepare.sh", "generate_assets.sh"):
            shutil.copyfile(source / name, scripts / name)
        shutil.copyfile(source.parent / "start.sh", self.root / "start.sh")

    def run_bash(self, command, **settings):
        env = dict(PATH=os.environ["PATH"], HOME=str(self.root), IMAGE="test-image", **settings)
        return subprocess.run(["bash", "-euc", command], env=env, cwd=self.root,
                              capture_output=True, text=True, timeout=5)

    def settings(self, **settings):
        result = self.run_bash("""
            source scripts/config.sh
            source scripts/nodes.sh
            image_ident() { echo test-image; }
            check_prefill_rows
            prepared_state
            dsv41_engine_env opts
            printf '%s\\n' "${opts[@]}"
        """, **settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        marker, *values = result.stdout.splitlines()
        return marker, [v for v in values if v.startswith("TF_DSV41_PREFILL_ROWS=")]

    def test_opt_in_and_marker(self):
        default, values = self.settings()
        self.assertNotIn("prefill_rows=", default)
        self.assertEqual(values, [])
        self.assertEqual(self.settings(PREFILL_ROWS=""), (default, []))
        for rows in ("32", "496", "1024", "2048"):
            with self.subTest(rows=rows):
                marker, values = self.settings(PREFILL_ROWS=rows)
                self.assertEqual(marker, default + "prefill_rows=" + rows + " ")
                self.assertEqual(values, ["TF_DSV41_PREFILL_ROWS=" + rows])

    def test_environment_overrides_local(self):
        (self.root / "scripts/local.sh").write_text("PREFILL_ROWS=1024\n")
        self.assertEqual(self.settings()[1], ["TF_DSV41_PREFILL_ROWS=1024"])
        self.assertEqual(self.settings(PREFILL_ROWS="2048")[1], ["TF_DSV41_PREFILL_ROWS=2048"])

    def test_four_k(self):
        marker, values = self.settings(PF_4K="1")
        self.assertEqual(values, [])
        self.assertIn("prefill_rows=4096", marker)
        self.assertEqual(self.settings(PF_4K="1", PREFILL_ROWS="4096"),
                         (marker, ["TF_DSV41_PREFILL_ROWS=4096"]))

    def test_reject_before_preparation_or_restart(self):
        for arg in ("16", "0016", "-32", "1025", "2064", "4096", "1024+0", "bad"):
            with self.subTest(arg=arg):
                result = self.run_bash("bash start.sh restart", PREFILL_ROWS=arg)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("PREFILL_ROWS must be", result.stderr)
        for command in ("bash start.sh restart", "bash scripts/prepare.sh", "bash scripts/generate_assets.sh"):
            with self.subTest(command=command):
                result = self.run_bash(command, PREFILL_ROWS="1024", PF_4K="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("PF_4K=1 requires PREFILL_ROWS", result.stderr)


if __name__ == "__main__":
    unittest.main()
