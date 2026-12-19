"""Offline tests for POST_BOOT_GIB forwarding and validation. No Spark, Docker or SSH required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def find_bash():
    for cand in [os.environ.get("BASH4"), shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash"]:
        if not cand or not os.path.exists(cand):
            continue
        out = subprocess.run([cand, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout.strip()
        if out.isdigit() and int(out) >= 4:
            return cand
    return None


BASH = find_bash()


@unittest.skipIf(BASH is None, "needs bash 4 or later")
class PostBootGibTest(unittest.TestCase):
    def run_config(self, extra_env=None, snippet=""):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/config.sh", Path(d) / "scripts/config.sh")
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": d, "IMAGE": "test", **(extra_env or {})}
            script = f"set -euo pipefail\nsource ./scripts/config.sh\n{snippet}\n"
            return subprocess.run([BASH, "-c", script], cwd=d, env=env, text=True, capture_output=True)

    def forwarded(self, extra_env=None):
        r = self.run_config(extra_env, 'dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"')
        self.assertEqual(r.returncode, 0, r.stderr)
        return [line for line in r.stdout.splitlines() if line.startswith("TF_DSV41_POST_BOOT_GIB=")]

    def validate(self, extra_env=None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "start.sh", root / "start.sh")
            for name in ("config.sh", "nodes.sh", "banner.sh", "memavail.sh"):
                shutil.copy(ROOT / "scripts" / name, root / "scripts" / name)
            with (root / "scripts" / "nodes.sh").open("a") as f:
                f.write('\nnccl_extra_collect() { exit 0; }\n')
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": d, "IMAGE": "test",
                   "VISION": "0", "SPARK_ATTIC": "0", **(extra_env or {})}
            return subprocess.run([BASH, "start.sh", "restart"], cwd=d, env=env, text=True, capture_output=True)

    def test_unset_by_default(self):
        self.assertEqual(self.forwarded(), [])

    def test_forwards_recipe_and_raw_env(self):
        self.assertEqual(self.forwarded({"POST_BOOT_GIB": "1.5"}), ["TF_DSV41_POST_BOOT_GIB=1.5"])
        self.assertEqual(self.forwarded({"POST_BOOT_GIB": "0"}), ["TF_DSV41_POST_BOOT_GIB=0"])
        self.assertEqual(self.forwarded({"TF_DSV41_POST_BOOT_GIB": "1.8"}), ["TF_DSV41_POST_BOOT_GIB=1.8"])
        self.assertEqual(
            self.forwarded({"POST_BOOT_GIB": "2.0", "TF_DSV41_POST_BOOT_GIB": "1.0"}),
            ["TF_DSV41_POST_BOOT_GIB=2.0"],
        )

    def test_start_validation_accepts_non_negative_and_rejects_invalid(self):
        for ok in ({}, {"POST_BOOT_GIB": ""}, {"POST_BOOT_GIB": "0"}, {"POST_BOOT_GIB": "1.5"}, {"TF_DSV41_POST_BOOT_GIB": "2"}):
            with self.subTest(ok=ok):
                r = self.validate(ok)
                self.assertEqual(r.returncode, 0, r.stderr)
        for bad in ({"POST_BOOT_GIB": "-1"}, {"POST_BOOT_GIB": "abc"}, {"POST_BOOT_GIB": "1.5GiB"},
                    {"TF_DSV41_POST_BOOT_GIB": "NaN"}, {"POST_BOOT_GIB": "9" * 400}, {"POST_BOOT_GIB": "17179869184"}):
            with self.subTest(bad=bad):
                r = self.validate(bad)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("POST_BOOT_GIB must be", r.stderr)


if __name__ == "__main__":
    unittest.main()
