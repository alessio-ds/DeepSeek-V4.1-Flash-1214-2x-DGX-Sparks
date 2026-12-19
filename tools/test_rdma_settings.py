#!/usr/bin/env python3
"""Exercise current RoCE settings without contacting either Spark."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RdmaSettingsTest(unittest.TestCase):
    def test_rank_transport_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            scripts = Path(folder) / "scripts"
            scripts.mkdir()
            shutil.copy2(ROOT / "scripts/config.sh", scripts)
            for chunk in ["0", "128"]:
                with self.subTest(chunk=chunk):
                    env = dict(PATH=os.environ["PATH"], HOME=folder, IMAGE="mock", ROCE_CHUNKED_KB=chunk,
                               ROCE_BLOCKS="4", ROCE_CPU="3", PLAN_TIMEOUT="75")
                    result = subprocess.run(
                        ["bash", "-euc", 'source scripts/config.sh; dsv41_engine_env args; printf "%s\\n" "${args[@]}"'],
                        env=env, cwd=folder, capture_output=True, text=True, timeout=10, check=True)
                    lines = result.stdout.splitlines()
                    for value in ("TF_TP_WORLD=2", "TF_COMM_BACKEND=roce", "TF_TP_PLAN_LINK=rdma",
                                  "TF_TP_ROCE_CPU=3", "TF_TP_ROCE_BLOCKS=4", "TF_TP_PLAN_TIMEOUT=75"):
                        self.assertEqual(lines.count(value), 1, value)
                    self.assertEqual([s for s in lines if s.startswith("TF_TP_ROCE_CHUNKED_KB=")],
                                     [] if chunk == "0" else ["TF_TP_ROCE_CHUNKED_KB=128"])


if __name__ == "__main__":
    unittest.main()
