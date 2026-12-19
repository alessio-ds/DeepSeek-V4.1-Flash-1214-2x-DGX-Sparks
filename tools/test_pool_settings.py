#!/usr/bin/env python3
"""Exercise the 1214 launcher in a temporary tree with no local configuration or devices."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PoolSettingsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts").mkdir()
        for f in ("start.sh", "scripts/config.sh", "scripts/nodes.sh", "scripts/banner.sh",
                  "scripts/memavail.sh", "scripts/port.sh"):
            shutil.copy2(ROOT / f, self.root / f)
        # No SSH, Docker daemon or RDMA hardware. Keep the real preflight,
        # environment construction and command formatting for both ranks.
        with (self.root / "scripts/nodes.sh").open("a") as f:
            f.write("""
detect_links() {
    MASTER_ADDR=192.0.2.1
    NODE_DEV=(port0 port1)
    NODE_HCAS=(rail0 rail1)
    NODE_GID=(1 2)
}
""")
        for name in ("ssh", "docker"):
            path = self.root / name
            path.write_text("#!/bin/sh\nexit 1\n")
            path.chmod(0o700)

    def launch(self, **settings):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root),
                   DRY_RUN="1", IMAGE="mock", PREPARE="0", VISION="0", SPARK_ATTIC="0", **settings)
        return subprocess.run(["bash", "start.sh"], env=env, cwd=self.root, capture_output=True,
                              text=True, timeout=15)

    def test_raw_engine_exports_cannot_override_rank_mapping(self):
        for context, pool, slots, split in [(1048576, 1572864, 4, 0), (65536, 131072, 6, 1)]:
            with self.subTest(slots=slots):
                settings = {} if slots == 4 else dict(CONTEXT=str(context), POOL_TOKENS=str(pool),
                                                      PARALLEL=str(slots), KV_SPLIT=str(split))
                expected = {"TF_DSV41_CONTEXT": context, "TF_DSV41_POOL_TOKENS": pool,
                            "TF_DSV41_SLOTS": slots, "TF_DSV41_KV_SPLIT": split}
                result = self.launch(WORKER="test-peer", **settings, **{k: "99" for k in expected})
                self.assertEqual(result.returncode, 0, result.stderr)
                commands = [shlex.split(s) for s in result.stdout.splitlines() if "docker run " in s]
                self.assertEqual(len(commands), 2)
                for rank, cmd in enumerate(reversed(commands)):
                    for key, value in {**expected, "TF_TP_RANK": rank}.items():
                        self.assertEqual([x for x in cmd if x.startswith(key + "=")], [f"{key}={value}"])
                    if rank == 0:
                        self.assertEqual(cmd[cmd.index("--context") + 1], str(context))
                        self.assertEqual(cmd[cmd.index("--parallel") + 1], str(slots))

    def test_bounds_before_worker_setup(self):
        for key, upper in [("CONTEXT", 1048576), ("PARALLEL", 16)]:
            for n in (1, upper, upper + 1, 2**64 + 1, 10**80):
                with self.subTest(setting=key, n=n):
                    result = self.launch(**{key: str(n)})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("WORKER is not set" if n <= upper else key + " is ", result.stderr)


if __name__ == "__main__":
    unittest.main()
