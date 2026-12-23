"""Run both real vision Docker commands with local stand-ins for the two nodes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TUNING = ["MALLOC_ARENA_MAX=2", "MALLOC_MMAP_THRESHOLD_=131072", "MALLOC_TRIM_THRESHOLD_=131072"]

# Exit at the head rank's launch, before any readiness probes. Reparse the worker command
# in a separate shell so the test sees the actual argv in both locations.
STUBS = r"""
check_workers() { :; }
need_workers() { :; }
detect_links() {
  MASTER_ADDR=127.0.0.1
  NODE_DEV=(fake fake); NODE_HCAS=(fake fake); NODE_GID=(0 0)
  LINK_HEAD_ADDR=(192.0.2.1 192.0.2.1); LINK_WORKER_ADDR=("" 192.0.2.2)
}
flock() { :; }
scp() { :; }
ssh() { exit 88; }
tar() { :; }
ss() { if [[ "$*" == *:18950* ]]; then echo LISTEN; fi; }
vision_ready() { :; }
worker() {
  shift
  if (( $# == 1 )); then NODE=worker bash -ec "$1"; else NODE=worker "$@"; fi
}
docker() {
  if [[ $1 == inspect ]]; then return 1; fi
  if [[ $1 == run ]]; then
    python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]),file=open("launches","a"))' "${NODE:-head}" "$@"
    if [[ ${NODE:-head} == head && "$*" == *" serve /model "* ]]; then exit 42; fi
  fi
}
export -f docker ss tar ssh scp
"""


class VisionMalloc(unittest.TestCase):
    def launch(self, *, local=None, **options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()
            (root / "tools" / "vision").mkdir(parents=True)
            (root / "tools" / "vision" / "vision_encoder.py").write_text("# stub\n")
            shutil.copyfile(ROOT / "start.sh", root / "start.sh")
            for name in ("config.sh", "nodes.sh", "banner.sh", "memavail.sh"):
                shutil.copyfile(ROOT / "scripts" / name, scripts / name)
            with (scripts / "nodes.sh").open("a") as f:
                f.write(STUBS)
            if local is not None:
                (scripts / "local.sh").write_text(local)
            env = dict(PATH=os.environ["PATH"], HOME=tmp, WORKER="worker", PREPARE="0", IMAGE="fake",
                       MIN_AVAIL_GIB="0", MEMGUARD_GIB="0", API_KEY="0", VISION_WAIT="1", SPARK_ATTIC="0", **options)
            p = subprocess.run(["bash", "start.sh", "restart"], cwd=tmp, env=env, timeout=8,
                               capture_output=True, text=True)
            log = root / "launches"
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return p, calls

    def test_vision_only_on_either_host(self):
        for host in ("head", "worker"):
            for setting in (None, "0", "1"):
                with self.subTest(host=host, setting=setting):
                    opts = {} if setting is None else {"VISION_MALLOC_TUNING": setting}
                    p, calls = self.launch(VISION_ON_WORKER=str(int(host == "worker")), ENGINE_MALLOC_TUNING="0", **opts)
                    self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
                    self.assertEqual(len(calls), 3)
                    vision, *ranks = calls
                    self.assertEqual(vision[0], host)
                    self.assertIn("/vision/vision_encoder.py", vision)
                    settings = [vision[i + 1] for i, s in enumerate(vision) if s == "-e"]
                    expected_preload = "VISION_PRELOAD=0" if host == "worker" else "VISION_PRELOAD=1"
                    self.assertEqual(settings, [expected_preload] + (TUNING if setting != "0" else []))
                    self.assertFalse(any("MALLOC_" in s for cmd in ranks for s in cmd))

    def test_engine_malloc_and_memory_reclaim_defaults(self):
        p, calls = self.launch(VISION="0")
        self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
        self.assertEqual(len(calls), 2)
        expected = [
            "TF_DSV41_ARENA=pack",
            "TF_DSV41_EX_STACKS=1",
            "TF_DSV41_STREAM_LAZY=1",
            "NCCL_MAX_NCHANNELS=4",
            "NCCL_PROTO=Simple",
            "NCCL_BUFFSIZE=2097152",
            *TUNING,
        ]
        for cmd in calls:
            envs = [cmd[i + 1] for i, s in enumerate(cmd) if s == "-e"]
            for item in expected:
                self.assertIn(item, envs)

    def test_engine_memory_reclaim_opt_outs_and_nccl_backend(self):
        p, calls = self.launch(
            VISION="0",
            ENGINE_MALLOC_TUNING="0",
            ENGINE_NCCL_TRIM="0",
            ARENA="0",
            EX_STACKS="0",
            STREAM_LAZY="0",
            COMM_BACKEND="nccl",
        )
        self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
        self.assertEqual(len(calls), 2)
        for cmd in calls:
            envs = [cmd[i + 1] for i, s in enumerate(cmd) if s == "-e"]
            for prefix in ("MALLOC_", "TF_DSV41_ARENA=", "TF_DSV41_EX_STACKS=", "TF_DSV41_STREAM_LAZY=",
                           "NCCL_MAX_NCHANNELS=", "NCCL_PROTO=", "NCCL_BUFFSIZE="):
                self.assertFalse(any(e.startswith(prefix) for e in envs), f"unexpected {prefix} in {envs}")

    def test_nccl_backend_keeps_proto_unset_when_trim_on(self):
        p, calls = self.launch(VISION="0", COMM_BACKEND="nccl")
        self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
        self.assertEqual(len(calls), 2)
        for cmd in calls:
            envs = [cmd[i + 1] for i, s in enumerate(cmd) if s == "-e"]
            self.assertIn("NCCL_MAX_NCHANNELS=4", envs)
            self.assertIn("NCCL_BUFFSIZE=2097152", envs)
            self.assertFalse(any(e.startswith("NCCL_PROTO=") for e in envs))

    def test_explicit_nccl_override_not_duplicated(self):
        p, calls = self.launch(VISION="0", NCCL_MAX_NCHANNELS="8", NCCL_BUFFSIZE="4194304")
        self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
        for cmd in calls:
            envs = [cmd[i + 1] for i, s in enumerate(cmd) if s == "-e"]
            self.assertEqual([e for e in envs if e.startswith("NCCL_MAX_NCHANNELS=")], ["NCCL_MAX_NCHANNELS=8"])
            self.assertEqual([e for e in envs if e.startswith("NCCL_BUFFSIZE=")], ["NCCL_BUFFSIZE=4194304"])

    def test_local_nccl_overrides_reach_both_ranks(self):
        local = "NCCL_MAX_NCHANNELS=8\nNCCL_BUFFSIZE=4194304\nNCCL_PROTO=LL\n"
        for options in ({}, {"NCCL_MAX_NCHANNELS": "2"}):
            with self.subTest(options=options):
                p, calls = self.launch(local=local, VISION="0", **options)
                self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
                self.assertEqual(len(calls), 2)
                for cmd in calls:
                    envs = [cmd[i + 1] for i, s in enumerate(cmd) if s == "-e"]
                    prefixes = ("NCCL_MAX_NCHANNELS=", "NCCL_BUFFSIZE=", "NCCL_PROTO=")
                    overrides = [e for e in envs if e.startswith(prefixes)]
                    self.assertCountEqual(overrides, [
                        "NCCL_MAX_NCHANNELS=" + options.get("NCCL_MAX_NCHANNELS", "8"),
                        "NCCL_BUFFSIZE=4194304",
                        "NCCL_PROTO=LL",
                    ])

    def test_invalid_local_nccl_override_rejected_before_launch(self):
        p, calls = self.launch(local="NCCL_PROTO='not valid'\n", VISION="0")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("NCCL_PROTO has a value", p.stderr)
        self.assertEqual(calls, [])

    def test_text_only(self):
        p, calls = self.launch(VISION="0", VISION_MALLOC_TUNING="1", ENGINE_MALLOC_TUNING="0")
        self.assertEqual(p.returncode, 42, p.stdout + p.stderr)
        self.assertEqual(len(calls), 2)
        self.assertFalse(any("MALLOC_" in s for cmd in calls for s in cmd))

    def test_invalid_setting_before_start(self):
        p, calls = self.launch(VISION_MALLOC_TUNING="maybe")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("VISION_MALLOC_TUNING must be", p.stderr)
        self.assertEqual(calls, [])

    def test_invalid_engine_malloc_setting_before_start(self):
        p, calls = self.launch(ENGINE_MALLOC_TUNING="maybe")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("ENGINE_MALLOC_TUNING must be", p.stderr)
        self.assertEqual(calls, [])

    def test_dry_run_shows_sidecar_settings_without_launching(self):
        p, calls = self.launch(local="VISION_MALLOC_TUNING=1\n", DRY_RUN="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(calls, [])
        for pair in TUNING:
            self.assertIn(pair, p.stdout + p.stderr)

    def test_dry_run_disables_tuning_when_zero(self):
        p, calls = self.launch(local="VISION_MALLOC_TUNING=0\nENGINE_MALLOC_TUNING=0\n", DRY_RUN="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(calls, [])
        for pair in TUNING:
            self.assertNotIn(pair, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
