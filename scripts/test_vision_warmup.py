"""Offline startup tests. No checkpoint, PyTorch, socket, Docker or SSH required."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


class VisionStartupTest(unittest.TestCase):
    def setUp(self):
        torch = MagicMock()
        torch.inference_mode.return_value = lambda fn: fn
        modules = {"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
                   "PIL": MagicMock(), "vision": MagicMock(__file__="vision.py"),
                   "image_processor": MagicMock(__file__="image_processor.py")}
        spec = importlib.util.spec_from_file_location("encoder", ROOT / "tools/vision/vision_encoder.py")
        enc = self.enc = importlib.util.module_from_spec(spec)
        argv = ["encoder", "--model", str(ROOT / "tools/vision")]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(enc)
        events = self.events = []
        enc.log = MagicMock()
        enc.load = lambda: events.append("load")
        enc.Image.new.return_value.save.side_effect = lambda buf, **kw: buf.write(b"png")
        enc.measure = MagicMock(return_value=("patches", "types", "grid"))
        span = MagicMock()
        span.shape = (206, 5120)
        span.view.return_value.cpu.return_value.numpy.return_value.tobytes.side_effect = lambda: events.append("copy")

        def encode(*args):
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            events.append("encode")
            return span, "grid"

        enc.encode = MagicMock(side_effect=encode)
        torch.cuda.synchronize.side_effect = lambda: events.append("sync")
        enc.gc = MagicMock()
        enc.gc.collect.side_effect = lambda: events.append("collect")
        torch.cuda.empty_cache.side_effect = lambda: events.append("empty")
        enc.S = MagicMock(side_effect=lambda *args: events.append("bind") or MagicMock())

    def start(self, **env):
        with patch.dict(os.environ, env, clear=True):
            self.enc.main()

    def test_default_and_disabled_only_load_weights(self):
        for env in ({}, {"VISION_WARMUP": "0"}):
            self.events.clear()
            self.start(VISION_PRELOAD="1", **env)
            self.assertEqual(self.events, ["load", "bind"])
        self.enc.Image.new.assert_not_called()

    def test_no_preload_stays_lazy(self):
        self.start(VISION_WARMUP="1")
        self.assertEqual(self.events, ["bind"])

    def test_one_local_image_and_cleanup_before_bind(self):
        self.start(VISION_PRELOAD="1", VISION_WARMUP="1")
        self.assertEqual(self.events, ["load", "encode", "sync", "copy", "collect", "empty", "bind"])
        self.enc.Image.new.assert_called_once_with("RGB", (640, 480))
        self.enc.measure.assert_called_once_with(b"png")
        self.enc.encode.assert_called_once_with("patches", "types", "grid")

    def test_failed_warmup_never_listens(self):
        self.enc.encode.side_effect = RuntimeError("encoder failed")
        with self.assertRaisesRegex(RuntimeError, "encoder failed"):
            self.start(VISION_PRELOAD="1", VISION_WARMUP="1")
        self.enc.S.assert_not_called()


class VisionLaunchTest(unittest.TestCase):
    STUBS = r"""
check_workers() { :; }
need_workers() { :; }
detect_links() {
  MASTER_ADDR=192.0.2.1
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
    echo "${NODE:-head} $*" >&2
    if [[ ${NODE:-head} == head && "$*" == *" serve /model "* ]]; then exit 42; fi
  fi
}
export -f docker ss tar ssh scp
"""

    def launch(self, **settings):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            (root / "tools" / "vision").mkdir(parents=True)
            (root / "tools" / "vision" / "vision_encoder.py").write_text("# stub\n")
            shutil.copy(ROOT / "start.sh", root / "start.sh")
            for name in ("config.sh", "nodes.sh", "banner.sh", "memavail.sh"):
                shutil.copy(ROOT / "scripts" / name, root / "scripts" / name)
            with (root / "scripts" / "nodes.sh").open("a") as f:
                f.write(self.STUBS)
            env = dict(PATH=os.environ["PATH"], HOME=d, WORKER="worker", PREPARE="0", IMAGE="test",
                       MIN_AVAIL_GIB="0", MEMGUARD_GIB="0", API_KEY="0", VISION_WAIT="1", SPARK_ATTIC="0", **settings)
            return subprocess.run(["bash", "start.sh", "restart"], cwd=d, env=env, text=True, capture_output=True, timeout=10)

    def test_both_placements(self):
        for worker, location in (("0", "head"), ("1", "worker")):
            for env in ({}, {"VISION_WARMUP": "0"}, {"VISION_WARMUP": "1"}):
                with self.subTest(worker=worker, env=env):
                    result = self.launch(VISION_ON_WORKER=worker, **env)
                    self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
                    vlines = [l for l in result.stderr.splitlines() if "vision_encoder.py" in l]
                    self.assertEqual(len(vlines), 1, result.stderr)
                    self.assertTrue(vlines[0].startswith(location + " "), vlines[0])
                    expected_preload = "-e VISION_PRELOAD=0" if worker == "1" else "-e VISION_PRELOAD=1"
                    self.assertIn(expected_preload, vlines[0])
                    self.assertEqual("-e VISION_WARMUP=1" in vlines[0], env.get("VISION_WARMUP") == "1")
                    dry = self.launch(VISION_ON_WORKER=worker, DRY_RUN="1", **env)
                    self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
                    self.assertIn("warmup=" + env.get("VISION_WARMUP", "0"), dry.stdout)
        # Explicit VISION_IDLE_UNLOAD_S=0 on worker keeps VISION_PRELOAD=1; nonzero on head sets VISION_PRELOAD=0.
        res_w0 = self.launch(VISION_ON_WORKER="1", VISION_IDLE_UNLOAD_S="0")
        self.assertEqual(res_w0.returncode, 42, res_w0.stdout + res_w0.stderr)
        vlines_w0 = [l for l in res_w0.stderr.splitlines() if "vision_encoder.py" in l]
        self.assertIn("-e VISION_PRELOAD=1", vlines_w0[0])
        res_h60 = self.launch(VISION_ON_WORKER="0", VISION_IDLE_UNLOAD_S="60")
        self.assertEqual(res_h60.returncode, 42, res_h60.stdout + res_h60.stderr)
        vlines_h60 = [l for l in res_h60.stderr.splitlines() if "vision_encoder.py" in l]
        self.assertIn("-e VISION_PRELOAD=0", vlines_h60[0])

    def test_warmup_idle_unload_warning(self):
        msg = "VISION_WARMUP=1 has no effect while VISION_IDLE_UNLOAD_S>0; set VISION_IDLE_UNLOAD_S=0 to keep the warm-up"
        for env in (
            {"VISION_ON_WORKER": "1", "VISION_WARMUP": "1", "DRY_RUN": "1"},
            {"VISION_ON_WORKER": "0", "VISION_IDLE_UNLOAD_S": "60", "VISION_WARMUP": "1", "DRY_RUN": "1"},
        ):
            with self.subTest(warn=True, env=env):
                res = self.launch(**env)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(msg, res.stderr)
        for env in (
            {"VISION_ON_WORKER": "1", "VISION_IDLE_UNLOAD_S": "0", "VISION_WARMUP": "1", "DRY_RUN": "1"},
            {"VISION_ON_WORKER": "0", "VISION_WARMUP": "1", "DRY_RUN": "1"},
            {"VISION_ON_WORKER": "1", "VISION_WARMUP": "0", "DRY_RUN": "1"},
        ):
            with self.subTest(warn=False, env=env):
                res = self.launch(**env)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertNotIn(msg, res.stderr)

    def test_invalid_setting_and_vision_off(self):
        bad = self.launch(VISION_WARMUP="yes")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("VISION_WARMUP must be 0 or 1", bad.stderr)
        bad_adaptive = self.launch(VISION_ADAPTIVE_TOKENS="yes")
        self.assertNotEqual(bad_adaptive.returncode, 0)
        self.assertIn("VISION_ADAPTIVE_TOKENS must be 0 or 1", bad_adaptive.stderr)
        off = self.launch(VISION="0", VISION_WARMUP="1", VISION_ADAPTIVE_TOKENS="1", DRY_RUN="1")
        self.assertEqual(off.returncode, 0, off.stdout + off.stderr)

    def test_adaptive_tokens_flag_on_head_and_worker(self):
        for worker, location in (("0", "head"), ("1", "worker")):
            for val in (None, "0", "1"):
                with self.subTest(worker=worker, val=val):
                    extra = {} if val is None else {"VISION_ADAPTIVE_TOKENS": val}
                    result = self.launch(VISION_ON_WORKER=worker, **extra)
                    self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
                    vlines = [l for l in result.stderr.splitlines() if "vision_encoder.py" in l]
                    self.assertEqual(len(vlines), 1, result.stderr)
                    self.assertTrue(vlines[0].startswith(location + " "), vlines[0])
                    self.assertEqual("--adaptive-tokens" in vlines[0], val == "1")
                    dry = self.launch(VISION_ON_WORKER=worker, DRY_RUN="1", **extra)
                    self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
                    self.assertIn("adaptive_tokens=" + (val or "0"), dry.stdout)


if __name__ == "__main__":
    unittest.main()
