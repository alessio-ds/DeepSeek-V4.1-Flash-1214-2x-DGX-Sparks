"""Offline unit tests for scripts/fleet-doctor.py and scripts/weights-integrity.py."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fleet_doctor = load_module("fleet_doctor", ROOT / "scripts" / "fleet-doctor.py")
weights_integrity = load_module("weights_integrity", ROOT / "scripts" / "weights-integrity.py")


def make_node(host="spark5", *, ok=True, running=True, img="abc123", env_hash="env1", env=None,
              avail_gib=8.0, page_size=4096, kernel="6.14.0", skew=0.0, roce_up=True, roce_errs=None):
    return {
        "target": host,
        "host": host,
        "ok": ok,
        "page_size": page_size,
        "kernel": kernel,
        "clock_offset_s": skew,
        "memory": {"MemTotal": 128 * (1024 ** 3), "MemAvailable": int(avail_gib * (1024 ** 3))},
        "engine": {
            "running": running,
            "tf_hash": img,
            "image_id": img,
            "num_env_sha256": env_hash,
            "num_env": env or {"TF_DSV41_NON_BOS_GUARD": "0"},
        },
        "gpu": {"temp_c": "48", "gfx_mhz": "2400", "hw_thermal_throttle": "Not Active", "sw_thermal_throttle": "Not Active"},
        "roce": [{"dev": "rocep1s0f1", "port": "1", "state": "4: ACTIVE" if roce_up else "1: DOWN", "rate": "200 Gb/sec", "errors": roce_errs or {}}],
    }


class FleetDoctorTests(unittest.TestCase):
    def test_healthy_pair_passes_with_zero_issues_and_warnings(self):
        issues, warnings = fleet_doctor.evaluate_fleet([make_node("spark5"), make_node("spark6")])
        self.assertEqual(issues, [])
        self.assertEqual(warnings, [])

    def test_detects_mismatched_image_and_env_and_low_mem(self):
        n0 = make_node("spark5", img="aaa111", env_hash="e0", env={"TF_DSV41_NON_BOS_GUARD": "1"}, avail_gib=1.2)
        n1 = make_node("spark6", img="bbb222", env_hash="e1", env={"TF_DSV41_NON_BOS_GUARD": "0"}, avail_gib=9.0, roce_up=False)
        issues, _ = fleet_doctor.evaluate_fleet([n0, n1], min_avail_gib=2.0)
        joined = "\n".join(issues)
        self.assertIn("Mismatched engine image", joined)
        self.assertIn("Mismatched TF_DSV41_*/TF_TP_* env", joined)
        self.assertIn("low MemAvailable", joined)
        self.assertIn("no ACTIVE InfiniBand/RoCE", joined)

    def test_warns_on_clock_skew_and_rdma_errors(self):
        n0 = make_node("spark5", skew=0.0, roce_errs={"packet_seq_err": 3})
        n1 = make_node("spark6", skew=2.5)
        issues, warnings = fleet_doctor.evaluate_fleet([n0, n1], max_skew_s=1.0)
        self.assertEqual(issues, [])
        joined = "\n".join(warnings)
        self.assertIn("Clock skew", joined)
        self.assertIn("RDMA error counters", joined)

    def test_warns_on_rdma_mtu_mismatch(self):
        n0 = make_node("spark5")
        n1 = make_node("spark6")
        n0["roce"][0]["active_mtu"] = 4096
        n1["roce"][0]["active_mtu"] = 1024
        issues, warnings = fleet_doctor.evaluate_fleet([n0, n1])
        self.assertEqual(issues, [])
        self.assertTrue(any("active_mtu" in w for w in warnings), warnings)

    def test_parse_config_resolves_dynamic_local_sh(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "scripts").mkdir()
            (root / "scripts" / "nodes.map").write_text('TARGET_WORKER="zurih@spark2"\n')
            (root / "scripts" / "local.sh").write_text(
                f'source "{root / "scripts" / "nodes.map"}"\n'
                ': "${WORKER:=$TARGET_WORKER}"\n'
                'PORT="${PORT:-9999}"\n'
            )
            (root / "scripts" / "config.sh").write_text(': "${WORKER:=}"\n: "${PORT:=8888}"\n')
            cfg = fleet_doctor.parse_config(root)
            self.assertEqual(cfg["WORKER"], "zurih@spark2")
            self.assertEqual(cfg["PORT"], "9999")


class WeightsIntegrityTests(unittest.TestCase):
    def test_verify_ranks_detects_clean_and_corrupted_artifacts(self):
        saved = [
            {"rank": 0, "artifacts": {
                "model/config.json": {"bytes": 100, "sample_sha256": "aaa", "sha256": "aaa"},
                "engram/engram-test-r0/l1.bin": {"bytes": 4096, "sample_sha256": "bbb"},
            }},
        ]
        self.assertEqual(weights_integrity.verify_ranks(saved, saved, "fast"), [])

        tampered = json.loads(json.dumps(saved))
        tampered[0]["artifacts"]["engram/engram-test-r0/l1.bin"]["sample_sha256"] = "ccc"
        errs = weights_integrity.verify_ranks(saved, tampered, "fast")
        self.assertEqual(len(errs), 1)
        self.assertIn("sample_sha256 mismatch", errs[0])

    def test_local_run_rank_fast_and_full_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "model"
            prep_dir = Path(td) / "prep"
            (prep_dir / "engram-abc-r0").mkdir(parents=True)
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"layers": 40}\n')
            (model_dir / "tokenizer.json").write_text('{"vocab": {}}\n')
            (model_dir / "model-00001.safetensors").write_bytes(b"\x01" * 8192)
            (prep_dir / "dsv41_token_map.bin").write_bytes(b"\x02" * 512)
            (prep_dir / "engram-abc-r0" / "shard.bin").write_bytes(b"\x03" * 4096)

            r0 = weights_integrity.run_rank(0, "local", "fast", str(model_dir), str(prep_dir))
            self.assertIn("model/config.json", r0["artifacts"])
            self.assertIn("model/model-00001.safetensors", r0["artifacts"])
            self.assertIn("prepared/dsv41_token_map.bin", r0["artifacts"])
            self.assertIn("engram/engram-abc-r0/shard.bin", r0["artifacts"])
            self.assertIn("sha256", r0["artifacts"]["model/config.json"])
            self.assertNotIn("sha256", r0["artifacts"]["model/model-00001.safetensors"])
            self.assertEqual(weights_integrity.verify_ranks([r0], [r0], "fast"), [])

            r0_full = weights_integrity.run_rank(0, "local", "full", str(model_dir), str(prep_dir))
            self.assertIn("sha256", r0_full["artifacts"]["model/model-00001.safetensors"])
            self.assertEqual(weights_integrity.verify_ranks([r0_full], [r0_full], "full"), [])


if __name__ == "__main__":
    unittest.main()
