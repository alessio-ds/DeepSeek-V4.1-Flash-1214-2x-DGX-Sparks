#!/usr/bin/env python3
"""Unit tests for the bounded CPU LRU embedding cache in tools/vision/vision_encoder.py.

Runs on plain host Python (no GPU, PyTorch, or Pillow required) by stubbing the
torch/PIL/model imports around an isolated load of vision_encoder.py.
"""

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import tracemalloc
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ENCODER_PATH = Path(__file__).resolve().with_name("vision_encoder.py")


class _FakeTypes:
    def __init__(self, n: int):
        self._n = n

    def numel(self) -> int:
        return self._n


class _FakeSpan:
    def __init__(self, n: int, blob: bytes):
        self.shape = (n, 5120)
        self._blob = blob

    def view(self, _dtype):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self

    def tobytes(self) -> bytes:
        return self._blob


def _load_encoder(argv):
    """Load vision_encoder.py in isolation with lightweight torch/PIL stubs."""
    fake_torch = types.ModuleType("torch")
    fake_torch.int16 = "int16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_torch.device = lambda _dev: contextlib.nullcontext()
    fake_torch.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        empty_cache=lambda: None,
        memory_allocated=lambda: 0,
    )
    fake_nn = types.ModuleType("torch.nn")
    fake_f = types.ModuleType("torch.nn.functional")
    fake_f.scaled_dot_product_attention = lambda *a, **kw: None
    fake_nn.functional = fake_f
    fake_torch.nn = fake_nn

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(MAX_IMAGE_PIXELS=0)

    fake_ip = types.ModuleType("image_processor")
    fake_ip.__file__ = "image_processor.py"
    fake_vision = types.ModuleType("vision")
    fake_vision.__file__ = "vision.py"
    fake_vision.Aligner = object
    fake_vision.ViT = object

    stubs = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_f,
        "PIL": fake_pil,
        "image_processor": fake_ip,
        "vision": fake_vision,
    }
    spec = importlib.util.spec_from_file_location("vision_encoder_under_test", ENCODER_PATH)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs), patch.object(sys, "argv", ["vision_encoder.py", *argv]), patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(mod)
    return mod


class VisionLruCacheTests(unittest.TestCase):
    def _wire_stubs(self, mod, blob_size=400 << 10, rows=10):
        encode_calls = []
        empty_cache_calls = []
        mod.fetch = lambda rec: rec["raw"]
        mod.measure = lambda raw: (None, _FakeTypes(rows), (1, 1, 2, 4))

        def fake_encode(_patches, _types, grid):
            encode_calls.append(len(encode_calls) + 1)
            payload = bytes([encode_calls[-1] & 0xFF]) * blob_size
            return _FakeSpan(rows, payload), grid

        mod.encode = fake_encode
        mod.torch.cuda.synchronize = lambda: None
        mod.torch.cuda.empty_cache = lambda: empty_cache_calls.append(1)
        return encode_calls, empty_cache_calls

    def test_hit_miss_lru_eviction_and_cuda_skip(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, cuda_flush = self._wire_stubs(mod, blob_size=400 << 10, rows=10)

        # Cold miss -> encodes and flushes CUDA cache
        out1, b1 = mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 1)
        self.assertEqual(len(cuda_flush), 1)
        self.assertEqual(len(b1), 1)
        self.assertEqual(len(b1[0]), 400 << 10)
        self.assertEqual(mod._cache_bytes, 400 << 10)

        # Repeat -> cache hit, no ViT call, no CUDA flush, identical bytes & hash
        out2, b2 = mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 1)
        self.assertEqual(len(cuda_flush), 1)
        self.assertEqual(b"".join(b2), b"".join(b1))
        self.assertEqual(out2[0]["hash"], out1[0]["hash"])
        self.assertEqual(out2[0]["rows"], 10)

        # Second image fits inside 1 MiB (800 KiB total)
        mod.handle({"images": [{"raw": b"imgB"}]})
        self.assertEqual(len(enc), 2)
        self.assertEqual(mod._cache_bytes, 800 << 10)

        # Touch imgA so imgB becomes LRU; adding imgC (400 KiB) must evict imgB, keeping imgA + imgC
        mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual(len(enc), 2)
        mod.handle({"images": [{"raw": b"imgC"}]})
        self.assertEqual(len(enc), 3)
        self.assertEqual(mod._cache_bytes, 800 << 10)
        self.assertIn(hashlib.sha256(b"imgA").digest(), mod._cache)
        self.assertNotIn(hashlib.sha256(b"imgB").digest(), mod._cache)
        self.assertIn(hashlib.sha256(b"imgC").digest(), mod._cache)

    def test_too_many_rows_enforced_on_cached_entries(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        self._wire_stubs(mod, blob_size=100 << 10, rows=10)

        mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}]})
        with self.assertRaises(mod.TooManyRows):
            mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}], "max_rows": 15})

    def test_oversized_entry_does_not_exceed_cap_or_evict_cache(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, _ = self._wire_stubs(mod, blob_size=400 << 10, rows=10)

        mod.handle({"images": [{"raw": b"small"}]})
        self.assertEqual(mod._cache_bytes, 400 << 10)

        # Switch stub to return a 2 MiB blob (> 1 MiB cap)
        def huge_encode(_p, _t, grid):
            enc.append(len(enc) + 1)
            return _FakeSpan(10, b"\xaa" * (2 << 20)), grid

        mod.encode = huge_encode
        _, blobs = mod.handle({"images": [{"raw": b"huge"}]})
        self.assertEqual(sum(len(b) for b in blobs), 2 << 20)
        # Existing entry retained, oversized entry not cached, byte count unchanged
        self.assertIn(hashlib.sha256(b"small").digest(), mod._cache)
        self.assertNotIn(hashlib.sha256(b"huge").digest(), mod._cache)
        self.assertEqual(mod._cache_bytes, 400 << 10)

    def test_zero_cache_mib_disables_cache(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "0"])
        enc, _ = self._wire_stubs(mod, blob_size=100 << 10, rows=10)

        mod.handle({"images": [{"raw": b"same"}]})
        mod.handle({"images": [{"raw": b"same"}]})
        self.assertEqual(len(enc), 2)
        self.assertEqual(len(mod._cache), 0)
        self.assertEqual(mod._cache_bytes, 0)

    def test_negative_cache_mib_clamps_to_disabled(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "-5"])
        self.assertEqual(mod._cache_max_bytes, 0)


    def test_default_disabled_and_idle_clear_and_mixed_batch(self):
        # Default without --cache-mib or env is disabled (0)
        mod0 = _load_encoder(["--model", str(ENCODER_PATH.parent)])
        self.assertEqual(mod0._cache_max_bytes, 0)

        # Mixed hit + miss in one request encodes only the miss and flushes CUDA
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1"])
        enc, cuda_flush = self._wire_stubs(mod, blob_size=200 << 10, rows=10)
        mod.handle({"images": [{"raw": b"imgA"}]})
        self.assertEqual((len(enc), len(cuda_flush)), (1, 1))
        out, blobs = mod.handle({"images": [{"raw": b"imgA"}, {"raw": b"imgB"}]})
        self.assertEqual((len(enc), len(cuda_flush)), (2, 2))
        self.assertEqual(len(out), 2)
        self.assertEqual(len(blobs), 2)
        self.assertEqual(sum(len(b) for b in blobs), 400 << 10)

        # Idle unload clears cached embeddings
        with mod._lock:
            mod._cache_clear()
        self.assertEqual(len(mod._cache), 0)
        self.assertEqual(mod._cache_bytes, 0)

    def test_segmented_reply_framing_and_no_full_batch_copy(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "0"])
        blob_size = 2 << 20  # 2 MiB per image x 2 images = 4 MiB payload
        self._wire_stubs(mod, blob_size=blob_size, rows=10)
        mod.fetch = lambda rec: rec["raw"].encode()

        req_bytes = json.dumps({"images": [{"raw": "img1"}, {"raw": "img2"}]}).encode()
        wire_in = struct.pack("<I", len(req_bytes)) + req_bytes

        class _SinkSocket:
            def __init__(self, data: bytes):
                self._buf = memoryview(data)
                self._pos = 0
                self.chunk_sizes = []
                self.header_chunk = b""
                self.digest = hashlib.sha256()

            def recv(self, n: int) -> bytes:
                if self._pos >= len(self._buf):
                    return b""
                end = min(len(self._buf), self._pos + n)
                out = bytes(self._buf[self._pos:end])
                self._pos = end
                return out

            def sendall(self, data: bytes):
                self.chunk_sizes.append(len(data))
                if not self.header_chunk:
                    self.header_chunk = bytes(data)
                else:
                    self.digest.update(data)

        sock = _SinkSocket(wire_in)
        tracemalloc.start()
        try:
            self.assertTrue(mod.handle_frame(sock))
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Header frame sent first, followed by each image blob without joining into a 4 MiB buffer.
        self.assertEqual(len(sock.chunk_sizes), 3)
        self.assertEqual(sock.chunk_sizes[1:], [blob_size, blob_size])
        (hdr_len,) = struct.unpack("<I", sock.header_chunk[:4])
        hdr = json.loads(sock.header_chunk[4:4 + hdr_len])
        (payload_len,) = struct.unpack("<Q", sock.header_chunk[4 + hdr_len:12 + hdr_len])
        self.assertTrue(hdr["ok"])
        self.assertEqual(len(hdr["images"]), 2)
        self.assertEqual(payload_len, 2 * blob_size)
        expected_digest = hashlib.sha256((b"\x01" * blob_size) + (b"\x02" * blob_size)).hexdigest()
        self.assertEqual(sock.digest.hexdigest(), expected_digest)
        # Peak stays well below ~2x payload on a fresh connection (old code joined + concatenated),
        # and after handle_frame returns, payload buffers are released (not retained between frames).
        self.assertLess(peak, int(2.6 * blob_size))
        self.assertLess(current, 512 << 10)

    def test_idle_unload_does_not_race_with_just_completed_request(self):
        import threading

        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "1", "--idle-unload-s", "10"])
        self._wire_stubs(mod, blob_size=64 << 10, rows=4)
        mod._model = ("vit", "aligner", {})
        # Pretend the model was previously idle far past idle_unload_s.
        mod._last = mod.time.monotonic() - 100.0
        in_encode = threading.Event()
        release_encode = threading.Event()
        orig_encode = mod.encode

        def gated_encode(p, t, g):
            in_encode.set()
            release_encode.wait(timeout=5.0)
            return orig_encode(p, t, g)

        mod.encode = gated_encode
        unload_result = []

        def run_req():
            mod.handle({"images": [{"raw": b"fresh"}]})

        def run_unloader():
            in_encode.wait(timeout=5.0)
            unload_result.append(mod.maybe_unload_idle())

        t_req = threading.Thread(target=run_req)
        t_unl = threading.Thread(target=run_unloader)
        t_req.start()
        t_unl.start()
        in_encode.wait(timeout=5.0)
        # Give unloader thread a moment to block on _lock before handle() finishes.
        mod.time.sleep(0.05)
        release_encode.set()
        t_req.join(timeout=5.0)
        t_unl.join(timeout=5.0)

        self.assertEqual(unload_result, [False])
        self.assertIsNotNone(mod._model)
        self.assertEqual(len(mod._cache), 1)


def _ref_plan_grid(width: int, height: int, args):
    """Pure-Python mirror of image_processor.plan_image_grid for host tests without torch/PIL."""
    p = args.vision_patch_size
    d = args.vision_downsample_ratio
    if args.vision_max_wh_ratio is not None and width > height * args.vision_max_wh_ratio:
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_w = math.ceil(width / p) * p
    best_h = math.ceil(height / p) * p

    def grid(bh, bw):
        return math.ceil((bh // p) / d), math.ceil((bw // p) / d)

    def ntok(lh, lw):
        return lh * (lw + 1) + 2

    lh, lw = grid(best_h, best_w)
    if ntok(lh, lw) > args.vision_max_n_token:
        r = height / width
        max_w = math.sqrt((args.vision_max_n_token - 2) / r + 0.25) - 0.5
        max_h = max_w * r
        cell = p * d
        if max_w < 1.0:
            best_h, best_w = (args.vision_max_n_token - 2) // 2 * cell, cell
        elif max_h < 1.0:
            best_h, best_w = cell, (args.vision_max_n_token - 3) * cell
        else:
            beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
            best_h = math.floor(height * beta / p) * p
            best_w = math.floor(width * beta / p) * p
        lh, lw = grid(best_h, best_w)
        assert ntok(lh, lw) <= args.vision_max_n_token
    return best_h // p, best_w // p, lh, lw


class VisionAdaptiveTokensTests(unittest.TestCase):
    def _wire_grid_stubs(self, mod, sizes):
        encode_calls = []
        seen_caps = []
        mod.fetch = lambda rec: rec["raw"]

        def fake_load_image(record, proc_args):
            seen_caps.append(proc_args.vision_max_n_token)
            w, h = sizes[record["data"]]
            vh, vw, lh, lw = _ref_plan_grid(w, h, proc_args)
            return None, vh, vw, lh, lw

        mod.ip.load_image = fake_load_image
        mod.ip.image_token_types = lambda lh, lw: _FakeTypes(lh * (lw + 1) + 2)

        def fake_encode(_patches, types_obj, grid):
            encode_calls.append(grid)
            return _FakeSpan(types_obj.numel(), b"\x11" * (types_obj.numel() * 16)), grid

        mod.encode = fake_encode
        return encode_calls, seen_caps

    def test_disabled_by_default_still_rejects_over_max_rows(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VISION_ADAPTIVE_TOKENS", None)
            mod = _load_encoder(["--model", str(ENCODER_PATH.parent)])
        self.assertFalse(mod.a.adaptive_tokens)
        mod.args.vision_max_n_token = 2048
        enc, _ = self._wire_grid_stubs(mod, {b"2560x1440": (2560, 1440)})
        # 2560x1440 at vision_max_n_token=2048 exceeds max_rows=1969 when adaptive mode is off.
        with self.assertRaises(mod.TooManyRows):
            mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1969})
        self.assertEqual(enc, [])

    def test_env_var_enables_adaptive_tokens(self):
        with patch.dict(os.environ, {"VISION_ADAPTIVE_TOKENS": "1"}):
            mod = _load_encoder(["--model", str(ENCODER_PATH.parent)])
        self.assertTrue(mod.a.adaptive_tokens)

    def test_adaptive_resize_progression_and_hash_and_cache_isolation(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--cache-mib", "4", "--adaptive-tokens"])
        mod.args.vision_max_n_token = 2048
        enc, seen_caps = self._wire_grid_stubs(mod, {b"2560x1440": (2560, 1440)})

        # Issue #302 scenario: 2560x1440 image across decreasing per-image max_rows caps.
        out_2048, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 2048})
        out_1969, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1969})
        out_1900, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1900})
        out_1600, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1600})
        out_1024, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1024})

        # Global checkpoint config must never be mutated.
        self.assertEqual(mod.args.vision_max_n_token, 2048)
        self.assertEqual(seen_caps, [2048, 1969, 1900, 1600, 1024])
        for cap, out in [(2048, out_2048), (1969, out_1969), (1900, out_1900), (1600, out_1600), (1024, out_1024)]:
            self.assertLessEqual(out[0]["rows"], cap)

        # Resized grids must produce distinct content hashes so TensorFold KV cache never collides.
        self.assertNotEqual(out_2048[0]["grid"], out_1969[0]["grid"])
        self.assertNotEqual(out_2048[0]["hash"], out_1969[0]["hash"])
        self.assertNotEqual(out_1969[0]["hash"], out_1600[0]["hash"])
        self.assertNotEqual(out_1600[0]["hash"], out_1024[0]["hash"])

        # Two caps that land on the exact same grid must keep the exact same content hash for prefix reuse.
        self.assertEqual(out_1969[0]["grid"], out_1900[0]["grid"])
        self.assertEqual(out_1969[0]["hash"], out_1900[0]["hash"])

        # Repeating a previously seen (digest, cap) hits the CPU LRU cache without re-encoding.
        before = len(enc)
        out_1969_cached, _ = mod.handle({"images": [{"raw": b"2560x1440"}], "max_rows": 1969})
        self.assertEqual(len(enc), before)
        self.assertEqual(out_1969_cached[0]["rows"], out_1969[0]["rows"])
        self.assertEqual(out_1969_cached[0]["hash"], out_1969[0]["hash"])
        self.assertEqual(out_1969_cached[0]["grid"], out_1969[0]["grid"])

    def test_multi_image_batch_and_min_token_boundary(self):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), "--adaptive-tokens"])
        sizes = {f"img{i}".encode(): (2560, 1440) for i in range(5)}
        enc, seen_caps = self._wire_grid_stubs(mod, sizes)

        # 5 large images in one RPC with max_rows=1000 -> equal share cap=200 each -> total <= 1000.
        out, blobs = mod.handle({
            "images": [{"raw": f"img{i}".encode()} for i in range(5)],
            "max_rows": 1000,
        })
        self.assertEqual(len(out), 5)
        self.assertEqual(len(blobs), 5)
        self.assertEqual(seen_caps, [200] * 5)
        self.assertLessEqual(sum(x["rows"] for x in out), 1000)

        # Exact minimum boundary: 4 tokens per image (1x1 grid = 1 * (1 + 1) + 2 = 4).
        out_min, _ = mod.handle({
            "images": [{"raw": b"img0"}, {"raw": b"img1"}, {"raw": b"img2"}],
            "max_rows": 12,
        })
        self.assertEqual([x["rows"] for x in out_min], [4, 4, 4])
        self.assertEqual([x["grid"][2:] for x in out_min], [(1, 1), (1, 1), (1, 1)])

        # Below minimum (11 // 3 = 3 < 4): fails fast with TooManyRows before fetching or encoding.
        enc_before = len(enc)
        with self.assertRaises(mod.TooManyRows):
            mod.handle({
                "images": [{"raw": b"img0"}, {"raw": b"img1"}, {"raw": b"img2"}],
                "max_rows": 11,
            })
        self.assertEqual(len(enc), enc_before)


if __name__ == "__main__":
    unittest.main()
