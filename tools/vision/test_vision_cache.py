#!/usr/bin/env python3
"""Unit tests for the bounded CPU LRU embedding cache in tools/vision/vision_encoder.py.

Runs on plain host Python (no GPU, PyTorch, or Pillow required) by stubbing the
torch/PIL/model imports around an isolated load of vision_encoder.py.
"""

import hashlib
import importlib.util
import json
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


if __name__ == "__main__":
    unittest.main()
