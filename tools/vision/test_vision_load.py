#!/usr/bin/env python3
"""Unit tests for the non-mmap safetensors loader in tools/vision/vision_encoder.py.

Runs on plain host Python (no GPU, PyTorch, or Pillow required) by stubbing the
torch/PIL/safetensors/model imports around an isolated load of vision_encoder.py.
"""

import contextlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ENCODER_PATH = Path(__file__).resolve().with_name("vision_encoder.py")


class _FakeTensor:
    def __init__(self, name, shape, events=None, clone_tag=False):
        self.name = name
        self.shape = tuple(shape)
        self._events = events if events is not None else []
        self.cloned = clone_tag
        self.copied_from = None
        self.moved_to = None

    def clone(self):
        self._events.append(("clone", self.name))
        return _FakeTensor(self.name, self.shape, self._events, clone_tag=True)

    def copy_(self, src, non_blocking=False):
        self._events.append(("copy_", self.name, src.name, src.cloned, non_blocking))
        self.copied_from = src

    def to(self, device, dtype):
        self._events.append(("to", self.name, self.cloned, device, dtype))
        self.moved_to = (device, dtype)
        return self


class _FakeModule:
    def __init__(self, params):
        self._params = params
        self.eval_called = False

    def state_dict(self):
        return self._params

    def eval(self):
        self.eval_called = True


def _load_encoder(model_dir, events, device_stack):
    @contextlib.contextmanager
    def _device_ctx(dev):
        device_stack.append(dev)
        events.append(("device_enter", dev))
        try:
            yield
        finally:
            device_stack.pop()
            events.append(("device_exit", dev))

    @contextlib.contextmanager
    def _no_grad():
        yield

    fake_torch = types.ModuleType("torch")
    fake_torch.int16 = "int16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_torch.no_grad = _no_grad
    fake_torch.device = _device_ctx
    fake_torch.set_default_dtype = lambda dt: events.append(("default_dtype", dt))
    fake_torch.set_default_device = lambda dev: events.append(("default_device", dev))
    fake_torch.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        empty_cache=lambda: events.append(("empty_cache",)),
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
    fake_vision.ViT = lambda _args: _FakeModule({"w": _FakeTensor("vision.w", (2, 2), events)})
    fake_vision.Aligner = lambda _args: _FakeModule({"b": _FakeTensor("aligner.b", (2,), events)})

    stubs = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_f,
        "PIL": fake_pil,
        "image_processor": fake_ip,
        "vision": fake_vision,
    }
    spec = importlib.util.spec_from_file_location("vision_encoder_load_test", ENCODER_PATH)
    mod = importlib.util.module_from_spec(spec)
    with (
        patch.dict(sys.modules, stubs),
        patch.object(sys, "argv", ["vision_encoder.py", "--model", str(model_dir)]),
        patch.object(sys, "path", sys.path.copy()),
    ):
        spec.loader.exec_module(mod)
    return mod


def _write_index(tmp_dir, weight_map=None):
    if weight_map is None:
        weight_map = {
            "vision.w": "model-00001.safetensors",
            "aligner.b": "model-00001.safetensors",
            "image_start": "model-00001.safetensors",
            "image_newline": "model-00001.safetensors",
            "image_end": "model-00001.safetensors",
        }
    idx_path = Path(tmp_dir) / "model.safetensors.index.json"
    idx_path.write_text(json.dumps({"weight_map": weight_map}))
    return idx_path


class VisionShardLoadTests(unittest.TestCase):
    def test_open_shard_prefers_pread_when_supported(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_encoder(tmp, events, [])
            calls = []

            def fake_safe_open(path, framework, device, **kw):
                calls.append((path, framework, device, kw))
                return "ctx"

            ctx, needs_clone = mod._open_shard(fake_safe_open, "/tmp/shard.safetensors")
            self.assertEqual(ctx, "ctx")
            self.assertFalse(needs_clone)
            self.assertEqual(calls, [("/tmp/shard.safetensors", "pt", "cpu", {"backend": "pread"})])

    def test_open_shard_falls_back_on_backend_typeerror_and_reraises_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_encoder(tmp, [], [])
            calls = []

            def old_safe_open(path, framework, device):
                calls.append((path, framework, device))
                return "old_ctx"

            ctx, needs_clone = mod._open_shard(old_safe_open, "/tmp/s.safetensors")
            self.assertEqual(ctx, "old_ctx")
            self.assertTrue(needs_clone)
            self.assertEqual(calls, [("/tmp/s.safetensors", "pt", "cpu")])

            def bad_safe_open(*_args, **_kw):
                raise TypeError("unexpected internal failure")

            with self.assertRaisesRegex(TypeError, "unexpected internal failure"):
                mod._open_shard(bad_safe_open, "/tmp/s.safetensors")

    def test_load_uses_pread_offset_order_cpu_ctx_and_drops_after_close(self):
        events = []
        device_stack = []
        shapes = {
            "vision.w": (2, 2),
            "aligner.b": (2,),
            "image_start": (4,),
            "image_newline": (4,),
            "image_end": (4,),
        }
        offset_order = ["image_end", "aligner.b", "vision.w", "image_newline", "image_start"]
        open_kwargs = []
        get_order = []

        class _FakeHandle:
            def __enter__(self):
                events.append(("shard_enter",))
                return self

            def __exit__(self, *_exc):
                events.append(("shard_exit",))

            def offset_keys(self):
                return ["unrelated.key", *offset_order]

            def get_tensor(self, k):
                get_order.append((k, list(device_stack)))
                events.append(("get", k, list(device_stack)))
                return _FakeTensor(k, shapes[k], events)

        def fake_safe_open(_path, framework, device, **kw):
            open_kwargs.append((framework, device, kw))
            return _FakeHandle()

        fake_sf = types.ModuleType("safetensors")
        fake_sf.safe_open = fake_safe_open

        with tempfile.TemporaryDirectory() as tmp:
            _write_index(tmp)
            mod = _load_encoder(tmp, events, device_stack)
            mod._drop_page_cache = lambda p: events.append(("drop", Path(p).name))
            with (
                patch.dict(sys.modules, {"safetensors": fake_sf}),
                patch.object(mod.gc, "collect", side_effect=lambda: events.append(("gc",))),
            ):
                vit, aligner, delim = mod.load()

        self.assertEqual(open_kwargs, [("pt", "cpu", {"backend": "pread"})])
        self.assertEqual(get_order, [(k, ["cpu"]) for k in offset_order])
        self.assertTrue(vit.eval_called)
        self.assertTrue(aligner.eval_called)
        self.assertEqual(set(delim), {"image_start", "image_newline", "image_end"})
        self.assertFalse(any(e[0] == "clone" for e in events))

        exit_idx = events.index(("shard_exit",))
        drop_idx = events.index(("drop", "model-00001.safetensors"))
        gc_idx = events.index(("gc",))
        empty_idx = events.index(("empty_cache",))
        self.assertLess(exit_idx, drop_idx)
        self.assertLess(drop_idx, gc_idx)
        self.assertLess(gc_idx, empty_idx)

    def test_load_clones_tensors_when_falling_back_without_backend(self):
        events = []
        shapes = {
            "vision.w": (2, 2),
            "aligner.b": (2,),
            "image_start": (4,),
            "image_newline": (4,),
            "image_end": (4,),
        }

        class _FakeHandle:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def get_tensor(self, k):
                return _FakeTensor(k, shapes[k], events)

        def old_safe_open(_path, framework, device):
            assert (framework, device) == ("pt", "cpu")
            return _FakeHandle()

        fake_sf = types.ModuleType("safetensors")
        fake_sf.safe_open = old_safe_open

        with tempfile.TemporaryDirectory() as tmp:
            _write_index(tmp)
            mod = _load_encoder(tmp, events, [])
            mod._drop_page_cache = lambda _p: None
            with patch.dict(sys.modules, {"safetensors": fake_sf}):
                mod.load()

        copies = [e for e in events if e[0] == "copy_"]
        tos = [e for e in events if e[0] == "to"]
        self.assertEqual(len(copies), 2)
        self.assertTrue(all(e[3] is True for e in copies))
        self.assertEqual(len(tos), 3)
        self.assertTrue(all(e[2] is True for e in tos))

    def test_load_does_not_skip_key_missing_from_offset_keys(self):
        requested = []

        class _FakeHandle:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def offset_keys(self):
                # Deliberately omit vision.w
                return ["aligner.b", "image_start", "image_newline", "image_end"]

            def get_tensor(self, k):
                requested.append(k)
                if k == "vision.w":
                    raise KeyError("vision.w missing in shard")
                shape = (2,) if k == "aligner.b" else (4,)
                return _FakeTensor(k, shape)

        fake_sf = types.ModuleType("safetensors")
        fake_sf.safe_open = lambda *_a, **_kw: _FakeHandle()

        with tempfile.TemporaryDirectory() as tmp:
            _write_index(tmp)
            mod = _load_encoder(tmp, [], [])
            with patch.dict(sys.modules, {"safetensors": fake_sf}):
                with self.assertRaisesRegex(KeyError, "vision.w missing"):
                    mod.load()

        self.assertIn("vision.w", requested)

    def test_load_rejects_key_and_shape_mismatches(self):
        # Missing key
        fake_sf = types.ModuleType("safetensors")
        fake_sf.safe_open = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not open"))
        with tempfile.TemporaryDirectory() as tmp:
            _write_index(tmp, {"vision.w": "m.safetensors", "image_start": "m.safetensors"})
            mod = _load_encoder(tmp, [], [])
            with patch.dict(sys.modules, {"safetensors": fake_sf}):
                with self.assertRaisesRegex(RuntimeError, "keys mismatch"):
                    mod.load()

        # Shape mismatch
        class _BadShapeHandle:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def get_tensor(self, k):
                return _FakeTensor(k, (99, 99) if k == "vision.w" else (4,))

        fake_sf.safe_open = lambda *_a, **_kw: _BadShapeHandle()
        with tempfile.TemporaryDirectory() as tmp:
            _write_index(tmp)
            mod = _load_encoder(tmp, [], [])
            with patch.dict(sys.modules, {"safetensors": fake_sf}):
                with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                    mod.load()


if __name__ == "__main__":
    unittest.main()
