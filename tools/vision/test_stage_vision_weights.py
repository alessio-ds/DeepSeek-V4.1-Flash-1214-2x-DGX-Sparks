"""CPU-only tests for stage_vision_weights.py (the vision-only checkpoint copy for VISION_HOST).

python3 -m unittest discover -s tools/vision -p test_stage_vision_weights.py -v
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "stage_vision_weights.py")
sys.path.insert(0, HERE)
import stage_vision_weights as svw  # noqa: E402


def read_text(path):
    with open(path) as f:
        return f.read()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_safetensors(path, tensors):
    """tensors: {name: (dtype, shape, raw bytes)}, written in the order given."""
    header, offset, blobs = {"__metadata__": {"format": "pt"}}, 0, []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def read_tensors(path):
    header, start = svw.read_header(path)
    out = {}
    with open(path, "rb") as f:
        for name, e in header.items():
            b, end = e["data_offsets"]
            f.seek(start + b)
            out[name] = (e["dtype"], e["shape"], f.read(end - b))
    return out, start


def fake_checkpoint(root):
    """Two shards; the vision tensors are spread over both and mixed with language-model tensors."""
    s1 = {
        "layers.0.attn.wq": ("BF16", [4, 4], bytes(range(32))),
        "vision.patch_embed.weight": ("BF16", [2, 3], bytes([7]) * 12),
        "image_start": ("F32", [5], struct.pack("<5f", 1, 2, 3, 4, 5)),
    }
    s2 = {
        "aligner.proj.weight": ("BF16", [3, 3], bytes([9, 8, 7]) * 6),
        "layers.1.ffn.w1": ("F8_E4M3", [8], bytes(8)),
        "image_newline": ("F32", [5], struct.pack("<5f", 6, 7, 8, 9, 10)),
        "image_end": ("F32", [5], struct.pack("<5f", 0, 0, 0, 0, 1)),
    }
    write_safetensors(os.path.join(root, "model-00001.safetensors"), s1)
    write_safetensors(os.path.join(root, "model-00002.safetensors"), s2)
    wm = {k: "model-00001.safetensors" for k in s1}
    wm.update({k: "model-00002.safetensors" for k in s2})
    with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    os.makedirs(os.path.join(root, "inference", "__pycache__"))
    with open(os.path.join(root, "inference", "config.json"), "w") as f:
        json.dump({"vision_n_layers": 1}, f)
    with open(os.path.join(root, "inference", "vision.py"), "w") as f:
        f.write("# the checkpoint's own code\n")
    with open(os.path.join(root, "inference", "__pycache__", "vision.cpython-312.pyc"), "wb") as f:
        f.write(b"stale")
    vision = {k: v for k, v in {**s1, **s2}.items() if k.startswith(("vision.", "aligner.", "image_"))}
    return vision


def run(model, out):
    return subprocess.run([sys.executable, TOOL, "--model", model, "--out", out],
                          capture_output=True, text=True)


class StageVisionWeights(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tmp.name, "ckpt")
        os.makedirs(self.model)
        self.vision = fake_checkpoint(self.model)
        self.out = os.path.join(self.tmp.name, "stage", "model")

    def tearDown(self):
        self.tmp.cleanup()

    def test_copies_exactly_the_vision_tensors(self):
        r = run(self.model, self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        got, start = read_tensors(os.path.join(self.out, "vision.safetensors"))
        self.assertEqual(start % 8, 0, "tensor data must start 8-byte aligned")
        self.assertEqual(got, self.vision)
        index = read_json(os.path.join(self.out, "model.safetensors.index.json"))
        self.assertEqual(index["weight_map"], {k: "vision.safetensors" for k in self.vision})
        self.assertEqual(index["metadata"]["total_size"], sum(len(v[2]) for v in self.vision.values()))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "inference", "vision.py")))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "inference", "config.json")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "inference", "__pycache__")))

    def test_safetensors_library_reads_the_copy(self):
        try:
            from safetensors import safe_open
        except ImportError:
            self.skipTest("safetensors not installed")
        self.assertEqual(run(self.model, self.out).returncode, 0)
        with safe_open(os.path.join(self.out, "vision.safetensors"), framework="numpy") as h:
            self.assertEqual(sorted(h.keys()), sorted(self.vision))
            self.assertEqual(h.get_tensor("image_newline").tolist(), [6, 7, 8, 9, 10])

    def test_second_run_is_a_no_op_until_the_checkpoint_changes(self):
        self.assertEqual(run(self.model, self.out).returncode, 0)
        stamp = os.path.join(self.out, "STAMP")
        mtime = os.stat(os.path.join(self.out, "vision.safetensors")).st_mtime_ns
        r = run(self.model, self.out)
        self.assertIn("up to date", r.stdout)
        self.assertEqual(os.stat(os.path.join(self.out, "vision.safetensors")).st_mtime_ns, mtime)
        with open(os.path.join(self.model, "inference", "config.json"), "w") as f:
            json.dump({"vision_n_layers": 2}, f)
        old = read_text(stamp)
        r = run(self.model, self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("up to date", r.stdout)
        self.assertNotEqual(read_text(stamp), old)

    def test_refuses_a_directory_that_is_not_a_checkpoint(self):
        r = run(self.tmp.name, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("full checkpoint", r.stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_refuses_an_index_that_points_at_the_wrong_shard(self):
        index_path = os.path.join(self.model, "model.safetensors.index.json")
        index = read_json(index_path)
        index["weight_map"]["image_end"] = "model-00001.safetensors"
        with open(index_path, "w") as f:
            json.dump(index, f)
        r = run(self.model, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("does not hold image_end", r.stderr)
        self.assertFalse(os.path.exists(self.out))
        left = [d for _, dirs, _ in os.walk(self.tmp.name) for d in dirs if d.startswith(".vision-stage-")]
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
