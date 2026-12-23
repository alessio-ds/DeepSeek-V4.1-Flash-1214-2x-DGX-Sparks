#!/usr/bin/env python3
"""Stage what the vision side-encoder needs from a checkpoint into a small directory, so the encoder
can run on a box that does not hold the full Hugging Face checkpoint (VISION_HOST, scripts/common.sh).

vision_encoder.py reads three things from --model: inference/ (the checkpoint's own image_processor.py,
vision.py and config.json), model.safetensors.index.json, and the shards that hold the vision.*,
aligner.* and image_* tensors. This writes:

    OUT/inference/                      copied from the checkpoint
    OUT/vision.safetensors              only the vision.*, aligner.* and image_* tensors
    OUT/model.safetensors.index.json    a weight_map that points every one of them at vision.safetensors
    OUT/STAMP                           sha256 of the source index and inference/config.json

so OUT works as the encoder's --model. The tensors are copied byte for byte from the shards' safetensors
data (no PyTorch needed, no dtype conversion). When OUT/STAMP already matches the checkpoint nothing is
rewritten (exit 0, "up to date").

Usage: stage_vision_weights.py --model CHECKPOINT_DIR --out OUT
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile

PREFIXES = ("vision.", "aligner.", "image_")


def read_text(path):
    with open(path) as f:
        return f.read()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_header(path):
    """A safetensors file's header (name -> {dtype, shape, data_offsets}) and where its data starts."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 100 << 20:
            raise ValueError(f"{path}: safetensors header of {n} bytes")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def write_subset(out_path, picks):
    """Write a safetensors file holding `picks`: [(name, src_path, src_entry, data_start)], in name order,
    each tensor's bytes copied as they are."""
    header, offset = {}, 0
    for name, _, entry, _ in picks:
        b, e = entry["data_offsets"]
        header[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, offset + (e - b)]}
        offset += e - b
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # the data starts 8-byte aligned
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for _, src, entry, start in picks:
            b, e = entry["data_offsets"]
            with open(src, "rb") as f:
                f.seek(start + b)
                left = e - b
                while left:
                    chunk = f.read(min(left, 64 << 20))
                    if not chunk:
                        raise ValueError(f"{src}: truncated tensor data")
                    out.write(chunk)
                    left -= len(chunk)
    return offset


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="the full Hugging Face checkpoint directory")
    p.add_argument("--out", required=True, help="where to stage the vision-only copy")
    a = p.parse_args()

    index_path = os.path.join(a.model, "model.safetensors.index.json")
    config_path = os.path.join(a.model, "inference", "config.json")
    for need in (index_path, config_path):
        if not os.path.isfile(need):
            sys.exit(f"missing {need}: --model must be the full checkpoint directory")

    stamp = f"index {sha256_file(index_path)}\nconfig {sha256_file(config_path)}\n"
    stamp_path = os.path.join(a.out, "STAMP")
    if os.path.isfile(stamp_path) and read_text(stamp_path) == stamp:
        print(f"{a.out}: up to date")
        return

    weight_map = read_json(index_path)["weight_map"]
    want = sorted(k for k in weight_map if k.startswith(PREFIXES))
    if not want:
        sys.exit(f"{index_path} lists no vision.*, aligner.* or image_* tensors")

    picks = []
    for shard in sorted({weight_map[k] for k in want}):
        src = os.path.join(a.model, shard)
        header, start = read_header(src)
        for k in want:
            if weight_map[k] == shard:
                if k not in header:
                    sys.exit(f"{src} does not hold {k}, which the index places there")
                picks.append((k, src, header[k], start))
    picks.sort(key=lambda p: p[0])

    parent = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".vision-stage-", dir=parent)
    try:
        total = write_subset(os.path.join(tmp, "vision.safetensors"), picks)
        index = {"metadata": {"total_size": total}, "weight_map": {k: "vision.safetensors" for k in want}}
        with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f, indent=1)
        shutil.copytree(os.path.join(a.model, "inference"), os.path.join(tmp, "inference"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(tmp, "STAMP"), "w") as f:
            f.write(stamp)
        if os.path.isdir(a.out):
            shutil.rmtree(a.out)
        os.replace(tmp, a.out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"{a.out}: {len(picks)} tensors, {total / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
