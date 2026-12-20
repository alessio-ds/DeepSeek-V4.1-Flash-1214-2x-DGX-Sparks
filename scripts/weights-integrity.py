#!/usr/bin/env python3
"""SHA-256 weight, Engram & tokenizer integrity manifest tool for 2x DGX Spark TensorFold.

Ported from pico-dgx-ds4/scripts/weights-integrity.py and adapted for the 2x DGX Spark
EXL3 + packed Engram shard layout.

Modes:
  --generate   Hash rank 0 (head) and rank 1 (worker) model files, packed Engram shards,
               token map, and tokenizer in parallel and write a canonical JSON manifest.
  --verify     Verify both Sparks against the saved JSON manifest.
                 --mode fast  : size + sampled head/mid/tail 1 MiB SHA-256 + full config/tokenizer/token_map
                 --mode full  : full-file SHA-256 scrub of every artifact byte
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RANK_HASH_SCRIPT = r"""
import glob, hashlib, json, os, sys

mode = sys.argv[1]
rank = int(sys.argv[2])
model_dir = os.path.expanduser(sys.argv[3])
prepared_dir = os.path.expanduser(sys.argv[4])

def sample_sha256(path, size):
    h = hashlib.sha256()
    chunk = 1 << 20
    with open(path, "rb") as f:
        if size <= 3 * chunk:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size // 2 - chunk // 2)
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return h.hexdigest()

def full_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

files = []
for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
    p = os.path.join(model_dir, name)
    if os.path.exists(p):
        files.append((f"model/{name}", p, True))

for p in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
    files.append((f"model/{os.path.basename(p)}", p, False))

tok_map = os.path.join(prepared_dir, "dsv41_token_map.bin")
if os.path.exists(tok_map):
    files.append(("prepared/dsv41_token_map.bin", tok_map, True))

for d in sorted(glob.glob(os.path.join(prepared_dir, f"engram-*-r{rank}"))):
    if not os.path.isdir(d):
        continue
    base = os.path.basename(d)
    for p in sorted(glob.glob(os.path.join(d, "*.bin")) + glob.glob(os.path.join(d, "*.json"))):
        files.append((f"engram/{base}/{os.path.basename(p)}", p, p.endswith(".json")))

out = {"rank": rank, "artifacts": {}}
for role, path, always_full in files:
    if not os.path.exists(path):
        out["artifacts"][role] = {"path": path, "missing": True}
        continue
    st = os.stat(path)
    rec = {"path": path, "bytes": st.st_size, "sample_sha256": sample_sha256(path, st.st_size)}
    if mode == "full" or always_full:
        rec["sha256"] = full_sha256(path)
    out["artifacts"][role] = rec
print(json.dumps(out))
"""


def resolve_paths(root: Path = ROOT) -> dict:
    # Let bash evaluate config.sh (+ local.sh) so $HOME and defaults match start.sh identically.
    cmd = (
        "set -e; source ./scripts/config.sh; "
        'printf "%s\\n%s\\n%s\\n%s\\n" "$WORKER" "$MODEL_DIR" "$PREPARED_DIR" "$STATE_DIR"'
    )
    r = subprocess.run(["bash", "-c", cmd], cwd=str(root), capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()
    return {
        "worker": lines[0] if len(lines) > 0 else "",
        "model_dir": lines[1] if len(lines) > 1 else "",
        "prepared_dir": lines[2] if len(lines) > 2 else "",
        "state_dir": lines[3] if len(lines) > 3 else "",
    }


def run_rank(rank: int, host: str, mode: str, model_dir: str, prepared_dir: str) -> dict:
    if host == "local":
        r = subprocess.run(
            [sys.executable, "-c", RANK_HASH_SCRIPT, mode, str(rank), model_dir, prepared_dir],
            capture_output=True,
            text=True,
            timeout=1200,
        )
    else:
        # Substitute local $HOME with ~ so remote expansion uses the worker's own home directory.
        home = str(Path.home())
        r_model = model_dir.replace(home, "~", 1) if model_dir.startswith(home + "/") else model_dir
        r_prep = prepared_dir.replace(home, "~", 1) if prepared_dir.startswith(home + "/") else prepared_dir
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "python3", "-", mode, str(rank), r_model, r_prep],
            input=RANK_HASH_SCRIPT,
            capture_output=True,
            text=True,
            timeout=1200,
        )
    if r.returncode != 0:
        raise RuntimeError(f"rank {rank} ({host}) failed: {r.stderr.strip()}")
    return json.loads(r.stdout)


def compute_generation_id(ranks_data: list[dict]) -> str:
    canon = json.dumps(ranks_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def verify_ranks(saved_ranks: list[dict], live_ranks: list[dict], mode: str) -> list[str]:
    errors: list[str] = []
    live_by_rank = {r["rank"]: r for r in live_ranks}
    for s_rank in saved_ranks:
        r = s_rank["rank"]
        l_rank = live_by_rank.get(r)
        if l_rank is None:
            errors.append(f"rank {r}: missing from live scan")
            continue
        for role, s_art in s_rank["artifacts"].items():
            l_art = l_rank["artifacts"].get(role, {})
            if l_art.get("missing") or not l_art:
                errors.append(f"rank {r} {role}: MISSING")
                continue
            if l_art.get("bytes") != s_art.get("bytes"):
                errors.append(f"rank {r} {role}: size mismatch {l_art.get('bytes')} != {s_art.get('bytes')}")
            if l_art.get("sample_sha256") != s_art.get("sample_sha256"):
                errors.append(f"rank {r} {role}: sample_sha256 mismatch")
            if (mode == "full" or s_art.get("sha256")) and l_art.get("sha256") and s_art.get("sha256"):
                if l_art["sha256"] != s_art["sha256"]:
                    errors.append(f"rank {r} {role}: FULL sha256 mismatch")
    return errors


def main():
    ap = argparse.ArgumentParser(description="SHA-256 weight/Engram/tokenizer integrity tool for 2x DGX Sparks")
    ap.add_argument("--generate", action="store_true", help="Generate canonical JSON integrity manifest")
    ap.add_argument("--verify", action="store_true", help="Verify both Sparks against saved JSON manifest")
    ap.add_argument("--mode", choices=("fast", "full"), default="fast")
    ap.add_argument("--manifest", default="", help="Override manifest path")
    args = ap.parse_args()

    if not args.generate and not args.verify:
        args.verify = True

    paths = resolve_paths()
    hosts = [(0, "local")]
    if paths["worker"]:
        hosts.append((1, paths["worker"]))
    manifest_path = Path(args.manifest) if args.manifest else (Path(paths["state_dir"]) / "integrity_manifest.json")

    if args.generate:
        t0 = time.perf_counter()
        print(f"Generating {args.mode} integrity manifest across {len(hosts)} Spark(s)...", flush=True)
        with cf.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
            futs = [ex.submit(run_rank, r, h, args.mode, paths["model_dir"], paths["prepared_dir"]) for r, h in hosts]
            ranks_data = [f.result() for f in futs]
        gen_id = compute_generation_id(ranks_data)
        doc = {
            "format_version": 1,
            "mode": args.mode,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generation_id": gen_id,
            "ranks": ranks_data,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n")
        tmp.replace(manifest_path)
        total_files = sum(len(r["artifacts"]) for r in ranks_data)
        print(f"PASS generated {manifest_path} ({total_files} artifacts) in {time.perf_counter()-t0:.1f}s (generation_id={gen_id[:16]})")
        return

    if not manifest_path.exists():
        print(f"FAIL missing manifest {manifest_path} (run with --generate first)", file=sys.stderr)
        sys.exit(1)

    saved = json.loads(manifest_path.read_text())
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        futs = [ex.submit(run_rank, r, h, args.mode, paths["model_dir"], paths["prepared_dir"]) for r, h in hosts]
        live = [f.result() for f in futs]

    errors = verify_ranks(saved["ranks"], live, args.mode)
    dt = time.perf_counter() - t0
    if errors:
        print(f"FAIL integrity verification ({args.mode}, {dt:.1f}s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS integrity verification ({args.mode}, {dt:.2f}s) generation_id={saved['generation_id'][:16]}")


if __name__ == "__main__":
    main()
