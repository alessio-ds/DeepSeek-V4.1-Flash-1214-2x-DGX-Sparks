#!/usr/bin/env python3
"""Read-only 2-Spark fleet health & consistency doctor for DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.

Ported from pico-dgx-ds4/scripts/fleet-doctor.py and adapted for the 2x DGX Spark
TensorFold Docker stack.

Checks head (rank 0) and worker (rank 1) for:
  - Docker container status, image ID / tf.hash consistency, and normalized TF_DSV41_*/TF_TP_* env consistency
  - Kernel release & runtime page size consistency
  - Unified-memory headroom (MemAvailable, PSI memory, spark-attic socket)
  - GPU thermal / clock / power / throttle state (nvidia-smi)
  - InfiniBand/RoCE link state, rate, MTU, and hardware error counters
  - RTT-adjusted clock skew between head and worker
  - Live /health endpoint status (when server is running)
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Per-rank env keys that legitimately differ between rank 0 and rank 1.
RANK_LOCAL_ENV_EXACT = {
    "TF_TP_RANK",
    "TF_TP_ROCE_CPU",
    "TF_DSV41_ATTIC_MIB",
    "TF_DSV41_VISION_ADDR",
    "TF_DSV41_VISION_TIMEOUT_MS",
    "TF_DSV41_VISION_MAX_IMAGES",
    "TF_DSV41_VISION_MAX_ROWS",
    "TF_DSV41_VISION_MAX_VIDEO_FRAMES",
    "TF_DSV41_SESSION_DISK",
    "TF_DSV41_ENGRAM_SHARD",
    "TF_DSV41_TOKEN_MAP",
    "TF_DSV41_PREPARED_DIR",
}

NODE_PROBE = r"""
import glob, hashlib, json, os, platform, subprocess, sys, time

container_name = sys.argv[1]
vision_name = sys.argv[2]
attic_sock = sys.argv[3]

out = {
    "host": platform.node(),
    "ts": time.time(),
    "kernel": platform.release(),
    "page_size": os.sysconf("SC_PAGE_SIZE"),
    "attic_socket": os.path.exists(attic_sock),
}

# Memory
mem = {}
try:
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                mem[k] = int(v.strip().split()[0]) * 1024
except Exception as e:
    mem["error"] = str(e)
out["memory"] = mem

# PSI memory
try:
    with open("/proc/pressure/memory") as f:
        out["psi_memory"] = f.read().strip()
except Exception:
    out["psi_memory"] = None

# Docker container & normalized TF_* env
RANK_LOCAL = set(x for x in sys.argv[4].split(",") if x)
eng = {"running": False}
try:
    r = subprocess.run(["docker", "inspect", container_name], capture_output=True, text=True, timeout=8)
    if r.returncode == 0:
        info = json.loads(r.stdout)[0]
        state = info.get("State", {})
        cfg = info.get("Config", {})
        labels = cfg.get("Labels") or {}
        env_map = {}
        for item in cfg.get("Env") or []:
            if "=" not in item:
                continue
            k, v = item.split("=", 1)
            if (k.startswith("TF_DSV41_") or k.startswith("TF_TP_")) and k not in RANK_LOCAL:
                if "SECRET" in k or "KEY" in k or "TOKEN" in k or "MASTER" in k:
                    continue
                env_map[k] = v
        canon = json.dumps(env_map, sort_keys=True)
        eng = {
            "running": bool(state.get("Running")),
            "status": state.get("Status", ""),
            "image": cfg.get("Image", ""),
            "image_id": info.get("Image", ""),
            "tf_hash": labels.get("tf.hash", ""),
            "num_env_sha256": hashlib.sha256(canon.encode()).hexdigest()[:16],
            "num_env": env_map,
        }
except Exception as e:
    eng["error"] = str(e)
out["engine"] = eng

vis = {"running": False}
try:
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}} {{.State.Status}}", vision_name],
                       capture_output=True, text=True, timeout=5)
    if r.returncode == 0 and r.stdout.strip():
        parts = r.stdout.strip().split(None, 1)
        vis = {"running": parts[0] == "true", "status": parts[1] if len(parts) > 1 else ""}
except Exception as e:
    vis["error"] = str(e)
out["vision"] = vis

# GPU telemetry
gpu = {}
try:
    q = "name,temperature.gpu,power.draw,clocks.current.graphics,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=5)
    if r.returncode == 0 and r.stdout.strip():
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        gpu = {
            "name": parts[0] if len(parts) > 0 else "",
            "temp_c": parts[1] if len(parts) > 1 else "",
            "power_w": parts[2] if len(parts) > 2 else "",
            "gfx_mhz": parts[3] if len(parts) > 3 else "",
            "hw_thermal_throttle": parts[4] if len(parts) > 4 else "",
            "sw_thermal_throttle": parts[5] if len(parts) > 5 else "",
        }
except Exception as e:
    gpu["error"] = str(e)
out["gpu"] = gpu

# InfiniBand / RoCE links & hardware error counters
nics = []
for port_dir in sorted(glob.glob("/sys/class/infiniband/*/ports/*")):
    parts = port_dir.split("/")
    dev, port = parts[4], parts[6]
    def rd(p):
        try:
            return open(p).read().strip()
        except Exception:
            return ""
    state = rd(f"{port_dir}/state")
    rate = rd(f"{port_dir}/rate")
    active_mtu_raw = rd(f"{port_dir}/active_mtu")
    active_mtu = int(active_mtu_raw.split()[0]) if active_mtu_raw and active_mtu_raw.split()[0].isdigit() else None
    dev_dir = f"/sys/class/infiniband/{dev}/device"
    domain = ""
    try:
        pci = os.path.basename(os.path.realpath(dev_dir))
        if ":" in pci:
            domain = pci.split(":", 1)[0]
    except Exception:
        pass
    net_mtu = None
    for nd in sorted(glob.glob(f"{dev_dir}/net/*")):
        m = rd(f"{nd}/mtu")
        if m.isdigit():
            net_mtu = int(m)
            break
    errs = {}
    for cdir in ("counters", "hw_counters"):
        for cname in ("port_rcv_errors", "port_xmit_discards", "symbol_error",
                      "link_error_recovery", "out_of_sequence", "packet_seq_err",
                      "rnr_nak_retry_err", "rx_icrc_encapsulated"):
            val = rd(f"{port_dir}/{cdir}/{cname}")
            if val.isdigit() and int(val) > 0:
                errs[cname] = int(val)
    nics.append({"dev": dev, "port": port, "state": state, "rate": rate,
                 "active_mtu": active_mtu, "net_mtu": net_mtu, "domain": domain, "errors": errs})
out["roce"] = nics

print(json.dumps(out))
"""


def parse_config(root: Path = ROOT) -> dict:
    cfg = {
        "WORKER": "",
        "CONTAINER_NAME": "dsv41-1017-exl3-tf",
        "VISION_CONTAINER": "dsv41-vision",
        "SPARK_ATTIC_SOCKET": "/run/spark-attic/attic.sock",
        "HOST": "0.0.0.0",
        "PORT": "8888",
    }
    keys = list(cfg.keys())
    # Resolve scripts/local.sh + scripts/config.sh via a read-only bash subshell so dynamic
    # assignments (e.g. sourced node maps, : "${WORKER:=...}", $HOME expansion) work accurately.
    script_files = [root / fname for fname in ("scripts/local.sh", "scripts/config.sh") if (root / fname).exists()]
    resolved_via_bash = False
    if script_files:
        bash_src = (
            'for f in "$@"; do source "$f" >/dev/null 2>&1 || exit 1; done; '
            + "".join(f'printf "%s=%s\\0" "{k}" "${{{k}:-}}"; ' for k in keys)
        )
        try:
            r = subprocess.run(
                ["bash", "-c", bash_src, "bash", *[str(f) for f in script_files]],
                capture_output=True,
                timeout=10,
            )
            if r.returncode == 0 and r.stdout:
                for entry in r.stdout.decode("utf-8", "replace").split("\0"):
                    if "=" in entry:
                        k, v = entry.split("=", 1)
                        if k in cfg and v:
                            cfg[k] = v
                resolved_via_bash = True
        except Exception:
            pass
    if not resolved_via_bash:
        # Fallback for config/local files that cannot be sourced (literal assignments only).
        for fname in ("scripts/config.sh", "scripts/local.sh"):
            p = root / fname
            if not p.exists():
                continue
            text = p.read_text()
            for k in keys:
                m = re.search(rf'^\s*(?:export\s+)?{k}=(?:"([^"]*)"|\'([^\']*)\'|([^\s#]+))', text, re.M)
                if m:
                    val = next((g for g in m.groups() if g is not None), "")
                    m_def = re.fullmatch(r'\$\{' + re.escape(k) + r':-([^}]*)\}', val)
                    if m_def:
                        val = m_def.group(1)
                    if val and "$" not in val:
                        cfg[k] = val
    for k in keys:
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    return cfg


def probe_node(target: str, cfg: dict) -> dict:
    args = [
        cfg["CONTAINER_NAME"],
        cfg["VISION_CONTAINER"],
        cfg["SPARK_ATTIC_SOCKET"],
        ",".join(sorted(RANK_LOCAL_ENV_EXACT)),
    ]
    t0 = time.time()
    try:
        if target == "local":
            r = subprocess.run([sys.executable, "-c", NODE_PROBE, *args], capture_output=True, text=True, timeout=15)
        else:
            remote_cmd = "python3 - " + " ".join(shlex.quote(a) for a in args)
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", target, remote_cmd],
                input=NODE_PROBE,
                capture_output=True,
                text=True,
                timeout=20,
            )
        t1 = time.time()
        if r.returncode != 0:
            return {"target": target, "ok": False, "error": (r.stderr or r.stdout).strip() or f"rc={r.returncode}"}
        data = json.loads(r.stdout)
        data["target"] = target
        data["ok"] = True
        data["rtt_s"] = round(t1 - t0, 4)
        data["clock_offset_s"] = round(data["ts"] - 0.5 * (t0 + t1), 4)
        return data
    except Exception as e:
        return {"target": target, "ok": False, "error": str(e)}


def check_health(cfg: dict) -> dict:
    host = cfg["HOST"]
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    url = f"http://{host}:{cfg['PORT']}/health"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            body = resp.read().decode("utf-8", "replace").strip()
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = body
            return {"reachable": True, "status": resp.status, "body": parsed}
    except Exception as e:
        return {"reachable": False, "error": str(e)}


def evaluate_fleet(results: list[dict], min_avail_gib: float = 2.0, max_skew_s: float = 1.0) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    warnings: list[str] = []

    for r in results:
        if not r.get("ok"):
            issues.append(f"Node {r['target']} unreachable: {r.get('error')}")

    ok_nodes = [r for r in results if r.get("ok")]
    if not ok_nodes:
        return issues, warnings

    psizes = {r["page_size"] for r in ok_nodes}
    if len(psizes) > 1:
        issues.append(f"Mixed page sizes across fleet: {sorted(psizes)}")

    kernels = {r["kernel"] for r in ok_nodes}
    if len(kernels) > 1:
        warnings.append(f"Mixed kernel releases across fleet: {sorted(kernels)}")

    running = [r for r in ok_nodes if r.get("engine", {}).get("running")]
    if 0 < len(running) < len(ok_nodes):
        issues.append(f"Engine container running on only {len(running)}/{len(ok_nodes)} nodes")
    elif len(running) == 0:
        warnings.append("Engine container is not currently running on any node")
    else:
        tf_hashes = {r["engine"].get("tf_hash") or r["engine"].get("image_id") for r in running}
        if len(tf_hashes) > 1:
            issues.append(f"Mismatched engine image across ranks: {sorted(tf_hashes)}")
        env_hashes = {r["engine"].get("num_env_sha256") for r in running}
        if len(env_hashes) > 1:
            # Show which keys actually differ
            e0 = running[0]["engine"].get("num_env", {})
            diffs = []
            for other in running[1:]:
                e1 = other["engine"].get("num_env", {})
                for k in sorted(set(e0) | set(e1)):
                    if e0.get(k) != e1.get(k):
                        diffs.append(f"{k}({e0.get(k)!r}!={e1.get(k)!r})")
            issues.append("Mismatched TF_DSV41_*/TF_TP_* env across ranks: " + ", ".join(diffs[:6]))

    for r in ok_nodes:
        avail_gib = r.get("memory", {}).get("MemAvailable", 0) / (1024 ** 3)
        if avail_gib < min_avail_gib:
            issues.append(f"{r['host']}: low MemAvailable {avail_gib:.2f} GiB (< {min_avail_gib} GiB)")

    offs = [r.get("clock_offset_s", 0.0) for r in ok_nodes]
    skew = max(offs) - min(offs)
    if skew > max_skew_s:
        warnings.append(f"Clock skew {skew:.3f}s exceeds {max_skew_s}s")

    for r in ok_nodes:
        gpu = r.get("gpu", {})
        if gpu.get("hw_thermal_throttle") == "Active" or gpu.get("sw_thermal_throttle") == "Active":
            warnings.append(f"{r['host']}: GPU thermal throttling active ({gpu.get('temp_c')}C)")

    active_mtus = set()
    net_mtus = set()
    for r in ok_nodes:
        active = [n for n in r.get("roce", []) if "ACTIVE" in n.get("state", "")]
        if not active:
            issues.append(f"{r['host']}: no ACTIVE InfiniBand/RoCE port found")
        for n in active:
            if n.get("active_mtu") is not None:
                active_mtus.add(n["active_mtu"])
            if n.get("net_mtu") is not None:
                net_mtus.add(n["net_mtu"])
            if n.get("errors"):
                warnings.append(f"{r['host']} {n['dev']}:{n['port']} non-zero RDMA error counters: {n['errors']}")
    if len(active_mtus) > 1:
        warnings.append(f"Mismatched RDMA active_mtu across ACTIVE ports: {sorted(active_mtus)}")
    if len(net_mtus) > 1:
        warnings.append(f"Mismatched RoCE net_mtu across ACTIVE ports: {sorted(net_mtus)}")

    return issues, warnings


def main():
    ap = argparse.ArgumentParser(description="Read-only 2-Spark fleet health & consistency doctor")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--min-avail-gib", type=float, default=2.0, help="Minimum MemAvailable GiB (default 2.0)")
    ap.add_argument("--max-skew-s", type=float, default=1.0, help="Maximum clock skew across ranks in seconds")
    args = ap.parse_args()

    cfg = parse_config()
    nodes = ["local"] + ([cfg["WORKER"]] if cfg.get("WORKER") else [])
    with cf.ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        results = list(ex.map(lambda n: probe_node(n, cfg), nodes))

    issues, warnings = evaluate_fleet(results, min_avail_gib=args.min_avail_gib, max_skew_s=args.max_skew_s)
    health = check_health(cfg) if any(r.get("engine", {}).get("running") for r in results if r.get("ok")) else None

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "health": health,
        "nodes": results,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== 2x DGX SPARK FLEET DOCTOR ===")
        for r in results:
            if not r.get("ok"):
                print(f"  [FAIL] {r['target']}: {r.get('error')}")
                continue
            avail = r["memory"].get("MemAvailable", 0) / (1024 ** 3)
            tot = r["memory"].get("MemTotal", 0) / (1024 ** 3)
            eng = r["engine"]
            gpu = r.get("gpu", {})
            active_roce = sum(1 for n in r.get("roce", []) if "ACTIVE" in n.get("state", ""))
            tag = (eng.get("tf_hash") or eng.get("image_id", "-"))[:12]
            env_short = eng.get("num_env_sha256", "-")[:10]
            vis = "up" if r.get("vision", {}).get("running") else "off"
            attic = "yes" if r.get("attic_socket") else "no"
            print(
                f"  [OK]   {r['host']:8s} | mem={avail:5.1f}/{tot:5.1f} GiB | "
                f"page={r['page_size']//1024}K | gpu={gpu.get('temp_c','?')}C {gpu.get('gfx_mhz','?')}MHz | "
                f"roce={active_roce} up | attic={attic} | vis={vis} | img={tag} env={env_short}"
            )
        if health is not None:
            print(f"  /health: {health.get('body') if health.get('reachable') else 'UNREACHABLE (' + health.get('error', '') + ')'}")
        if warnings:
            print("WARNINGS:")
            for w in warnings:
                print(f"  - {w}")
        if issues:
            print("ISSUES:")
            for i in issues:
                print(f"  - {i}")
        else:
            print("STATUS: PASS (0 blocking issues)")

    sys.exit(0 if not issues else 1)


if __name__ == "__main__":
    main()
