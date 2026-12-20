#!/usr/bin/env bash
# Capture a self-contained hang/stall/crash diagnostic bundle across both DGX Sparks
# (head rank 0 + worker rank 1 + vision sidecar). Ported from pico-dgx-ds4/scripts/hang-capture.sh
# and adapted for the 2x DGX Spark TensorFold Docker stack.
#
# Usage: ./scripts/hang-capture.sh [OUT_DIR]
set -u
export LC_ALL=C

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
source ./scripts/config.sh
source ./scripts/nodes.sh

OUT="${1:-$LOG_DIR/hang-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT" || exit 1

echo "hang-capture: $OUT (container=$CONTAINER_NAME vision=$VISION_CONTAINER worker=${WORKER:-unset})"

capture_host() {
  local tag="$1"
  local target="$2" # "local" or worker ssh host
  local prefix="$OUT/$tag"

  run_cmd() {
    if [[ "$target" == "local" ]]; then
      bash -c "$1"
    else
      ssh -o BatchMode=yes -o ConnectTimeout=8 "$target" "$1"
    fi
  }

  {
    echo "== DATE =="; run_cmd 'date -u "+%Y-%m-%dT%H:%M:%SZ"'; echo
    echo "== GPU =="; run_cmd 'nvidia-smi --query-gpu=name,utilization.gpu,power.draw,memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader' 2>&1; echo
    echo "== MEMORY =="; run_cmd 'grep -E "^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapTotal|SwapFree):" /proc/meminfo' 2>&1; echo
    echo "== PSI MEMORY =="; run_cmd 'cat /proc/pressure/memory 2>/dev/null || echo unavailable'; echo
    echo "== CONTAINERS =="; run_cmd "docker ps -a --filter name=$(printf '%q' "$CONTAINER_NAME") --filter name=$(printf '%q' "$VISION_CONTAINER") --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'" 2>&1; echo
    echo "== DOCKER STATS =="; run_cmd "docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}} pids={{.PIDs}}' $(printf '%q' "$CONTAINER_NAME") $(printf '%q' "$VISION_CONTAINER") 2>/dev/null || true"; echo
    echo "== RDMA LINKS =="; run_cmd 'for d in /sys/class/infiniband/*/ports/*; do [ -d "$d" ] || continue; echo "$d state=$(cat "$d/state" 2>/dev/null) rate=$(cat "$d/rate" 2>/dev/null)"; done' 2>&1; echo
  } > "$prefix-summary.txt" 2>&1

  # Spinning threads inside the engine container (2s CPU tick delta).
  run_cmd "
export LC_ALL=C
p=\$(docker inspect -f '{{.State.Pid}}' $(printf '%q' "$CONTAINER_NAME") 2>/dev/null || true)
[ -n \"\$p\" ] && [ \"\$p\" -gt 0 ] 2>/dev/null || { echo 'container not running'; exit 0; }
snap() {
  for t in /proc/\"\$p\"/task/*; do
    line=\$(cat \"\$t/stat\" 2>/dev/null) || continue
    rest=\${line#*) }
    set -- \$rest
    echo \"\$(basename \"\$t\")\" \"\$(( \${12} + \${13} ))\" \"\${37}\" \"\$(cat \"\$t/comm\" 2>/dev/null)\"
  done
}
tmpa=\$(mktemp); tmpb=\$(mktemp)
trap 'rm -f \"\$tmpa\" \"\$tmpb\"' EXIT
snap > \"\$tmpa\"; sleep 2; snap > \"\$tmpb\"
join -j1 <(sort -k1,1 \"\$tmpa\" | awk '{print \$1, \$2}') <(sort -k1,1 \"\$tmpb\" | awk '{print \$1, \$2}') |
  awk '{d = \$3 - \$2; if (d > 0) print d, \$1}' | sort -rn | head -n 12 |
  while read -r d tid; do
    line=\$(cat \"/proc/\$p/task/\$tid/stat\" 2>/dev/null) || continue
    rest=\${line#*) }; set -- \$rest
    printf '%6d ticks in 2s  tid %-6s cpu %-3s %s\n' \"\$d\" \"\$tid\" \"\${37}\" \"\$(cat \"/proc/\$p/task/\$tid/comm\" 2>/dev/null)\"
  done
" > "$prefix-threads.txt" 2>&1

  # Optional gdb backtrace (best-effort; only runs if passwordless sudo + gdb exist).
  run_cmd "
p=\$(docker inspect -f '{{.State.Pid}}' $(printf '%q' "$CONTAINER_NAME") 2>/dev/null || true)
if [ -n \"\$p\" ] && [ \"\$p\" -gt 0 ] 2>/dev/null && command -v gdb >/dev/null 2>&1; then
  timeout 45 sudo -n gdb -p \"\$p\" -batch -ex 'set pagination off' -ex 'thread apply all bt 20' 2>&1 || true
else
  echo 'gdb skipped (container not running or gdb unavailable)'
fi
" > "$prefix-gdb.txt" 2>&1

  # Engine, vision, memguard, and kernel log tails.
  run_cmd "docker logs --tail 200 $(printf '%q' "$CONTAINER_NAME") 2>&1 || true" > "$prefix-engine.log" 2>&1
  run_cmd "docker logs --tail 100 $(printf '%q' "$VISION_CONTAINER") 2>&1 || true" > "$prefix-vision.log" 2>&1
  run_cmd "tail -n 100 $(printf '%q' "$LOG_DIR/memguard.log") 2>/dev/null || echo 'no memguard.log'" > "$prefix-memguard.log" 2>&1
  run_cmd "journalctl -k --no-pager -n 150 2>/dev/null | grep -iE 'NV_ERR_NO_MEMORY|Xid|CmpltTO|oom|Out of memory|mlx5|roce|rdma' | tail -n 60 || true" > "$prefix-kernel.log" 2>&1
}

capture_host "head-rank0" "local"
if [[ -n "${WORKER:-}" ]]; then
  capture_host "worker-rank1" "$WORKER"
fi

# Capture /health if reachable locally.
API_HOST="$HOST"
[[ "$API_HOST" == "0.0.0.0" || "$API_HOST" == "::" ]] && API_HOST="127.0.0.1"
curl -sS --max-time 3 "http://$API_HOST:$PORT/health" > "$OUT/health.json" 2>&1 || true

echo "-- head spinning threads:"
head -n 5 "$OUT/head-rank0-threads.txt" | sed 's/^/   /'
if [[ -f "$OUT/worker-rank1-threads.txt" ]]; then
  echo "-- worker spinning threads:"
  head -n 5 "$OUT/worker-rank1-threads.txt" | sed 's/^/   /'
fi
echo "-- done: attach $OUT to the report as-is"
