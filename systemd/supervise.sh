#!/usr/bin/env bash
# Supervised launcher for the 2x DGX Spark DeepSeek-V4.1 TensorFold pair.
# Invoked by systemd/dsv41-tensorfold.service from the recipe root directory.
#
# Adds two safeguards in front of `FOREGROUND=1 PREPARE=0 ./start.sh`:
#   1. After a cold boot, waits up to 10 minutes for Docker on both head and worker before
#      launching, instead of burning systemd's StartLimitBurst on transient boot races.
#   2. If rank 0 is already running (e.g. started manually with ./start.sh), adopts it via
#      `docker wait` instead of exiting 0 and causing systemd to run ExecStop (./stop.sh)
#      against the live pair.
#
# Exit code mirrors rank 0:
#   - 0 on graceful stop (./stop.sh / docker stop) -> systemd leaves the unit stopped.
#   - Non-zero (e.g. 137 memguard kill, 75 broken RoCE pair) -> Restart=on-failure recovers both ranks.
set -euo pipefail

RECIPE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$RECIPE"

# Load CONTAINER_NAME, WORKER, and resilient container helpers from the recipe.
# shellcheck source=../scripts/config.sh
source "$RECIPE/scripts/config.sh"
# shellcheck source=../scripts/nodes.sh
source "$RECIPE/scripts/nodes.sh"
[[ -n "${WORKER:-}" ]] || { echo "supervise: WORKER is not set in scripts/local.sh" >&2; exit 1; }

running_here() {
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == "true" ]]
}

for _ in $(seq 120); do
  if docker info >/dev/null 2>&1; then
    running_here && break
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER" docker info >/dev/null 2>&1 && break
  fi
  sleep 5
done

if running_here; then
  echo "supervise: adopting running pair $CONTAINER_NAME (rank 0)"
  code_file=""
  wait_pid=""
  _sup_cleanup() {
    trap '' INT TERM
    [[ -n "$wait_pid" ]] && { kill "$wait_pid" 2>/dev/null || true; wait "$wait_pid" 2>/dev/null || true; }
    [[ -z "$code_file" ]] || rm -f -- "$code_file"
    exit 130
  }
  trap _sup_cleanup INT TERM
  while :; do
    if [[ -z "$code_file" ]]; then
      code_file=$(mktemp "${TMPDIR:-/tmp}/dsv41-adopt.XXXXXX") || code_file=""
    fi
    if [[ -z "$code_file" ]] || ! : > "$code_file" 2>/dev/null; then
      warn "supervise: could not prepare adopted exit-code file; retrying"
      sleep 2 & wait_pid=$!; wait "$wait_pid" 2>/dev/null || true; wait_pid=""
      continue
    fi
    container_wait_code "$CONTAINER_NAME" > "$code_file" &
    wait_pid=$!
    wait_rc=0; wait "$wait_pid" 2>/dev/null || wait_rc=$?
    wait_pid=""
    if (( wait_rc == 0 )) && [[ -s "$code_file" ]]; then
      read -r code < "$code_file" || code=""
      if [[ "$code" =~ ^[0-9]+$ ]]; then
        rm -f -- "$code_file"
        echo "supervise: rank 0 exited with code $code"
        exit "$code"
      fi
    fi
    sleep 2 & wait_pid=$!; wait "$wait_pid" 2>/dev/null || true; wait_pid=""
  done
fi

exec env FOREGROUND=1 PREPARE=0 ./start.sh
