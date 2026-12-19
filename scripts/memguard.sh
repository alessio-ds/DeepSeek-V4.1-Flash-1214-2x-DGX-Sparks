#!/usr/bin/env bash
# Memory watchdog for a DGX Spark running a rank: a Spark's GPU shares its 121 GiB with the host, so a rank that takes
# all of it does not get a clean CUDA out-of-memory error, the whole machine stops answering (and has to be power-cycled).
# This kills the rank's container (docker kill, no grace period) before the machine gets there, on either of two levels:
#   - MemAvailable under the HARD floor (default 1 GiB) in two samples in a row (0.25 s apart): at once;
#   - MemAvailable under the (soft) floor for HOLD seconds without once coming back over it (default 4 s): a long prompt's workspace
#     takes a few GiB for a moment and gives them back, which is not a rank in trouble. A dip that recovers is logged, not killed.
# Self-contained: start.sh copies it to the worker.
#
# Usage: memguard.sh start <container> <floor GiB> <log file> <pid file> [hold seconds [hard floor GiB]]
#                                                       (replaces a guard already running for the pid file)
#        memguard.sh stop <pid file>
# The engine has its own runtime floors (FLOOR_HARD_GIB / GRAPH_FLOOR_GIB / PF_WS_FLOOR_GIB), so a healthy rank stays
# above MEMGUARD_GIB; this watchdog is the last-resort safeguard against unified-memory lockups.
set -u

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
avail_kb() { local k v; while read -r k v _; do [[ $k == MemAvailable: ]] && { echo "$v"; return; }; done <"${MEMGUARD_MEMINFO:-/proc/meminfo}"; }

stop_guard() {
  local pidfile=$1 pid
  [[ -f "$pidfile" ]] || return 0
  pid=$(cat "$pidfile" 2>/dev/null)
  if [[ "$pid" =~ ^[0-9]+$ ]] && grep -q memguard "/proc/$pid/cmdline" 2>/dev/null; then
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 50); do [[ -d /proc/$pid ]] || break; sleep 0.1; done   # its exit handler runs first
  fi
  rm -f "$pidfile"
}
# a sleep a signal ends at once (a plain sleep holds the guard's exit handler back until it is over)
nap() { sleep "$1" & wait $!; }

meminfo_summary() {
  awk '
    /^(MemTotal|MemFree|MemAvailable|Buffers|Cached|Mapped|Dirty|Writeback|AnonPages|Shmem|Slab|SReclaimable|SUnreclaim|Unevictable|Mlocked|SwapFree):/ {
      k = $1; sub(/:$/, "", k)
      printf "%s%s=%dMiB", (n++ ? " " : ""), k, int($2 / 1024)
    }
    END { if (n) printf "\n" }
  ' "${MEMGUARD_MEMINFO:-/proc/meminfo}" 2>/dev/null
}

run_guard() {
  # EPOCHREALTIME uses the locale's decimal separator. Strip a literal dot
  # below and parse the fractional GiB and second settings in the same locale.
  export LC_ALL=C
  local c=$1 floor_kb hard_kb log=$3 pidfile=$4 hold_us a snap="" memsnap="" host now since=0 low_min=0 hard_low=0 floor_gib=$2 hold=${5:-4} hard_gib=${6:-1} trigger elapsed_ms kill_rc fail_streak=0
  floor_kb=$(awk -v g="$floor_gib" 'BEGIN {printf "%d", g * 1048576}')
  hard_kb=$(awk -v g="$hard_gib" 'BEGIN {printf "%d", g * 1048576}')
  hold_us=$(awk -v h="$hold" 'BEGIN {printf "%d", h * 1000000}')
  snap=$(mktemp "${TMPDIR:-/tmp}/memguard-snap.XXXXXX") || snap=""
  memsnap=$(mktemp "${TMPDIR:-/tmp}/memguard-mem.XXXXXX") || memsnap=""
  host=$(hostname 2>/dev/null || echo unknown)
  mkdir -p "$(dirname "$log")" "$(dirname "$pidfile")"
  echo $$ > "$pidfile"
  _mg_cleanup() {
    [[ "$(cat "$pidfile" 2>/dev/null)" == "$$" ]] && rm -f -- "$pidfile"
    [[ -z "$snap" ]] || rm -f -- "$snap"
    [[ -z "$memsnap" ]] || rm -f -- "$memsnap"
  }
  trap '_mg_cleanup' EXIT
  trap 'exit 0' TERM INT
  echo "$(stamp) memguard: watching $c on $host, floor $floor_gib GiB for $hold s, hard floor $hard_gib GiB (MemAvailable $(( $(avail_kb) / 1048576 )) GiB now)" >> "$log"
  while nap 0.25; do
    a=$(avail_kb)
    now=${EPOCHREALTIME/./}
    if (( a >= floor_kb )); then
      if (( since )); then
        echo "$(stamp) memguard: MemAvailable was under the $floor_gib GiB floor for $(( (now - since) / 1000 )) ms (lowest $(( low_min / 1024 )) MiB) and recovered: no kill" >> "$log"
      fi
      since=0; hard_low=0; fail_streak=0; continue
    fi
    if (( ! since )); then since=$now; low_min=$a; fi
    (( a < low_min )) && low_min=$a
    if (( a < hard_kb )); then (( ++hard_low )); else hard_low=0; fi
    # the hard floor needs two samples (a single read can be a glitch), the soft floor needs HOLD seconds under it throughout
    if (( hard_low < 2 && now - since < hold_us )); then continue; fi
    if (( hard_low >= 2 )); then trigger=hard; else trigger=sustained; fi
    elapsed_ms=$(( (now - since) / 1000 ))
    # Kill first, log afterwards: on a machine that is already thrashing every command ahead of the kill costs time. The
    # process and meminfo snapshots run beside it (they capture pre-reclaim state); docker kill fails when the container is not running.
    ps -eo rss,pid,comm --sort=-rss 2>/dev/null | head -6 > "${snap:-/dev/null}" &
    meminfo_summary > "${memsnap:-/dev/null}" &
    kill_rc=0
    timeout 20 docker kill "$c" >/dev/null 2>&1 || kill_rc=$?
    wait
    if (( kill_rc == 0 )); then
      since=0; hard_low=0; fail_streak=0
      {
        echo "$(stamp) memguard: trigger=$trigger host=$host container=$c sample=$(( a / 1024 ))MiB lowest=$(( low_min / 1024 ))MiB elapsed=${elapsed_ms}ms floor=${floor_gib}GiB/${hold}s hard=${hard_gib}GiB: killed container $c"
        [[ -n "$memsnap" && -s "$memsnap" ]] && sed 's/^/    meminfo: /' "$memsnap"
        [[ -n "$snap" && -s "$snap" ]] && sed 's/^/    /' "$snap"
      } >> "$log"
      nap 5
    else
      # Do NOT sleep 5s or reset pressure counters on a failed kill: retry immediately on the next sample while rate-limiting log lines.
      (( ++fail_streak ))
      if (( fail_streak == 1 || fail_streak % 20 == 0 )); then
        {
          echo "$(stamp) memguard: trigger=$trigger host=$host container=$c sample=$(( a / 1024 ))MiB lowest=$(( low_min / 1024 ))MiB elapsed=${elapsed_ms}ms floor=${floor_gib}GiB/${hold}s hard=${hard_gib}GiB: docker kill exited $kill_rc (attempt $fail_streak)"
          [[ -n "$memsnap" && -s "$memsnap" ]] && sed 's/^/    meminfo: /' "$memsnap"
        } >> "$log"
      fi
    fi
  done
}

case "${1:-}" in
  start)
    shift
    (( $# >= 4 && $# <= 6 )) || { echo "usage: memguard.sh start <container> <floor GiB> <log file> <pid file> [hold seconds [hard floor GiB]]" >&2; exit 2; }
    [[ "$2" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "memguard: floor is a number of GiB (2 or 2.5), not $2" >&2; exit 2; }
    [[ -z "${5:-}" || "$5" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "memguard: hold is a number of seconds, not $5" >&2; exit 2; }
    [[ -z "${6:-}" || "$6" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "memguard: the hard floor is a number of GiB, not $6" >&2; exit 2; }
    stop_guard "$4"
    # detach: its own session, no terminal, so it outlives the ssh or shell that started it. Close fd 8, start.sh's lock
    # (flock on STATE_DIR/start.lock): a guard that kept it would hold the lock for as long as it runs.
    setsid nohup "$0" run "$@" >/dev/null 2>&1 < /dev/null 8>&- 9>&- &
    for _ in 1 2 3 4 5 6 7 8 9 10; do [[ -f "$4" ]] && exit 0; sleep 0.2; done
    echo "memguard: did not start" >&2; exit 1 ;;
  run) shift; run_guard "$@" ;;
  stop) stop_guard "${2:?usage: memguard.sh stop <pid file>}" ;;
  *) echo "usage: memguard.sh start|stop ..." >&2; exit 2 ;;
esac
