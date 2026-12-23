#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) on two DGX Sparks with upstream TensorFold (ashhart/TensorFold):
#   - Rank 0 (this Spark): tensorfold-dsv41 serve /model ... (OpenAI/Anthropic API on PORT)
#   - Rank 1 (WORKER):     tf-dsv41 follow /model /assets
# Usage: ./start.sh [restart|vision] [extra tensorfold-dsv41 serve args]
#   ./start.sh vision         # restart just the configured sidecar while rank 0 is running
#   DRY_RUN=1 ./start.sh       # print both docker commands without starting anything
#   FOREGROUND=1 ./start.sh    # stay attached to rank 0 logs (for systemd)
#   PREPARE=0 ./start.sh       # skip automatic scripts/prepare.sh check
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/nodes.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"
MODE=start
case "${1:-}" in
  restart|vision) MODE=$1; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
[[ "$VISION" =~ ^[01]$ ]] || die "VISION must be 0 or 1"
[[ "$SESSION_DISK" =~ ^[01]$ ]] || die "SESSION_DISK must be 0 or 1, not $SESSION_DISK"
[[ "$ENGINE_MALLOC_TUNING" =~ ^[01]$ ]] || die "ENGINE_MALLOC_TUNING must be 0 or 1"
[[ "$ENGINE_NCCL_TRIM" =~ ^[01]$ ]] || die "ENGINE_NCCL_TRIM must be 0 or 1"
[[ "$VISION_CONTAINER" != "$CONTAINER_NAME" ]] || die "VISION_CONTAINER must differ from CONTAINER_NAME"

running_here()   { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }

vision_args=()
vision_apply_placement_defaults() {
  if (( ! ${_VISION_IDLE_UNLOAD_EXPLICIT:-0} )); then
    VISION_IDLE_UNLOAD_S=$([[ "$VISION_ON_WORKER" == 1 ]] && echo 60 || echo 0)
  fi
  vision_args=(-e "VISION_PRELOAD=$(( VISION_IDLE_UNLOAD_S > 0 ? 0 : 1 ))")
  [[ "$VISION_WARMUP" != 1 ]] || vision_args+=(-e VISION_WARMUP=1)
  if [[ "$VISION_WARMUP" == 1 && "$VISION_IDLE_UNLOAD_S" -gt 0 ]]; then
    warn "VISION_WARMUP=1 has no effect while VISION_IDLE_UNLOAD_S>0; set VISION_IDLE_UNLOAD_S=0 to keep the warm-up"
  fi
  [[ "$VISION_MALLOC_TUNING" != 1 ]] || vision_args+=(-e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=131072 -e MALLOC_TRIM_THRESHOLD_=131072)
}

vision_resolve_endpoints() {
  local host part
  vision_apply_placement_defaults
  if [[ "$VISION_ON_WORKER" == 1 ]]; then
    if [[ -n "$VISION_ADDR" ]]; then
      VISION_BIND="${VISION_HOST:-${VISION_ADDR%:*}}"
    else
      VISION_BIND="${VISION_HOST:-${LINK_WORKER_ADDR[1]:-$FABRIC_PEER}}"
      [[ -n "$VISION_BIND" ]] || die "VISION_ON_WORKER=1 requires FABRIC_PEER or a detected CX7 worker IP (or set VISION_ADDR)"
      VISION_ADDR="$VISION_BIND:$VISION_PORT"
    fi
  else
    VISION_BIND="${VISION_HOST:-127.0.0.1}"
    if [[ -z "$VISION_ADDR" ]]; then
      if [[ "$VISION_BIND" == 0.0.0.0 ]]; then
        VISION_ADDR="127.0.0.1:$VISION_PORT"
      else
        VISION_ADDR="$VISION_BIND:$VISION_PORT"
      fi
    fi
  fi
  [[ "${VISION_ADDR##*:}" == "$VISION_PORT" ]] || die "VISION_ADDR must use VISION_PORT"
  local dial_host="${VISION_ADDR%:*}"
  [[ "$dial_host" != 0.0.0.0 ]] || die "VISION_ADDR cannot use wildcard address 0.0.0.0"
  for host in "$VISION_BIND" "$dial_host"; do
    if [[ "$host" == localhost ]]; then
      [[ "$VISION_ON_WORKER" == 0 ]] || die "VISION_ON_WORKER=1 cannot use loopback address $host"
      continue
    fi
    [[ "$host" =~ ^(0|[1-9][0-9]{0,2})(\.(0|[1-9][0-9]{0,2})){3}$ ]] || die "vision requires a valid IPv4 address (no leading zeros): $host"
    for part in ${host//./ }; do (( 10#$part <= 255 )) || die "invalid vision IPv4 address: $host"; done
    if [[ "$VISION_ON_WORKER" == 1 && "$host" == 127.* ]]; then
      die "VISION_ON_WORKER=1 cannot use loopback address $host"
    fi
  done
  if [[ "$VISION_BIND" != 0.0.0.0 && "$VISION_BIND" != "$dial_host" ]]; then
    if ! [[ "$VISION_ON_WORKER" == 0 && ( "$VISION_BIND" == 127.0.0.1 || "$VISION_BIND" == localhost ) && ( "$dial_host" == 127.0.0.1 || "$dial_host" == localhost ) ]]; then
      die "VISION_HOST ($VISION_BIND) must match VISION_ADDR host ($dial_host) or be 0.0.0.0"
    fi
  fi
}

vision_resolve_auto() {
  [[ "$VISION" == 1 && "$VISION_ON_WORKER" == auto ]] || return 0
  local worker_ip="${LINK_WORKER_ADDR[1]:-$FABRIC_PEER}"
  if [[ -n "${WORKER_DOWN[1]:-}" || -z "$worker_ip" ]]; then
    VISION_ON_WORKER=0
    log "Vision placement (auto): head (worker $(worker_host 1) unreachable or no CX7 worker IP)"
    vision_resolve_endpoints
    return 0
  fi
  local here_gb="${HERE_GB:-}" worker_gb="${WORKER_GB:-}" delta
  [[ -n "$here_gb" ]] || here_gb=$(mem_available_gib 2>/dev/null || echo "")
  [[ -n "$worker_gb" ]] || worker_gb=$(worker 1 "$(declare -f mem_counting mem_available_gib); mem_available_gib" 2>/dev/null || echo "")
  if ! [[ "$here_gb" =~ ^[0-9]+([.][0-9]+)?$ && "$worker_gb" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    VISION_ON_WORKER=0
    log "Vision placement (auto): head (could not compare available memory: head=${here_gb:-?}, worker=${worker_gb:-?})"
    vision_resolve_endpoints
    return 0
  fi
  delta=$(awk -v h="$here_gb" -v w="$worker_gb" 'BEGIN {printf "%.1f", w - h}')
  if awk -v h="$here_gb" -v w="$worker_gb" -v m="$VISION_AUTO_MARGIN_GIB" 'BEGIN {exit !(w - h + 1e-6 >= m)}'; then
    VISION_ON_WORKER=1
    log "Vision placement (auto): worker $(worker_host 1) (${worker_gb} GiB avail vs ${here_gb} GiB here; delta +${delta} GiB >= ${VISION_AUTO_MARGIN_GIB} GiB margin)"
  else
    VISION_ON_WORKER=0
    log "Vision placement (auto): head (${here_gb} GiB avail here vs ${worker_gb} GiB on $(worker_host 1); delta ${delta} GiB < ${VISION_AUTO_MARGIN_GIB} GiB margin)"
  fi
  vision_resolve_endpoints
}

vision_preflight() {
  local v
  vision_args=()
  [[ "$VISION" == 1 ]] || return 0
  [[ "$VISION_ON_WORKER" =~ ^(0|1|auto)$ ]] || die "VISION_ON_WORKER must be 0, 1, or auto"
  [[ "$VISION_AUTO_MARGIN_GIB" =~ ^[0-9]+([.][0-9]+)?$ ]] || \
    die "VISION_AUTO_MARGIN_GIB must be a non-negative number, not $VISION_AUTO_MARGIN_GIB"
  if [[ "$VISION_ON_WORKER" == auto ]]; then
    [[ -z "$VISION_ADDR" ]] || die "VISION_ON_WORKER=auto cannot be combined with VISION_ADDR (set VISION_ON_WORKER=0 or 1)"
    [[ -z "${VISION_HOST:-}" ]] || die "VISION_ON_WORKER=auto cannot be combined with VISION_HOST (set VISION_ON_WORKER=0 or 1)"
  fi
  [[ "$VISION_WARMUP" =~ ^[01]$ ]] || die "VISION_WARMUP must be 0 or 1"
  [[ "$VISION_MALLOC_TUNING" =~ ^[01]$ ]] || die "VISION_MALLOC_TUNING must be 0 or 1"
  [[ "$VISION_ADAPTIVE_TOKENS" =~ ^[01]$ ]] || die "VISION_ADAPTIVE_TOKENS must be 0 or 1"
  [[ "$VISION_EMBED_CACHE_MIB" =~ ^(0|[1-9][0-9]{0,3})$ ]] && (( VISION_EMBED_CACHE_MIB <= 4096 )) || \
    die "VISION_EMBED_CACHE_MIB must be an integer from 0 to 4096, not $VISION_EMBED_CACHE_MIB"
  [[ "$VISION_IDLE_UNLOAD_S" =~ ^(0|[1-9][0-9]{0,5})$ ]] || \
    die "VISION_IDLE_UNLOAD_S must be an integer from 0 to 999999, not $VISION_IDLE_UNLOAD_S"
  [[ "$VISION_CONTAINER" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "invalid VISION_CONTAINER"
  for v in VISION_PORT VISION_WAIT VISION_MAX_IMAGES VISION_MAX_ROWS; do
    [[ "${!v}" =~ ^[1-9][0-9]{0,8}$ ]] || die "$v must be a positive integer"
  done
  (( VISION_PORT <= 65535 )) || die "VISION_PORT must be in 1..65535"
  (( VISION_MAX_IMAGES <= 100 )) || die "VISION_MAX_IMAGES must be in 1..100"
  (( VISION_MAX_ROWS >= 1024 && VISION_MAX_ROWS <= 110000 )) || die "VISION_MAX_ROWS must be in 1024..110000"
  [[ -r tools/vision/vision_encoder.py ]] || die "missing tools/vision/vision_encoder.py"
  [[ "$VISION_ON_WORKER" == auto ]] || vision_resolve_endpoints
}

# start.lock stays held throughout foreground serving. Serialize sidecar replacements separately.
vision_lock() {
  (( DRY )) && return 0
  mkdir -p "$STATE_DIR"
  exec 9>"$STATE_DIR/vision.lock"
  flock -n 9 || die "another vision launch is in progress"
}

vision_unlock() {
  (( DRY )) && return 0
  exec 9>&-
}

wait_vision() {
  local on_worker=$1 state="" running="" code="" vlogs="" where="" check_cmd="" _vline=""
  if [[ "$on_worker" == 1 ]]; then
    where=" on $(worker_host 1)"
    check_cmd="ssh $(worker_host 1) docker logs $VISION_CONTAINER"
  else
    check_cmd="docker logs $VISION_CONTAINER"
  fi
  for _ in $(seq 1 "$VISION_WAIT"); do
    vision_ready "$VISION_ADDR" && return 0
    if [[ "$on_worker" == 1 ]]; then
      state=$(worker 1 "docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' $(printf '%q' "$VISION_CONTAINER") 2>/dev/null" || true)
    else
      state=$(docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' "$VISION_CONTAINER" 2>/dev/null || true)
    fi
    if [[ "$state" == false\ * ]]; then
      read -r running code <<< "$state" || true
      break
    fi
    sleep 1
  done
  if [[ "$running" != false ]]; then
    vision_ready "$VISION_ADDR" && return 0
  fi
  if [[ "$on_worker" == 1 ]]; then
    vlogs=$(worker 1 "docker logs --tail 20 $(printf '%q' "$VISION_CONTAINER") 2>&1" || true)
  else
    vlogs=$(docker logs --tail 20 "$VISION_CONTAINER" 2>&1 || true)
  fi
  if [[ -n "$vlogs" ]]; then
    warn "last lines of $VISION_CONTAINER$where:"
    while IFS= read -r _vline; do printf '  %s\n' "$_vline" >&2; done <<< "$vlogs"
  fi
  if [[ "$vlogs" == *"No CUDA GPUs are available"* || "$vlogs" == *"CUDA driver version is insufficient"* ]]; then
    warn "CUDA is not reachable inside Docker$where; check host nvidia-smi and test: docker run --rm --gpus all $IMAGE nvidia-smi (if the host driver was updated, reboot or refresh nvidia-ctk and restart docker)"
  fi
  if [[ "$running" == false ]]; then
    die "vision sidecar $VISION_CONTAINER$where exited early (code ${code:-?}) before listening at $VISION_ADDR (check: $check_cmd)"
  fi
  if [[ "$on_worker" == 1 ]]; then
    die "vision sidecar failed health check from rank 0 at $VISION_ADDR on $(worker_host 1) (check: $check_cmd)"
  fi
  die "vision sidecar failed health check at $VISION_ADDR (check: $check_cmd)"
}

start_vision() {
  [[ "${VISION:-1}" == 1 ]] || return 0
  if [[ "$VISION_MALLOC_TUNING" == 1 ]]; then
    log "Vision sidecar glibc settings: MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072"
  fi
  if [[ "${VISION_ON_WORKER:-0}" == 1 ]]; then
    if (( DRY )); then
      log "[dry-run] vision sidecar $VISION_CONTAINER on $(worker_host 1) ($VISION_BIND:$VISION_PORT, max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS, preload=$(( VISION_IDLE_UNLOAD_S > 0 ? 0 : 1 )), warmup=$VISION_WARMUP, cache_mib=$VISION_EMBED_CACHE_MIB, idle_unload_s=$VISION_IDLE_UNLOAD_S, adaptive_tokens=$VISION_ADAPTIVE_TOKENS)"
    else
      # Stage files on the worker BEFORE stopping any live sidecar so transfer failures keep it up.
      worker 1 'test -n "$HOME" && rm -rf "$HOME/.cache/dsv41-tensorfold/vision.staging" && mkdir -p "$HOME/.cache/dsv41-tensorfold/vision.staging"' \
        || die "could not prepare vision staging dir on $(worker_host 1)"
      tar -C "$PWD/tools/vision" -cf - . | worker 1 'test -n "$HOME" && tar -C "$HOME/.cache/dsv41-tensorfold/vision.staging" -xf -' \
        || die "could not copy vision files to $(worker_host 1)"
      worker 1 'test -n "$HOME" && rm -rf "$HOME/.cache/dsv41-tensorfold/vision" && mv "$HOME/.cache/dsv41-tensorfold/vision.staging" "$HOME/.cache/dsv41-tensorfold/vision"' \
        || die "could not activate staged vision files on $(worker_host 1)"
      [[ "$MODE" == vision ]] || docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      worker 1 "docker rm -f $(printf '%q' "$VISION_CONTAINER") >/dev/null 2>&1; true"
      log "Vision sidecar: $VISION_CONTAINER on $(worker_host 1) ($VISION_BIND:$VISION_PORT, up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows, preload=$(( VISION_IDLE_UNLOAD_S > 0 ? 0 : 1 )), warmup=$VISION_WARMUP, cache_mib=$VISION_EMBED_CACHE_MIB, idle_unload_s=$VISION_IDLE_UNLOAD_S, adaptive_tokens=$VISION_ADAPTIVE_TOKENS)"
      local wcmd
      wcmd='test -n "$HOME" && '
      wcmd+="docker run -d --name $(printf '%q' "$VISION_CONTAINER") --init --gpus all --network host --memory=6g"
      local a
      for a in "${vision_args[@]}"; do wcmd+=" $(printf '%q' "$a")"; done
      wcmd+=" -v $(printf '%q' "$WORKER_MODEL_DIR"):/model:ro -v \"\$HOME/.cache/dsv41-tensorfold/vision:/vision:ro\""
      wcmd+=" --entrypoint python3 $(printf '%q' "$IMAGE") /vision/vision_encoder.py"
      wcmd+=" --model /model --host $(printf '%q' "$VISION_BIND") --port $(printf '%q' "$VISION_PORT")"
      wcmd+=" --max-images $(printf '%q' "$VISION_MAX_IMAGES") --max-rows $(printf '%q' "$VISION_MAX_ROWS")"
      wcmd+=" --idle-unload-s $(printf '%q' "$VISION_IDLE_UNLOAD_S") --cache-mib $(printf '%q' "$VISION_EMBED_CACHE_MIB")"
      [[ "$VISION_ADAPTIVE_TOKENS" != 1 ]] || wcmd+=" --adaptive-tokens"
      wcmd+=" >/dev/null"
      worker 1 "$wcmd" || die "could not start vision sidecar on $(worker_host 1)"
      wait_vision 1
    fi
  else
    if (( DRY )); then
      log "[dry-run] vision sidecar $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS, preload=$(( VISION_IDLE_UNLOAD_S > 0 ? 0 : 1 )), warmup=$VISION_WARMUP, cache_mib=$VISION_EMBED_CACHE_MIB, idle_unload_s=$VISION_IDLE_UNLOAD_S, adaptive_tokens=$VISION_ADAPTIVE_TOKENS)"
    else
      docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      [[ "$MODE" == vision ]] || worker 1 "docker rm -f $(printf '%q' "$VISION_CONTAINER") >/dev/null 2>&1; true" 2>/dev/null || true
      log "Vision sidecar: $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows, preload=$(( VISION_IDLE_UNLOAD_S > 0 ? 0 : 1 )), warmup=$VISION_WARMUP, cache_mib=$VISION_EMBED_CACHE_MIB, idle_unload_s=$VISION_IDLE_UNLOAD_S, adaptive_tokens=$VISION_ADAPTIVE_TOKENS)"
      local vcmd=(--model /model --host "$VISION_BIND" --port "$VISION_PORT"
                  --max-images "$VISION_MAX_IMAGES" --max-rows "$VISION_MAX_ROWS"
                  --idle-unload-s "$VISION_IDLE_UNLOAD_S" --cache-mib "$VISION_EMBED_CACHE_MIB")
      [[ "$VISION_ADAPTIVE_TOKENS" != 1 ]] || vcmd+=(--adaptive-tokens)
      docker run -d --name "$VISION_CONTAINER" --init --gpus all --network host --memory=6g \
        "${vision_args[@]}" \
        -v "$MODEL_DIR:/model:ro" \
        -v "$PWD/tools/vision:/vision:ro" \
        --entrypoint python3 \
        "$IMAGE" /vision/vision_encoder.py "${vcmd[@]}" >/dev/null
      wait_vision 0
    fi
  fi
}

if [[ "$MODE" == vision ]]; then
  (( $# == 0 )) || die "usage: ./start.sh vision"
  [[ "$VISION" == 1 ]] || die "vision is disabled (VISION=0)"
  if [[ "$VISION_ON_WORKER" == auto ]]; then
    vision_preflight
    if (( ! DRY )); then
      running_here || die "rank 0 must be running before restarting vision"
      r0_env=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_NAME")
      dial=$(printf '%s\n' "$r0_env" | sed -n 's/^TF_DSV41_VISION_ADDR=//p')
      [[ -n "$dial" ]] || die "rank 0 has a different vision endpoint or vision is off. Run ./start.sh restart"
      if [[ "${dial%:*}" == localhost || "${dial%:*}" == 127.* ]]; then
        VISION_ON_WORKER=0
      else
        VISION_ON_WORKER=1
        check_workers
        need_worker 1
        detect_links
      fi
      vision_resolve_endpoints
    else
      check_workers
      need_worker 1
      detect_links
      vision_resolve_auto
    fi
  else
    if [[ "$VISION_ON_WORKER" == 1 ]]; then
      check_workers
      need_worker 1
      [[ -n "$VISION_ADDR" ]] || detect_links
    fi
    vision_preflight
  fi
  vision_lock
  if (( ! DRY )); then
    running_here || die "rank 0 must be running before restarting vision"
    r0_env=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_NAME")
    dial=$(printf '%s\n' "$r0_env" | sed -n 's/^TF_DSV41_VISION_ADDR=//p')
    [[ "$dial" == "$VISION_ADDR" ]] || die "rank 0 has a different vision endpoint or vision is off. Run ./start.sh restart"
    r0_imgs=$(printf '%s\n' "$r0_env" | sed -n 's/^TF_DSV41_VISION_MAX_IMAGES=//p')
    r0_rows=$(printf '%s\n' "$r0_env" | sed -n 's/^TF_DSV41_VISION_MAX_ROWS=//p')
    [[ -z "$r0_imgs" || "$r0_imgs" == "$VISION_MAX_IMAGES" ]] || die "rank 0 has VISION_MAX_IMAGES=$r0_imgs (requested $VISION_MAX_IMAGES). Run ./start.sh restart"
    [[ -z "$r0_rows" || "$r0_rows" == "$VISION_MAX_ROWS" ]] || die "rank 0 has VISION_MAX_ROWS=$r0_rows (requested $VISION_MAX_ROWS). Run ./start.sh restart"
    if [[ "$VISION_ON_WORKER" == 1 ]]; then
      worker 1 "docker image inspect $(printf '%q' "$IMAGE") >/dev/null" || die "image $IMAGE missing on worker"
    else
      docker image inspect "$IMAGE" >/dev/null || die "image $IMAGE missing"
    fi
  fi
  start_vision
  vision_unlock
  exit 0
fi
check_prefill_rows
for v in CONTEXT POOL_TOKENS PARALLEL MAX_TOKENS; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, not ${!v}"
done
# Check decimal length first. Bash arithmetic wraps values larger than a machine integer.
(( ${#CONTEXT} <= 7 && CONTEXT <= 1048576 )) || die "CONTEXT is at most 1048576, not $CONTEXT"
(( ${#PARALLEL} <= 2 && PARALLEL <= 16 )) || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ -z "$PREFILL_OLDEST_PCT" || "$PREFILL_OLDEST_PCT" =~ ^(0|[1-9][0-9]?|100)$ ]] || die "PREFILL_OLDEST_PCT must be a whole percentage from 0 to 100"
[[ -z "$PREFILL_SHARE" || "$PREFILL_SHARE" =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || die "PREFILL_SHARE must be a decimal above 0 and at most 1 (for example 0.65), not $PREFILL_SHARE"
[[ -z "$LOOKUP_MAX_ROWS" || "$LOOKUP_MAX_ROWS" =~ ^([2-9]|1[0-6])$ ]] || die "LOOKUP_MAX_ROWS must be an integer from 2 to 16, not $LOOKUP_MAX_ROWS"
check_runtime_memory_knobs
check_prepared_knobs
for v in THINKING_BUDGET_LOW THINKING_BUDGET_MEDIUM; do
  [[ "${!v}" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( ${!v} <= 4294967295 )) || die "$v must be an integer from 0 to 4294967295, not ${!v}"
done
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh|max)$ ]] || die "REASONING_EFFORT must be low, medium, high, xhigh or max"
[[ "$TOOL_GRAMMAR" =~ ^[01]$ ]] || die "TOOL_GRAMMAR must be 0 or 1, not $TOOL_GRAMMAR"
[[ -z "$TEMPERATURE" || "$TEMPERATURE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "TEMPERATURE must be a non-negative number, not $TEMPERATURE"
[[ -z "$TOP_P" || "$TOP_P" =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || die "TOP_P must be a decimal above 0 and at most 1, not $TOP_P"
[[ -z "$TOP_K" || "$TOP_K" =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "TOP_K must be a non-negative integer, not $TOP_K"
[[ -z "$MIN_P" || "$MIN_P" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || die "MIN_P must be a decimal from 0 to 1, not $MIN_P"
[[ "$SPARK_ATTIC" =~ ^(auto|0|1)$ ]] || die "SPARK_ATTIC must be auto, 0, or 1, not $SPARK_ATTIC"
[[ "$SPARK_ATTIC_MIB" == auto || ( "$SPARK_ATTIC_MIB" =~ ^[1-9][0-9]*$ && $(( SPARK_ATTIC_MIB % 2 )) -eq 0 ) ]] || \
  die "SPARK_ATTIC_MIB must be auto or a positive even integer (multiple of 2 MiB), not $SPARK_ATTIC_MIB"
[[ "$SPARK_ATTIC_MAX_MIB" =~ ^[1-9][0-9]*$ ]] || die "SPARK_ATTIC_MAX_MIB must be a positive integer, not $SPARK_ATTIC_MAX_MIB"
[[ "$IMAGES_MODE" != native || "$OWN_PREFILL" != 0 ]] || die "IMAGES_MODE=native requires OWN_PREFILL=1"
[[ -z "${ROCE_EXT_VERBS:-}" || "$ROCE_EXT_VERBS" =~ ^(0|1)$ ]] || die "ROCE_EXT_VERBS must be 0 or 1, not $ROCE_EXT_VERBS"
[[ -z "${ROCE_INLINE:-}" || "$ROCE_INLINE" =~ ^(0|[1-9][0-9]{0,4})$ ]] || die "ROCE_INLINE must be a non-negative integer, not $ROCE_INLINE"
[[ -z "${L2PF_SKIP_IX:-}" || "$L2PF_SKIP_IX" =~ ^(0|1)$ ]] || die "L2PF_SKIP_IX must be 0 or 1, not $L2PF_SKIP_IX"
nccl_extra_collect
check_workers
need_workers

# Rank 0 command
SERVE=(tensorfold-dsv41 serve /model --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
       --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ "$THINKING" != 0 ]] || SERVE+=(--no-thinking)
[[ "$DRAFTS" != 0 ]] || SERVE+=(--no-drafts)
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
[[ "${THINKING_BUDGET_LOW:-0}" == 0 ]] || SERVE+=(--thinking-budget-low "$THINKING_BUDGET_LOW")
[[ "${THINKING_BUDGET_MEDIUM:-0}" == 0 ]] || SERVE+=(--thinking-budget-medium "$THINKING_BUDGET_MEDIUM")
[[ "$LOOP_GUARD" != 1 ]] || SERVE+=(--loop-guard)
[[ -z "$TEMPERATURE" ]] || SERVE+=(--temperature "$TEMPERATURE")
[[ -z "$TOP_P" ]] || SERVE+=(--top-p "$TOP_P")
[[ -z "$TOP_K" ]] || SERVE+=(--top-k "$TOP_K")
[[ -z "$MIN_P" ]] || SERVE+=(--min-p "$MIN_P")
[[ "$API_KEY" != 1 ]] || SERVE+=(--api-key-file "$API_KEY_IN_CONTAINER")
SERVE+=("$@")

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  TensorFold (ashhart/TensorFold @ %s) · %s%s\n' "$M" "${TF_REF:0:8}" "$SERVED_NAME" "$R"
printf '%s  %s · 2 x DGX Spark · %s slots · %s ctx / %s pool · EXL3 mul1 · port %s%s\n\n' \
  "$D" "$MODEL_NAME" "$PARALLEL" "$CONTEXT" "$POOL_TOKENS" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PREPARED_DIR" "$RUNTIME_CACHE_DIR" "$RUNTIME_CACHE_DIR/file-digests"
[[ "$SESSION_DISK" != 1 ]] || mkdir -p "$SESSIONS_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing docker commands; nothing is stopped, started or prepared"

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"
running_worker() { [[ "$(worker "$1" docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
exists_here()    { docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }
exists_worker()  { worker "$1" docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }

if (( ! DRY )) && [[ "$MODE" == start ]] && running_here && running_worker 1; then
  state=$(prepared_state) || die "cannot compute prepared_state"
  [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || \
    die "requested configuration differs from running server; run ./start.sh restart"
  log "$CONTAINER_NAME is already running on both Sparks (port $PORT). Use ./start.sh restart or ./stop.sh."
  exit 0
fi

# Both preparation and an ordinary restart can stop the running ranks.
detect_links
vision_preflight
vision_lock

# ---------------------------------------------------------------- 1. setup
step 1 "Setup: image, mul1 weights, packed Engram shards, and Triton AOT assets"
need_prepare=0
case "${PREPARE:-auto}" in
  1) need_prepare=1 ;;
  0) ;;
  *) state=$(prepared_state) || die "cannot compute prepared_state"
     [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || need_prepare=1 ;;
esac
if (( need_prepare )); then
  if (( DRY )); then
    log "DRY_RUN: scripts/prepare.sh would run now"
  else
    if running_here || running_worker 1; then
      log "Stopping running server before preparation"
      ./stop.sh
    fi
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE, $MODEL_NAME, packed Engram shards, and assets"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || (( DRY )) || die "image $IMAGE missing"

# ---------------------------------------------------------------- 2. checks
step 2 "Checks: link, previous server, port, memory"
log "Link: rendezvous $MASTER_ADDR:$MASTER_PORT"
for r in 0 1; do
  log "  rank $r ($( (( r == 0 )) && echo this node || worker_host "$r")): RoCE ${NODE_HCAS[r]} (GID ${NODE_GID[r]})"
done
log "Memory guardrails: pool=$POOL_TOKENS tokens (context=$CONTEXT, parallel=$PARALLEL), floors hard=${FLOOR_HARD_GIB} / ws=${PF_WS_FLOOR_GIB} / graph=${GRAPH_FLOOR_GIB} GiB, caches graphs_max=${GRAPHS_MAX} programs_max=${PROGRAMS_MAX}${DRAFT_GRAPHS_MAX:+ draft_graphs_max=$DRAFT_GRAPHS_MAX}, memguard=${MEMGUARD_GIB} GiB"
if (( _POOL_TOKENS_DEFAULTED && CONTEXT < 1048576 )); then
  _suggested_pool=$(( ((CONTEXT + 511) / 512) * 512 * PARALLEL ))
  warn "CONTEXT=$CONTEXT limits each stream, but the shared KV pool is still POOL_TOKENS=$POOL_TOKENS."
  if (( _suggested_pool < POOL_TOKENS )); then
    warn "To reduce KV memory, consider setting POOL_TOKENS=$_suggested_pool for $PARALLEL slots in scripts/local.sh (smaller pools leave less room for cached sessions)."
  fi
  unset _suggested_pool
fi

if (( ! DRY )); then
  if exists_here || exists_worker 1; then ./stop.sh; fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  worker 1 "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1; true"
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
  if (( MIN_AVAIL_GIB > 0 )); then
    await_memory || true
    here_gb=$HERE_GB
    if awk -v a="$here_gb" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $here_gb GiB memory available here, $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
    g=$WORKER_GB
    if awk -v a="$g" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $g GiB memory available on $(worker_host 1), $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
  fi
  memguard_start
fi
vision_resolve_auto

# ---------------------------------------------------------------- 3. launch
FG_TMPDIR=""
foreground() {
  local target=${1:-$CONTAINER_NAME}
  local poll_s=${FOREGROUND_POLL_S:-30}
  local confirm_s=${FOREGROUND_CONFIRM_S:-5}
  local wait_poll_s=${FOREGROUND_WAIT_POLL_S:-2}
  local log_backoff_s=${FOREGROUND_LOG_BACKOFF_S:-2}
  local tmpdir=${FG_TMPDIR:-}
  if [[ -z "$tmpdir" || ! -d "$tmpdir" ]]; then
    tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/dsv41-fg.XXXXXX") || die "could not create foreground state directory"
  fi
  local watch_pid="" logs_pid="" wait_pid="" code=1 wait_rc=0
  local worker_dead_flag="$tmpdir/worker-dead"
  local code_file="$tmpdir/exit-code"
  local probe_file="$tmpdir/worker-state"

  _fg_cleanup_helpers() {
    local p
    for p in "$watch_pid" "$logs_pid" "$wait_pid"; do
      [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
    done
    for p in "$watch_pid" "$logs_pid" "$wait_pid"; do
      [[ -n "$p" ]] && wait "$p" 2>/dev/null || true
    done
    watch_pid=""; logs_pid=""; wait_pid=""
  }
  _fg_on_signal() {
    trap '' INT TERM
    _fg_cleanup_helpers
    rm -rf -- "$tmpdir"
    ./stop.sh || true
    exit 130
  }
  trap _fg_on_signal INT TERM

  # Worker watchdog: single-SSH tri-state probe (backgrounded so SIGTERM interrupts active SSH);
  # stays alive until the parent terminates it, and retries stopping rank 0 if a stop fails transiently.
  ( exec 8>&-
    child_pid=""
    trap '[[ -n "$child_pid" ]] && { kill "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; }; exit 0' INT TERM
    fails=0
    unknown_streak=0
    while :; do
      if (( fails > 0 )); then sleep_s=$confirm_s; else sleep_s=$poll_s; fi
      sleep "$sleep_s" & child_pid=$!; wait "$child_pid" 2>/dev/null || exit 0; child_pid=""
      : > "$probe_file"
      worker_container_state 1 "$CONTAINER_NAME" > "$probe_file" & child_pid=$!
      wait "$child_pid" 2>/dev/null || true; child_pid=""
      st=$(cat "$probe_file" 2>/dev/null || echo unknown)
      case "$st" in
        running)
          fails=0; unknown_streak=0 ;;
        stopped|missing)
          unknown_streak=0
          (( ++fails ))
          if (( fails >= 2 )); then
            warn "rank 1 on $(worker_host 1) confirmed $st ($fails checks): stopping rank 0"
            : > "$worker_dead_flag"
            while :; do
              DOCKER_TIMEOUT_S=$(( ${STOP_TIMEOUT:-30} + 15 )) _docker_bounded stop -t "${STOP_TIMEOUT:-30}" "$target" >/dev/null 2>&1 & child_pid=$!
              stop_rc=0; wait "$child_pid" 2>/dev/null || stop_rc=$?; child_pid=""
              if (( stop_rc == 0 )); then
                break
              fi
              if [[ "$(_docker_bounded inspect -f '{{.State.Running}}' "$target" 2>/dev/null || true)" == false ]]; then
                break
              fi
              warn "failed to stop rank 0 after confirmed worker $st (rc=$stop_rc); retrying in ${confirm_s}s"
              sleep "$confirm_s" & child_pid=$!; wait "$child_pid" 2>/dev/null || exit 0; child_pid=""
            done
            # Keep alive until parent's authoritative waiter observes head exit and terminates helpers.
            while :; do
              sleep "$poll_s" & child_pid=$!; wait "$child_pid" 2>/dev/null || exit 0; child_pid=""
            done
          fi
          warn "rank 1 on $(worker_host 1) reported $st; confirming in ${confirm_s}s" ;;
        *)
          fails=0
          (( ++unknown_streak ))
          if (( unknown_streak == 1 || unknown_streak % 10 == 0 )); then
            warn "rank 1 on $(worker_host 1) probe returned unknown (streak $unknown_streak); keeping rank 0 running"
          fi ;;
      esac
    done ) &
  watch_pid=$!

  # Best-effort log follower: reconnects on EOF/log rotation until the parent terminates it.
  ( exec 8>&-
    child_pid=""
    trap '[[ -n "$child_pid" ]] && { kill "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; }; exit 0' INT TERM
    first=1
    while :; do
      if (( first )); then
        docker logs -f "$target" & child_pid=$!; wait "$child_pid" 2>/dev/null || true; child_pid=""
        first=0
      else
        docker logs -f --tail 0 "$target" & child_pid=$!; wait "$child_pid" 2>/dev/null || true; child_pid=""
      fi
      sleep "$log_backoff_s" & child_pid=$!; wait "$child_pid" 2>/dev/null || exit 0; child_pid=""
    done ) &
  logs_pid=$!

  # Authoritative rank-0 waiter: only a confirmed exit code ends the foreground loop; internal waiter errors retry.
  while :; do
    if ! : > "$code_file" 2>/dev/null; then
      warn "could not prepare rank 0 exit-code file ($code_file); retrying"
      sleep "$wait_poll_s" & wait_pid=$!; wait "$wait_pid" 2>/dev/null || true; wait_pid=""
      continue
    fi
    ( exec 8>&-
      container_wait_code "$target" "$wait_poll_s" > "$code_file" ) &
    wait_pid=$!
    wait_rc=0
    wait "$wait_pid" 2>/dev/null || wait_rc=$?
    wait_pid=""
    if (( wait_rc == 0 )) && [[ -s "$code_file" ]]; then
      read -r code < "$code_file" || code=""
      if [[ "$code" =~ ^[0-9]+$ ]]; then
        break
      fi
    fi
    warn "rank 0 waiter exited without a confirmed exit code (rc=$wait_rc); retrying"
    sleep "$wait_poll_s" & wait_pid=$!; wait "$wait_pid" 2>/dev/null || true; wait_pid=""
  done

  _fg_cleanup_helpers
  if [[ -e "$worker_dead_flag" && "$code" == 0 ]]; then
    code=1
  fi
  rm -rf -- "$tmpdir"
  worker 1 "docker stop -t ${STOP_TIMEOUT:-30} '$CONTAINER_NAME'" >/dev/null 2>&1 || true
  exit "$code"
}

dsv41_engine_env ENGINE_ENV
MASTER_IP="${LINK_HEAD_ADDR[1]:-$MASTER_ADDR}"
ENGINE_ENV+=("TF_TP_MASTER=$MASTER_IP" "TF_TP_PORT=$MASTER_PORT" "TF_TP_DEVICE=0")
envs() { local x; for x in "$@"; do printf -- '-e %q ' "$x"; done; }

RUN_ARGS="--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband"
[[ -z "$LOG_MAX_SIZE" ]] || RUN_ARGS+=" --log-driver json-file --log-opt max-size=$LOG_MAX_SIZE --log-opt max-file=$LOG_MAX_FILE"

SECCOMP_LOCAL="$PWD/scripts/seccomp-io-uring.json"
SECCOMP_WORKER="\$HOME/.local/state/dsv41-tensorfold/seccomp-io-uring.json"
SECCOMP_ARG_LOCAL=""
SECCOMP_ARG_WORKER=""
if [[ "${SECCOMP_IO_URING:-1}" == 1 && -s "$SECCOMP_LOCAL" ]]; then
  SECCOMP_ARG_LOCAL="--security-opt seccomp=$SECCOMP_LOCAL"
  SECCOMP_ARG_WORKER="--security-opt seccomp=$SECCOMP_WORKER"
  if (( ! DRY )); then
    worker 1 "mkdir -p \$HOME/.local/state/dsv41-tensorfold"
    scp -q "$SECCOMP_LOCAL" "$(worker_host 1):.local/state/dsv41-tensorfold/seccomp-io-uring.json"
  fi
fi

AUTH=()
if [[ "$API_KEY" == 1 ]]; then
  if (( DRY )); then log "DRY_RUN: API_KEY=1 would read $API_KEY_FILE"
  else api_key_ensure; AUTH=(-H "@$(api_header_file)"); fi
fi

# Multi-host TP bootstrap requires a shared rank secret file (mode 600) on every rank
RANK_SECRET_FILE="$STATE_DIR/rank-secret"
WORKER_RANK_SECRET_FILE="\$HOME/.local/state/dsv41-tensorfold/rank-secret"
if (( ! DRY )); then
  if [[ ! -s "$RANK_SECRET_FILE" ]]; then
    ( umask 077; head -c 32 /dev/urandom | base64 > "$RANK_SECRET_FILE" )
    chmod 600 "$RANK_SECRET_FILE"
  fi
  worker 1 "mkdir -p \$HOME/.local/state/dsv41-tensorfold && chmod 700 \$HOME/.local/state/dsv41-tensorfold"
  scp -q "$RANK_SECRET_FILE" "$(worker_host 1):.local/state/dsv41-tensorfold/rank-secret"
  worker 1 "chmod 600 $WORKER_RANK_SECRET_FILE"
fi
ENGINE_ENV+=("TF_RANK_SECRET_FILE=/run/secrets/rank-secret")

# ---------------------------------------------------------------- spark-attic (GB10 display carveout)
ATTIC_ACTIVE=(0 0)
ATTIC_MIB=(0 0)
ATTIC_SOCK_DIR="$(dirname "$SPARK_ATTIC_SOCKET")"
ATTIC_SOCK_NAME="$(basename "$SPARK_ATTIC_SOCKET")"

attic_probe_cmd() {
  python3 - "$SPARK_ATTIC_SOCKET" "$SPARK_ATTIC_KEY_FILE" "$SPARK_ATTIC_STATUS_FILE" \
    "$SPARK_ATTIC_MIB" "$SPARK_ATTIC_MAX_MIB" "$SPARK_ATTIC" "$DRY" <<'PY'
import json, os, stat, sys, time
sock, key, st_path, req_mib, max_mib, mode, dry = sys.argv[1:8]
max_mib = int(max_mib)
dry = (dry == "1")
try:
    s = os.stat(sock)
    if not stat.S_ISSOCK(s.st_mode):
        print("missing"); sys.exit(0)
except OSError:
    print("missing"); sys.exit(0)
if not os.path.exists(key):
    print("missing_key"); sys.exit(0)

def check_once():
    if not os.path.exists(st_path):
        if req_mib != "auto":
            return f"ok {int(req_mib)} ? ?"
        if mode == "1":
            return f"ok {min(1792, max_mib) // 2 * 2} ? ?"
        return "no_status"
    try:
        with open(st_path) as f:
            d = json.load(f)
    except Exception as e:
        return f"bad_status:{e}"
    every_s = int(d.get("every_s") or 10)
    updated = d.get("updated")
    if isinstance(updated, (int, float)) and updated > 0:
        age = time.time() - updated
        if age > max(60, every_s * 4):
            return f"stale:{int(age)}s"
    state = str(d.get("state") or "")
    if state != "ready":
        why = str(d.get("why") or "").replace(" ", "_")
        return f"not_ready:{state}:{why}" if why else f"not_ready:{state}"
    size_mib = int(d.get("size_mib") or 0)
    largest = int(d.get("largest_mib") or d.get("free_mib") or 0)
    lent = int(d.get("lent_mib") or 0)
    draining = int(d.get("draining_mib") or 0)
    ver = str(d.get("version") or "?")
    avail = (largest // 2) * 2
    if avail < 2 and (lent > 0 or draining > 0):
        if dry:
            avail = (size_mib // 2) * 2
        else:
            return "wait_reclaim"
    if req_mib == "auto":
        mib = (min(avail, max_mib) // 2) * 2
    else:
        want = int(req_mib)
        if want > avail:
            return f"insufficient:want={want}MiB,avail={avail}MiB"
        mib = want
    if mib < 2:
        return f"empty:size={size_mib}MiB"
    return f"ok {mib} {size_mib} {ver}"

deadline = time.time() + (0 if dry else 12)
while True:
    res = check_once()
    if res != "wait_reclaim" or time.time() >= deadline:
        if res == "wait_reclaim":
            res = "busy:slices_still_lent"
        print(res)
        break
    time.sleep(1)
PY
}

if [[ "$SPARK_ATTIC" != 0 ]]; then
  for r in 0 1; do
    if (( r == 0 )); then
      _ahost="this node"
      _ares=$(attic_probe_cmd 2>/dev/null) || _ares="probe_error"
    else
      _ahost="$(worker_host 1)"
      _ares=$(worker 1 "$(declare -f attic_probe_cmd); SPARK_ATTIC_SOCKET=$(printf '%q' "$SPARK_ATTIC_SOCKET") SPARK_ATTIC_KEY_FILE=$(printf '%q' "$SPARK_ATTIC_KEY_FILE") SPARK_ATTIC_STATUS_FILE=$(printf '%q' "$SPARK_ATTIC_STATUS_FILE") SPARK_ATTIC_MIB=$(printf '%q' "$SPARK_ATTIC_MIB") SPARK_ATTIC_MAX_MIB=$(printf '%q' "$SPARK_ATTIC_MAX_MIB") SPARK_ATTIC=$(printf '%q' "$SPARK_ATTIC") DRY=$(printf '%q' "$DRY") attic_probe_cmd" 2>/dev/null) || _ares="probe_error"
    fi
    read -r _astatus _amib _asize _aver <<< "$_ares"
    if [[ "$_astatus" == ok ]]; then
      ATTIC_ACTIVE[r]=1
      ATTIC_MIB[r]="$_amib"
      log "spark-attic: rank $r ($_ahost): borrowing ${_amib} MiB display carveout (atticd ${_aver}, ${_asize} MiB pool)"
    elif [[ "$SPARK_ATTIC" == 1 ]]; then
      die "SPARK_ATTIC=1 required on rank $r ($_ahost), probe returned: $_ares (see https://github.com/bertholomus/spark-attic or set SPARK_ATTIC=auto/0)"
    elif [[ "$_astatus" != missing ]]; then
      warn "spark-attic: rank $r ($_ahost) skipped ($_ares); using ordinary device memory"
    fi
  done
  unset _ahost _ares _astatus _amib _asize _aver
fi

step 3 "Launch: container $CONTAINER_NAME, rank 1 on $(worker_host 1), then rank 0 here"

if (( ! DRY )) && [[ "${FOREGROUND:-0}" == 1 ]]; then
  FG_TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/dsv41-fg.XXXXXX") || die "could not create foreground state directory"
  trap '[[ -n "${FG_TMPDIR:-}" ]] && rm -rf -- "$FG_TMPDIR"' EXIT
fi

start_vision
vision_unlock

ATTIC_VOL_R1=""
ATTIC_ENV_R1=()
if (( ATTIC_ACTIVE[1] == 1 )); then
  ATTIC_VOL_R1="-v $(printf '%q' "$ATTIC_SOCK_DIR"):/run/spark-attic -v $(printf '%q' "$SPARK_ATTIC_KEY_FILE"):/etc/spark-attic/key:ro"
  ATTIC_ENV_R1=(
    "TF_CUDA_CARVEOUT=1"
    "TF_CUDA_CARVEOUT_SOURCE=daemon"
    "TF_CUDA_CARVEOUT_SOCKET=/run/spark-attic/$ATTIC_SOCK_NAME"
    "TF_CUDA_CARVEOUT_KEY_FILE=/etc/spark-attic/key"
    "TF_CUDA_CARVEOUT_MIB=${ATTIC_MIB[1]}"
  )
fi

SESSION_MKDIR_R1=""
SESSION_VOL_R1=""
if [[ "$SESSION_DISK" == 1 ]]; then
  SESSION_MKDIR_R1=" $WORKER_SESSIONS_DIR"
  SESSION_VOL_R1="-v $WORKER_SESSIONS_DIR:/sessions"
fi
cmd1="tf-dsv41 follow /model /assets"
remote="mkdir -p $WORKER_PREPARED_DIR${SESSION_MKDIR_R1} $WORKER_RUNTIME_CACHE_DIR $WORKER_RUNTIME_CACHE_DIR/file-digests && \
  docker run -d --name $CONTAINER_NAME $RUN_ARGS $SECCOMP_ARG_WORKER \
    -v $WORKER_MODEL_DIR:/model:ro \
    -v $WORKER_ENGRAM_DIR:/engram:ro \
    -v $WORKER_ASSETS_DIR:/assets:ro \
    -v $WORKER_RANK_SECRET_FILE:/run/secrets/rank-secret:ro \
    -v $WORKER_PREPARED_DIR:/prepared \
    ${SESSION_VOL_R1} \
    -v $WORKER_RUNTIME_CACHE_DIR:/cache \
    -v $WORKER_RUNTIME_CACHE_DIR/file-digests:/root/.cache/tensorfold/file-digests \
    ${ATTIC_VOL_R1} \
    $(envs "${ENGINE_ENV[@]}" "${ATTIC_ENV_R1[@]}" "TF_TP_RANK=1" "TF_TP_ROCE_HCA=${NODE_HCAS[1]}") \
    $(rank_nccl_env 1) \
    $IMAGE $cmd1"

if (( DRY )); then
  printf '[dry-run] rank 1 on %s:\n  %s\n' "$(worker_host 1)" "$remote"
else
  log "Rank 1 on $(worker_host 1): $cmd1"
  worker 1 "$remote" >/dev/null || die "could not start rank 1 on $(worker_host 1)"
fi

here=(docker run -d --name "$CONTAINER_NAME" $RUN_ARGS $SECCOMP_ARG_LOCAL
      -v "$MODEL_DIR:/model:ro"
      -v "$HEAD_ENGRAM_DIR:/engram:ro"
      -v "$ASSETS_DIR:/assets:ro"
      -v "$RANK_SECRET_FILE:/run/secrets/rank-secret:ro"
      -v "$PREPARED_DIR:/prepared"
      -v "$RUNTIME_CACHE_DIR:/cache"
      -v "$RUNTIME_CACHE_DIR/file-digests:/root/.cache/tensorfold/file-digests")
[[ "$SESSION_DISK" != 1 ]] || here+=(-v "$SESSIONS_DIR:/sessions")
if [[ "$API_KEY" == 1 ]]; then here+=(-v "$API_KEY_FILE:$API_KEY_IN_CONTAINER:ro"); fi
ATTIC_ENV_R0=()
if (( ATTIC_ACTIVE[0] == 1 )); then
  here+=(-v "$ATTIC_SOCK_DIR:/run/spark-attic" -v "$SPARK_ATTIC_KEY_FILE:/etc/spark-attic/key:ro")
  ATTIC_ENV_R0=(
    "TF_CUDA_CARVEOUT=1"
    "TF_CUDA_CARVEOUT_SOURCE=daemon"
    "TF_CUDA_CARVEOUT_SOCKET=/run/spark-attic/$ATTIC_SOCK_NAME"
    "TF_CUDA_CARVEOUT_KEY_FILE=/etc/spark-attic/key"
    "TF_CUDA_CARVEOUT_MIB=${ATTIC_MIB[0]}"
  )
fi
for x in "${ENGINE_ENV[@]}" "${ATTIC_ENV_R0[@]}" "TF_TP_RANK=0" "TF_TP_ROCE_HCA=${NODE_HCAS[0]}"; do here+=(-e "$x"); done
rank_nccl_args 0
here+=("${NCCL_ARGS[@]}" "$IMAGE" "${SERVE[@]}")

if (( DRY )); then
  printf '[dry-run] rank 0 here:\n  %s\n' "$(printf '%q ' "${here[@]}")"
  exit 0
fi
log "Rank 0 here: ${SERVE[*]}"
HEAD_CID=$("${here[@]}")
HEAD_CID=${HEAD_CID%%$'\n'*}
[[ "$HEAD_CID" =~ ^[0-9a-f]{12,64}$ ]] || HEAD_CID="$CONTAINER_NAME"
[[ "${FOREGROUND:-0}" != 1 ]] || foreground "$HEAD_CID"

# ---------------------------------------------------------------- 4. load
step 4 "Loading: ~99 GiB of EXL3 mul1 weights per Spark, Engram tables, and KV pool"
docker logs -f "$CONTAINER_NAME" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  printf '%s── rank 1 (%s): last log lines ──%s\n' "$D" "$(worker_host 1)" "$R"
  worker 1 docker logs --tail 25 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
until curl -sf --max-time 5 "${AUTH[@]}" "$URL/v1/models" >/dev/null 2>&1; do
  running_here || fail "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  running_worker 1 || fail "rank 1 on $(worker_host 1) exited before the server was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  sleep 5
done
kill $LOGS_PID 2>/dev/null || true
log "Server answered after $((SECONDS - start))s"

# ---------------------------------------------------------------- 5. smoke test
step 5 "Smoke test: one chat completion through both ranks"
if smoke=$(curl -s --max-time 300 "${AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 16, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Reply with the number only.\"}]}" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the ranks are still running"
fi

if awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}'; then
  mem_here=$(mem_available_gib)
  mem_there=$(worker 1 "$(declare -f mem_counting mem_available_gib); mem_available_gib" 2>/dev/null || echo "?")
  log "Memory after load: ${mem_here} GiB available here, ${mem_there} GiB on $(worker_host 1) (memguard floor: $MEMGUARD_GIB GiB)"
  if [[ "$VISION" == 1 && "$VISION_ON_WORKER" == 0 ]] && \
     awk -v h="$mem_here" -v w="$mem_there" 'BEGIN {exit !(h ~ /^[0-9]+(\.[0-9]+)?$/ && w ~ /^[0-9]+(\.[0-9]+)?$/ && h < 5.5 && w - h >= 1.5)}'; then
    warn "Head has ${mem_here} GiB available vs ${mem_there} GiB on $(worker_host 1) while running $VISION_CONTAINER locally; consider VISION_ON_WORKER=auto (or 1) in scripts/local.sh to balance memory under long-context sessions"
  fi
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED_NAME" "$PORT" "$R"
_attic_line=""
if (( ATTIC_ACTIVE[0] == 1 || ATTIC_ACTIVE[1] == 1 )); then
  _attic_line=$'\n'"    Attic    rank 0: $( (( ATTIC_ACTIVE[0] == 1 )) && echo "${ATTIC_MIB[0]} MiB" || echo off ) · rank 1: $( (( ATTIC_ACTIVE[1] == 1 )) && echo "${ATTIC_MIB[1]} MiB" || echo off ) (spark-attic)"
fi
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED_NAME)
    Engine   ashhart/TensorFold @ ${TF_REF:0:12} (dsv41-serve)
    Weights  $MODEL_DIR (EXL3 mul1)
    Window   $CONTEXT tokens · $PARALLEL slots · pool $POOL_TOKENS · drafts $( [[ "$DRAFTS" == 1 ]] && echo on || echo off)${_attic_line}
    Logs     docker logs -f $CONTAINER_NAME   (rank 1: ssh $(worker_host 1) docker logs -f $CONTAINER_NAME)
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
