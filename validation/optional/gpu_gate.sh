# Start gate for GPU jobs, sourced after validation/common.sh. Replaces three functions of common.sh, so run_seeds, eval_seeds and
# ensure_env_spec of common.sh go through it unchanged: never more than MAX_GPU_JOBS (3) GPU jobs in total on this PC.
# Why common.sh is not enough: it counts trainers only (not rollouts, env captures), and it checks before it takes the
# start-up lock, so two launchers can pass the same check and start one after the other.
GATE_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_jobs.py"
MAX_GPU_JOBS="${MAX_GPU_JOBS:-3}"
[[ "${MAX_GPU_JOBS}" =~ ^[123]$ ]] || { echo "MAX_GPU_JOBS must be 1, 2 or 3"; exit 1; }
GATE_POLL_S="${GATE_POLL_S:-60}"
GATE_HOLD_S="${GATE_HOLD_S:-120}"   # the start-up lock stays taken this long after a start, as in common.sh
GATE_NEED_MB=11000

gate_stop() {  # ends this lane when the stop file exists (checked before every start and while waiting)
  [[ -n "${STOP_FILE:-}" && -e "${STOP_FILE}" ]] || return 0
  log "[stop] ${STOP_FILE} exists: nothing more is started here"
  exit 3
}

gpu_headroom() {  # <mb> [lock file] -> 0 when one more GPU job may start; prints the reason otherwise
  python3 -B "${GATE_PY}" --need-mb "$1" --max-jobs "${MAX_GPU_JOBS}" --settle "${GPU_SETTLE_S}" --lock "${2:-}"
}

wait_gpu_headroom() {  # <mb>  until the gate is open twice, GATE_POLL_S apart (lane.sh polls every 30 s and so comes first)
  local why="" last=""
  GATE_NEED_MB="$1"
  [[ "${DRY_RUN}" == "1" ]] && return 0
  while true; do
    gate_stop
    if why="$(gpu_headroom "$1")"; then
      sleep "${GATE_POLL_S}"
      if why="$(gpu_headroom "$1")"; then return 0; fi
    fi
    [[ "${why}" == "${last}" ]] || log "waiting: ${why}"
    last="${why}"
    sleep "${GATE_POLL_S}"
  done
}

startup_lock() {  # take the shared start-up lock, look again under it, keep it for GATE_HOLD_S after the start
  local why file="${RUN_LOG_DIR}/.startup.lock"
  while true; do
    exec 9>"${file}"
    flock 9
    gate_stop
    if why="$(gpu_headroom "${GATE_NEED_MB}" "${file}" 9>&-)"; then break; fi
    exec 9>&-
    log "not starting under the lock: ${why}"
    sleep "${GATE_POLL_S}"
    wait_gpu_headroom "${GATE_NEED_MB}"
  done
  ( sleep "${GATE_HOLD_S}" & )
  exec 9>&-
}
