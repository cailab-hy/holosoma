#!/usr/bin/env bash
# Offline WBT job queue shared by workers, for the G1 and X2 datasets (2026-11-25: the alpha grid
# {0.3, 1, 2, 3, 5} x seeds 1-5 of both robots; state in validation/logs/alpha_grid_queue2/ since 2026-12-01, when the
# workers were restarted with the lower Hong-AW evaluation gate; the earlier queues alpha_grid_queue/ and offline_queue/
# are frozen).
# A job is one line "<seed> <dataset> <algo> <alpha|->":
#   dataset  g1_largebox g1_kick2 g1_dance1 x2_largebox x2_kick2 x2_dance1
#   algo     bc iql cql aw_cql hong_advantage_cql epq acl_ql_v2   (alpha = --algo.config.cql-weight, 5 = the preset)
# X2 jobs use the same run names and arguments as validation/optional/x2_wbt_sweep.sh. G1 CQL-family jobs use the
# command lines of the G1 alpha sweeps (validation/optional/g1_wbt_*_alpha_sweep.sh): algo:cql / algo:hong-advantage-cql
# subcommands, the largebox PRe-CQL runs named *_aw_cql_H50 with the H=50 sidecar, and ACL-QL v2 as the acl-ql preset with
# per-sample weighting and the NLL behaviour loss.
# Each job trains without the simulator evaluation and then evaluates its last 10 checkpoints (91k-100k) with
# offline_eval_checkpoints.py. Finished runs and evaluations are skipped, so jobs can be queued again at any time.
#
#   bash validation/optional/offline_queue.sh add "1 g1_dance1 hong_advantage_cql 0.3" "3 x2_dance1 bc -"   # or: add < file
#   bash validation/optional/offline_queue.sh worker                  # one worker per concurrent run
#   bash validation/optional/offline_queue.sh run-one 1 g1_dance1 epq 2
#   bash validation/optional/offline_queue.sh status
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# GPU_GATE=<file>: replaces the GPU gate of common.sh (x2_grid_pcs.sh sets it on the main PC, where rollouts run too)
if [[ -n "${GPU_GATE:-}" ]]; then source "${GPU_GATE}"; fi
STATE="${STATE:-${VALIDATION_DIR}/logs/alpha_grid_queue2}"
SIM_FREE="${SIM_FREE:-0}"            # 1: train without the simulator (training.sim_free; env spec captured once per config)
# free GPU memory before a CQL-family / IQL training starts; measured peaks (X2 dance1, 2026-12-10): CQL 12.0 GiB with
# the simulator, CQL 9.7 / ACL-QL v2 9.9 GiB without it (8.7 GiB of it the dataset GPU cache)
TRAIN_MB="${TRAIN_MB:-$([[ "${SIM_FREE}" == "1" ]] && echo 11000 || echo 13000)}"
BC_TRAIN_MB="${BC_TRAIN_MB:-6000}"   # ... before a BC training starts (about 3.3 GB with one simulator env)
EVAL_MB="${EVAL_MB:-11000}"
EVAL_HONG_MB="${EVAL_HONG_MB:-${EVAL_MB}}"   # Hong-AW evaluation no longer puts the dataset on the GPU (offline_eval_checkpoints.py, 2026-12-01)
MIN_FREE_GB="${MIN_FREE_GB:-20}"      # a worker takes no new job while less disk than this is free (one run writes 2.3 GB)
mkdir -p "${STATE}"
touch "${STATE}/jobs.txt"
[[ -f "${STATE}/next" ]] || echo 0 > "${STATE}/next"

with_lock() {  # <cmd...>  run under the queue lock
  local rc=0
  exec 8>"${STATE}/lock"
  flock 8
  "$@" || rc=$?
  flock -u 8
  exec 8>&-
  return "${rc}"
}

wait_disk() {  # block until MIN_FREE_GB of disk is free
  local free said=0
  while true; do
    mkdir -p "${TRAIN_LOG_ROOT}"      # the run folders may lie on another disk than the repo
    free="$(df -BG --output=avail "${TRAIN_LOG_ROOT}" | tail -n 1 | tr -dc 0-9)"
    if [[ "${free}" -ge "${MIN_FREE_GB}" ]]; then [[ "${said}" == 1 ]] && log "disk: ${free} GB free, going on"; return 0; fi
    [[ "${said}" == 1 ]] || log "disk: only ${free} GB free (MIN_FREE_GB=${MIN_FREE_GB}), waiting"
    said=1; sleep 300
  done
}

_append_jobs() {  # job lines as arguments, or on stdin when there are none
  if [[ $# -gt 0 ]]; then printf '%s\n' "$@" >> "${STATE}/jobs.txt"; else cat >> "${STATE}/jobs.txt"; fi
}

_pop_job() {
  local n
  n="$(cat "${STATE}/next")"
  [[ "${n}" -lt "$(grep -c '' "${STATE}/jobs.txt")" ]] || return 0      # empty: do not count on, or jobs added later are skipped
  echo $((n + 1)) > "${STATE}/next"
  sed -n "$((n + 1))p" "${STATE}/jobs.txt"
}

alpha_tag() {  # 1 -> 1p0, 0.3 -> 0p3, 10 -> 10p0
  local a="${1/./p}"
  [[ "${a}" == *p* ]] || a="${a}p0"
  echo "${a}"
}

dataset_paths() {  # <dataset> -> sets prefix, h5
  case "$1" in
    g1_largebox) prefix="g1_29dof_wbt";                    h5="${G1_H5}" ;;
    g1_kick2)    prefix="g1_29dof_wbt_lafan_kick2";        h5="${KICK2_H5}" ;;
    g1_dance1)   prefix="g1_29dof_wbt_lafan_dance1";       h5="${LAFAN_H5}" ;;
    x2_largebox) prefix="x2_ultra_29dof_wbt";              h5="${X2_H5}" ;;
    x2_kick2)    prefix="x2_ultra_29dof_wbt_lafan_kick2";  h5="${X2_KICK2_H5}" ;;
    x2_dance1)   prefix="x2_ultra_29dof_wbt_lafan_dance1"; h5="${X2_DANCE1_H5}" ;;
    *) return 1 ;;
  esac
}

run_job() {  # <seed> <dataset> <algo> <alpha|->
  local seed="$1" dataset="$2" algo="$3" alpha="$4" prefix h5 name exp aw_out train_mb="${TRAIN_MB}" eval_mb="${EVAL_MB}"
  local -a extra=()
  dataset_paths "${dataset}" || { log "unknown dataset ${dataset}"; return 1; }
  name="${prefix}_${algo}"; exp="${prefix}_${algo}"
  case "${algo}" in
    bc) train_mb="${BC_TRAIN_MB}" ;;
    iql) ;;
    cql|aw_cql|hong_advantage_cql|epq|acl_ql_v2)
      case "${algo}" in
        aw_cql)
          aw_out="${h5}.aw_weights.npz"
          [[ "${dataset}" == g1_largebox ]] && aw_out="${h5}.aw_weights.H50.npz"
          ensure_aw_sidecar "${h5}" 50 "${aw_out}" ;;
        epq)                ensure_epq_sidecar "${h5}" ;;
        acl_ql_v2)          ensure_acl_sidecar "${h5}" ;;
        hong_advantage_cql) eval_mb="${EVAL_HONG_MB}" ;;
      esac
      if [[ "${dataset}" == g1_* ]]; then  # the command lines of the G1 alpha sweeps
        case "${algo}" in
          cql)                extra=(algo:cql) ;;
          hong_advantage_cql) extra=(algo:hong-advantage-cql) ;;
          aw_cql)
            if [[ "${dataset}" == g1_largebox ]]; then
              name="${prefix}_aw_cql_H50"
              extra=(algo:aw-cql --algo.config.aw-weights-path "${aw_out}")
            fi ;;
          acl_ql_v2)
            exp="${prefix}_acl_ql"
            extra=(--algo.config.acl-per-sample-weighting True --algo.config.acl-behavior-bc-loss nll) ;;
        esac
      fi ;;
    *) log "unknown algorithm ${algo}"; return 1 ;;
  esac
  if [[ "${alpha}" != "-" && "${alpha}" != "5" ]]; then
    name="${name}_alpha$(alpha_tag "${alpha}")"
    extra+=(--algo.config.cql-weight "${alpha}")
  fi
  local -a simfree=()
  if [[ "${SIM_FREE}" == "1" ]]; then
    ensure_env_spec "${exp//_/-}" --training.offline-eval False --training.num-envs 1 "${extra[@]}" || return 1
    simfree=(--training.sim-free True)
  fi
  SEEDS="${seed}" GPU_FREE_MB="${train_mb}" run_seeds "${name}" "${exp//_/-}" \
    --training.offline-eval False --training.num-envs 1 "${extra[@]}" "${simfree[@]}"
  SEEDS="${seed}" EVAL_GPU_FREE_MB="${eval_mb}" eval_seeds "${name}" --last 10 --every 0 --num-envs 4096
}

case "${1:-}" in
  add)     shift; with_lock _append_jobs "$@"; log "queue: $(wc -l < "${STATE}/jobs.txt") jobs, next $(cat "${STATE}/next")" ;;
  status)  n="$(cat "${STATE}/next")"; t="$(wc -l < "${STATE}/jobs.txt")"
           echo "taken ${n} of ${t} jobs; next: $(sed -n "$((n + 1))p" "${STATE}/jobs.txt")" ;;
  run-one) activate_env; shift; run_job "$@"; finish ;;
  worker)
    activate_env
    while true; do
      wait_disk
      job="$(with_lock _pop_job)"
      [[ -n "${job}" ]] || break
      log "===== job: ${job}"
      # shellcheck disable=SC2086
      run_job ${job} || log "[FAIL] job ${job}"
    done
    log "queue empty"
    finish ;;
  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
