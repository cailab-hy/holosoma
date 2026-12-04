#!/usr/bin/env bash
# AgiBot X2 Ultra offline sweep over seeds and the conservative weight alpha (cql_weight), run by workers that share one
# job queue. A job is one (seed, motion, algorithm, alpha): trained without the simulator evaluation, then its last 10
# checkpoints (91k-100k) evaluated afterwards with offline_eval_checkpoints.py, as in x2_wbt_offline_posthoc.sh.
# Finished runs and evaluations are skipped, so the queue can be rebuilt and restarted at any time.
#
#   bash validation/optional/x2_wbt_sweep.sh make-queue   # job list, seed-major (all of seed 1 first)
#   bash validation/optional/x2_wbt_sweep.sh worker       # one worker per concurrent run; add or stop workers any time
#   bash validation/optional/x2_wbt_sweep.sh run-one 1 kick2 cql 1   # a single job outside the queue
#
#   SEEDS="1 2 3" ALPHAS="1 3 5 10" MOTIONS="kick2 largebox dance1"
#   ALPHA_ALGOS="cql aw_cql hong_advantage_cql epq acl_ql_v2"   (alpha = --algo.config.cql-weight; 5 = the preset, no suffix)
#   PLAIN_ALGOS="bc iql"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SWEEP_SEEDS="${SEEDS:-1 2 3}"
ALPHAS="${ALPHAS:-1 3 5 10}"
MOTIONS="${MOTIONS:-kick2 largebox dance1}"
ALPHA_ALGOS="${ALPHA_ALGOS:-cql aw_cql hong_advantage_cql epq acl_ql_v2}"
PLAIN_ALGOS="${PLAIN_ALGOS:-bc iql}"
STATE="${STATE:-${VALIDATION_DIR}/logs/x2_sweep}"
TRAIN_MB="${TRAIN_MB:-13000}"
EVAL_MB="${EVAL_MB:-11000}"
EVAL_HONG_MB="${EVAL_HONG_MB:-20000}"
mkdir -p "${STATE}"

make_queue() {
  local seed motion algo alpha
  : > "${STATE}/jobs.txt"
  for seed in ${SWEEP_SEEDS}; do
    for motion in ${MOTIONS}; do
      for algo in ${PLAIN_ALGOS}; do echo "${seed} ${motion} ${algo} -" >> "${STATE}/jobs.txt"; done
      for algo in ${ALPHA_ALGOS}; do
        for alpha in ${ALPHAS}; do echo "${seed} ${motion} ${algo} ${alpha}" >> "${STATE}/jobs.txt"; done
      done
    done
  done
  echo 0 > "${STATE}/next"
  log "queue: $(wc -l < "${STATE}/jobs.txt") jobs -> ${STATE}/jobs.txt"
}

next_job() {  # prints the next job line (empty when the queue is done)
  local n
  exec 8>"${STATE}/lock"
  flock 8
  n="$(cat "${STATE}/next" 2>/dev/null || echo 0)"
  echo $((n + 1)) > "${STATE}/next"
  flock -u 8
  exec 8>&-
  sed -n "$((n + 1))p" "${STATE}/jobs.txt"
}

alpha_tag() {  # 1 -> 1p0, 0.3 -> 0p3, 10 -> 10p0
  local a="${1/./p}"
  [[ "${a}" == *p* ]] || a="${a}p0"
  echo "${a}"
}

run_job() {  # <seed> <motion> <algo> <alpha|->
  local seed="$1" motion="$2" algo="$3" alpha="$4" prefix h5 name exp eval_mb
  local -a extra=()
  case "${motion}" in
    largebox) prefix="x2_ultra_29dof_wbt";              h5="${X2_H5}" ;;
    kick2)    prefix="x2_ultra_29dof_wbt_lafan_kick2";  h5="${X2_KICK2_H5}" ;;
    dance1)   prefix="x2_ultra_29dof_wbt_lafan_dance1"; h5="${X2_DANCE1_H5}" ;;
    *) log "unknown motion ${motion}"; return 1 ;;
  esac
  name="${prefix}_${algo}"; exp="${prefix}_${algo}"; eval_mb="${EVAL_MB}"
  case "${algo}" in
    aw_cql)             ensure_aw_sidecar "${h5}" 50 "${h5}.aw_weights.npz" ;;
    epq)                ensure_epq_sidecar "${h5}" ;;
    acl_ql_v2)          ensure_acl_sidecar "${h5}" ;;
    hong_advantage_cql) eval_mb="${EVAL_HONG_MB}" ;;
    bc|iql|cql) ;;
    *) log "unknown algorithm ${algo}"; return 1 ;;
  esac
  if [[ "${alpha}" != "-" && "${alpha}" != "5" ]]; then
    name="${name}_alpha$(alpha_tag "${alpha}")"
    extra+=(--algo.config.cql-weight "${alpha}")
  fi
  SEEDS="${seed}" GPU_FREE_MB="${TRAIN_MB}" run_seeds "${name}" "${exp//_/-}" "${extra[@]}" \
    --training.offline-eval False --training.num-envs 1
  SEEDS="${seed}" EVAL_GPU_FREE_MB="${eval_mb}" eval_seeds "${name}" --last 10 --every 0 --num-envs 4096
}

case "${1:-}" in
  make-queue) make_queue ;;
  run-one)    activate_env; shift; run_job "$@"; finish ;;   # one job outside the queue: run-one <seed> <motion> <algo> <alpha|->
  worker)
    activate_env
    [[ -s "${STATE}/jobs.txt" ]] || { echo "no queue: run make-queue first"; exit 1; }
    while true; do
      job="$(next_job)"
      [[ -n "${job}" ]] || break
      log "===== job: ${job}"
      # shellcheck disable=SC2086
      run_job ${job} || log "[FAIL] job ${job}"
    done
    log "queue empty"
    finish ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
