#!/usr/bin/env bash
# Offline algorithms on the AgiBot X2 Ultra datasets with post-hoc evaluation: every run trains without the
# simulator evaluation (--training.offline-eval False, one environment), then its last 10 checkpoints
# (91k-100k) are evaluated with 4096 episodes each by offline_eval_checkpoints.py, which writes the same
# Eval/* scalars into the run directory. Same hyperparameters, checkpoint cadence and evaluation protocol
# as the G1 tables; only the learning curve between 1k and 90k is not recorded (EVAL_EVERY=10000 adds one).
#   MOTIONS=kick2 ALGOS="cql aw_cql" SEEDS=1 bash validation/optional/x2_wbt_offline_posthoc.sh
# Runs wait for GPU headroom before starting (common.sh gate): a training process needs ~TRAIN_MB,
# an evaluation ~EVAL_MB (Hong-AW keeps the dataset on the GPU for its sampler: EVAL_HONG_MB).
# ALGOS: bc cql iql aw_cql hong_advantage_cql epq acl_ql_v2 td3_bc
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1}"
MOTIONS="${MOTIONS:-kick2 largebox dance1}"
ALGOS="${ALGOS:-cql aw_cql hong_advantage_cql epq iql acl_ql_v2 bc}"
TRAIN_MB="${TRAIN_MB:-13000}"
EVAL_MB="${EVAL_MB:-11000}"
EVAL_HONG_MB="${EVAL_HONG_MB:-20000}"
EVAL_LAST="${EVAL_LAST:-10}"
EVAL_EVERY="${EVAL_EVERY:-0}"
EVAL_NUM_ENVS="${EVAL_NUM_ENVS:-4096}"
activate_env
for motion in ${MOTIONS}; do
  case "${motion}" in
    largebox) prefix="x2_ultra_29dof_wbt";              h5="${X2_H5}" ;;
    kick2)    prefix="x2_ultra_29dof_wbt_lafan_kick2";  h5="${X2_KICK2_H5}" ;;
    dance1)   prefix="x2_ultra_29dof_wbt_lafan_dance1"; h5="${X2_DANCE1_H5}" ;;
    *) echo "unknown motion ${motion}"; exit 1 ;;
  esac
  require_file "${h5}" "run: MOTIONS=${motion} bash validation/optional/x2_wbt_fastsac_collect.sh"
  for algo in ${ALGOS}; do
    EVAL_GPU_FREE_MB="${EVAL_MB}"
    case "${algo}" in
      aw_cql)             ensure_aw_sidecar "${h5}" 50 "${h5}.aw_weights.npz" ;;
      epq)                ensure_epq_sidecar "${h5}" ;;
      acl_ql_v2)          ensure_acl_sidecar "${h5}" ;;
      hong_advantage_cql) EVAL_GPU_FREE_MB="${EVAL_HONG_MB}" ;;
      bc|cql|iql|td3_bc) ;;
      *) echo "unknown algorithm ${algo}"; exit 1 ;;
    esac
    exp="${prefix}_${algo}"
    GPU_FREE_MB="${TRAIN_MB}" run_seeds "${prefix}_${algo}" "${exp//_/-}" \
      --training.offline-eval False --training.num-envs 1
    eval_seeds "${prefix}_${algo}" --last "${EVAL_LAST}" --every "${EVAL_EVERY}" --num-envs "${EVAL_NUM_ENVS}"
  done
done
finish
