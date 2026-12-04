#!/usr/bin/env bash
# Offline algorithms on the AgiBot X2 Ultra datasets, same protocol as the G1 tables
# (alpha = cql_weight = 5, 100k iterations, 4096 eval episodes).
#   MOTIONS="kick2 largebox dance1" ALGOS="cql aw_cql" SEEDS=1 bash validation/optional/x2_wbt_offline.sh
# The runs of one lane are sequential; start one lane per motion to run the motions side by side.
# ALGOS: bc cql iql aw_cql hong_advantage_cql epq acl_ql_v2 td3_bc
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1}"
MOTIONS="${MOTIONS:-kick2 largebox dance1}"
ALGOS="${ALGOS:-cql aw_cql hong_advantage_cql epq iql acl_ql_v2 bc}"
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
    extra=()
    case "${algo}" in
      aw_cql)    ensure_aw_sidecar "${h5}" 50 "${h5}.aw_weights.npz" ;;
      epq)       ensure_epq_sidecar "${h5}" ;;
      acl_ql_v2) ensure_acl_sidecar "${h5}" ;;
      bc)        extra=(--training.num-envs 4096) ;;
      cql|iql|hong_advantage_cql|td3_bc) ;;
      *) echo "unknown algorithm ${algo}"; exit 1 ;;
    esac
    exp="${prefix}_${algo}"
    run_seeds "${prefix}_${algo}" "${exp//_/-}" "${extra[@]}"
  done
done
finish
