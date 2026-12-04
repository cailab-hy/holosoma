#!/usr/bin/env bash
# Like x2_wbt_offline.sh, but every run waits for GPU headroom first: a CQL-family run (CQL, AW-CQL,
# Hong-AW, EPQ, ACL-QL) takes ~18 GB on the X2 datasets, IQL and BC ~9 GB, so on a 48 GB GPU two
# CQL-family runs plus one IQL/BC fit side by side and a third CQL-family run goes out of memory.
#   MOTIONS=dance1 ALGOS="bc cql aw_cql" SEEDS=1 bash validation/optional/x2_wbt_offline_gated.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1}"
MOTIONS="${MOTIONS:-kick2 largebox dance1}"
ALGOS="${ALGOS:-cql aw_cql hong_advantage_cql epq iql acl_ql_v2 bc}"
BIG_MB="${BIG_MB:-19500}"     # free memory a CQL-family run needs
SMALL_MB="${SMALL_MB:-10500}"  # free memory an IQL / BC run needs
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
    GPU_FREE_MB="${BIG_MB}"
    case "${algo}" in
      aw_cql)    ensure_aw_sidecar "${h5}" 50 "${h5}.aw_weights.npz" ;;
      epq)       ensure_epq_sidecar "${h5}" ;;
      acl_ql_v2) ensure_acl_sidecar "${h5}" ;;
      bc)        extra=(--training.num-envs 4096); GPU_FREE_MB="${SMALL_MB}" ;;
      iql)       GPU_FREE_MB="${SMALL_MB}" ;;
      cql|hong_advantage_cql|td3_bc) ;;
      *) echo "unknown algorithm ${algo}"; exit 1 ;;
    esac
    exp="${prefix}_${algo}"
    run_seeds "${prefix}_${algo}" "${exp//_/-}" "${extra[@]}"
  done
done
finish
