#!/usr/bin/env bash
# kick2 H robustness: AW-CQL (PRe) with H=25 / H=100 phase-bin sidecars (H50 is g1_wbt_kick2_aw_cql.sh). Seeds 1-5.
#   HS="25 100" SEEDS="1 2 3 4 5" bash validation/g1_wbt_kick2/ablation/g1_wbt_kick2_h_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
HS="${HS:-25 100}"
activate_env
for H in ${HS}; do
  SIDECAR="${KICK2_H5}.aw_weights.H${H}.npz"
  ensure_aw_sidecar "${KICK2_H5}" "${H}" "${SIDECAR}"
  run_seeds "g1_29dof_wbt_lafan_kick2_aw_cql_H${H}" g1-29dof-wbt-lafan-kick2-aw-cql algo:aw-cql --algo.config.aw-weights-path "${SIDECAR}"
done
finish
