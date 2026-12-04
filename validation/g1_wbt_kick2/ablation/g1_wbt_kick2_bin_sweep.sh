#!/usr/bin/env bash
# kick2 progress-bin resolution: AW-CQL (PRe, H50) with K=10 / K=40 bins (K=20 is the main arm, K=1 the global baseline). Seeds 1-5.
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
KS="${KS:-10 40}"
activate_env
for K in ${KS}; do
  SIDECAR="${KICK2_H5}.aw_weights.H50.K${K}.npz"
  ensure_aw_sidecar_bins "${KICK2_H5}" 50 "${K}" "${SIDECAR}"
  run_seeds "g1_29dof_wbt_lafan_kick2_aw_cql_H50_K${K}" g1-29dof-wbt-lafan-kick2-aw-cql algo:aw-cql --algo.config.aw-weights-path "${SIDECAR}"
done
finish
