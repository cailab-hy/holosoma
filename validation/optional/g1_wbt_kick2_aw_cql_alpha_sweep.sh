#!/usr/bin/env bash
# Optional: AW-CQL (PRe, kick2 phase-bin H50 sidecar) alpha (cql_weight) sweep on LAFAN double kick.
# alpha = 5 is g1_wbt_kick2_aw_cql.sh and is not rerun. Paired with g1_wbt_kick2_cql_alpha_sweep.sh.
#   ALPHAS="1.0 10.0" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_kick2_aw_cql_alpha_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
ALPHAS="${ALPHAS:-1.0}"
require_file "${KICK2_H5}.aw_weights.npz" "run: python scripts/aw_precompute_weights.py ${KICK2_H5}"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_lafan_kick2_aw_cql_${tag}" g1-29dof-wbt-lafan-kick2-aw-cql algo:aw-cql \
    --algo.config.aw-weights-path "${KICK2_H5}.aw_weights.npz" --algo.config.cql-weight "${alpha}"
done
finish
