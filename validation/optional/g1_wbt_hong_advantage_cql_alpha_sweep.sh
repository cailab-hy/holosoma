#!/usr/bin/env bash
# Optional: Hong-Advantage CQL alpha (cql_weight) sweep on largebox. alpha = 5 is the main ablation run
# (g1_wbt_hong_advantage_cql.sh) and is not rerun here. Paired with the CQL / AW-CQL alpha sweeps.
#   ALPHAS="1.0" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_hong_advantage_cql_alpha_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
ALPHAS="${ALPHAS:-1.0}"
require_file "${G1_H5}" "collect the largebox dataset first"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_hong_advantage_cql_${tag}" g1-29dof-wbt-hong-advantage-cql algo:hong-advantage-cql \
    --algo.config.cql-weight "${alpha}"
done
finish
