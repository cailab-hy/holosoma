#!/usr/bin/env bash
# Optional: Hong-Advantage CQL alpha (cql_weight) sweep on LAFAN double kick. alpha = 5 is
# g1_wbt_kick2_hong_advantage_cql.sh and is not rerun. Paired with the kick2 CQL / AW-CQL alpha sweeps.
#   ALPHAS="3.0" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_kick2_hong_advantage_cql_alpha_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
ALPHAS="${ALPHAS:-1.0}"
require_file "${KICK2_H5}" "run g1_wbt_kick2_collect.sh first"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_lafan_kick2_hong_advantage_cql_${tag}" g1-29dof-wbt-lafan-kick2-hong-advantage-cql \
    algo:hong-advantage-cql --algo.config.cql-weight "${alpha}"
done
finish
