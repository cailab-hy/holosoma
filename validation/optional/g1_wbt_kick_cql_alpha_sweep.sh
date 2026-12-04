#!/usr/bin/env bash
# Optional: CQL alpha (cql_weight) sweep on LAFAN single kick. alpha = 5 is g1_wbt_kick_cql.sh and is not rerun.
# alpha = 0 skips the conservative term entirely (plain offline SAC on the same critic/actor setup).
#   ALPHAS="0.0" SEEDS="1 2 3" bash validation/optional/g1_wbt_kick_cql_alpha_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
ALPHAS="${ALPHAS:-1.0}"
require_file "${KICK_H5}" "collect the LAFAN single kick dataset first"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_lafan_kick_cql_${tag}" g1-29dof-wbt-lafan-kick-cql algo:cql --algo.config.cql-weight "${alpha}"
done
finish
