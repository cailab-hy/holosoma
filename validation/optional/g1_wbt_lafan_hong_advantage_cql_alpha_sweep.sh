#!/usr/bin/env bash
# LAFAN dance1 Hong-AW CQL conservative-weight sweep: ALPHAS="1.0" SEEDS="1 2 3 4 5"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
ALPHAS="${ALPHAS:-1.0}"
require_file "${LAFAN_H5}" "collect the LAFAN dance1 dataset first"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_lafan_dance1_hong_advantage_cql_${tag}" g1-29dof-wbt-lafan-dance1-hong-advantage-cql \
    algo:hong-advantage-cql --algo.config.cql-weight "${alpha}"
done
finish
