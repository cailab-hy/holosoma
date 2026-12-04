#!/usr/bin/env bash
# LAFAN dance1 AW-CQL (PRe-CQL) conservative-weight sweep: ALPHAS="1.0 3.0" SEEDS="1 2 3 4 5"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
ALPHAS="${ALPHAS:-1.0 3.0}"
activate_env
require_file "${LAFAN_H5}.aw_weights.npz" "run: python scripts/aw_precompute_weights.py ${LAFAN_H5}"
for alpha in ${ALPHAS}; do
  tag="alpha${alpha/./p}"
  run_seeds "g1_29dof_wbt_lafan_dance1_aw_cql_${tag}" g1-29dof-wbt-lafan-dance1-aw-cql --algo.config.cql-weight "${alpha}"
done
finish
