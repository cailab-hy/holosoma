#!/usr/bin/env bash
# Cross-motion table (LAFAN dance1): Hong-Advantage CQL (Hong et al. ICLR 2023 trajectory AW sampling,
# temperature 0.2, CQL objective unchanged, cql_weight 5), seeds 1-5. Paired with g1_wbt_lafan_cql.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
require_file "${LAFAN_H5}" "collect the LAFAN dance1 dataset first"
run_seeds g1_29dof_wbt_lafan_dance1_hong_advantage_cql g1-29dof-wbt-lafan-dance1-hong-advantage-cql algo:hong-advantage-cql --algo.config.cql-weight 5.0
finish
