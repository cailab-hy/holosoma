#!/usr/bin/env bash
# kick2 Asym-CQL: asymmetric w+/w- weights (scripts/asym_precompute_weights.py on the kick2 PRe sidecar). Seeds 1-5.
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
require_file "${KICK2_H5}.asym_weights.npz" "run: python scripts/asym_precompute_weights.py ${KICK2_H5}"
run_seeds g1_29dof_wbt_lafan_kick2_asym_cql g1-29dof-wbt-lafan-kick2-asym-cql
finish
