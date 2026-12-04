#!/usr/bin/env bash
# kick2 frozen V_H baseline: learned, cross-fitted V_H(s, kappa) in place of the phase-bin baseline; same downstream as PRe. Seeds 1-5.
#   VH_SIGMA=recomputed (default, sigma of the V_H residual) | pre (PRe sigma)
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
VH_SIGMA="${VH_SIGMA:-recomputed}"
activate_env
case "${VH_SIGMA}" in
  recomputed) SIDECAR="${KICK2_H5}.aw_weights.H50.vh.npz"; TAG="aw_cql_H50_vh" ;;
  pre)        SIDECAR="${KICK2_H5}.aw_weights.H50.vh_presigma.npz"; TAG="aw_cql_H50_vh_presigma" ;;
  *) echo "VH_SIGMA must be recomputed or pre"; exit 1 ;;
esac
require_file "${SIDECAR}" "run: python scripts/vh_precompute_weights.py ${KICK2_H5} --H 50 --pre ${KICK2_H5}.aw_weights.H50.npz --out-dir validation/results/vh_baseline_kick2"
run_seeds "g1_29dof_wbt_lafan_kick2_${TAG}" g1-29dof-wbt-lafan-kick2-aw-cql algo:aw-cql --algo.config.aw-weights-path "${SIDECAR}"
finish
