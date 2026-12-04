#!/usr/bin/env bash
# ACL-QL v2 (per-sample w_mu*Q, NLL behavior policy) conservative-reference-alpha sweep over motions.
#   MOTIONS="largebox kick2 dance1" ALPHAS="1.0" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_acl_ql_v2_alpha_sweep.sh
# alpha enters ACL-QL only through the Eq. (21) surrogate (the critic term has no alpha prefactor).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
ALPHAS="${ALPHAS:-1.0}"
MOTIONS="${MOTIONS:-largebox kick2 dance1}"
activate_env
for motion in ${MOTIONS}; do
  case "${motion}" in
    largebox) h5="${G1_H5}";    prefix="g1_29dof_wbt";              exp="g1-29dof-wbt-acl-ql" ;;
    kick2)    h5="${KICK2_H5}"; prefix="g1_29dof_wbt_lafan_kick2";  exp="g1-29dof-wbt-lafan-kick2-acl-ql" ;;
    dance1)   h5="${LAFAN_H5}"; prefix="g1_29dof_wbt_lafan_dance1"; exp="g1-29dof-wbt-lafan-dance1-acl-ql" ;;
    *) echo "unknown motion ${motion}"; exit 1 ;;
  esac
  ensure_acl_sidecar "${h5}"
  for alpha in ${ALPHAS}; do
    tag="alpha${alpha/./p}"
    run_seeds "${prefix}_acl_ql_v2_${tag}" "${exp}" \
      --algo.config.cql-weight "${alpha}" \
      --algo.config.acl-per-sample-weighting True \
      --algo.config.acl-behavior-bc-loss nll
  done
done
finish
