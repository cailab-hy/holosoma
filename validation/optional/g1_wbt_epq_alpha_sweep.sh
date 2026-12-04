#!/usr/bin/env bash
# EPQ (Exclusively Penalized Q-learning) over motions and conservative weights alpha (= cql_weight).
#   MOTIONS="largebox kick2 dance1" ALPHAS="5.0" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_epq_alpha_sweep.sh
# alpha=5 runs are named <prefix>_epq (the common-setting main row), other alphas <prefix>_epq_alpha<a>.
# EPQ-specific knobs default to the official *-full-replay-v2 settings; override with EXTRA_ARGS, e.g.
#   EXTRA_ARGS="--algo.config.epq-tau 1.5" ...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
ALPHAS="${ALPHAS:-5.0}"
MOTIONS="${MOTIONS:-largebox kick2 dance1}"
activate_env
for motion in ${MOTIONS}; do
  case "${motion}" in
    largebox) h5="${G1_H5}";    prefix="g1_29dof_wbt";              exp="g1-29dof-wbt-epq" ;;
    kick2)    h5="${KICK2_H5}"; prefix="g1_29dof_wbt_lafan_kick2";  exp="g1-29dof-wbt-lafan-kick2-epq" ;;
    dance1)   h5="${LAFAN_H5}"; prefix="g1_29dof_wbt_lafan_dance1"; exp="g1-29dof-wbt-lafan-dance1-epq" ;;
    *) echo "unknown motion ${motion}"; exit 1 ;;
  esac
  ensure_epq_sidecar "${h5}"
  for alpha in ${ALPHAS}; do
    if [[ "${alpha}" == "5.0" || "${alpha}" == "5" ]]; then name="${prefix}_epq"; else name="${prefix}_epq_alpha${alpha/./p}"; fi
    run_seeds "${name}" "${exp}" --algo.config.cql-weight "${alpha}"
  done
done
finish
