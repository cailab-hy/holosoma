#!/usr/bin/env bash
# BC over motions with the common evaluation protocol (4096 eval episodes, i.e. --training.num-envs 4096).
#   MOTIONS="largebox kick2 dance1" SEEDS="1 2 3 4 5" bash validation/optional/g1_wbt_bc_motions.sh
# The original largebox BC runs (2026-09) used num_envs=512 (512 eval episodes); pass FORCE=1 to re-run them.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
MOTIONS="${MOTIONS:-largebox kick2 dance1}"
activate_env
for motion in ${MOTIONS}; do
  case "${motion}" in
    largebox) name="g1_29dof_wbt_bc";              exp="g1-29dof-wbt-bc" ;;
    kick2)    name="g1_29dof_wbt_lafan_kick2_bc";  exp="g1-29dof-wbt-lafan-kick2-bc" ;;
    dance1)   name="g1_29dof_wbt_lafan_dance1_bc"; exp="g1-29dof-wbt-lafan-dance1-bc" ;;
    *) echo "unknown motion ${motion}"; exit 1 ;;
  esac
  run_seeds "${name}" "${exp}" --training.num-envs 4096
done
finish
