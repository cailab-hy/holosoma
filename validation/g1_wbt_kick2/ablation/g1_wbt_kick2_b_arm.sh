#!/usr/bin/env bash
# kick2 weight placement: B-arm / dataset-action-only (LSE - w Q_D), same PRe sidecar and hyperparameters as AW-CQL. Seeds 1-5.
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
activate_env
require_file "${KICK2_H5}.aw_weights.npz" "run: python scripts/aw_precompute_weights.py ${KICK2_H5}"
run_seeds g1_29dof_wbt_lafan_kick2_b_arm g1-29dof-wbt-lafan-kick2-b-arm
finish
