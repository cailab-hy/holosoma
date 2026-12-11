#!/usr/bin/env bash
# AgiBot X2 Ultra locomotion (velocity-command walking), FastSAC, with the current robot config (soft gains).
# Preset: exp:x2-ultra-29dof-fast-sac (src/holosoma/holosoma/config_values/loco/x2/), a port of the G1 FastSAC
# loco preset plus two foot-impact penalties (penalty_feet_landing_vel, penalty_feet_contact_force); see
# validation/results/x2_loco/foot_impact/README.md for why.
#   SEEDS=1 bash validation/optional/x2_loco_fast_sac.sh       (DRY_RUN=1 prints the command)
# Extra CLI arguments can be passed through EXTRA_ARGS (e.g. EXTRA_ARGS="--training.num-envs 2048").
set -euo pipefail
ENTRY="${ENTRY:-src/holosoma/holosoma/train_agent.py}"
SEEDS="${SEEDS:-1}"
FINAL_STEP="${FINAL_STEP:-50000}"
# Loco runs log to logs/<training.project>, not logs/WholeBodyTracking (the common.sh default used to detect finished runs).
TRAIN_LOG_ROOT="${TRAIN_LOG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/logs/hv-x2-manager}"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
activate_env
run_seeds "x2_ultra_29dof_loco_fast_sac" "x2-ultra-29dof-fast-sac"
finish
