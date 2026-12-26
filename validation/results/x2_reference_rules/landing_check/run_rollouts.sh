#!/usr/bin/env bash
# Landing-check rollouts of the confirmed X2 teachers (IsaacSim, one after another, 64 envs each, about 1 min of GPU each).
# Repo root: bash validation/results/x2_reference_rules/landing_check/run_rollouts.sh   (ORDER="kick2" picks motions, FORCE=1 redoes)
# The run of a motion is the newest logs/WholeBodyTracking/*-<default run name>_seed${SEED:-1}-locomotion.
set -uo pipefail
cd /home/cai/holosoma
source scripts/source_isaacsim_setup.sh >/dev/null 2>&1
L=validation/results/x2_reference_rules/landing_check
W=logs/WholeBodyTracking
declare -A NAME=(
  [kick2]="x2_ultra_29dof_wbt_lafan_kick2_fast_sac_episode_data"
  [largebox]="x2_ultra_29dof_wbt_fast_sac_episode_data"
  [dance1]="x2_ultra_29dof_wbt_lafan_dance1_fast_sac_episode_data"
)
for name in ${ORDER:-kick2 largebox dance1}; do
  run="$(ls -d $W/*-"${NAME[$name]}_seed${SEED:-1}"-locomotion 2>/dev/null | tail -1)"
  [[ "$name" == kick2 ]] && name=kick2_k1flat115r_s1      # since 2026-12-26 the default teacher; rollouts/kick2.npz stays the k070s teacher
  ck="$run/model_${ITER:-0010000}.pt"
  if [[ ! -f "$ck" ]]; then echo "[miss] $name: $ck"; continue; fi
  if [[ -f "$L/rollouts/$name.npz" && "${FORCE:-0}" != "1" ]]; then echo "[skip] $name"; continue; fi
  echo "[run ] $name $(date +%T) $ck"
  timeout 1200 python -B $L/measure_wbt_rollout.py --checkpoint "$ck" --out "$L/rollouts/$name.npz" --num-envs "${ENVS:-64}" > "$L/logs/$name.log" 2>&1
  echo "[done] $name exit=$? $(date +%T)"
done
echo "[all done] $(date +%T)"
