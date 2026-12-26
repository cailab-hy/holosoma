#!/usr/bin/env bash
# One checkpoint of a renamed k070s run and one of a pilot that now stands under the default name, evaluated again after the switch (4096 robots): same clip, same values as before? Goes through the shared GPU gate.
set -uo pipefail
cd /home/cai/holosoma
D=validation/results/x2_reference_rules/kick2_default_20261226; W=logs/WholeBodyTracking; LOCK=validation/logs/.startup.lock; mkdir -p $D/test_eval
set +u; source scripts/source_isaacsim_setup.sh >/dev/null 2>&1; set -u; export OMNI_KIT_ACCEPT_EULA=1
for r in x2_ultra_29dof_wbt_lafan_kick2_k070s_cql_seed2 x2_ultra_29dof_wbt_lafan_kick2_aw_cql_alpha2p0_seed1; do
  d="$(ls -d $W/*-$r-locomotion | tail -1)"; o="$PWD/$D/test_eval/$r"; mkdir -p "$o"
  exec 9>$LOCK; flock 9; until python3 -B validation/optional/gpu_jobs.py --need-mb 11000 --max-jobs 3 --settle 0 >/dev/null; do sleep 5; done; ( sleep 100 >/dev/null 2>&1 & ); exec 9>&-
  echo "[$(date +%T)] $r"; WANDB_MODE=disabled python src/holosoma/holosoma/offline_eval_checkpoints.py "$PWD/$d" --last 0 --every 0 --steps 95000 --out-dir "$o" --num-envs 4096 > "$o/log.txt" 2>&1; echo "[$(date +%T)] exit $?"
  grep -a -m 3 -oE "[^ ]*fight1_subject3[^ ]*npz|motion.{0,40}[0-9]+ frames" "$o/log.txt" | sort | uniq -c | head -3
  python3 - "$d" "$o" <<'PY'
import json, sys
K = "Eval/stop_reason_percent/motion_ends"; a = json.load(open(sys.argv[1] + "/posthoc_eval.json"))["evals"]["95000"]; b = json.load(open(sys.argv[2] + "/posthoc_eval.json"))["evals"]["95000"]
print("   completion at 95000: before", round(a.get(K, 0.0), 2), "| now", round(b.get(K, 0.0), 2), "| episodes", a.get("Eval/num_episodes"), b.get("Eval/num_episodes"), "| mean length", round(a.get("Eval/episode_length_mean", a.get("Eval/ep_len_mean", 0)) or 0, 1), round(b.get("Eval/episode_length_mean", b.get("Eval/ep_len_mean", 0)) or 0, 1))
PY
done
