#!/usr/bin/env bash
# Record evaluation videos (1 env) of the best PRe-CQL checkpoint per motion.
#   bash scripts/record_best_videos.sh                 # all three motions
#   bash scripts/record_best_videos.sh kick2           # one motion: largebox | dance1 | kick2
#   WIDTH=1920 HEIGHT=1080 REPEATS=3 bash scripts/record_best_videos.sh dance1
#   SEED=2 REPEATS=1 bash scripts/record_best_videos.sh largebox   # other episode seed (repeat r uses SEED+r-1)
#   CAM_OFFSET="[2.5,2.5,1.0]" bash scripts/record_best_videos.sh kick2   # camera further away (python list syntax)
#   EXTRA="--training.max-eval-steps 2000" bash scripts/record_best_videos.sh kick2            # any extra eval overrides
# Camera: cartesian follow-cam on the pelvis (offset CAM_OFFSET, aimed at the pelvis); command overlay off.
# Each repeat is one episode with a different seed and is saved as its own mp4 under videos/<motion>/.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set +u; source scripts/source_isaacsim_setup.sh; set -u
export OMNI_KIT_ACCEPT_EULA=1
# Hold the validation start-up lock for the whole recording: queued training runs (validation/common.sh
# run_seeds) wait instead of starting while this eval holds GPU memory (a start-up during recording OOMs).
mkdir -p validation/logs
exec 9>validation/logs/.startup.lock
echo "[$(date +%T)] waiting for the start-up lock (a training run may be starting)..."
flock 9
echo "[$(date +%T)] lock acquired; new training runs wait until recording finishes"
WIDTH="${WIDTH:-1280}"; HEIGHT="${HEIGHT:-720}"; REPEATS="${REPEATS:-5}"; SEED="${SEED:-1}"
CAM_OFFSET="${CAM_OFFSET:-[1.7,1.7,0.6]}"; EXTRA="${EXTRA:-}"
L=logs/WholeBodyTracking
declare -A CKPT=(
  # PRe-CQL alpha=1 seed3, 100k (eval success at this checkpoint 87.1%)
  [largebox]="$L/20261001_112631-g1_29dof_wbt_aw_cql_H50_alpha1p0_seed3-locomotion/model_0100000.pt"
  # PRe-CQL alpha=5 seed1, 100k (98.0%)
  [dance1]="$L/20260917_081155-g1_29dof_wbt_lafan_dance1_aw_cql_seed1-locomotion/model_0100000.pt"
  # PRe-CQL alpha=1 seed3, best checkpoint 76k (93.4%)
  [kick2]="$L/20261012_202557-g1_29dof_wbt_lafan_kick2_aw_cql_alpha1p0_seed3-locomotion/model_0076000.pt"
)
MOTIONS=("$@"); [[ ${#MOTIONS[@]} -eq 0 ]] && MOTIONS=(largebox dance1 kick2)
for m in "${MOTIONS[@]}"; do
  ckpt="${CKPT[$m]:-}"; [[ -f "${ckpt}" ]] || { echo "unknown motion or missing checkpoint: $m"; continue; }
  out="videos/${m}"; mkdir -p "${out}"
  echo "[$(date +%T)] ${m}: ${ckpt} -> ${out}/"
  python src/holosoma/holosoma/eval_agent.py --checkpoint "${ckpt}" simulator:isaacsim logger:disabled \
    --logger.video.enabled True --logger.video.interval 1 --logger.video.upload-to-wandb False \
    --logger.video.save-dir "${out}" --logger.video.width "${WIDTH}" --logger.video.height "${HEIGHT}" \
    --training.num-envs 1 --training.eval-num-envs 1 --training.eval-num-episodes 1 \
    --training.eval-num-repeats "${REPEATS}" --training.export-onnx False \
    --algo.config.use-gpu-cache False --training.seed "${SEED}" \
    --logger.video.show-command-overlay False --simulator.config.debug-viz False ${EXTRA} \
    logger.video.camera:cartesian-camera-config \
    --logger.video.camera.offset "${CAM_OFFSET}" --logger.video.camera.target-offset "[0.0,0.0,0.0]" 2>&1 \
    | grep -a --line-buffered -E "Eval Repeat\]|Eval Summary\]|saved video|Traceback|Error"
done
