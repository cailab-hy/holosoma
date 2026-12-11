#!/usr/bin/env bash
# Shared helpers for the paper validation sweeps (validation/**/*.sh).
#
# Each leaf script calls `run_seeds <run_name> <exp> [extra tyro args...]`, which launches
# offline_train_agent.py once per seed with `--training.name <run_name>_seed<N>`, one run at
# a time (or JOBS at a time), and skips seeds whose final checkpoint already exists under
# logs/WholeBodyTracking/*-<run_name>_seed<N>-locomotion/.
#
# Environment overrides (all optional):
#   SEEDS="1 2 3"        seeds to run (each leaf script sets its paper default)
#   JOBS=1               concurrent runs (an offline run needs roughly 10-18 GB of GPU memory)
#   SIMULATOR=isaacsim   simulator:<...> subcommand
#   LOGGER=wandb         logger:<...> subcommand (wandb | disabled)
#   EXTRA_ARGS=""        appended verbatim to every command, e.g. "--training.num-envs 1024"
#   DRY_RUN=1            print the commands without running them
#   FORCE=1              rerun even if the final checkpoint exists
#   FINAL_STEP=100000    checkpoint step that marks a finished run
#   ENTRY=...            training entry point (default: offline_train_agent.py)
#   RUN_LOG_DIR=...      where per-run console logs go (default: validation/logs)
#   GPU_FREE_MB=0        before each launch wait until at least this much GPU memory is free and every
#                        running trainer is older than GPU_SETTLE_S (default 600 s; a run reaches its
#                        peak memory a few minutes after start). 0 disables the gate.
#   MAX_TRAINERS=0       with the gate: also wait until fewer than this many trainers run (0 = no limit)
#   EVAL_GPU_FREE_MB=0   the same gate for eval_seeds (post-hoc checkpoint evaluation)
set -euo pipefail

VALIDATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOLOSOMA_ROOT="$(cd "${VALIDATION_DIR}/.." && pwd)"
ENTRY="${ENTRY:-src/holosoma/holosoma/offline_train_agent.py}"
SIMULATOR="${SIMULATOR:-isaacsim}"
LOGGER="${LOGGER:-wandb}"
JOBS="${JOBS:-1}"
GPU_FREE_MB="${GPU_FREE_MB:-0}"
GPU_SETTLE_S="${GPU_SETTLE_S:-600}"
MAX_TRAINERS="${MAX_TRAINERS:-0}"
EVAL_GPU_FREE_MB="${EVAL_GPU_FREE_MB:-0}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
FINAL_STEP="${FINAL_STEP:-100000}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
RUN_LOG_DIR="${RUN_LOG_DIR:-${VALIDATION_DIR}/logs}"
TRAIN_LOG_ROOT="${TRAIN_LOG_ROOT:-${HOLOSOMA_ROOT}/logs/WholeBodyTracking}"

# Datasets (paths relative to the repo root, as the experiment configs expect).
G1_H5="offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5"
LAFAN_H5="offline_data/g1_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5"
KICK_H5="offline_data/g1_29dof_wbt_lafan_kick_fastsac_1m_episode_env256_dataset.h5"
KICK2_H5="offline_data/g1_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5"
# AgiBot X2 Ultra (validation/optional/x2_wbt_fastsac_collect.sh writes them)
X2_H5="offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5"
X2_KICK2_H5="offline_data/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5"
X2_DANCE1_H5="offline_data/x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5"

FAIL_FILE="$(mktemp -t holosoma_validation_failed.XXXXXX)"
trap 'rm -f "${FAIL_FILE}"' EXIT

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

activate_env() {
  cd "${HOLOSOMA_ROOT}"
  if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME:-hssim}" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "${HOLOSOMA_ROOT}/scripts/source_isaacsim_setup.sh"
    set -u
  fi
  export OMNI_KIT_ACCEPT_EULA=1
  # Repo-local wandb account (see scripts/source_isaacsim_setup.sh); also applied when hssim was already active.
  if [[ -f "${HOLOSOMA_ROOT}/.wandb.env" ]]; then
    set -a; . "${HOLOSOMA_ROOT}/.wandb.env"; set +a
    log "wandb: repo-local account from .wandb.env (entity: ${WANDB_ENTITY:-<key default>})"
  fi
}

require_file() {  # <path> <hint>
  if [[ ! -f "$1" ]]; then
    log "missing required file: $1"
    log "  $2"
    exit 1
  fi
}

ensure_epq_sidecar() {  # <h5> [extra args for scripts/epq_precompute_is_weight.py]
  local h5="$1"; shift
  local out="${h5}.epq_is_weight.npz"
  if [[ -f "${out}" ]]; then return 0; fi
  log "EPQ IS-weight sidecar missing, computing: ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/epq_precompute_is_weight.py ${h5} $*"; return 0; fi
  python scripts/epq_precompute_is_weight.py "${h5}" "$@"
}

ensure_env_spec() {  # <exp> [tyro overrides...]  environment spec of simulator-free offline training (training.sim_free),
  # captured once per environment config with the simulator (scripts/capture_offline_env_spec.py)
  local exp="$1"; shift
  local -a args extra
  # shellcheck disable=SC2206
  extra=(${EXTRA_ARGS})
  args=("exp:${exp}" "simulator:${SIMULATOR}" "$@" "${extra[@]}")
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/capture_offline_env_spec.py ${args[*]}"; return 0; fi
  if python scripts/capture_offline_env_spec.py "${args[@]}" --check > /dev/null 2>&1; then return 0; fi
  log "env spec missing, capturing with the simulator: ${exp}"
  wait_gpu_headroom 4000
  startup_lock
  python scripts/capture_offline_env_spec.py "${args[@]}" || { log "[FAIL] env spec ${exp}"; return 1; }
}

ensure_acl_sidecar() {  # <h5>
  local h5="$1" out="$1.acl_quality.npz"
  if [[ -f "${out}" ]]; then return 0; fi
  log "ACL quality sidecar missing, computing: ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/acl_precompute_quality.py ${h5}"; return 0; fi
  python scripts/acl_precompute_quality.py "${h5}"
}

ensure_aw_sidecar() {  # <h5> <H> <out>
  local h5="$1" horizon="$2" out="$3"
  if [[ -f "${out}" ]]; then return 0; fi
  log "AW weight sidecar missing, computing (H=${horizon}): ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/aw_precompute_weights.py ${h5} --H ${horizon} --out ${out}"; return 0; fi
  python scripts/aw_precompute_weights.py "${h5}" --H "${horizon}" --out "${out}"
}

ensure_aw_sidecar_global() {  # <h5> <H> <out>   global-baseline control (ignores phase)
  local h5="$1" horizon="$2" out="$3"
  if [[ -f "${out}" ]]; then return 0; fi
  log "AW global-baseline sidecar missing, computing (H=${horizon}): ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/aw_precompute_weights.py ${h5} --H ${horizon} --baseline global --out ${out}"; return 0; fi
  python scripts/aw_precompute_weights.py "${h5}" --H "${horizon}" --baseline global --out "${out}"
}

ensure_vh_sidecar() {  # <h5> <H>   frozen V_H baseline ablation: writes <h5>.aw_weights.H<H>.vh.npz and .vh_presigma.npz
  local h5="$1" horizon="$2"
  local out="${h5}.aw_weights.H${horizon}.vh.npz"
  if [[ -f "${out}" && -f "${out/.vh.npz/.vh_presigma.npz}" ]]; then return 0; fi
  require_file "${h5}.aw_weights.H${horizon}.npz" "PRe sidecar needed for the shared G^H / sigma: run ensure_aw_sidecar first"
  log "V_H baseline sidecars missing, fitting cross-fitted V_H (H=${horizon}): ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/vh_precompute_weights.py ${h5} --H ${horizon} --pre ${h5}.aw_weights.H${horizon}.npz"; return 0; fi
  python scripts/vh_precompute_weights.py "${h5}" --H "${horizon}" --pre "${h5}.aw_weights.H${horizon}.npz"
}

ensure_oper_sidecar() {  # <h5> <mode: odpr|ess|raw> <out>   ODPR-CQL weight sidecar built from OPER-A seeds 1-3
  local h5="$1" mode="$2" out="$3" seed
  if [[ -f "${out}" ]]; then return 0; fi
  local -a opers=() extra=()
  for seed in 1 2 3; do
    require_file "${h5}.oper_a.seed${seed}.npz" "run: python scripts/oper_precompute_weights.py ${h5} --seed ${seed} --out ${h5}.oper_a.seed${seed}.npz"
    opers+=("${h5}.oper_a.seed${seed}.npz")
  done
  [[ "${mode}" == "ess" ]] && extra=(--match-ess "${h5}.aw_weights.H50.npz")
  log "OPER-A sidecar missing, building (mode=${mode}): ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/odpr_make_sidecar.py --oper ${opers[*]} --mode ${mode} ${extra[*]} --out ${out}"; return 0; fi
  python scripts/odpr_make_sidecar.py --oper "${opers[@]}" --mode "${mode}" "${extra[@]}" --out "${out}"
}

ensure_aw_sidecar_bins() {  # <h5> <H> <K> <out>   phase-baseline sidecar with K progress bins (bin-count sensitivity)
  local h5="$1" horizon="$2" k="$3" out="$4"
  if [[ -f "${out}" ]]; then return 0; fi
  log "AW sidecar with ${k} bins missing, computing (H=${horizon}): ${out}"
  if [[ "${DRY_RUN}" == "1" ]]; then echo "python scripts/aw_precompute_weights.py ${h5} --H ${horizon} --n-bins ${k} --out ${out}"; return 0; fi
  python scripts/aw_precompute_weights.py "${h5}" --H "${horizon}" --n-bins "${k}" --out "${out}"
}

run_finished() {  # <run_name>  -> 0 if a run dir with the final checkpoint exists
  local name="$1" d step5 step7
  step5="$(printf 'model_%05d.pt' "${FINAL_STEP}")"
  step7="$(printf 'model_%07d.pt' "${FINAL_STEP}")"
  for d in "${TRAIN_LOG_ROOT}"/*-"${name}"-locomotion; do
    [[ -d "${d}" ]] || continue
    if [[ -f "${d}/${step5}" || -f "${d}/${step7}" ]]; then return 0; fi
  done
  return 1
}

_launch() {  # <run_name> <log> <cmd...>
  local run="$1" logfile="$2"; shift 2
  if "$@" > "${logfile}" 2>&1 && run_finished "${run}"; then
    log "[done] ${run}"
  else
    log "[FAIL] ${run} (see ${logfile})"
    echo "${run}" >> "${FAIL_FILE}"
  fi
}

gpu_headroom() {  # <mb> -> 0 when at least <mb> MiB of GPU memory is free and no trainer is still starting up
  local need="$1" used total age
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ',')
  [[ $((total - used)) -ge "${need}" ]] || return 1
  local -a ages=()
  mapfile -t ages < <(pgrep -f 'holosoma/(offline_train_agent|train_agent|offline_eval_checkpoints)\.py' | xargs -r ps -o etimes= -p 2>/dev/null)
  if [[ "${MAX_TRAINERS}" -gt 0 && "${#ages[@]}" -ge "${MAX_TRAINERS}" ]]; then return 1; fi
  for age in "${ages[@]}"; do
    [[ "${age}" -ge "${GPU_SETTLE_S}" ]] || return 1
  done
  return 0
}

wait_gpu_headroom() {  # <mb>  block until gpu_headroom holds twice, 60 s apart
  local need="$1"
  if [[ "${need}" -le 0 || "${DRY_RUN}" == "1" ]]; then return 0; fi
  if gpu_headroom "${need}"; then return 0; fi
  log "waiting for ${need} MiB of free GPU memory$([[ "${MAX_TRAINERS}" -gt 0 ]] && echo ", fewer than ${MAX_TRAINERS} trainers") and no trainer younger than ${GPU_SETTLE_S} s"
  until gpu_headroom "${need}" && sleep 60 && gpu_headroom "${need}"; do sleep 60; done
  log "GPU headroom available"
}

startup_lock() {  # serialise run start-ups across lanes for ~2 min (IsaacSim URDF->USD conversion writes a shared dir)
  exec 9>"${RUN_LOG_DIR}/.startup.lock"
  flock 9
  ( sleep 120 & )   # inherits fd 9 and keeps the lock until it exits; not a job of this shell, so "wait -n" in run_seeds only sees runs
  exec 9>&-
}

run_seeds() {  # <run_name> <exp> [extra tyro args...]
  local name="$1" exp="$2"; shift 2
  local seed run logfile active=0
  local -a cmd extra
  # shellcheck disable=SC2206
  extra=(${EXTRA_ARGS})
  mkdir -p "${RUN_LOG_DIR}"
  for seed in ${SEEDS}; do
    run="${name}_seed${seed}"
    if [[ "${FORCE}" != "1" ]] && run_finished "${run}"; then
      log "[skip] ${run} (final checkpoint model_${FINAL_STEP} exists)"
      continue
    fi
    cmd=(python "${ENTRY}" "exp:${exp}" "simulator:${SIMULATOR}" "logger:${LOGGER}"
         --training.seed "${seed}" --training.name "${run}" "$@" "${extra[@]}")
    logfile="${RUN_LOG_DIR}/${run}.$(date +%Y%m%d_%H%M%S).log"
    log "[run ] ${run}: ${cmd[*]}"
    [[ "${DRY_RUN}" == "1" ]] && continue
    wait_gpu_headroom "${GPU_FREE_MB}"
    startup_lock
    if [[ "${JOBS}" -gt 1 ]]; then
      _launch "${run}" "${logfile}" "${cmd[@]}" &
      active=$((active + 1))
      if [[ ${active} -ge ${JOBS} ]]; then wait -n; active=$((active - 1)); fi
    else
      # exit status alone is not enough: a crash during setup can still exit 0 (watchdog), so
      # a run only counts as done when its final checkpoint exists.
      if "${cmd[@]}" 2>&1 | tee "${logfile}" && run_finished "${run}"; then
        log "[done] ${run}"
      else
        log "[FAIL] ${run} (see ${logfile})"
        echo "${run}" >> "${FAIL_FILE}"
      fi
    fi
  done
  wait
}

run_dir_of() {  # <run_name> -> the latest run dir of <run_name> that holds the final checkpoint
  local name="$1" d step5 step7 found=""
  step5="$(printf 'model_%05d.pt' "${FINAL_STEP}")"
  step7="$(printf 'model_%07d.pt' "${FINAL_STEP}")"
  for d in "${TRAIN_LOG_ROOT}"/*-"${name}"-locomotion; do
    [[ -d "${d}" ]] || continue
    if [[ -f "${d}/${step5}" || -f "${d}/${step7}" ]]; then found="${d}"; fi
  done
  [[ -n "${found}" ]] && echo "${found}"
}

eval_seeds() {  # <run_name> [offline_eval_checkpoints.py args...]  post-hoc evaluation of the finished runs of every seed
  local name="$1"; shift
  local seed run d logfile
  mkdir -p "${RUN_LOG_DIR}"
  for seed in ${SEEDS}; do
    run="${name}_seed${seed}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      log "[eval] ${run}: python src/holosoma/holosoma/offline_eval_checkpoints.py <run dir of ${run}> --skip-existing $*"
      continue
    fi
    d="$(run_dir_of "${run}")" || { log "[FAIL] eval ${run}: no finished run"; echo "eval ${run}" >> "${FAIL_FILE}"; continue; }
    if [[ -f "${d}/posthoc_eval.json" ]] && grep -q "\"${FINAL_STEP}\"" "${d}/posthoc_eval.json"; then
      log "[skip] eval ${run} (posthoc_eval.json already has step ${FINAL_STEP})"   # evaluations run in step order
      continue
    fi
    logfile="${RUN_LOG_DIR}/${run}.posthoc_eval.$(date +%Y%m%d_%H%M%S).log"
    log "[eval] ${run}: python src/holosoma/holosoma/offline_eval_checkpoints.py ${d} --skip-existing $*"
    wait_gpu_headroom "${EVAL_GPU_FREE_MB}"
    startup_lock
    if python src/holosoma/holosoma/offline_eval_checkpoints.py "${d}" --skip-existing "$@" > "${logfile}" 2>&1; then
      log "[done] eval ${run}"
    else
      log "[FAIL] eval ${run} (see ${logfile})"
      echo "eval ${run}" >> "${FAIL_FILE}"
    fi
  done
}

run_scripts() {  # <script.sh>...  run leaf scripts sequentially, keep going on failure
  local s
  for s in "$@"; do
    log "===== $(basename "${s}") ====="
    if ! bash "${s}"; then echo "$(basename "${s}")" >> "${FAIL_FILE}"; fi
  done
}

finish() {
  if [[ -s "${FAIL_FILE}" ]]; then
    log "FAILED runs:"; sed 's/^/  /' "${FAIL_FILE}"
    exit 1
  fi
  log "all runs finished (or skipped)"
}
