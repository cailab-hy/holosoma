#!/usr/bin/env bash
# X2 alpha grid split over three PCs (2026-12-11; defaults, order and the commands for the other PCs renewed 2026-12-26).
# Same grid as G1: alpha {0.3, 1, 2, 3, 5} x seeds 1-5 for CQL, PRe-CQL (aw_cql), Hong-AW CQL, EPQ and ACL-QL v2, plus BC
# and IQL with seeds 1-5, on the three X2 datasets under their default names:
#   x2_kick2     since 2026-12-26: kick 1 at 1.15x, landing of kick 2 repaired (clip 29f20bba, 2,516,114 rows).
#                Before: k070s (clip 746b76f2, 2,515,170 rows); its runs and data keep the tag k070s
#   x2_largebox  since 2026-12-21: lb_fwd_lw3 (clip 893cff69, 2,521,139 rows). Before: rules1210 (2,513,701 rows)
#   x2_dance1    rules1210 since 2026-12-11 (clip c59fb8b5, 2,514,554 rows)
# Order on every PC: 1. CQL and PRe-CQL of kick2 and largebox  2. their other methods  3. dance1.
# Training runs without the simulator (SIM_FREE=1, training.sim_free); every run is then evaluated on its last 10
# checkpoints (91k-100k) by offline_queue.sh as usual.
#
# A (motion, seed) block (25 CQL-family runs) always stays on one PC, so every method/alpha comparison within a seed
# is made on the same hardware.
#   main   RTX 6000 Ada 48 GB, 3 workers: kick2 and largebox seeds 1-3, dance1 seeds 1-2, BC/IQL of its blocks and of seed 5
#   r3090  RTX 3090 24 GB, 2 workers:     kick2 and largebox seed 4, dance1 seeds 3-4, BC/IQL of its blocks
#   r7780  RTX 5000 Ada Laptop 16 GB, 1 worker: seed 5 of every motion (CQL family only)
#
#   bash validation/optional/x2_grid_pcs.sh jobs    <pc>       print the job lines of <pc>
#   bash validation/optional/x2_grid_pcs.sh check              clips, datasets, side files, env specs against x2_grid1211.md5
#   bash validation/optional/x2_grid_pcs.sh data    [dir]      main PC: the folder x2_grid_data for the SSD (hard links, no extra
#                                                              disk space) in [dir], ~/x2_grid1211_upload unless given
#   bash validation/optional/x2_grid_pcs.sh stop    <pc>       end the queue workers of this PC and the run each has open
#   bash validation/optional/x2_grid_pcs.sh prepare <pc> <dir> r3090 / r7780: put runs and data of an older default aside
#                                                              (renamed, nothing deleted), copy the data from <dir> (the
#                                                              folder x2_grid_data on the SSD), then check
#   bash validation/optional/x2_grid_pcs.sh renew   <pc> <SSD> r3090 / r7780: stop, prepare (from <SSD>/x2_grid_data), restart,
#                                                              then pack the results that are finished to <SSD>
#   bash validation/optional/x2_grid_pcs.sh start   <pc>       queue the whole list (STATE=validation/logs/x2_grid1226_<pc>) and
#                                                              start the workers in the background (nohup). The same after a
#                                                              stop, crash or reboot: finished runs and evals are skipped, runs
#                                                              that were open start over. (restart <pc> does the same)
#   bash validation/optional/x2_grid_pcs.sh status  <pc>       queue position, finished trainings and evaluations
#   bash validation/optional/x2_grid_pcs.sh pack    <pc> [dir] tar of the evaluated runs not packed before (eval results,
#                                                              config, events, checkpoints 91k-100k), written to [dir]
#                                                              (e.g. the SSD; not FAT32, the tar is tens of GB)
#   bash validation/optional/x2_grid_pcs.sh unpack  <tar>...   on the main PC: add the packed runs to logs/WholeBodyTracking
# DATASETS="x2_kick2 x2_largebox" limits every command to these motions and uses its own queue.
# Workers wait while MAX_TRAINERS (3 unless set) trainers/evaluations of any kind run, and while less than MIN_FREE_GB
# (20 unless set) of disk is free.
# Step-by-step guide per PC (Korean): validation/optional/x2_grid1211_README_ko.md
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
MANIFEST="${MANIFEST:-${HERE}/x2_grid1211.md5}"
GRID="x2_grid1226"
ALPHAS="5 3 2 1 0.3"
CQL_PAIR="cql aw_cql"
CQL_OTHER="hong_advantage_cql epq acl_ql_v2"
ALL_DATASETS="x2_kick2 x2_largebox x2_dance1"
DATASETS="${DATASETS:-${ALL_DATASETS}}"
for _d in ${DATASETS}; do [[ " ${ALL_DATASETS} " == *" ${_d} "* ]] || { echo "unknown dataset '${_d}' (${ALL_DATASETS})" >&2; exit 1; }; done
in_datasets() { [[ " ${DATASETS} " == *" $1 "* ]]; }

rows_of() {  # <dataset> -> rows of the present default data set (every trainer logs the count)
  case "$1" in x2_kick2) echo 2516114 ;; x2_largebox) echo 2521139 ;; x2_dance1) echo 2514554 ;; esac
}
old_tag() {  # <dataset> -> tag of the default before the present one
  case "$1" in x2_kick2) echo k070s ;; x2_largebox) echo rules1210 ;; esac
}
prefix_of() {  # <dataset> -> start of the run names
  case "$1" in x2_kick2) echo x2_ultra_29dof_wbt_lafan_kick2 ;; x2_largebox) echo x2_ultra_29dof_wbt ;; x2_dance1) echo x2_ultra_29dof_wbt_lafan_dance1 ;; esac
}
CELL='(bc|iql|cql|aw_cql|hong_advantage_cql|epq|acl_ql_v2)(_alpha[0-9]+p[0-9])?_seed[1-5]'

seeds_of() {  # <pc> <dataset>
  case "$1:$2" in
    main:x2_dance1)  echo "1 2" ;;
    main:*)          echo "1 2 3" ;;
    r3090:x2_dance1) echo "3 4" ;;
    r3090:*)         echo "4" ;;
    r7780:*)         echo "5" ;;
    *) echo "unknown pc '$1' (main, r3090, r7780)" >&2; return 1 ;;
  esac
}

pc_workers() {
  case "$1" in main) echo 3 ;; r3090) echo 2 ;; r7780) echo 1 ;; *) echo "unknown pc '$1' (main, r3090, r7780)" >&2; return 1 ;; esac
}

pc_jobs() {  # <pc>
  local pc="$1" dataset seed alpha algo
  pc_workers "${pc}" > /dev/null
  # 1. CQL and PRe-CQL of kick2 and largebox
  for alpha in ${ALPHAS}; do for seed in 1 2 3 4 5; do for dataset in x2_kick2 x2_largebox; do
    in_datasets "${dataset}" || continue
    [[ " $(seeds_of "${pc}" "${dataset}") " == *" ${seed} "* ]] || continue
    for algo in ${CQL_PAIR}; do echo "${seed} ${dataset} ${algo} ${alpha}"; done
  done; done; done
  # 2. the other methods of kick2 and largebox
  for seed in 1 2 3 4 5; do for dataset in x2_kick2 x2_largebox; do
    in_datasets "${dataset}" || continue
    [[ " $(seeds_of "${pc}" "${dataset}") " == *" ${seed} "* ]] || continue
    if [[ "${pc}" != r7780 ]]; then echo "${seed} ${dataset} bc -"; echo "${seed} ${dataset} iql -"; fi
    for alpha in ${ALPHAS}; do for algo in ${CQL_OTHER}; do echo "${seed} ${dataset} ${algo} ${alpha}"; done; done
  done; done
  if [[ "${pc}" == main ]]; then  # BC / IQL of the r7780 seed, which runs one job at a time
    for dataset in x2_kick2 x2_largebox; do in_datasets "${dataset}" && { echo "5 ${dataset} bc -"; echo "5 ${dataset} iql -"; }; done
  fi
  # 3. dance1
  if in_datasets x2_dance1; then
    for seed in $(seeds_of "${pc}" x2_dance1); do
      if [[ "${pc}" != r7780 ]]; then echo "${seed} x2_dance1 bc -"; echo "${seed} x2_dance1 iql -"; fi
      for alpha in ${ALPHAS}; do for algo in ${CQL_PAIR} ${CQL_OTHER}; do echo "${seed} x2_dance1 ${algo} ${alpha}"; done; done
    done
    [[ "${pc}" == main ]] && { echo "5 x2_dance1 bc -"; echo "5 x2_dance1 iql -"; }
  fi
  return 0
}

state_of() {  # one queue per PC, a separate one when DATASETS limits the grid (e.g. x2_grid1226_main_x2_largebox)
  if [[ "${DATASETS}" == "${ALL_DATASETS}" ]]; then echo "${ROOT}/validation/logs/${GRID}_$1"
  else echo "${ROOT}/validation/logs/${GRID}_$1_${DATASETS// /_}"; fi
}

dataset_of_run() {  # <run dir> -> dataset of a grid run under a default name, nothing for any other run
  local r="${1##*/}"
  r="${r#*-}"; r="${r%-locomotion}"
  if [[ "${r}" =~ ^x2_ultra_29dof_wbt_lafan_kick2_${CELL}$ ]]; then echo x2_kick2
  elif [[ "${r}" =~ ^x2_ultra_29dof_wbt_lafan_dance1_${CELL}$ ]]; then echo x2_dance1
  elif [[ "${r}" =~ ^x2_ultra_29dof_wbt_${CELL}$ ]]; then echo x2_largebox; fi
}

rows_in_log() {  # <run dir> -> data rows the trainer logged ("cache with N samples" / "(N samples")
  grep -a -o -m 1 -E '(cache with |\()[0-9]+ samples' "$1/train.log" 2>/dev/null | grep -o -E '[0-9]+' | head -n 1 || true
}

worker_pids() { pgrep -f '^([^ ]*/)?bash [^ ]*optional/offline_queue\.sh worker$' || true; }
tree_pids() {  # <pid>...  the processes and everything below them
  local p; for p in "$@"; do echo "${p}"; tree_pids $(pgrep -P "${p}" || true); done
}

right_pc() {  # <pc>  refuse when the GPU of this machine is not the one of <pc> (a copied command with the wrong name)
  local g; g="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  case "$1:${g}" in main:*"RTX 6000 Ada"*|r3090:*"RTX 3090"*|r7780:*"RTX 5000 Ada"*) return 0 ;; esac
  echo "this machine has '${g:-no GPU that nvidia-smi can see}', that is not ${1}: main = RTX 6000 Ada, r3090 = RTX 3090, r7780 = RTX 5000 Ada" >&2; exit 1
}

left_gb() {  # <pc> -> GB that the jobs of <pc> without a finished run still write (a run 2.2 GB, IQL 2.9, BC 0.3)
  local seed ds algo alpha al t=0
  while read -r seed ds algo alpha; do
    al=""; if [[ "${alpha}" != - && "${alpha}" != 5 ]]; then al="${alpha/./p}"; [[ "${al}" == *p* ]] || al="${al}p0"; al="_alpha${al}"; fi
    if compgen -G "${ROOT}/logs/WholeBodyTracking/*-$(prefix_of "${ds}")_${algo}${al}_seed${seed}-locomotion/model_0100000.pt" > /dev/null; then continue; fi
    case "${algo}" in bc) t=$((t + 3)) ;; iql) t=$((t + 29)) ;; *) t=$((t + 22)) ;; esac
  done < <(pc_jobs "$1")
  echo $((t / 10))
}
disk_line() {  # <pc>
  local free need; free="$(df -BG --output=avail "${ROOT}" | tail -n 1 | tr -dc 0-9)"; need="$(left_gb "$1")"
  echo "disk: ${free} GB free, the unfinished jobs of ${1} write about ${need} GB; workers take no new job below ${MIN_FREE_GB:-20} GB$([[ "${free}" -ge $((need + ${MIN_FREE_GB:-20})) ]] || echo "  -> NOT ENOUGH, free some disk")"
}

list_check() {  # a md5 list from before the switch would keep the k070s data on r3090 / r7780 and train on it under the new names
  grep -q '  src/.*/fight1_subject3_frames_5000_5241_mj\.npz$' "${MANIFEST}" || { echo "${MANIFEST} is older than this script: git pull (main PC: x2_default_sidecars.sh x2_kick2, commit, push)" >&2; exit 1; }
}
source_check() {  # <x2_grid_data on the SSD>  every file there, room for the copies here
  local sum f need=0 free
  list_check
  while read -r sum f; do
    [[ "${f}" == offline_data/* ]] || continue
    [[ -f "$1/${f}" ]] || { echo "missing in $1: ${f} (nothing was changed)" >&2; exit 1; }
    if [[ ! -f "${ROOT}/${f}" || "$(stat -L -c %s "${ROOT}/${f}")" != "$(stat -L -c %s "$1/${f}")" ]]; then need=$((need + $(stat -L -c %s "$1/${f}"))); fi
  done < "${MANIFEST}"
  mkdir -p "${ROOT}/offline_data/env_specs"; free="$(df -B1 --output=avail "${ROOT}/offline_data" | tail -n 1 | tr -dc 0-9)"
  [[ "${free}" -gt $((need + 1000000000)) ]] || { echo "not enough disk: $((need / 1000000000)) GB to copy, $((free / 1000000000)) GB free (nothing was changed)" >&2; exit 1; }
}

free_check() {  # refuse while grid work runs on this PC
  if [[ -n "$(worker_pids)" ]] || pgrep -f 'holosoma/(offline_train_agent|offline_eval_checkpoints)\.py' > /dev/null; then
    echo "trainings or queue workers still run on this PC: first  bash validation/optional/x2_grid_pcs.sh stop <pc>" >&2; exit 1
  fi
}

old_runs() {  # run dirs under a default name that were trained on another data set (or whose log shows no row count)
  local d ds rows
  for d in "${ROOT}"/logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
    [[ -d "${d}" ]] || continue
    ds="$(dataset_of_run "${d}")"
    [[ "${ds}" == x2_kick2 || "${ds}" == x2_largebox ]] || continue
    rows="$(rows_in_log "${d}")"
    # just started or aborted before the data was read: the queue never takes it for finished, and it may be in training now
    [[ -n "${rows}" || -f "${d}/model_0100000.pt" ]] || continue
    [[ "${rows}" == "$(rows_of "${ds}")" ]] || echo "${d} ${ds} ${rows:-none}"
  done
}

rename_old_runs() {  # gives the runs of old_runs the tag of their data set; nothing is deleted
  local d ds rows p new n=0
  while read -r d ds rows; do
    [[ -n "${d}" ]] || continue
    p="$(prefix_of "${ds}")"; new="${d/-${p}_/-${p}_$(old_tag "${ds}")_}"
    [[ "${new}" != "${d}" && ! -e "${new}" ]] || { echo "cannot rename ${d}" >&2; return 1; }
    mv "${d}" "${new}"; echo "  ${d##*/} (rows ${rows}) -> ${new##*/}"; n=$((n + 1))
  done < <(old_runs)
  echo "  ${n} run(s) renamed"
}

old_name() {  # <path of a data file> -> the name it gets when another file takes its place
  local f="$1" tag=old
  case "${f}" in *_lafan_kick2_*) tag=k070s_s1 ;; *_wbt_fastsac_episode1m_*) tag=rules1210 ;; esac
  echo "${f/_dataset.h5/_${tag}_dataset.h5}"
}

case "${1:-}" in
  check)
    cd "${ROOT}"
    md5sum -c "${MANIFEST}" ;;
  jobs)
    pc_jobs "${2:?pc}" ;;
  data)  # data [dir]   main PC: <dir>/x2_grid_data for the SSD, hard links (no extra disk space), checked against the list
    dir="${2:-${HOME}/x2_grid1211_upload}/x2_grid_data"
    cd "${ROOT}"; mkdir -p "${dir}/offline_data/env_specs"
    while read -r _ f; do [[ "${f}" != offline_data/* ]] || ln -f "${f}" "${dir}/${f}" 2>/dev/null || cp -f "${f}" "${dir}/${f}"; done < "${MANIFEST}"
    grep '  offline_data/' "${MANIFEST}" | (cd "${dir}" && md5sum -c)
    if [[ "$(stat -c %d "${dir}/offline_data")" == "$(stat -L -c %d offline_data)" ]]; then echo "ready: copy the folder ${dir} ($(du -shL "${dir}" | cut -f1)) to the SSD"
    else echo "ready on the SSD: ${dir} ($(du -sh "${dir}" | cut -f1))"; fi ;;
  stop)
    pc="${2:?pc}"; pc_workers "${pc}" > /dev/null
    mapfile -t w < <(worker_pids)
    if [[ "${#w[@]}" == 0 ]]; then echo "no queue workers on this PC"; else
      kill -STOP "${w[@]}" 2>/dev/null || true      # no new run while the tree is listed
      mapfile -t all < <(tree_pids "${w[@]}")
      echo "ending ${#w[@]} worker(s) and the runs they have open:"
      ps -o pid=,etime=,args= -p "$(IFS=,; echo "${all[*]}")" | grep -E 'offline_(train_agent|eval_checkpoints|queue)' | cut -c1-200 || true
      kill "${all[@]}" 2>/dev/null || true
      kill -CONT "${w[@]}" 2>/dev/null || true
      for _ in $(seq 60); do kill -0 "${all[@]}" 2>/dev/null || break; sleep 1; done
      kill -0 "${all[@]}" 2>/dev/null && kill -9 "${all[@]}" 2>/dev/null || true
    fi
    if pgrep -af 'holosoma/(offline_train_agent|offline_eval_checkpoints)\.py' | cut -c1-200; then
      echo "these runs were not started by a worker; end them by PID if they belong to the grid"
    else echo "nothing of the grid runs on this PC now"; fi ;;
  prepare)
    pc="${2:?pc}"; src="${3:?folder with the data (x2_grid_data on the SSD)}"; pc_workers "${pc}" > /dev/null
    [[ "${pc}" != main ]] || { echo "prepare is for r3090 and r7780; the main PC holds the originals" >&2; exit 1; }
    right_pc "${pc}"
    [[ -d "${src}/offline_data" ]] || { echo "no folder ${src}/offline_data: give the folder x2_grid_data" >&2; exit 1; }
    src="$(cd "${src}" && pwd)"
    cd "${ROOT}"
    free_check; source_check "${src}"
    # the clips come with git: a wrong one means that this PC has old code
    grep '  src/' "${MANIFEST}" | md5sum -c --quiet || { echo "the clips are not the present ones: git pull first" >&2; exit 1; }
    echo "== runs trained on an older default data set: renamed, not deleted"
    rename_old_runs
    echo "== data files"
    mkdir -p offline_data/env_specs
    while read -r sum f; do
      [[ "${f}" == offline_data/* ]] || continue
      if [[ -f "${f}" ]] && [[ "$(md5sum < "${f}" | cut -d' ' -f1)" == "${sum}" ]]; then echo "  kept    ${f}"; continue; fi
      [[ -f "${src}/${f}" ]] || { echo "missing in ${src}: ${f}" >&2; exit 1; }
      if [[ -f "${f}" ]]; then
        o="$(old_name "${f}")"
        if [[ "${o}" != "${f}" && ! -e "${o}" ]]; then mv "${f}" "${o}"; echo "  aside   ${f} -> ${o##*/}"
        else o="${f}.old_$(date +%Y%m%d_%H%M%S)"; mv "${f}" "${o}"; echo "  aside   ${f} -> ${o##*/}"; fi
      fi
      cp -f "${src}/${f}" "${f}.part" && mv "${f}.part" "${f}" || { rm -f "${f}.part"; echo "copy of ${f} failed; run the same command again when the cause is gone" >&2; exit 1; }
      echo "  copied  ${f}"
    done < "${MANIFEST}"
    echo "== check"
    md5sum -c "${MANIFEST}"
    echo "ready. Next:  bash validation/optional/x2_grid_pcs.sh start ${pc}" ;;
  renew)
    pc="${2:?pc}"; ssd="${3:?SSD folder that holds x2_grid_data}"; pc_workers "${pc}" > /dev/null
    [[ "${pc}" != main ]] || { echo "renew is for r3090 and r7780" >&2; exit 1; }
    right_pc "${pc}"
    [[ -d "${ssd}/x2_grid_data/offline_data" ]] || { echo "no folder ${ssd}/x2_grid_data: nothing was stopped" >&2; exit 1; }
    ssd="$(cd "${ssd}" && pwd)"; me="${HERE}/x2_grid_pcs.sh"; state="$(state_of "${pc}")"
    if [[ -s "${state}/jobs.txt" && -n "$(worker_pids)" ]]; then
      echo "the new grid runs on this PC already, nothing was stopped. Progress: x2_grid_pcs.sh status ${pc}   results to the SSD: x2_grid_pcs.sh pack ${pc} <SSD>" >&2; exit 1
    fi
    source_check "${ssd}/x2_grid_data"
    for step in "stop ${pc}" "prepare ${pc}" "restart ${pc}" "pack ${pc}"; do  # restart: also right when the queue exists already (runs ended by stop are queued again)
      echo; echo "##### ${step}"
      # shellcheck disable=SC2086
      case "${step}" in prepare*) bash "${me}" ${step} "${ssd}/x2_grid_data" ;; pack*) bash "${me}" ${step} "${ssd}" ;; *) bash "${me}" ${step} ;; esac
    done ;;
  start|restart)
    pc="${2:?pc}"; pc_workers "${pc}" > /dev/null; right_pc "${pc}"; list_check
    cd "${ROOT}"
    md5sum -c --quiet "${MANIFEST}" || { echo "data check failed: see prepare, or copy the files listed in ${MANIFEST}" >&2; exit 1; }
    state="$(state_of "${pc}")"
    if [[ -n "$(worker_pids)" ]]; then
      echo "queue workers are already running on this PC (pgrep -af offline_queue.sh); stop them or let them finish first" >&2
      exit 1
    fi
    old="$(old_runs)"
    if [[ -n "${old}" ]]; then  # the queue would take them for finished cells of the present data
      echo "runs of an older data set stand under the present names (last column: rows in their log). $([[ "${pc}" == main ]] && echo "Rename them (add the tag):" || echo "Run prepare first:")" >&2
      echo "${old}" | sed 's|.*/WholeBodyTracking/|  |' >&2; exit 1
    fi
    # The whole list is queued again at every start, in its order: finished runs and evaluations are skipped, runs that were open at
    # a stop, crash or reboot start over in a new run directory at their old place in the order.
    mkdir -p "${state}"
    if [[ -s "${state}/jobs.txt" ]]; then t="$(date +%Y%m%d_%H%M%S)"; mv "${state}/jobs.txt" "${state}/jobs.${t}.txt"; mv "${state}/next" "${state}/next.${t}"; fi
    pc_jobs "${pc}" | STATE="${state}" bash "${HERE}/offline_queue.sh" add
    disk_line "${pc}"
    n="$(pc_workers "${pc}")"
    # wandb only where the repo-local account file exists (it is not in git); the runs write their own
    # tensorboard events and posthoc_eval.json either way.
    logger="${LOGGER:-$([[ -f "${ROOT}/.wandb.env" ]] && echo wandb || echo disabled)}"
    echo "logger: ${logger}"
    # main PC only: a stricter gate that also counts rollouts and other CUDA jobs (at most 3 GPU jobs in total)
    gate="${HERE}/gpu_gate.sh"
    [[ "${pc}" == main && -f "${gate}" ]] || gate=""
    for i in $(seq 1 "${n}"); do
      log="${ROOT}/validation/logs/${GRID}_${pc}_worker${i}.$(date +%Y%m%d_%H%M%S).log"
      GPU_GATE="${gate}" MAX_GPU_JOBS="${MAX_TRAINERS:-3}" SIM_FREE=1 STATE="${state}" LOGGER="${logger}" MAX_TRAINERS="${MAX_TRAINERS:-3}" nohup bash "${HERE}/offline_queue.sh" worker > "${log}" 2>&1 &
      echo "worker ${i}: pid $! log ${log}"
      sleep 5
    done ;;
  status)
    pc="${2:?pc}"; pc_workers "${pc}" > /dev/null; state="$(state_of "${pc}")"
    if [[ -d "${state}" ]]; then STATE="${state}" bash "${HERE}/offline_queue.sh" status; else echo "no queue yet (${state})"; fi
    declare -A trained evaluated old
    for d in "${ROOT}"/logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ -f "${d}/model_0100000.pt" ]] || continue
      ds="$(dataset_of_run "${d}")"; [[ -n "${ds}" ]] || continue
      if [[ "${ds}" != x2_dance1 && "$(rows_in_log "${d}")" != "$(rows_of "${ds}")" ]]; then old[${ds}]=$((${old[${ds}]:-0} + 1)); continue; fi
      trained[${ds}]=$((${trained[${ds}]:-0} + 1))
      if grep -qs '"100000"' "${d}/posthoc_eval.json"; then evaluated[${ds}]=$((${evaluated[${ds}]:-0} + 1)); fi
    done
    for ds in ${DATASETS}; do
      echo "${ds}: ${trained[${ds}]:-0} trained, ${evaluated[${ds}]:-0} evaluated (this PC has $(pc_jobs "${pc}" | grep -c " ${ds} ") jobs)$([[ -n "${old[${ds}]:-}" ]] && echo ", and ${old[${ds}]} run(s) of an older data set (prepare puts them aside)" || true)"
    done
    echo "jobs of this PC: $(pc_jobs "${pc}" | wc -l); workers alive: $(worker_pids | wc -l) of $(pc_workers "${pc}")"; disk_line "${pc}"
    pgrep -af 'holosoma/(offline_train_agent|offline_eval_checkpoints)\.py' | grep -v 'bash -c' | grep -o -E 'training\.name [^ ]+|checkpoints\.py [^ ]+' | sed 's/^/running: /' || true ;;
  pack)  # pack <pc> [dest dir, e.g. the SSD]   only runs not packed before (ALL=1: every evaluated run)
    pc="${2:?pc}"; dest="${3:-${ROOT}}"
    cd "${ROOT}"
    packed="${ROOT}/validation/logs/x2_grid1211_${pc}_packed.txt"
    mkdir -p "${packed%/*}"; touch "${packed}"
    out="${dest}/x2_grid1211_${pc}_results_$(date +%Y%m%d_%H%M).tar"
    list="$(mktemp)"; runs="$(mktemp)"
    for d in logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ "${d}" == *fast_sac* || "${d}" == *_wbt_rules1210_* ]] && continue
      grep -qs '"100000"' "${d}/posthoc_eval.json" || continue
      if [[ "$(dataset_of_run "${d}")" == x2_largebox && "$(rows_in_log "${d}")" != "$(rows_of x2_largebox)" ]]; then continue; fi
      if [[ "${ALL:-0}" != "1" ]] && grep -qxF -e "${d}" -e "${d/_lafan_kick2_k070s_/_lafan_kick2_}" "${packed}"; then continue; fi
      n_ckpt="$({ ls "${d}"/model_009[1-9]000.pt "${d}"/model_0100000.pt 2>/dev/null || true; } | wc -l)"
      [[ "${n_ckpt}" == 10 ]] || echo "warning: ${d} has ${n_ckpt} of the 10 checkpoints 91k-100k" >&2
      echo "${d}" >> "${runs}"
      ls "${d}"/posthoc_eval.json "${d}"/posthoc_eval.log "${d}"/holosoma_config.yaml "${d}"/events.out.tfevents* \
         "${d}"/train.log "${d}"/model_009[1-9]000.pt "${d}"/model_0100000.pt 2>/dev/null >> "${list}" || true
    done
    n_runs="$(wc -l < "${runs}")"
    if [[ "${n_runs}" == 0 ]]; then
      echo "nothing new to pack (${packed} lists the runs packed before; ALL=1 packs every evaluated run)"
    else
      tar -cf "${out}.part" -T "${list}"
      [[ "$(tar -tf "${out}.part" | wc -l)" == "$(wc -l < "${list}")" ]] || { echo "archive check failed: ${out}.part" >&2; exit 1; }
      mv "${out}.part" "${out}"
      cat "${runs}" >> "${packed}"
      echo "${out}: ${n_runs} runs, $(wc -l < "${list}") files, $(du -h "${out}" | cut -f1)"
    fi
    rm -f "${list}" "${runs}" ;;
  unpack)  # unpack <tar>...   on the main PC: adds the runs under logs/WholeBodyTracking, never overwrites a file
    shift; [[ $# -gt 0 ]] || { echo "unpack <tar>..." >&2; exit 1; }
    cd "${ROOT}"
    skip="$(mktemp)"
    for t in "$@"; do
      # on a full disk tar leaves cut-off files, and --skip-old-files would keep them at the next try
      if [[ "$(df -B1 --output=avail logs/WholeBodyTracking | tail -n 1 | tr -dc 0-9)" -lt $(($(stat -L -c %s "${t}") + 5000000000)) ]]; then
        echo "not enough disk for ${t} ($(du -h "${t}" | cut -f1) + 5 GB); it was not unpacked" >&2; exit 1
      fi
      : > "${skip}"
      while read -r d; do
        ds="$(dataset_of_run "${d}")"; [[ "${ds}" == x2_kick2 || "${ds}" == x2_largebox ]] || continue
        p="$(prefix_of "${ds}")"; if [[ -e "${d/-${p}_/-${p}_$(old_tag "${ds}")_}" ]]; then echo "${d}" >> "${skip}"; fi
      done < <(tar -tf "${t}" | cut -d/ -f1-3 | sort -u)
      tar -xf "${t}" --skip-old-files --anchored --exclude-from="${skip}"
      echo "${t}: $(tar -tf "${t}" | grep -c '/posthoc_eval.json$') runs, $(wc -l < "${skip}") of them here already under the tag of their old data set; into logs/WholeBodyTracking"
    done
    rm -f "${skip}"
    echo "runs of an older default data set among them (packed before prepare):"
    rename_old_runs ;;
  *)
    sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'; exit 1 ;;
esac
