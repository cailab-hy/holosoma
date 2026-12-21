#!/usr/bin/env bash
# X2 alpha grid (2026-12-11) split over three PCs. Same grid as G1: alpha {0.3, 1, 2, 3, 5} x seeds 1-5 for CQL, PRe-CQL
# (aw_cql), Hong-AW CQL, EPQ and ACL-QL v2, plus BC and IQL with seeds 1-5, on the three X2 datasets
# (largebox rules1210 b0.64 handw3.0, kick2 rules1211 k070s, dance1 rules1210, under their default names since 2026-12-11).
# 2026-12-21: the largebox default (clip, data set, teacher) is now lb_fwd_lw3 collection seed 1; the largebox runs on the
# old data set were moved to /home/cai/holosoma_trash/cleanup_20261221_largebox. DATASETS="x2_largebox" limits every
# command to the largebox blocks and uses its own queue (STATE=validation/logs/x2_grid1211_<pc>_x2_largebox):
#   DATASETS=x2_largebox bash validation/optional/x2_grid_pcs.sh start main
# start/restart: workers wait while 3 GPU trainers/evaluations of any kind run (MAX_TRAINERS=3 unless set).
# Training runs without the simulator (SIM_FREE=1, training.sim_free); every run is then evaluated on its last 10
# checkpoints (91k-100k) by offline_queue.sh as usual.
#
# A (motion, seed) block (25 CQL-family runs) always stays on one PC, so every method/alpha comparison within a seed
# is made on the same hardware.
#   main   RTX 6000 Ada 48 GB, 3 workers: seeds 1-2 of every motion, seed 3 of largebox and kick2, BC/IQL of its blocks
#          and of seed 5
#   r3090  RTX 3090 24 GB, 2 workers:     seed 3 of dance1, seed 4 of every motion, BC/IQL of its blocks
#   r7780  RTX 5000 Ada Laptop 16 GB, 1 worker: seed 5 of every motion (CQL family only)
#
#   bash validation/optional/x2_grid_pcs.sh check            datasets, sidecars and env specs against x2_grid1211.md5
#   bash validation/optional/x2_grid_pcs.sh jobs  <pc>       print the job lines of <pc>
#   bash validation/optional/x2_grid_pcs.sh start <pc>       queue the jobs once (STATE=validation/logs/x2_grid1211_<pc>)
#                                                             and start the workers in the background (nohup)
#   bash validation/optional/x2_grid_pcs.sh restart <pc>     after a crash / reboot (no workers running): queue the whole
#                                                             list again (finished runs and evals are skipped), start workers
#   bash validation/optional/x2_grid_pcs.sh status <pc>      queue position, finished trainings and evaluations
#   bash validation/optional/x2_grid_pcs.sh pack  <pc> [dir]  tar of the evaluated runs not packed before (eval results,
#                                                             config, events, checkpoints 91k-100k), written to [dir]
#                                                             (e.g. the SSD; not FAT32, the tar is tens of GB)
#   bash validation/optional/x2_grid_pcs.sh unpack <tar>...  on the main PC: add the packed runs to logs/WholeBodyTracking
# Files to copy to r3090 / r7780 next to the code (same paths under the repo root), listed in x2_grid1211.md5.
# Step-by-step guide per PC (Korean): validation/optional/x2_grid1211_README_ko.md
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
MANIFEST="${HERE}/x2_grid1211.md5"
ALPHAS="0.3 1 2 3 5"
CQL_FAMILY="cql aw_cql hong_advantage_cql epq acl_ql_v2"
ALL_DATASETS="x2_largebox x2_kick2 x2_dance1"
DATASETS="${DATASETS:-${ALL_DATASETS}}"
for _d in ${DATASETS}; do [[ " ${ALL_DATASETS} " == *" ${_d} "* ]] || { echo "unknown dataset '${_d}' (${ALL_DATASETS})" >&2; exit 1; }; done
in_datasets() { [[ " ${DATASETS} " == *" $1 "* ]]; }

pc_blocks() {  # <pc> -> "<dataset>:<seed>" blocks of 25 CQL-family runs, in run order (seed 1 of every motion first)
  case "$1" in
    main)  echo "x2_largebox:1 x2_kick2:1 x2_dance1:1 x2_largebox:2 x2_kick2:2 x2_dance1:2 x2_largebox:3 x2_kick2:3" ;;
    r3090) echo "x2_dance1:3 x2_largebox:4 x2_kick2:4 x2_dance1:4" ;;
    r7780) echo "x2_largebox:5 x2_kick2:5 x2_dance1:5" ;;
    *) echo "unknown pc '$1' (main, r3090, r7780)" >&2; return 1 ;;
  esac
}

pc_workers() {
  case "$1" in main) echo 3 ;; r3090) echo 2 ;; r7780) echo 1 ;; esac
}

pc_jobs() {  # <pc>
  local pc="$1" block dataset seed alpha algo
  for block in $(pc_blocks "${pc}"); do
    dataset="${block%%:*}"; seed="${block##*:}"
    in_datasets "${dataset}" || continue
    if [[ "${pc}" != r7780 ]]; then
      echo "${seed} ${dataset} bc -"
      echo "${seed} ${dataset} iql -"
    fi
    for alpha in ${ALPHAS}; do
      for algo in ${CQL_FAMILY}; do
        echo "${seed} ${dataset} ${algo} ${alpha}"
      done
    done
  done
  if [[ "${pc}" == main ]]; then  # BC / IQL of the r7780 seed, which runs one job at a time
    for dataset in ${DATASETS}; do
      echo "5 ${dataset} bc -"
      echo "5 ${dataset} iql -"
    done
  fi
}

state_of() {  # one queue per PC, a separate one when DATASETS limits the grid (e.g. x2_grid1211_main_x2_largebox)
  if [[ "${DATASETS}" == "${ALL_DATASETS}" ]]; then echo "${ROOT}/validation/logs/x2_grid1211_$1"
  else echo "${ROOT}/validation/logs/x2_grid1211_$1_${DATASETS// /_}"; fi
}

case "${1:-}" in
  check)
    cd "${ROOT}"
    md5sum -c "${MANIFEST}" ;;
  jobs)
    pc_jobs "${2:?pc}" ;;
  start|restart)
    pc="${2:?pc}"; pc_blocks "${pc}" > /dev/null
    cd "${ROOT}"
    md5sum -c --quiet "${MANIFEST}" || { echo "data check failed: copy the files listed in ${MANIFEST}" >&2; exit 1; }
    state="$(state_of "${pc}")"
    if pgrep -f "offline_queue.sh worker" > /dev/null; then
      echo "queue workers are already running on this PC (pgrep -af offline_queue.sh); stop them or let them finish first" >&2
      exit 1
    fi
    if [[ "$1" == restart ]]; then
      # After a crash or reboot: the jobs that were running are gone from the queue, so queue the whole list again.
      # Finished trainings and evaluations are skipped, unfinished runs start over in a new run directory.
      pc_jobs "${pc}" | STATE="${state}" bash "${HERE}/offline_queue.sh" add
    elif [[ -s "${state}/jobs.txt" ]]; then
      echo "queue exists (${state}), starting workers only (after a crash use: restart ${pc})"
    else
      mkdir -p "${state}"
      pc_jobs "${pc}" | STATE="${state}" bash "${HERE}/offline_queue.sh" add
    fi
    n="$(pc_workers "${pc}")"
    # wandb only where the repo-local account file exists (it is not in git); the runs write their own
    # tensorboard events and posthoc_eval.json either way.
    logger="${LOGGER:-$([[ -f "${ROOT}/.wandb.env" ]] && echo wandb || echo disabled)}"
    echo "logger: ${logger}"
    for i in $(seq 1 "${n}"); do
      log="${ROOT}/validation/logs/x2_grid1211_${pc}_worker${i}.$(date +%Y%m%d_%H%M%S).log"
      SIM_FREE=1 STATE="${state}" LOGGER="${logger}" MAX_TRAINERS="${MAX_TRAINERS:-3}" nohup bash "${HERE}/offline_queue.sh" worker > "${log}" 2>&1 &
      echo "worker ${i}: pid $! log ${log}"
      sleep 5
    done ;;
  status)
    pc="${2:?pc}"; state="$(state_of "${pc}")"
    if [[ -d "${state}" ]]; then STATE="${state}" bash "${HERE}/offline_queue.sh" status; else echo "no queue yet (${state})"; fi
    trained=0; evaluated=0
    for d in "${ROOT}"/logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ -f "${d}/model_0100000.pt" ]] || continue
      [[ "${d}" == *fast_sac* ]] && continue
      case "${d}" in *_lafan_kick2_*) ds=x2_kick2 ;; *_lafan_dance1_*) ds=x2_dance1 ;; *_lafan_*) continue ;; *) ds=x2_largebox ;; esac
      in_datasets "${ds}" || continue
      trained=$((trained + 1))
      grep -qs '"100000"' "${d}/posthoc_eval.json" && evaluated=$((evaluated + 1))
    done
    echo "X2 offline runs on this PC: ${trained} trained, ${evaluated} evaluated (of $(pc_jobs "${pc}" | wc -l) jobs)" ;;
  pack)  # pack <pc> [dest dir, e.g. the SSD]   only runs not packed before (ALL=1: every evaluated run)
    pc="${2:?pc}"; dest="${3:-${ROOT}}"
    cd "${ROOT}"
    packed="${ROOT}/validation/logs/x2_grid1211_${pc}_packed.txt"
    touch "${packed}"
    out="${dest}/x2_grid1211_${pc}_results_$(date +%Y%m%d_%H%M).tar"
    list="$(mktemp)"; runs="$(mktemp)"
    for d in logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ "${d}" == *fast_sac* ]] && continue
      grep -qs '"100000"' "${d}/posthoc_eval.json" || continue
      if [[ "${ALL:-0}" != "1" ]] && grep -qxF "${d}" "${packed}"; then continue; fi
      n_ckpt="$(ls "${d}"/model_009[1-9]000.pt "${d}"/model_0100000.pt 2>/dev/null | wc -l)"
      [[ "${n_ckpt}" == 10 ]] || echo "warning: ${d} has ${n_ckpt} of the 10 checkpoints 91k-100k" >&2
      echo "${d}" >> "${runs}"
      ls "${d}"/posthoc_eval.json "${d}"/posthoc_eval.log "${d}"/holosoma_config.yaml "${d}"/events.out.tfevents* \
         "${d}"/train.log "${d}"/model_009[1-9]000.pt "${d}"/model_0100000.pt 2>/dev/null >> "${list}"
    done
    n_runs="$(wc -l < "${runs}")"
    if [[ "${n_runs}" == 0 ]]; then
      echo "nothing new to pack (${packed} lists the runs packed before; ALL=1 packs every evaluated run)"
    else
      tar -cf "${out}" -T "${list}"
      [[ "$(tar -tf "${out}" | wc -l)" == "$(wc -l < "${list}")" ]] || { echo "archive check failed: ${out}" >&2; exit 1; }
      cat "${runs}" >> "${packed}"
      echo "${out}: ${n_runs} runs, $(wc -l < "${list}") files, $(du -h "${out}" | cut -f1)"
    fi
    rm -f "${list}" "${runs}" ;;
  unpack)  # unpack <tar>...   on the main PC: adds the runs under logs/WholeBodyTracking, never overwrites a file
    shift; [[ $# -gt 0 ]] || { echo "unpack <tar>..." >&2; exit 1; }
    cd "${ROOT}"
    for t in "$@"; do
      tar -xf "${t}" --skip-old-files
      echo "${t}: $(tar -tf "${t}" | grep -c '/posthoc_eval.json$') runs unpacked into logs/WholeBodyTracking"
    done ;;
  *)
    sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'; exit 1 ;;
esac
