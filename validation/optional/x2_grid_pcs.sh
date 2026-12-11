#!/usr/bin/env bash
# X2 alpha grid (2026-12-11) split over three PCs. Same grid as G1: alpha {0.3, 1, 2, 3, 5} x seeds 1-5 for CQL, PRe-CQL
# (aw_cql), Hong-AW CQL, EPQ and ACL-QL v2, plus BC and IQL with seeds 1-5, on the three X2 datasets
# (largebox rules1210 b0.64 handw3.0, kick2 rules1211 k070s, dance1 rules1210, under their default names since 2026-12-11).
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
#   bash validation/optional/x2_grid_pcs.sh status <pc>      queue position, finished trainings and evaluations
#   bash validation/optional/x2_grid_pcs.sh pack  <pc>       tar of the finished runs (eval results, config, events,
#                                                             checkpoints 91k-100k) to bring back to the main PC
# Files to copy to r3090 / r7780 next to the code (same paths under the repo root), listed in x2_grid1211.md5.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
MANIFEST="${HERE}/x2_grid1211.md5"
ALPHAS="0.3 1 2 3 5"
CQL_FAMILY="cql aw_cql hong_advantage_cql epq acl_ql_v2"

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
    for dataset in x2_largebox x2_kick2 x2_dance1; do
      echo "5 ${dataset} bc -"
      echo "5 ${dataset} iql -"
    done
  fi
}

state_of() { echo "${ROOT}/validation/logs/x2_grid1211_$1"; }

case "${1:-}" in
  check)
    cd "${ROOT}"
    md5sum -c "${MANIFEST}" ;;
  jobs)
    pc_jobs "${2:?pc}" ;;
  start)
    pc="${2:?pc}"; pc_blocks "${pc}" > /dev/null
    cd "${ROOT}"
    md5sum -c --quiet "${MANIFEST}" || { echo "data check failed: copy the files listed in ${MANIFEST}" >&2; exit 1; }
    state="$(state_of "${pc}")"
    if [[ -s "${state}/jobs.txt" ]]; then
      echo "queue exists (${state}), starting workers only"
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
      SIM_FREE=1 STATE="${state}" LOGGER="${logger}" nohup bash "${HERE}/offline_queue.sh" worker > "${log}" 2>&1 &
      echo "worker ${i}: pid $! log ${log}"
      sleep 5
    done ;;
  status)
    pc="${2:?pc}"; state="$(state_of "${pc}")"
    STATE="${state}" bash "${HERE}/offline_queue.sh" status
    trained=0; evaluated=0
    for d in "${ROOT}"/logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ -f "${d}/model_0100000.pt" ]] || continue
      [[ "${d}" == *fast_sac* ]] && continue
      trained=$((trained + 1))
      grep -qs '"100000"' "${d}/posthoc_eval.json" && evaluated=$((evaluated + 1))
    done
    echo "X2 offline runs on this PC: ${trained} trained, ${evaluated} evaluated (of $(pc_jobs "${pc}" | wc -l) jobs)" ;;
  pack)
    pc="${2:?pc}"
    cd "${ROOT}"
    out="x2_grid1211_${pc}_results_$(date +%Y%m%d_%H%M).tar"
    list="$(mktemp)"
    for d in logs/WholeBodyTracking/*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion; do
      [[ "${d}" == *fast_sac* ]] && continue
      grep -qs '"100000"' "${d}/posthoc_eval.json" || continue
      ls "${d}"/posthoc_eval.json "${d}"/posthoc_eval.log "${d}"/holosoma_config.yaml "${d}"/events.out.tfevents* \
         "${d}"/train.log "${d}"/model_009[1-9]000.pt "${d}"/model_0100000.pt 2>/dev/null >> "${list}"
    done
    tar -cf "${out}" -T "${list}"
    echo "${out}: $(grep -c posthoc_eval.json "${list}") evaluated runs, $(du -h "${out}" | cut -f1)"
    rm -f "${list}" ;;
  *)
    sed -n '2,25p' "$0"; exit 1 ;;
esac
