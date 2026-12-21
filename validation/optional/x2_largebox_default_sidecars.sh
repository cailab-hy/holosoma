#!/usr/bin/env bash
# 2026-12-21: sidecars of the new X2 largebox default data set (lb_fwd_lw3 collection seed 1, renamed to the default name),
# then the largebox lines of x2_grid1211.md5 (the files r3090 / r7780 must copy). The EPQ sidecar runs on the GPU, so this
# waits until fewer than 3 GPU compute processes run (at most 3 GPU jobs at a time).
#   bash validation/optional/x2_largebox_default_sidecars.sh
set -uo pipefail
cd /home/cai/holosoma
source validation/common.sh
H5="offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5"
MAN=validation/optional/x2_grid1211.md5
activate_env
require_file "${H5}" "the X2 largebox default data set"
ensure_aw_sidecar "${H5}" 50 "${H5}.aw_weights.npz"
ensure_acl_sidecar "${H5}"
if [[ ! -f "${H5}.epq_is_weight.npz" ]]; then
  # WAIT_LOGS: lane logs of other GPU work that must have ended first (a "[done] eval" or "[FAIL]" line in each), so a
  # lane that is still waiting for its own start cannot make this the 4th GPU job
  for f in ${WAIT_LOGS:-}; do
    until grep -qE "\[done\] eval|\[FAIL\]" "${f}" 2>/dev/null; do sleep 60; done
  done
  until [[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -lt 3 ]]; do sleep 60; done
  log "GPU slot free, computing the EPQ sidecar"
  ensure_epq_sidecar "${H5}" || { log "[FAIL] EPQ sidecar"; exit 1; }
fi
log "updating the largebox lines of ${MAN}"
tmp="$(mktemp)"
grep -v "  ${H5}" "${MAN}" > "${tmp}"
md5sum "${H5}" "${H5}.acl_quality.npz" "${H5}.aw_weights.npz" "${H5}.epq_is_weight.npz" > "${tmp}.lb"
cat "${tmp}.lb" "${tmp}" > "${MAN}"
rm -f "${tmp}" "${tmp}.lb"
md5sum -c "${MAN}" && log "manifest OK"
finish
