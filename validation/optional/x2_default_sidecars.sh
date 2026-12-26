#!/usr/bin/env bash
# Side files (PRe-CQL weights, ACL quality, EPQ weights) of an X2 default data set and its lines in x2_grid1211.md5, the list of the
# files that r3090 / r7780 must hold. Run on the main PC after a default data set was exchanged. The EPQ file needs the GPU; this waits
# until fewer than 3 GPU compute processes run. Files that exist are kept (move the old ones away first).
#   bash validation/optional/x2_default_sidecars.sh x2_kick2        (or x2_largebox, x2_dance1)
# 2026-12-26: replaces x2_largebox_default_sidecars.sh.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source validation/common.sh
CLIPS=src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking
case "${1:-}" in
  x2_kick2)    H5="${X2_KICK2_H5}";  CLIP="${CLIPS}/fight1_subject3_frames_5000_5241_mj.npz" ;;
  x2_largebox) H5="${X2_H5}";        CLIP="${CLIPS}/sub3_largebox_003_mj.npz" ;;
  x2_dance1)   H5="${X2_DANCE1_H5}"; CLIP="${CLIPS}/dance1_subject3_frames_172_412_mj.npz" ;;
  *) sed -n '2,7p' "$0"; exit 1 ;;
esac
MAN=validation/optional/x2_grid1211.md5
activate_env
require_file "${H5}" "the default data set"
ensure_aw_sidecar "${H5}" 50 "${H5}.aw_weights.npz"
ensure_acl_sidecar "${H5}"
if [[ ! -f "${H5}.epq_is_weight.npz" ]]; then
  until [[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -lt 3 ]]; do sleep 60; done
  log "GPU slot free, computing the EPQ side file"
  ensure_epq_sidecar "${H5}" || { log "[FAIL] EPQ side file"; exit 1; }
fi
python scripts/aw_precompute_weights.py "${H5}" --verify || { log "[FAIL] PRe side file does not belong to this data set"; exit 1; }
log "updating the lines of ${1} in ${MAN}"
tmp="$(mktemp)"
grep -v -F -e "  ${H5}" -e "  ${CLIP}" "${MAN}" > "${tmp}"
md5sum "${H5}" "${H5}.acl_quality.npz" "${H5}.aw_weights.npz" "${H5}.epq_is_weight.npz" "${CLIP}" >> "${tmp}"
sort -k2 "${tmp}" > "${MAN}"
rm -f "${tmp}"
md5sum -c "${MAN}" && log "manifest OK"
finish
