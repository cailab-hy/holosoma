#!/usr/bin/env python3
"""pilot_compare.py (validation/results/x2_largebox_reference_fix) with the 2026-12-10 common-rules largebox dataset added.

usage (repo root), as pilot_compare.py:
  hssim:        python validation/results/x2_reference_rules/largebox/tools/pilot_compare_rules1210.py h5 OUT_DIR [ids]
  retargeting:  python validation/results/x2_reference_rules/largebox/tools/pilot_compare_rules1210.py fk OUT_DIR
ids: rules1210 plus those of pilot_compare.py (cap22fc, waist48, g1matchedhp, g1, ...)
"""
import os
import sys

sys.path.insert(0, "validation/results/x2_largebox_reference_fix")
import pilot_compare as pc  # noqa: E402

NAME = "X2 rules1210 b0.64"
pc.DATASETS[NAME] = ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
                     "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz")
pc.IDS[NAME] = "rules1210"

if __name__ == "__main__":
    stage, out = sys.argv[1], sys.argv[2]
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    {"h5": pc.stage_h5, "fk": pc.stage_fk}[stage](out, only)
