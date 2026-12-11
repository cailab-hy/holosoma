# kick2 height candidates (2026-12-10)

The "middle" reference (kick 2 at 83 cm, `final_20261210/`) failed in the FastSAC collection run: every late episode ends
with bad tracking in clip frames 205-219 (the kick-2 launch). Two lower candidates, standard clip name, common rules applied:

| folder | kick 2 apex | built from | copy of |
|---|---|---|---|
| `k060/` | 59.9 cm | refB (slide x 0.4, kick-2 ratio 0.76) -> common rules | `../kick2/` |
| `k070/` | 68.6 cm | original -> knee speed <= 0.9 x limit -> slide x 0.4, kick-2 ratio 0.85 -> common rules | `../kick2_vlim90_slide40_k085/` |

Runs: `REFS=<folder> TAG=rules1210_k060|k070 MOTIONS=kick2 bash validation/optional/x2_wbt_rules_refs_collect.sh`

## Second-kick posture (2026-12-11)

The landing check (`../landing_check/README_ko.md`) showed that the teachers do not follow the second kick of `k070/` (they hop on the
stance foot, stay more upright, kick higher and drop the foot early). `k070p/` is `k070`'s input with the per-clip adjustment
`../kick2_posture/build_kick2_posture.py --kick 203 253` before the common rules:

| folder | kick 2 apex | built from | copy of |
|---|---|---|---|
| `k070p/` | 68.6 cm | original -> knee speed <= 0.9 x limit -> slide x 0.4, kick-2 ratio 0.85 -> second-kick posture (stance foot planted, pelvis tilt peak 35 deg, CoM over the stance sole, skip travel removed) -> common rules | `../kick2_vlim90_slide40_k085_posture/` |

Run: `REFS=<repo>/validation/results/x2_reference_rules/kick2_candidates/k070p TAG=rules1211_k070p MOTIONS=kick2 bash validation/optional/x2_wbt_rules_refs_collect.sh`

## Step before the second kick (2026-12-11)

The teacher of `k070p/` does not take the step before the second kick (clip frames 188-198: the left foot goes 33 cm in 0.2 s
without leaving the floor while the loaded right foot slides 11 cm; `../landing_check/kick2_prestep_detail.txt`). `k070s/` is
`k070p`'s input with a second per-clip adjustment, `../kick2_posture/build_kick2_prestep.py`, before the common rules:

| folder | kick 2 apex | built from | copy of |
|---|---|---|---|
| `k070s/` | 68.6 cm | ... -> second-kick posture -> step before the second kick (right foot planted from its landing to the kick, heel-off in place; left foot a step of 0.32 s, 5.5 cm high, to the same stance place; CoM path planned for the LIPM zero-moment point) -> common rules | `../kick2_vlim90_slide40_k085_posture_step/` |

Build (the edit and the common rules are run alternately, see `../kick2_posture/README_ko.md`; last pass):
`build_kick2_prestep.py IN_posture.npz OUT_posture_step.npz --left-step 180 196 --right-place -47.5 124 -27.95 --zmp-margin 0.03 --feet-from ../kick2_posture/prestep_feet_pass3_rules_output.npz`, then `run_rules.sh kick2_vlim90_slide40_k085_posture_step OUT_posture_step.npz`

Run: `REFS=<repo>/validation/results/x2_reference_rules/kick2_candidates/k070s TAG=rules1211_k070s MOTIONS=kick2 bash validation/optional/x2_wbt_rules_refs_collect.sh`
