#!/usr/bin/env bash
# Build one rule-processed reference with its logs:  run_rules.sh NAME IN.npz [apply_reference_rules.py options]
#   NAME/<IN's file name>        the processed clip (same schema, frame count, fps and file name)
#   NAME/build.log               the exact commands and the tool's output
#   NAME/report.json             phases, touchdowns, placement changes, self-checks (apply_reference_rules.py --report)
#   NAME/measure_before.json, measure_after.json, measure.txt    measure_reference_feet.py --events --json
#   NAME/check.txt, check.json   check_reference_rules.py (before vs after)
#   NAME/smooth.txt, smooth.json check_reference_smoothness.py (new one-frame glitches / reversals, acceleration table)
# Run from the repo root (retargeting python: mujoco, cvxpy).
set -u
HERE=validation/results/x2_reference_rules
PY=${PY:-$HOME/.holosoma_deps/miniconda3/envs/hsretargeting/bin/python}
MJCF=src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml
URDF=src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf
name=$1; in=$2; shift 2
out=$HERE/$name; mkdir -p "$out"
clip=$out/$(basename "$in")
run() { echo "\$ $*"; "$@"; echo "[exit $?]"; }
{
  echo "# $(date '+%Y-%m-%d %H:%M:%S')  cwd: $(pwd)"
  run "$PY" -B $HERE/apply_reference_rules.py "$in" "$clip" --report "$out/report.json" "$@"
} > "$out/build.log" 2>&1
{
  run "$PY" -B $HERE/measure_reference_feet.py --mjcf $MJCF --events --json "$out/measure_before.json" "$in"
  run "$PY" -B $HERE/measure_reference_feet.py --mjcf $MJCF --events --json "$out/measure_after.json" "$clip"
} > "$out/measure.txt" 2>&1
{
  run "$PY" -B $HERE/check_reference_rules.py --mjcf $MJCF --urdf $URDF "$in" "$clip" --json "$out/check.json"
} > "$out/check.txt" 2>&1
{
  run "$PY" -B $HERE/check_reference_smoothness.py "$in" "$clip" --json "$out/smooth.json"
} > "$out/smooth.txt" 2>&1
tail -n 3 "$out/build.log" | cut -c1-200
tail -n 2 "$out/smooth.txt" | cut -c1-200
tail -n 2 "$out/check.txt" | cut -c1-600
