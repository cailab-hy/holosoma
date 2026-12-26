#!/usr/bin/env bash
# Waits until the last pilot chains of round 10 (chain23.sh: alpha 1; chain25.sh: alpha 2, offline seed 2) have ended, then second pass of the switch: these four cells and the teacher of the new data get the default names.
# It must be through before the grid reaches kick2 alpha 2 seed 2 (13th training of main, about 04:00 on 12/27).     stop: end this task
set -uo pipefail
cd /home/cai/holosoma
D=validation/results/x2_reference_rules/kick2_default_20261226; G=validation/results/x2_reference_rules/kick2_g1like/round10_harder/gpu; PY=~/.holosoma_deps/miniconda3/envs/hssim/bin/python
until grep -q "chain23 .*all done" validation/logs/kick2_r10_chain23.log && grep -q "chain25 .*all done" validation/logs/kick2_r10_chain25.log; do
  [[ $(date +%Y%m%d%H%M) -lt 202612270200 ]] || { echo "NOT DONE at 02:00: look at chain23 / chain25 / hold_cells.py, then start  do 2  by hand"; exit 1; }
  sleep 15
done
echo "[$(date +%T)] both chains have ended"; touch $G/cache/release_120r; sleep 20
for i in $(seq 40); do
  if CUDA_VISIBLE_DEVICES="" $PY -B $D/kick2_default.py do 2 > $D/do2.txt 2>&1; then echo "[$(date +%T)] pass 2 done"; tail -n 3 $D/do2.txt | cut -c1-200; break; fi
  echo "[$(date +%T)] pass 2 refused: $(tail -n 1 $D/do2.txt | cut -c1-200)"; sleep 60
done
grep -q "PASS 2 FINISHED" $D/do2.txt || { echo "PASS 2 DID NOT RUN: see $D/do2.txt"; exit 1; }
python3 validation/optional/x2_grid_table.py 2>/dev/null | sed -n '1,14p'; bash validation/optional/x2_grid_pcs.sh status main
