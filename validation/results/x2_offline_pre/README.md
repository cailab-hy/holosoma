# X2 offline PRe-CQL (aw_cql) runs, current soft gains

## dance1, alpha 3, seed 1 (2026-12-09)

- Command: `bash validation/optional/x2_wbt_sweep.sh run-one 1 dance1 aw_cql 3`.
- Dataset: `offline_data/x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5`, collected with soft
  gains on 2026-12-07. The AW sidecar was rebuilt for it and passes `--verify`.
- Run dir: `logs/WholeBodyTracking/20261209_073640-x2_ultra_29dof_wbt_lafan_dance1_aw_cql_alpha3p0_seed1-locomotion`.
- Post-hoc evaluation: checkpoints 91k-100k, 4096 episodes each, `offline_eval_checkpoints.py`. The raw results are in
  `x2_dance1_aw_cql_alpha3_seed1_posthoc_eval.json`.

| ckpt | success % | bad tracking % | timeout % |
|---|---|---|---|
| 91000 | 98.88 | 0.73 | 0.39 |
| 92000 | 99.00 | 0.39 | 0.61 |
| 93000 | 99.46 | 0.15 | 0.39 |
| 94000 | 99.02 | 0.49 | 0.49 |
| **95000** | **99.58** | **0.15** | **0.27** |
| 96000 | 98.10 | 1.34 | 0.56 |
| 97000 | 99.22 | 0.24 | 0.54 |
| 98000 | 98.63 | 0.98 | 0.39 |
| 99000 | 99.19 | 0.32 | 0.49 |
| 100000 | 98.97 | 0.54 | 0.49 |

- Last-10 mean is 99.01%.
- The best checkpoint is `model_0095000.pt` / `.onnx` in the run dir.
- With 4096 episodes the binomial SE is about 0.15 pp. Most checkpoints from 93k to 99k are therefore within noise of
  each other; 96k and 98k are clearly lower.
- For comparison: the old-gain X2 run (seed 1) reached 94.5%, and G1 averages 97.5% over 5 seeds (alpha 3, final10).
