# AgiBot X2 Ultra, offline algorithms, seed 1 (2026-11-19/20)

> kick2 rows updated 2026-11-21: re-run on the dataset collected with the refB reference (X2-only edits: post-kick-1
> stance-foot slide shortened, second kick lowered 0.82 -> 0.62 m; validation/results/x2_kick2_saturation/variant_choice.md,
> data/robots/x2/README.md). The previous kick2 results (old reference) were: success BC 25.3, IQL 24.8, CQL 0.0,
> ACL-QL v2 0.1, Hong-AW 0.0, EPQ 0.0, PRe-CQL 0.9; their dataset and run directories were moved out of the repository.
> largebox and dance1 rows are unchanged.

Protocol: 100k iterations, alpha = cql_weight = 5, trained with `--training.offline-eval False`, checkpoints
91k-100k evaluated afterwards with `offline_eval_checkpoints.py` (4096 episodes each, the training-time
protocol); values are the mean of the 10 evaluations. Lanes: `validation/optional/x2_wbt_offline_posthoc.sh`.

| Motion | BC | IQL | CQL | ACL-QL v2 | Hong-AW CQL | EPQ | PRe-CQL |
|---|---|---|---|---|---|---|---|
| largebox success % | 22.6 | 65.9 | 9.8 | 4.4 | 0.0 | 26.3 | **71.7** |
| kick2 success %    | 17.8 | 30.8 | 0.0 | 3.2 | 0.0 | 0.0 | **38.5** |
| dance1 success %   | 60.0 | **90.9** | 82.8 | 65.9 | 81.4 | 88.8 | 89.3 |
| largebox return | 22.8 | 40.5 | 21.0 | 18.9 | 14.1 | 28.3 | **42.3** |
| kick2 return    | 21.4 | 36.0 | 21.8 | 23.3 | 20.9 | 22.4 | **39.2** |
| dance1 return   | 34.7 | **45.5** | 42.6 | 37.3 | 41.9 | 44.9 | 45.1 |
